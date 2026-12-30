# Using CTA

`cta --help` and `cta <command> --help` list every option. `cta list` shows the trace formats, comparisons, plots and export formats.

## Record a run

```bash
cta profile cprofile -o runs/v1 -- python train.py
```

This runs the command under a profiler and saves the result in a folder that every other command can read. `cta list` shows the other profilers, such as `nsys`, `kineto` and `tensorrt`. You can also skip this and give CTA traces you already have.

## Trace formats

| Tool | Files |
| --- | --- |
| PyTorch Kineto | `.json`, `.json.gz` |
| Nsight Systems | `.sqlite`, `.nsys-rep` |
| Nsight Compute | `.csv`, `.ncu-rep` (needs the `ncu` extra) |
| JAX / XProf | `.trace.json.gz`, `.xplane.pb`, `.pftrace` |
| TensorRT `trtexec` | the JSON exports |
| Chakra | `.et`, host trace `.json` |
| GOAL | `.goal`, `.bin` |
| Jetson `jtop` | `.json` |

Install an extra with, for example, `pip install "compute-trace-analysis[ncu]"`. The others are `viz` for plots and `jax` for the upstream `xprof` tools.

## Look at one run

```bash
cta inspect path/to/trace                    # what is in it
cta analyze path/to/trace --warmup-steps 2   # its numbers, without the first two steps
```

## Compare runs

```bash
cta compare baseline.json.gz candidate.json.gz --labels Baseline,Candidate --warmup-steps 1
cta compare a b --aspects network,kernels
```

The first run is the baseline. You can give several candidates, or list everything in a [manifest](../examples/resnet50_precision/README.md#the-manifest).

To save the result, add `--out-dir DIR --export markdown,csv,json,pdf`. `--format json` prints it as JSON.

## Plots

```bash
cta plot a b --kind breakdown --format svg
cta plot --list-kinds
```

Plots need the `viz` extra: `pip install "compute-trace-analysis[viz]"`.

## Fail on a regression

```bash
cta compare a b --gate "mean_step_ms:5%"
```

The command exits with code 2 if the candidate is more than 5% worse than the baseline.

- "Worse" depends on the metric: longer for `mean_step_ms`, lower for `throughput_per_s`. The sign of the number is ignored.
- With several candidates, each one is checked against the baseline.
- A gate on a metric without a percent change is an error. That happens when a run doesn't have the metric, or when the baseline is 0 and the candidate isn't. `--allow-missing-gates` skips such gates.

## What a regression costs

Give CTA your price, and a failed gate also shows a monthly estimate:

```bash
cta compare a.json b.json --gate "mean_step_ms:5%" --warmup-steps 1 \
    --cost-per-gpu-hour 2.50 --gpus 64 --hours-per-month 720
```

```
✗ Gate failed on 'mean_step_ms' (latency, b): regressed by 8.00%, more than the allowed 5.00%
  Estimated cost: +$9,216/month if the same work is still done (+8.00% run time × 64 GPUs × 720 h × $2.50; 10 steps, 1 warm-up step skipped, 1 run each)
```

The hours are per GPU, so 720 is a whole 30-day month. `--currency EUR` changes the label but converts nothing. In a manifest, put the same names under `config`: `cost: {cost_per_gpu_hour: 2.50, gpus: 64, hours_per_month: 720}`.

Before you rely on the amount:

- Skip the warm-up steps. In a short run, start-up can be most of the amount. A run with no more steps than `--warmup-steps` has none skipped, and the line shows that.
- Compare runs that do the same work per step. A larger batch takes longer and looks like a slowdown.
- The amount covers the whole regression, including the part the gate allows.
- Only `mean_step_ms` and `throughput_per_s` get an amount. Both measure the same slowdown, so don't add them up. Throughput also counts the time between steps, so gate it to catch stalls there.
- Record each version at least twice. With two groups of two or more runs, a change that could be noise gets no amount, though the gate still fails. With single runs, or three or more groups, nothing checks for noise.

## Several GPUs

Either profile the launcher with nsys, or give each rank its own folder and analyze the folder above them:

```bash
cta profile nsys -o runs/ddp -- torchrun --nproc_per_node 2 train.py
torchrun --nproc_per_node 2 --no-python bash -c 'cta profile kineto -o "runs/ddp/rank$RANK" -- python train.py'
```

CTA can only split a run into steps if your script marks them: `ProfilerStep#N` ranges for Kineto, or NVTX ranges such as `step_3` for nsys.

## Check that two traces describe the same work

```bash
cta verify-equivalence trace_a trace_b
```

This checks a GOAL schedule against the Chakra trace it was made from: the number of ranks, the compute time and the bytes sent. These are totals, so also [plot who sends to whom](../examples/chakra_goal/README.md).

## Python

```python
import cta

report = cta.compare("baseline.json.gz", "candidate.json.gz",
                     labels=["Baseline", "Candidate"], warmup_steps=1)
kernels = report.to_polars("kernels", table="by_family")
report.plot("topk", "kernels.pdf")
```

- `cta.analyze(path)` reads a single run.
- `cta.profile_command("nsys", ["python", "train.py"], out_dir="runs/gpu")` records a command.
- `with cta.profile("cprofile", out_dir="runs/v1"):` records a block of code.
- `cta.CostInputs(cost_per_gpu_hour=2.50, gpus=64, hours_per_month=720)` is the `cost` argument of `cta.compare`.
