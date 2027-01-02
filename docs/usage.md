# Using CTA

`cta --help` and `cta <command> --help` list every option. `cta list` shows the trace formats, comparisons, plots and export formats.

## Record a run

```bash
cta profile cprofile -o runs/v1 -- python train.py
```

This runs the command under a profiler and saves the result in a folder that every other command can read. `cta list` shows the other profilers, such as `nsys`, `kineto` and `tensorrt`. Options of a profiler go in `--opt`, for example `cta profile nsys --opt trace=cuda,nvtx -- python train.py`. If the profiler has no such option, CTA prints the ones it has before the run starts. You can also skip this and give CTA traces you already have.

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
- For several gates, repeat the option or use commas: `--gate "mean_step_ms:5%,total_kernel_ms:10%"`. Two different limits for the same metric are an error.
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

## See what CTA does

```bash
cta compare a b -v                               # what CTA does, on stderr
cta compare a b -vv                              # every detail
cta compare a b --log-level info,ingest=debug    # every detail of one part
cta compare a b --log-file run.jsonl             # every detail, in a file
```

These options work with every command, before or after its name. The output on stdout stays the same, so `--format json` can still be piped.

With `-v`, a comparison of two traces takes 10 to 20 lines. These are some of the lines of `cta compare a b --max-steps 2 --gate mean_step_ms:5,p99_latency_ms:5 --allow-missing-gates -v`, without the time at the start:

```
INFO    ingest.discovery: found traces source=a label=a files_by_format={"nsys":1} world_size_by_format={"nsys":1}
INFO    ingest.cache: not read from the cache group=a trial=0 format=nsys reason="the cache folder is new or empty" entry=c3cbe50d
INFO    adapters.nsys.reader: 19 of 583 kernels and copies were launched outside every step group=a trial=0 format=nsys
INFO    ingest.cache: ingest of 1 file(s) group=a trial=0 format=nsys entry=c3cbe50d table_rows={"kernels":583,"network_ops":1,"steps":40,"runtime":28,"osrt":0,"gpu_metrics":1501172,"runtime_calls":3225} dur_ms=1805.801
INFO    engine: running 4 of 14 aspect(s) selected=["latency","kernels","overlap","network"]
INFO    analysis.step_slicing: rows that the rank, device and step options leave group=a table_rows_before={"steps":40,"kernels":583,"network_ops":1} table_rows_after={"steps":2,"kernels":30,"network_ops":0}
INFO    gating: gate passed metric=mean_step_ms aspect=latency candidate=b baseline_mean=260.0864805 candidate_mean=180.7159765 regression_pct=-30.516966451856764 allowed_pct=5.0 lower_is_better=true direction=declared failed=false
WARNING engine: gates not checked, because no aspect reports them metrics=["p99_latency_ms"]
```

The `adapters` lines say what the reader of a format guessed or left out. With `-vv` they also say which rank each file got and why. These lines are saved with the cached tables, so you see them on every run. The ones that were repeated from the cache end in `from_cache=true`.

A `WARNING` is something that probably makes the result differ from what you wanted, such as a gate that was not checked, or the same trace given twice.

`--log-file` adds to the file if it is already a CTA log, and refuses any other file. Each line is a JSON object. In a script, use the `event` name and the fields in `data`, because the text in `msg` can change:

```bash
jq -r 'select(.event == "cache.miss") | [.data.group, .data.reason] | @tsv' run.jsonl  # why a trace was read again
jq 'select(.event == "aspects.skipped") | .data.reasons' run.jsonl  # why an aspect did not run
jq -c 'select(.event == "slice.done") | .data' run.jsonl  # rows before and after --ranks, --devices and the step options
jq -r 'select(.event == "gate.checked") | .data | [.metric, .candidate, .regression_pct, .allowed_pct] | @tsv' run.jsonl  # what each gate compared
jq -r 'select(.event == "aspect.run") | [.data.dur_ms, .data.aspect] | @tsv' run.jsonl | sort -n  # the time of each aspect
```

CTA prints a warning, for example about a trace without step markers or without a rank you asked for with `--ranks`, as one line on stderr, also without these options. The log file gets it too:

```bash
jq -c 'select(.level == "warning") | [.msg, .data]' run.jsonl
```

The file can contain paths, file names and kernel names from your traces, so read it before you attach it to an issue. JAX and the TensorBoard handler of PyTorch, for example, put the host name in the file name of a trace. The arguments of a program that `cta profile` runs are not logged, only its name and how many there are. An error or warning can contain them, so for that command the log only has the type of an error and the event name of a warning.

To log every run, set `CTA_LOG` to a level such as `info` or `info,ingest=debug`. `-v` and `--log-level` replace it.

`cta profile -v` shows the profiler, the rank and the launcher variable it comes from, how long your program ran and its exit code, how much the profiler wrote and the rows in each table. `kineto`, `jax` and `chakra` run inside the process of your program. That process writes to the same log, with the same `run` and its own `pid`. Under a launcher such as `torchrun`, all ranks can share one log file: what CTA logs about the profiling has the `rank`, and `run` tells which other records belong to it. CTA's logging is off while your program runs, and it doesn't change the program's own. To see why a capture failed or has no GPU work:

```bash
cta profile kineto --log-file run.jsonl -o runs/v1 -- python train.py
jq -c 'select(.event == "kineto.activities" or .event == "inproc.end") | [.pid, .msg, .data]' run.jsonl
```

With `cta profile`, put `--` before your program. Without it, a `-v`, `--log-level` or `--log-file` after the program is an error, because CTA can't tell whom it is for:

```bash
cta profile cprofile -v -- python -m pytest -v    # the second -v is for pytest
```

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
