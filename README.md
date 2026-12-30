# CTA: compute-trace-analysis

CTA compares performance traces and shows what changed between two runs.

![One GPT-2 training step at two batch sizes](https://raw.githubusercontent.com/cabhinaba3/compute-trace-analysis/main/examples/gpt2_batch_size/plot.png)

*One step of GPT-2 training. After computing, the GPU waits for the last gradients, for about as long with the small batch as with the large one. The traces are generated from the times of real runs, see [the example](https://github.com/cabhinaba3/compute-trace-analysis/blob/main/examples/gpt2_batch_size/README.md).*

## Install

You need Linux or macOS and Python 3.12 or newer.

```bash
pip install "compute-trace-analysis[viz]"
```

`viz` is for the plots. If there is no wheel for your system, pip compiles CTA and needs a C compiler.

## Use

```bash
cta profile cprofile -o runs/v1 -- python train.py    # record a run, or use traces you have
cta compare runs/v1 runs/v2                           # compare two runs
cta plot runs/v1 runs/v2 --kind topk                  # plot what changed
```

CTA reads traces from PyTorch (Kineto), Nsight Systems, Nsight Compute, JAX, TensorRT, Chakra, GOAL and Jetson (jtop).

## Read more

- [Examples](https://github.com/cabhinaba3/compute-trace-analysis/blob/main/examples/README.md)
- [Using CTA](https://github.com/cabhinaba3/compute-trace-analysis/blob/main/docs/usage.md): plots, gates for CI, several GPUs, Python
- [Adding your own formats and plots](https://github.com/cabhinaba3/compute-trace-analysis/blob/main/docs/extending.md)
- [Contributing](https://github.com/cabhinaba3/compute-trace-analysis/blob/main/CONTRIBUTING.md)

## License

[GPL-2.0](https://github.com/cabhinaba3/compute-trace-analysis/blob/main/LICENSE). To cite CTA, see [CITATION.cff](https://github.com/cabhinaba3/compute-trace-analysis/blob/main/CITATION.cff).
