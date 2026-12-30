# Examples

Each folder has a page with the commands, one plot and what it shows. They need the repository and the `viz` extra for the plots, but no GPU:

```bash
git clone https://github.com/cabhinaba3/compute-trace-analysis.git
cd compute-trace-analysis
pip install "compute-trace-analysis[viz]"
```

| Example | Shows |
| --- | --- |
| [Two versions of a Python script](python_script/README.md) | recording a run, finding the function that changed, failing a CI job |
| [GPT-2 on two GPUs, large and small batch](gpt2_batch_size/README.md) | when the GPUs wait for each other, and why |
| [ResNet-50 in FP32 and FP16](resnet50_precision/README.md) | which layers got faster, and a manifest that holds the runs and options |
| [A Chakra trace and two GOAL schedules](chakra_goal/README.md) | two schedules with the same totals that use the network differently |
