# Training example: MaxText (JAX) recipes on Primus

The bench script and setup files of a multi-branch training session that optimizes a MaxText pretraining recipe with
Primus from `rocm/jax-training:maxtext-v26.10` on one 8-GPU node: Mixtral 8x7B BF16 by default, any other MaxText
recipe through `HL_CONFIG` (Qwen3-30B-A3B BF16 was the validation run). Copy this directory into a Primus checkout as
`.hyperloom/` and follow [Optimize a training recipe](../../docs/how-to/optimize-training.md), whose MaxText section
walks through the setup; the contract `bench.sh` implements is the same as the Megatron example's.

| File | What it is |
|---|---|
| `bench.sh` | One test: `HL_MODE=perf` (throughput), `loss` (loss and gradient parity on real data), `profile` (a JAX profiler trace) or `kernel_check` (Primus-Turbo's JAX tests), and the idle-slot run `run` (a script), running MaxText and Primus-Turbo (rebuilt for JAX when its `csrc` differs) from the checkout over the installed ones |
| `grad_probe.py` | Primus's entry point with a probe that writes the loss run's gradient fingerprint (`grad_norms.json`) from inside the jitted step |
| `parse_log.py` | Reads the training log and MaxText's metrics file (or a kernel check's JUnit report) into `result.json`; `noise` gives the spread of a few results |
| `kernel_timing.py` | A pytest plugin the kernel check loads to trace every GPU kernel its tests run with the JAX profiler |
| `prepare_data.sh` | Downloads a tokenizer and two c4 shards and tokenizes them into the parquet rows MaxText's grain pipeline reads |
| `probe_image.sh` | Prints the Primus, MaxText and Primus-Turbo commits and the library versions an image ships |
| `rgpu.yaml.example` | The rgpu project file the tests run under, copied to the checkout's `.rgpu.yaml` |
