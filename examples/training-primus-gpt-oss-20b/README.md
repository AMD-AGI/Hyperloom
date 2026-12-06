# Training example: GPT-OSS-20B BF16 on Primus

The bench script and setup files of a multi-branch training session that optimizes Megatron GPT-OSS-20B BF16
pretraining from `rocm/primus:v26.10` on one MI325X node. Copy this directory into a Primus checkout as `.hyperloom/`
and follow [Optimize a training recipe](../../docs/how-to/optimize-training.md), which walks through the setup and
states the contract `bench.sh` implements.

| File | What it is |
|---|---|
| `bench.sh` | One test: `HL_MODE=perf` (throughput), `loss` (loss and gradient parity on real data), `profile` (a torch profiler trace) or `kernel_check` (Primus-Turbo tests), and the idle-slot runs `run` (a script) and `gemm_tune` (hipBLASLt runtime tuning), importing Primus-Turbo (rebuilt when its `csrc` differs) and aiter from the checkout over the installed builds |
| `grad_probe.py` | Primus's entry point with a probe that writes the loss run's gradient fingerprint (`grad_norms.json`) |
| `parse_log.py` | Reads the training log (or a kernel check's JUnit report) into `result.json`; `noise` gives the spread of a few results |
| `kernel_timing.py` | A pytest plugin the kernel check loads to time every GPU kernel its tests run |
| `gemm_tuning.py` | Primus's entry point with hipBLASLt's runtime tuning on rank 0, writing the `gemm_tune` mode's table |
| `prepare_data.sh` | Downloads the GPT-OSS tokenizer and two c4 shards and tokenizes them into a Megatron dataset |
| `probe_image.sh` | Prints the Primus commit and the library versions an image ships |
| `rgpu.yaml.example` | The rgpu project file the tests run under, copied to the checkout's `.rgpu.yaml` |
