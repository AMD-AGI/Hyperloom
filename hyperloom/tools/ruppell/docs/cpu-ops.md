# The CPU op tree (RUPPELL_CPU_OPS)

On by default (`RUPPELL_CPU_OPS=0` turns it off; `names` records op names
only). ruppell also records, on every host
thread, the aten ops PyTorch runs (with their inputs' dims, dtypes, strides
and scalar values) and the
ruppell scopes as intervals, the module tree. Every kernel then carries the
aten op that launched it, graph-replayed kernels included: the op that was
running when their graph node was captured. This is what TraceLens's op
categories and performance models read.

```bash
RUPPELL_BUILD=... bash runtime/build.sh                    # in the traced program's environment: builds the op library too
python -m ruppell run --out RUN -- ...                      # RUPPELL_CPU_OPS=names: names only; =0: off
python -m ruppell export RUN --format torch --steps A:B -o rank0.json   # then TraceLens, as in tracelens.md
```

`runtime/build.sh` builds the op library when its Python (`PYTHON`, default
`python3`) has torch; `runtime/build_cpu_ops.sh` builds it alone, for another
Python. On by default, a process that cannot record the tree (no library, one
built for another torch) runs without it and prints why; `RUPPELL_CPU_OPS=1`
asks for it, and such a process then refuses to start.

Under vLLM in a container, run `runtime/build.sh` with the container's Python,
so the library is built for the torch vLLM runs.

## How it works

- **`runtime/src/cpu_ops.cpp`**, built against libtorch only,
  registers a global `RecordFunction` callback for aten ops
  and user `record_function` scopes. It does not use `torch.profiler` or
  Kineto, and no GPU tracer: nothing competes with the tool's
  rocprofiler session. Op signatures are interned per thread; the library
  refuses a torch other than the one it was built for.
- **A signature** (`ops.tsv`: id, then JSON) holds the op's name and, unless
  `RUPPELL_CPU_OPS=names`, per input what the torch profiler writes with
  `record_shapes`, made the same way:
  - `dims` and `types` (`Input Dims`, `Input type`): a tensor's sizes and
    dtype, `TensorList`, `Scalar`, `ScalarList`, or `""` for anything else
    (a device, a string, None);
  - `strides` (`Input Strides`): a strided tensor's strides, per tensor of a
    list, `[]` otherwise;
  - `concrete` (`Concrete Inputs`): a scalar, or a list of at most 30 scalars,
    printed by `IValue`'s `operator<<` (`"2"`, `"0.5"`, `"True"`,
    `"[2, 2]"`), `""` otherwise.

  Records from older ruppell versions have no `strides` or `concrete`, and the export then
  leaves those keys out. `tests/test_cpu_op_args_offline.py` builds the library
  against the local torch and checks all four against the torch profiler on the
  same ops (66 ops on torch 2.14.1, 0 differ). Every distinct scalar value
  makes a new signature (a `narrow`'s start, a `view`'s size list), as it does
  in the profiler's own tables.
- **The platform tool owns the clock.** The library calls
  `ruppell_op_enter` / `ruppell_op_exit`; the tool timestamps both ends in its
  own domain and writes `ops.bin` (`ruppell_op_rec`) and `ops.tsv`
  (`runtime/src/cpu_tree.h`, included by `tool.cpp`). The
  tool also times each scope from `ruppell_push` to `ruppell_pop`.
- **The engine** gives each kernel the innermost aten op open on its thread at
  its launch point: the launching call's start for an eager kernel; for a
  replayed kernel, its launch while capturing.
- **Exports**: the Chrome trace shows ops and scopes as nested host slices and
  each kernel's op in its args; `--format torch` writes the real ops (`cpu_op`,
  with `Input Dims`, `Input type`, `Input Strides` and `Concrete Inputs`) and
  scopes (`nn.Module:` events), eager
  launches inside their real ops, replayed kernels under their captured op.
- **The viewer** (`ruppell view`): each host thread's ops as a track; a
  kernel's details give its op and that op's inputs (type, dims, strides,
  value), for a replayed kernel the ops it was captured under, and for one in
  a vLLM eager break the op the break was captured in. An op's own details
  give its inputs the same way.

## Checked

On MI350X:
- **DeepSeek V4.1 Flash served at C8,** under rocprofv3, against a markers-only control: it served
  normally, and every dispatch matched the witness. An earlier version killed every worker on a
  `__torch_dispatch__` tensor; the op library now handles it.
- **DLRMv4 training on 8 ranks:** 379,332 aten ops on rank 0 in 30 steps, at +1.12% step time.

TraceLens's perf models have not been run on a ROCm CPU op tree yet.

## Cost

**Sampled, it is within noise, and so it is on by default.** With `RUPPELL_DETAIL=5/1000` the callback is
paused outside detail steps. Qwen3-8B on MI350X, TP1, three rotated rounds
on one node: the op tree against the sampled tracer alone,
measured against that tracer's own round-to-round spread.

| | op tree − sampled | sampled's spread |
| --- | --- | --- |
| C8 / C32 output tok/s | −1.5 / −4.1 | 5.6 / 33.2 |
| C8 / C32 median TTFT | 0.0 / −2.6 ms | 29.4 / 9.6 ms |
| C32 median TPOT | −0.08 ms | |

Per step, from a sampled run's records: nothing outside detail steps; on a detail
step, 4–6 ms more on a 1024-token prefill step (17 ms plain, about 25 ms with
the sampled tracer's dispatch tracing) and 0.25 ms on a decode step. Traced in
full, `RUPPELL_CPU_OPS=0` gives back its share of the
cost.
