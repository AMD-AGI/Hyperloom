# runtime: the platform layer

A C++ tool library loaded into the traced process by the ROCm profiler SDK
(`src/tool.cpp`), a HIP marker library (`src/marker.hip`), and the record
layouts they share with the Python side (`src/records.h`). Build:
`bash build.sh` (g++ for the tool, hipcc for the marker and the probe);
`RUPPELL_BUILD` sets the output directory.

`python -m ruppell build` is the same build with two things around it: it
finds the toolchain first and refuses in one line that names a missing piece,
and it writes `build.json` beside the libraries (what was built, from which
commit, each file with its SHA-256), which `ruppell run` holds the libraries
to. `python -m ruppell doctor` then says whether the environment is ready to be
traced, with a short traced program (`python/ruppell/build.py`, `doctor.py`).

## What it records

- **Kernel dispatches** (lossless SDK buffer): GPU start and end, correlation
  to the launching call, external correlation (scope or marker), kernel id,
  dispatch id, queue, agent, grid and workgroup (`dispatch.bin`).
- **Memory copies on the DMA engines** (the SDK's memory-copy tracing, in the
  dispatch context, so sampled with kernel detail): start and end, bytes,
  direction, source and destination agents, correlation and external
  correlation (`copies.bin`, `ruppell_copy_rec`). `hipMemset` and the copies
  HIP runs as blit kernels are kernel dispatches. `RUPPELL_COPIES=0` turns
  copy records off.
- **ROCTX ranges** (`RUPPELL_NVTX=1`; off by default): the SDK's marker
  callbacks (push, pop, start, stop, mark), timestamped by the tool on the
  calling thread, written when each range closes (`ranges.bin`,
  `ruppell_range_rec`; names in `ranges.tsv`, domain `roctx`). PyTorch's
  `torch.cuda.nvtx` and `emit_nvtx` call ROCTX on ROCm.
- **HIP API calls** (same buffer): start, end, correlation, thread, operation
  (`api.bin`, names in `api_ops.tsv`).
- **Graph lifecycle** from HIP API callbacks: capture begin and end (with the
  graph), instantiate (exec to graph), launch (exec and its correlation id),
  and every launch or memory operation made while a stream is capturing, with
  the scope active at that moment (`capture.bin`).
- **Kernel names** from code-object callbacks (`kernels.tsv`).
- **Scopes, graph keys, context** defined by the Python API (`defs.tsv`) and
  per-step fields (`steps.tsv`).
- **Clock pairs**: SDK timestamp, realtime and monotonic clocks, every second
  (`clock.tsv`).
- **Its own time** in buffer callbacks (`self.bin`), and counts and drops in
  `meta.json`.

## How attribution works (python/ruppell/validate/core.py)

- Replayed kernels: the SDK gives them the `hipGraphLaunch` call's correlation
  id and no graph node id, so they join to the capture by position in the
  replay (ordered by dispatch id), only when every replay has as many
  dispatches as the capture has launches and runs the same kernel sequence;
  otherwise the graph is refused, with the reason.
- Eager kernels: the scope pushed on the launching thread (external
  correlation).
- Steps: intervals between marker kernels (`ruppell_step_marker`) on the GPU
  timeline, identified by the external correlation value pushed around each
  marker launch.

## Things the SDK taught us

Globals must outlive static destructors (the SDK finalizes later), kernels on
one queue overlap by up to a few hundred ns, replays start before
`hipGraphLaunch` returns, and two tools can share a process when both are
preloaded.
