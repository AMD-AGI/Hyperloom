# Workarounds

ruppell works around bugs and limits of the software it traces through: ROCm's profiler SDK, HIP and ROCr, RCCL,
PyTorch and the frameworks. This page lists them.

- **The switchable ones** each have a switch and a list of the versions they are known for. They are decided per
  run, by version, and recorded.
- **The rest** are built into how ruppell records and cannot be turned off without breaking it. They are listed
  at the end with the reason.

```bash
python -m ruppell workarounds            # the versions found here, and what `ruppell run` would decide
python -m ruppell workarounds --json
RUPPELL_WORKAROUNDS=off python -m ruppell run ...   # every switchable workaround off, unless its switch says on
```

## How a workaround is decided

Each switchable workaround has one environment variable:
- **`on` or `off`** forces it.
- **`auto`, or unset,** decides by version:
  - it applies on a version where the bug was seen (`bad`);
  - it does not apply on a version seen without it (`good`);
  - on any other version, or one it cannot find, it does what its row says (`unknown`): apply, where being wrong
    costs a crash, or skip, where the bug is only known on a few versions.
- **The variables these workarounds had before keep their values,** for example `RUPPELL_COUNTER_DRAIN=0` and
  `RUPPELL_NCCL_KERNEL_CH=1`.
- **`RUPPELL_WORKAROUNDS`:**
  - `off` turns every workaround off that its own switch does not force on, to see whether a newer stack still
    needs it;
  - `on` applies every one.

## The versions ruppell finds

`ruppell run` reads them from disk before the command starts ([`../python/ruppell/versions.py`](../python/ruppell/versions.py)).
It loads no GPU library and does not import torch.

| Component | From |
| --- | --- |
| ROCm | `$ROCM_PATH/.info/version` (else `/opt/rocm`) |
| HIP | `include/hip/hip_version.h` |
| RCCL | `include/rccl/rccl.h` (`NCCL_MAJOR`, `NCCL_MINOR`, `NCCL_PATCH`) |
| The profiler SDK | the library the tool links (`ldd`), whose file name carries x.y.z |

- **A torch wheel can carry its own HIP or RCCL** (in `torch/lib`, found without importing torch). Then the
  process does not load the system's, so the entry says `bundled with torch` and its version is unknown.
- **Inside the traced process,** `ruppell.init()` records what was really mapped, as the context field
  `platform_loaded`: the HIP, ROCr, SDK, RCCL and roctracer libraries, and torch's own versions if torch is
  already imported.
- **At analysis,** the replay repair decides by the SDK version the process's records were written with
  (`meta.json`'s `sdk_version`).
- **`run.json`** holds `versions` and `workarounds`: each workaround, whether it applied, what decided it (`auto`,
  `switch`, `all` for `RUPPELL_WORKAROUNDS`, or `n/a` without its adapter), and why.
- **An adapter's workaround** applies only when that adapter is on (`RUPPELL_SGLANG=1`), whatever its switch
  or `RUPPELL_WORKAROUNDS` say. One acting at launch lives in the adapter's launch module
  (`adapters/sglang/launch.py`), which `ruppell run` calls when the adapter is on.

## The switchable workarounds

| Workaround | Works around | Switch | Acts | auto |
| --- | --- | --- | --- | --- |
| `hip_graph_packet_capture` | HIP (CLR): with graph packet capture on, kernel dispatch tracing crashes graph replays, or slows them down several times; ruppell sets `DEBUG_CLR_GRAPH_PACKET_CAPTURE=0` | `RUPPELL_WA_HIP_GRAPH_PACKET_CAPTURE`; a `DEBUG_CLR_GRAPH_PACKET_CAPTURE` you set wins | at launch, in witness mode too | applies on ROCm 7.2.0–7.2.3; on 7.2.4 only with deep queues (about 100,000 kernels unsynchronized), so it skips 7.2.4 except under SGLang (next row); other versions: skip. Reported: ROCm/rocm-systems#14586 |
| `sglang_graph_packet_capture` | the same, under the SGLang adapter: on ROCm 7.2.4 SGLang never queues that deep, but packet capture off costs its serving nothing measurable, so it is turned off there too | `RUPPELL_WA_SGLANG_GRAPH_PACKET_CAPTURE`; a `DEBUG_CLR_GRAPH_PACKET_CAPTURE` you set wins | at launch, with `RUPPELL_SGLANG=1` only (the adapter's launch module) | applies on ROCm 7.2.4; other versions: skip |
| `sdk_early_init` | rocprofiler-sdk / ROCr: loaded when HSA loads, dispatch tracing crashed SGLang's decode graph replays in ROCr's `InterceptQueue`; ruppell loads the SDK before HIP | `RUPPELL_ROCM_EARLY_INIT` (`1`, `0`) | at launch, unless another SDK tool (rocprofv3) is present | applies: no version known without the bug |
| `counter_drain_stop` | rocprofiler-sdk: stopping counting with counted kernels queued hung the GPU | `RUPPELL_COUNTER_DRAIN` (`1`/`both`, `stop`, `start`, `0`) | in the process, at each counter step | applies: seen on SDK 1.3.2, none known without it |
| `counter_drain_start` | rocprofiler-sdk: starting counting with kernels in flight hung a served model's first counter step | `RUPPELL_COUNTER_DRAIN` | in the process, at each counter step; ROCm | applies: seen on SDK 1.3.2, none known without it |
| `counter_throttle` | rocprofiler-sdk: with thousands of dispatches queued while it counts, dispatch counting stalls (rocprofv3 `--pmc` alone, from 6,000 per sync); ruppell waits for the device every N kernel launches while counting | `RUPPELL_COUNTER_THROTTLE` (`1`, `0`); N: `RUPPELL_COUNTER_THROTTLE_EVERY` (default 16) | in the tool, at each kernel launch in a counter step, except while a stream captures; ROCm | applies: seen on SDK 1.3.2, none known without it |
| `rccl_channel_events_off` | RCCL 2.27: with kernel channel events, it uploads proxy ops from two threads at once when eager collectives run between graph replays, and fails a collective | `RUPPELL_NCCL_KERNEL_CH` (`1` = events on, so the workaround off; `0`) | at launch | applies on RCCL 2.27 and any RCCL not yet seen without the bug (none yet). The fix: ROCm/rccl#2194 |
| `replay_recorrelation` | rocprofiler-sdk: a graph's second-queue kernels tagged with a concurrent call's correlation id; ruppell repairs such a replay under a strict guard | `RUPPELL_WA_REPLAY_RECORRELATION` | at analysis | applies: seen on SDK 1.3.2, not reported upstream yet |
| `roctx_preload` | PyTorch: its ROCTX calls go to roctracer's `libroctx64` and never reach the SDK; ruppell preloads the SDK's ROCTX library | `RUPPELL_ROCTX_PRELOAD` (`1`, `0`) | at launch, with `RUPPELL_NVTX` | applies |

**Evidence:**
- `hip_graph_packet_capture`: a bare PyTorch graph replay under kernel dispatch tracing (many tiny kernels per
  graph, replayed with a sync after every replay or none): 10 of 10 traced runs crash on 7.2.0; 6 of 6
  deep-queue runs fail on 7.2.4; 11 of 11 run clean with packet capture off. On 7.2.3 (SDK 1.1.0) no crash was
  seen, but a decode step of vLLM 0.27.1 (Qwen3-8B, TP1) takes 27.0 ms traced, 8.5 with packet capture off and 6.6
  untraced. 7.2.0 to 7.2.3 have the same HIP graph code and the same SDK code that rewrites each captured packet.
  The small program `ruppell doctor` runs on 7.2.3 (200 replays without a sync) crashes with packet capture off as
  well, and more often: 20 of 20 runs, against 2 of 20 with it on. So the doctor's `smoke` check fails there, while
  the vLLM server ran clean.
- `sglang_graph_packet_capture`: SGLang (Qwen3-8B TP1) on 7.2.4 at full detail costs -5.9 % with packet capture
  off, against -3.8 to -5.6 % with it on, so it is turned off under SGLang only.
- `counter_drain_start`: its proof is `graph_probe`'s busy mode (`GRAPH_PROBE_BUSY_US`), with and without the
  start drain.
- `counter_throttle`:
  - **Where it hangs:** `graph_probe` hangs from about 3,000 eager kernels per counter step, and an eager training
    step at its first counter step.
  - **What avoided it:** waiting every 16 kernels did; every 250 did not.
  - **Outside ruppell:** a 20-line reproducer hangs under rocprofv3 alone.
  - **What the tool records:** its waits, in `meta.json`'s counters (`dispatch.throttle`).
- `rccl_channel_events_off`: the race and its fix are in ROCm/rccl#2194; the crash is described in
  [`limitations.md`](limitations.md).

**To add one:** an entry in [`../python/ruppell/workarounds.py`](../python/ruppell/workarounds.py), with its
component, the bug, the evidence, its switch and the versions it is known for. Code that applies it asks
`workarounds.decide()` (at launch or analysis) or `workarounds.on()` (in the process), never its variable directly.
When a release fixes it, add that version to `good`.

## Always on

These are part of how ruppell records. A switch would only let it record wrongly.

| Fix | For | Where |
| --- | --- | --- |
| Skip the SDK's early load when `ROCPROFILER_LIBRARY_CTOR` is set (dlopen under it crashed) | rocprofiler-sdk | `_rocm_early/sitecustomize.py` |
| Graph and exec handles resolved in record order (PyTorch reuses them) | PyTorch, HIP | `analysis/graphs.py` |
| A ring of counter groups (buffered counter records lack the callback's user data) | rocprofiler-sdk 1.3.2 | `gray_parrot.cpp` |
| Counter configurations and the device sampler set up once HSA is up | rocprofiler-sdk | `gray_parrot.cpp` |
| Device counters as differences (the SDK's count from the context's start) | rocprofiler-sdk | `gray_parrot.cpp` |
| Counters refused when another counting context holds the process | rocprofiler-sdk | `gray_parrot.cpp` |
| The tool preloaded beside another SDK tool | rocprofv3 | `cli.py` |
| The NCCL plugin pinned (`RTLD_NODELETE`), and its task slots kept | NCCL, RCCL | `nccl_profiler.cpp` |
| RCCL's timer unit measured, a robust timer fit | RCCL | `analysis/nccl.py` |
| Forked children stop tracing (`pthread_atfork`) | DataLoader workers | the runtime |
| Periodic flushes, `meta.json` by rename, `records_complete` at shutdown | servers killing workers | the runtime, adapters |
| Globals leaked on purpose (the SDK and NCCL finalize after static destructors) | the vendors' libraries | the runtime |
| Module hooks do nothing while Dynamo traces | PyTorch | `torch_hooks.py` |
| CPU op tree: tensors with Python-held or symbolic sizes recorded without dims | PyTorch | `cpu_ops.cpp` |

Opt-in features that change what the program runs, and say so where they act:
- **`RUPPELL_TUNING`:** pins Inductor's and Triton's autotuning.
- **The vLLM adapter's compile-cache handling** (`RUPPELL_VLLM_COMPILED=0` turns its compiled-path support off).
