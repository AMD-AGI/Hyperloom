# Limitations

What the traces and the census cannot be trusted for yet, and why.

The ones a reader of an output needs travel with it
([`python/ruppell/limits.py`](../python/ruppell/limits.py)): every Chrome trace,
TraceLens file and census summary has `limitations` (id, what it applies to,
text) for its run; collective kernels carry `ruppell_limits:
["collective-wait"]`; `LIMITATIONS.md` is written beside the TraceLens files,
so that it stays with the reports made from them.

- **Per-rank collective time and rank skew are not the untraced server's.**
  A collective kernel's time is transfer plus waiting for the slowest rank,
  and tracing moves which rank is slowest: on DSV4.1 first-token steps
  about 95% of each rank's all-reduce time was waiting, and the rank that
  waited least changed from rank 3 untraced to rank 1 traced (0.05× to 23×
  per rank). The transfer estimate (each launch's shortest duration across
  ranks) agreed within 1%. Use it for collective cost; do not rank
  optimization sites by collective wait or by which rank straggles.
- **Full tracing changes the operating point; sample for serving.** Tracing
  every kernel costs the host time per kernel (the profiler SDK's dispatch
  tracing): from under 1 µs to about 3 µs by platform release, about 3 ms per
  DSV4.1 decode step. A run recorded with detail sampling reports its own
  figure, from its traced steps beside its untraced ones (`traced_step_cost`
  in `birdeye.json`, [birdeye.md](birdeye.md)). At C8 that made ITL
  1.26–1.47× and raised requests in flight by a quarter, so the traced server
  ran a different load. With detail sampling (`RUPPELL_DETAIL=5/1000`, DSV4.1
  Flash on MI350X, ruppell 0.12.3, the CPU op tree on) the operating point
  holds at C8 and C32. Per request, ITL is within ±1% at
  C8 in every bucket and at C32 in every bucket of 97 requests or more (−0.8
  to +0.4%; +2.5% in 256–512K, 32 requests), and TTFT within ±1.2% at C8 and
  ±3% at C32. Before the two fixes below, C32's ITL read 1.2–2.0% higher, its
  TTFT 2.6–4.5%, and C32's in-flight count 0.2% over the bound. The TTFT's two
  causes are fixed since: the tool stays out of vLLM's API server (0.11.0), and
  detail windows skip the steps carrying first tokens (0.12.3,
  `RUPPELL_DETAIL_SKIP`). Use traces for where GPU time goes
  within a step; do not compare a traced run's latency or throughput with an
  untraced baseline.
- **The tool stays out of vLLM's API server.** The profiler SDK
  initializes in every process that loads HIP, and vLLM's API server loads
  it with torch but never calls it: with every HIP call recorded it made
  none. Initialized there, the tool made the server's first burst of
  requests reach their first token later: C32's first 32 requests, about
  15 ms each, outside vLLM's own TTFT, once per server, with the tool's
  tracing services off as well (Qwen3-8B, MI350X). So the tool returns at
  once in that process
  (`vllm serve`'s own, or `-m vllm.entrypoints.openai.api_server`), and
  `RUPPELL_TRACE_API_SERVER=1` traces it. Extra API servers
  (`--api-server-count`) start through multiprocessing and still initialize
  it.
- **A large capture needs memory in proportion to a rank's records, and the
  commands differ in how many ranks they hold at once.**
  - **`db`, `birdeye`, `sql`, `rules` and `index`** analyse one process per
    worker into the run database, as many workers at once as memory holds,
    and compute their tables there.
  - **`census` and `check`** read what the database keeps of each process.
  - **`export` and `tracelens`** analyse the slices that hold their steps when
    given a window, and every process in one Python process when not: their
    memory is then the whole run's.
  - **Measured sizes, and what to run on a small machine:**
    [analysing-a-run.md](analysing-a-run.md).
- **The vLLM adapter covers the v2 model runner with breakable graphs.** It
  has traced a ROCm vLLM build with the v2 model runner (DSV4.1, MI350X)
  and a later ROCm vLLM build (MI350X, the
  accuracy study), each with breakable CUDA graphs, so
  module hooks run. vLLM's compiled path (`-O2`) is covered since 0.9.0
  (`adapters/vllm/compiled.py`): each compiled piece, each launch site of its
  Inductor program and each split op gets its module's scope, checked against
  breakable runs by launches per module on Qwen3-8B and Qwen3-30B-A3B TP2.
  A kernel no site places keeps the scope `compiled.piece`. It disables vLLM's
  compile cache (a hit loads no FX graphs): a second start runs Dynamo again,
  15-20 s more to ready on Qwen3 (MI350X), and since 0.9.1 keeps Triton's
  cache where Inductor's is, so vLLM's own Triton kernels are not compiled
  again. Hooks do not fire inside other
  `torch.compile` regions, whose kernels take the scope around the region
  unless the Inductor adapter is used (a scope per `record_function` region
  and per program call, [`features.md`](features.md));
  other vLLM versions may move the wrapped methods (the adapter checks their
  signatures and does not attach rather than half-trace: the process then
  runs with its kernel records off, and `ruppell check` fails "adapters
  attached" with what differs).
- **Scopes name modules, not aten ops.** An op is the module's class and the
  shape is the first input's. TraceLens's FLOP and roofline models key on
  aten op names and argument shapes, so they do not apply: it reports time
  per scope and kernel, not TFLOP/s or bound classification. The CPU op tree
  (`RUPPELL_CPU_OPS`, [`cpu-ops.md`](cpu-ops.md)) records the aten ops. On
  DSV4.1 (ROCm), with run-time tuning pinned, a server traced with it ran the
  same GPU programs as an untraced one; its kernel-time parity check is not
  yet recorded.
- **Hardware counters are off by default.**
  gray-parrot (`RUPPELL_COUNTERS`, [`gray-parrot/`](gray-parrot/README.md))
  counts on chosen counter steps, which are left out of every time.
  - **Counting is per kernel.**
    - **The drains** ([`workarounds.md`](workarounds.md)):
      - **Before a stop:** stopping with counted kernels still queued hung the GPU in a probe.
      - **Before a start:** starting with kernels in flight hung a served Qwen3-8B's first
        counter step.
    - **With both drains** (MI350X): served Qwen3-8B and Qwen3-30B-A3B at TP2 counted every
      counter step in full.
    - **Cycle counters read the GPU's state, not only the kernel's work.**
      - **Which:** `GRBM_COUNT`, `SQ_BUSY_CU_CYCLES` and `SQ_WAVE_CYCLES` count time in GPU clocks.
      - **Why they move:** the start drain idles the GPU before each counter step.
      - **How far:** on one-wave kernels they read 10–24% away from rocprofv3's, which never idles the GPU.
      - **What still matches:** deterministic counters exactly, and a demo's cycle counters within
        rocprofv3's spread.
    - **Eager programs stall in large counter steps** (SDK 1.3.2).
      - **What hangs:** a counter step with more than about 2,000 eager dispatches (a training step
        holds about 5,000). The GPU stays busy, and the host waits for good.
      - **It is the SDK's.** rocprofv3 `--pmc` alone hangs too, from 6,000 dispatches between syncs, with
        the GPU idle. ruppell meets it sooner.
      - **ruppell throttles counting for it** (workaround `counter_throttle`, on by default).
        - **What it does:** while counting, ruppell waits for the device every 16 kernel launches. It never
          waits while a stream captures.
        - **What it fixed:** the training step counted all 30,492 dispatches of its 6 counter steps, with every
          counter; it stalls with the throttle off.
        - **What it costs:** about 0.5 s of waits per counter step there, in steps timing already leaves out.
        - **Served models:** about 2 waits per counter step. Qwen3-8B and Qwen3-30B-A3B at TP2 counted in full.
        - **Its switches:** `RUPPELL_COUNTER_THROTTLE=0` turns it off; `RUPPELL_COUNTER_THROTTLE_EVERY` sets the
          launches between waits.
      - **Without the throttle,** `AMD_SERIALIZE_KERNEL=3` also avoids it, but it slows every step about 2.5×.
    - **The step after a counter step is left out of timing too**: its kernels ran as fast,
      but it spanned 7% longer, the host refilling the queue after the drain.
      `RUPPELL_UNTIMED_AFTER_COUNTER=0` keeps it.
    - **The cost at 1/100** (served Qwen3-8B, MI350X): 4.8–6.0% of throughput and 5.1–7.4% of
      TPOT against counters unset. A decode counter step takes 7–9× a decode step's time.
      - **Hence the readings rule,** the default (`RUPPELL_COUNTER_READINGS`,
        [`gray-parrot/README.md`](gray-parrot/README.md) §1.1).
        - **How it counts:** each step kind once in 100 of its own steps until every group has 3 readings,
          then once in 1000. So rare kinds (prefill, mixed) are counted rarely.
        - **What it changes:** a long served run pays a fraction of 1/100's cost. A short one (the first
          ~1,500 steps) pays about the same.
        - **Prefill's counters early,** `RUPPELL_COUNTER_RARE_KINDS=1`, cost TTFT. A rare kind is then
          counted at its next step, and those steps carry first tokens: median TTFT rose 64–119% on a served
          Qwen3-8B. Use it for a profiling run, not a load whose TTFT is read.
    - **Off by default.**
  - **Device activity** (`RUPPELL_DEVICE_COUNTERS`, the profiler SDK's device counting service;
    MI350X):
    - **Its reads wake the GPU's command processor.** Each read is command-processor work.
      - **What it does to the old measure:** an idle MI350X read `gpu_busy_pct` (`GRBM_GUI_ACTIVE`) 20% at 100 Hz,
        56% at 1 kHz and 91% at 10 kHz with no kernel running. amd-smi's own activity rose with it (3%, 26%, 85%),
        and the idle clock moved too.
      - **Since 0.12.2 the measure is `shader_busy_pct`** (`GRBM_SPI_BUSY`, waves in flight). The reads do not
        count: idle reads 0.1–0.25% at every rate. `gpu_busy_pct` is still computed for runs
        that read `GRBM_GUI_ACTIVE`.
    - **`shader_busy_pct` is averaged over the XCCs,** so it is not "a kernel is running".
      - **Where the GPU is full, it is close:** matmuls 96.8% against the trace's 99.7%; served mixed steps 92.7
        against 98.7%.
      - **Where kernels leave XCCs empty, it is lower:** served Qwen3-8B decode steps read 78% while a kernel runs
        95% of the time. A kernel on one XCC reads an eighth.
      - **Partly idle steps match the trace:** prefill 4.6 against 5.1%.
      - **For "is anything running",** read `kernel_busy_pct` (the trace's share with a kernel running), which the
        reports put beside it.
    - **Cost, served Qwen3-8B on MI350X:**
      - **At TP1, 1 kHz** (the default) is within the run-to-run spread (−0.3% to −0.8% at C8, 0.0% at C32). 10 kHz
        costs 3–4%.
      - **Under tensor parallelism the cost follows the rate.** TP2, three rounds rotated:

        | Rate | C8 | C32 |
        | --- | --- | --- |
        | 1 kHz | −13.3% | −11.8% |
        | 100 Hz | −1.1% | −1.4% |
        | 10 Hz | −0.1% | −0.4% |

        - **Why:** a read takes 93 µs on average and up to 4 ms. A read that holds up one GPU holds the others at
          the next collective; TP1 has none to hold.
        - **Since 0.13.2,** the vLLM and SGLang adapters lower the rate to 100 Hz in a process that is one of several
          ranks, unless a rate was given (`RUPPELL_DEVICE_COUNTERS=activity@1kHz` keeps 1 kHz). A reading then spans
          10 ms, several decode steps.
      - **The reads lower a partly busy GPU's clock,** by filling its gaps with command-processor work.
        - **At 1 kHz:** a half-busy matmul phase reads 1,734 against 1,964 MHz, and amd-smi's activity 62 against
          43%; 10 Hz changes nothing. A fully busy GPU keeps its clock.
        - **What it costs:** on one GPU, no throughput. At TP2, 100 Hz still lowers the clock by 125 MHz for 1%.
        - **What is not involved:** the performance level stays `AUTO`, and the SDK's device lock and Peak TOPS Limiter
          switch (with `CAP_PERFMON`) change nothing.
    - **Which GPUs a process reads:** since 0.13.1, the GPUs it loads code objects on.
      - **What that means:** each worker of a tensor-parallel server reads its own GPU, and a process with no GPU
        work reads none.
      - **Before:** every process read every GPU HIP sees, so at TP2 each GPU was read twice.
      - **To read every visible GPU:** `RUPPELL_DEVICE_AGENTS=visible`.
    - **HBM bytes are exact on streaming work:** reads and writes of known size (8 GiB and 4 GiB tensors) read
      1.000 of the bytes moved, from the device service at 1 kHz, in step scope and per kernel alike.
      - **On cache-resident work, per kernel reads more** than the device service: 2.8 times on a graph demo.
        Counting per kernel serializes the kernels, which changes what the caches keep. The device service's
        figure is the run's.
      - **`TCC_EA0_RDREQ_DRAM` counts 128-byte requests on gfx950:** a quarter of the bytes, whatever its
        description says. The bytes come from `TCC_EA0_RDREQ_DRAM_32B`.
    - **The reads stop at exit before the HSA runtime shuts down** (fixed in 0.12.1).
      - **The bug:** before, a HIP program linking ruppell's marker library could shut the runtime down while the
        sampler still read. That is how native programs mark their steps; `graph_probe` does it. At exit the
        library's HIP module is finalized, and HSA went down with it. The program died of SIGSEGV inside
        `rocprofiler_sample_device_counting_service` after its last step, and left no `meta.json`.
        A small HIP program crashed linked to the library, and not without it.
      - **The fix:** the sampler registers an exit handler once its reads start, after the runtimes' own.
      - **The check:** `tests/gp/device_exit_check.sh BUILD` on a ROCm GPU.
    - **`RUPPELL_COUNTER_SCOPE=step`:** one reading per counter step, kernels left concurrent. Deterministic
      counters equal the per-kernel counts exactly (100 of 100 steps, the demo and graph_probe); cache and
      cycle counters do not, as per-kernel counting serializes. Its cost on a served Qwen3-8B was within the
      spread.
- **ROCTX ranges are off by default.** `RUPPELL_NVTX=1` records them, and their
  limits differ from scopes':
  - **Replayed kernels:** a replayed kernel takes the range open when its graph was captured,
    not the one around the replay (`nvtx-capture-time`).
  - **Start/end ranges and marks** are recorded but attribute no kernel. Ranges attribute
    kernels, not copies.
  - **Cost:** every call has a cost, and vLLM's layerwise ranges make many calls: measure the
    throughput cost on your platform before you read a traced run's speed.
  - **PyTorch's ranges:** PyTorch calls ROCTX through roctracer's `libroctx64`, which reaches the profiler
    SDK only with the SDK's ROCTX library preloaded. `ruppell run` preloads it, and a program
    started otherwise records no ranges.
  - **What emits them:**
    - the RCCL in the images tested emits no ROCTX;
    - vLLM's layerwise ranges exist only in its V1 model runner, in eager mode;
    - `emit_nvtx` names each op call apart (`op_id`), so `ranges.tsv` grows with every call.
- **Collectives come from vLLM's adapter, or from the library's own record.**
  - **The adapter is vLLM's only.** Elsewhere ruppell has the NCCL plugin's record, which sees
    NCCL's and RCCL's calls but no custom all-reduce or symmetric-memory kernel.
  - **The 1–2 all-reduces per rank made before `ruppell.init`** have no adapter call; the
    library's record names them.
  - **What the libraries leave out:**
    - **RCCL's MSCCL kernels** get no record: RCCL reports nothing for them over interface v4.
      On MI350X that was DDP's 6.3 MB bucket and DLRMv4's every `ncclAllToAll`.
  - **RCCL's kernels name no function,** so its tasks pair with kernels by order, checked by the
    library's GPU timer, when channel events are on (they are off by default; see below).
    - **At 8 ranks** RCCL attaches other kernels' channel events to a task, so its spans are not
      the kernel's and the timer checks nothing.
    - **Other checks** then do the job: the adapter's sizes, or the PyTorch op behind each kernel.
  - **RCCL's channel events can crash a server.**
    - **What happened:** under DeepSeek V4.1 Flash's serving load (TP4, MI355X, RCCL 2.27.7), with the
      plugin's channel events (`ncclProfileKernelCh`) on, RCCL's proxy failed with "Proxy append out of
      bounds". RCCL then failed a logits all-gather with `ncclInternalError`, and the server died, in both
      traced runs.
    - **The symptom in `nccl.tsv`:** one rank wrote 314 million `ch` lines.
    - **Without channel events,** or without the plugin, or untraced, the server ran its replay.
    - **So `ruppell run` asks RCCL for no channel events** (`RUPPELL_NCCL_KERNEL_CH=0`), unless
      `RUPPELL_NCCL_KERNEL_CH=1` asks for them. `run.json` says which
      (`nccl_kernel_channels`).
      - **It prints a line either way:** a note when they are off by default, and a warning naming
        the RCCL fix when they are asked for.
    - **What that costs:** without channel events, RCCL's tasks have no GPU span, and their pairing with
      kernels has no GPU-timer check. The kernels themselves keep their dispatch times.
    - **The cause, a race in RCCL 2.27:** channel events travel as proxy ops, so with them on, every
      collective uploads proxy ops, on one node too.
      - **Two threads upload at once:** a graph's collectives upload from a host callback, on HIP's
        callback thread, and an eager collective's from the launching thread. vLLM runs eager collectives
        (the logits all-gather) between graph replays.
      - **Nothing serializes the two.** They corrupt the proxy's op list, which RCCL reports as an
        overflow.
      - **A 30-line reproducer shows it** (a graph of all-reduces, replayed with an eager all-reduce after
        each replay): it failed in 3 of 3 runs within seconds, while replays alone and eager calls alone
        ran clean.
      - **`NCCL_GRAPH_MIXING_SUPPORT=1`** made it rarer, not gone.
    - **The fix:** a lock around RCCL's proxy op uploads,
      [ROCm/rccl#2194](https://github.com/ROCm/rccl/pull/2194) (for ROCm 7.2; open, not merged as of 2026-12). With
      it, the server ran its replay with channel events on, and the reproducer ran clean in 3 of 3 runs. Later RCCL (in
      `ROCm/rocm-systems`) posts channel events from a profiler thread instead, with no proxy op.
    - **So keep channel events off on RCCL 2.27,** unless its library carries that fix.
  - **Bandwidth is the transfer estimate's,** each aligned launch's shortest duration across
    ranks. The run's collective kernels are longer than rccl-tests' by a few µs
    per call, which the libraries' own timers show too. So busbw is reported against the tests,
    not gated.
  - **Cost:** the adapter adds 10–20 µs of host time per eager collective call, which the
    wrapper's own 2–3 µs does not explain. Graph replays pay none.
- **Synthetic CPU timing for replayed kernels in the TraceLens file.** A
  replay's one launch call is shared out among its kernels. CPU-side analysis
  of graph launches (launch overhead, host gaps) uses ruppell's own trace,
  where the HIP API calls are at their real times.
- **Assignment rules, not observations, in a few places.** Kernels on side
  streams are assigned to the step whose CPU window launched them; a kernel
  that starts in a step and ends a few µs after its end marker belongs to the
  step it started in; a replay whose dispatches the profiler SDK
  mis-correlated is repaired only when its kernel sequence then matches the
  graph exactly. All are counted in the report.
- **Platform.** ruppell's validation gates ran on MI350X, SDK 1.0.1 and
  1.3.2. MI355X (gfx950) has traced DeepSeek V4.1 Flash serving (ROCm
  7.2.3): C8 and C32, every mixed step traced and decode at 5/1000. On its
  four points, 156,340 steps agreed in kind and rows on all four ranks, and
  every traced step's collectives aligned but one (1 of 509 at C8). On ROCm
  7.2.4 and 10.0.0 there, `rocprofv3` in the same process saw every dispatch
  ruppell recorded, with identical times, on the probe and the PyTorch demo,
  and a served run (Qwen3-8B on vLLM at TP2, ROCm 10.0.0, detail sampled
  10/100) passes `ruppell check`. No served
  model has run under the witness on MI355X, and the operating-point gate has
  not run there.
  ROCm 7.2.3 with torch 2.13 on MI350X: in the accuracy study, `rocprofv3` in
  the same process saw every dispatch ruppell recorded, with identical times,
  on the probe, the PyTorch demo, two served models and a training step.
  ROCm 10.0.0 (SDK 1.3.5) on MI350X: the same on the probe, the PyTorch demo
  and a served model. What was run on each release is listed in `RUN_ON`
  (`python/ruppell/versions.py`); a release that is not there is untested.
- **On ROCm 7.2.x, tracing can hang a tensor-parallel server that replays
  graphs.** The profiler SDK's queue interposition (rocprofiler-sdk 1.3.2)
  deadlocks when it has fewer async signal handler threads than kernels tied
  by a barrier, as the kernels of a collective across ranks are. Every tracer
  built on the SDK hangs alike: ruppell, `rocprofv3 --kernel-trace` and the
  PyTorch profiler.
  - **Reported on** `vllm/vllm-openai-rocm:deepseekv41-flash-0909` (ROCm
    7.2.3, SDK 1.3.2): DeepSeek V4.1 Flash at TP4 with graph replays, on
    MI355X. Under ruppell and rocprofv3 the server hangs at start-up, in
    vLLM's kernel warm-up after graph capture. Under the PyTorch profiler it
    hangs seconds after profiling starts. We have not reproduced it.
  - **The symptom:** every worker logs `queue_interposition.cpp:412] Async
    signal handler still waiting on signal` without end, the GPUs read busy,
    and the host waits in a synchronizing call. Untraced, the server runs.
  - **Not every 7.2.3 launch:** the DeepSeek V4.1 Flash serving above was
    traced on an earlier image, whose vLLM has no warm-up step after capture.
  - **Fixed upstream** by
    [ROCm/rocm-systems#9984](https://github.com/ROCm/rocm-systems/pull/9984)
    (merged to `develop` on 2026-09-15): one monitor thread in place of the
    handler pool. ROCm 7.2.3's SDK was built from a commit of 2026-07-09, and
    on 2026-11-12 the fix was not in the 7.2 release branch's history. We
    [asked for a backport](https://github.com/ROCm/rocm-systems/pull/9984#issuecomment-6831489451)
    that day. The fix waits on several signals at once, which corrupts the
    heap on ROCr 7.2.x
    ([ROCm/rocm-systems#14208](https://github.com/ROCm/rocm-systems/issues/14208)),
    so a backport needs the ROCr change too.
  - **To try on such an image, neither tested by us:**
    - `ROCPROFILER_ASYNC_SIGNAL_HANDLER_THREADS` above the number of
      barrier-linked kernels in flight (64, say), which avoids the condition
      the fix names;
    - `ROCPROFILER_QUEUE_INTERPOSITION=0`, reported to us to let a
      PyTorch-profiler capture finish under a serving load. With
      interposition off, a deep queue of graph-replayed kernels (about
      32,000) segfaults a runtime thread in vLLM's ROCm 7.2.3 image
      ([ROCm/rocm-systems#14587](https://github.com/ROCm/rocm-systems/issues/14587)),
      so check one run before relying on it.
- **Stopping a served model under `rocprofv3` takes care.** rocprofv3 writes
  each process's files when that process ends, from its own SIGINT handler.
  A SIGINT to the API server alone ends the server first, and the engine
  and worker processes, which ran every kernel, are killed without writing.
  What works (MI350X):
  - signal each GPU process in turn (workers, then the engine core, then the
    server), with the engine core and the server stopped meanwhile;
  - have rocprofv3 write to local disk (on an NFS mount with `sync` it wrote
    about 300 KB/s and outlasted every wait);
  - kill a process once rocprofv3 has logged its finalization, since vLLM's
    own shutdown can then hang.

  Served that way, rocprofv3 matched every dispatch (1,063,928 at TP1;
  2,008,140 per rank at TP2). ruppell's own records do not depend on it.

  On SGLang the GPU processes are the schedulers (`sglang::scheduler_TPn`),
  children of the launching server (MI350X, ROCm 7.2.0, GLM-5.2 at TP4):
  - stop the launching server (SIGSTOP), then SIGINT each scheduler;
  - **wait for rocprofv3's `tool finalization` line of each,** not for its
    file: the file exists while it is still being written. Schedulers
    killed four seconds after their files appeared left each file short by
    about 147,000 of 1,484,000 rows, and the witness then failed by 15,830
    dispatches on every rank;
  - then kill the schedulers and let the server end. After rocprofv3 has
    taken the SIGINT they do not end on SIGTERM either, so ruppell's adapter
    never makes its last flush: on such a run `ruppell check` fails "records
    complete" on every rank. Check a run of the same server without
    rocprofv3 for that.
- **A killed worker loses what it recorded after its last flush**, and its
  `dropped_records` does not count it. vLLM with `--shutdown-timeout 0` (its
  default) SIGKILLs the engine core's process tree on SIGINT, workers
  included, while they are in their own shutdown. Serve traced with
  `--shutdown-timeout 60`; the adapter warns at startup when it is 0. The
  adapter marks a worker's records complete once its shutdown flush has
  returned; a process with engine steps whose records end at neither that
  nor the final flush is listed by the census (`incomplete_processes`,
  limitation `incomplete-records`) and fails `ruppell check`'s "records
  complete". Runs traced before the mark existed read as incomplete:
  unproven, not necessarily short.
- **Records that did not reach the disk are not complete either.**
  - **A record file that could not be written** (a full disk, a quota, a
    file-size limit): the tool checks each file when it flushes and closes it,
    says so once on stderr, and lists the file with the system's reason in
    `meta.json` (`write_errors`). The record counts there are of records
    made; the files hold fewer, and `final` is `false`.
    On a full disk `meta.json` itself may not be written: the tool says that
    too, and the run keeps the last one it wrote, or none.
  - **A last flush of the profiler's buffers that failed:** `meta.json` says
    `final: false`, with the count of failed flushes (`flush_failures`). What
    the buffers held may be missing, unless the adapter's own flush at
    shutdown had already ended the records.
  - **Both fail "records complete"**, and the check's value says which.
