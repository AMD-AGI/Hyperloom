# gray-parrot: hardware counters in ruppell

gray-parrot is ruppell's hardware-counter module, a module of its own because it is large.
(Grey parrots are smart, and they count.)

**What it adds:** why a kernel is slow, beside where the time went.
- **Per kernel,** on the steps it samples: bytes moved to and from HBM, cache hit rates,
  occupancy, VALU and MFMA activity, FLOPs by precision.
- **Per step:** the same counters over a whole step, without serializing its kernels.
- **Over the run:** device activity sampled at a fixed rate.

**Off by default, because it is heavy.**
- **Per-kernel counting serializes the GPU's kernels:** every kernel on the device is serialized while
  counting is on, counted or not.
- **Configuring counting changes the device for the rest of the process.** In ROCm 7.2.1's SDK it
  turns the Peak TOPS Limiter off on every GPU.
- **Only one client can count on a GPU at a time.** gray-parrot competes with `rocprofv3 --pmc`.
- **With `RUPPELL_COUNTERS` unset, gray-parrot creates nothing:**
  - no profiler SDK context;
  - no thread and no record file.
  - ruppell's records and cost are those of a build without it, and `meta.json` says
    `"counters": "off"`.

## 1. How it works

Where a measurement decided a point of the design, the point says what was measured.

### 1.1 Switches

| Variable | Values | Default |
| --- | --- | --- |
| `RUPPELL_COUNTERS` | a set (`memory`, `compute`, `occupancy`, `roofline`), several sets, or `raw:NAME,NAME` in the vendor's names | unset: off |
| `RUPPELL_COUNTER_STEPS` | `K/N`: the last K of every N step ids carry counters (the fixed rule), so every rank picks the same ones. Unset, `meta.json`'s counter `steps` reads `1/100`, the readings rule's start rate; the rule itself is the context field `counter_rule` | unset: the readings rule below |
| `RUPPELL_COUNTER_READINGS` | The readings rule: per step kind (the adapter's `kind`), a step is counted once 100 of its kind's own steps have passed since that kind's last counter step, in its least-read group, until every group has this many readings; then at `RUPPELL_COUNTER_BACKOFF`'s rate. So each kind is counted once in 100 of its steps, and rare ones (prefill, mixed) rarely. `0`: the fixed rule at 1/100 | `3` |
| `RUPPELL_COUNTER_BACKOFF` | The readings rule: the rate once a kind has its readings (`0/1` stops counting it) | `1/1000` |
| `RUPPELL_COUNTER_RARE_KINDS` | The readings rule: `1` counts a rare kind at its next step until its groups have their readings (the gap counts every step, not the kind's own). It reads prefill's counters on a short load, at a TTFT cost: +64–119% median on a served Qwen3-8B | `0` |
| `RUPPELL_COUNTER_SCOPE` | `kernel` (per kernel, serialized) or `step` (one reading per step, kernels concurrent). `step` reads the device counting service from the counter step's start to its end, one reading per group per step, and is refused with `RUPPELL_DEVICE_COUNTERS` (one device service per agent) or `RUPPELL_COUNTER_KERNELS` (a step reading has no kernels to choose) | `kernel` |
| `RUPPELL_COUNTER_KERNELS` | a regex on kernel names: count those kernels only | every kernel |
| `RUPPELL_DEVICE_COUNTERS` | `SET` or `SET@RATE`, for example `activity` or `activity@100Hz`. Without a rate, 1 kHz (a read takes about 90 µs) | unset: off |

A program without an adapter switches counter steps itself with `ruppell.counters(on)`, as it
does detail with `ruppell.detail(on)`.

### 1.2 Counter steps are not timing steps

- **Counting changes timing.** A counter step is marked in `steps.tsv`, with the group it
  collected.
  - Its kernels keep their identity, step, scope and graph join.
  - Their durations are left out of every timing table: the census, birdeye's time columns,
    the Chrome export's step totals.
  - Time comes from the timing steps of the same kernel and shape.
- **A step never has both.**
  - With `RUPPELL_DETAIL=K/N`, counter steps come from the steps outside the detail sample.
  - With full detail, the counter steps are taken out of timing.
- **Every rank counts the same step,** as detail sampling does. A rank that serialized its step
  alone would make the others wait in its collectives.
- **The step after a counter step is left out of timing too.** On MI350X its kernels ran as fast
  as a timing step's, but the step spanned 7% longer, the host refilling the queue after the
  counter step's drain. `RUPPELL_UNTIMED_AFTER_COUNTER=0` keeps it.
- **A counter step costs 5–6 timing steps** on ruppell's PyTorch graph demo (MI350X).
- **Counting leaves a cost behind.** After a process's first counter step, every launch
  costs the launching thread more for the rest of the process, counted or not.
  - **How much:** on the PyTorch graph demo, a graph launch took 41-43 µs on the host against
    21 µs before, and each step's CPU window 30 % more; kernel durations moved 0.5-4 %. The step
    right after a counter step was no worse than the others.
  - **So:** a run's timing steps after its first counter step are not those of a run without
    counters. Compare a counting run with a counting run, and say so in the report.

### 1.3 Groups, passes, rotation

- **Sets and groups:** a set is defined per architecture as one or more groups.
- **One pass per group.** Each group must be collectable in one pass, checked when the run
  starts:
  - `rocprofiler_create_counter_config` refuses a group that needs more than one.
  - A set that does not fit is refused at start, with the counters that collided.
- **One group per counter step,** rotating over counter steps.
  - A kernel and shape gets a full set after as many counter steps as the set has groups.
  - The report gives the number of samples behind each counter.

### 1.4 The collector

**ROCm (the profiler SDK, already ruppell's tool interface):**
- **Per kernel: the dispatch counting service, in a context of its own.** Dispatch tracing
  already has one (`ctx_disp`), so that detail can be switched per step.
  - **Started only for counter steps.** While the context runs, the SDK serializes every
    dispatch on the GPU, the ones it does not count included.
  - **Stopped only once the device has finished the step.** Stopping it with counted kernels
    still queued hung the GPU; `ruppell.counters(False)` waits for the device first. With that
    wait, 1,000 starts and stops in a run ran clean.
  - **The callback** runs before each dispatch is queued and returns the step's group, or no
    counters. So the kernel filter (`RUPPELL_COUNTER_KERNELS`) saves counting work, not
    serialization.
  - **Records** carry the dispatch id, the sequence every SDK service shares. They join to
    `dispatch.bin`, and through it to steps, scopes and graph replays. The buffered records do
    not carry the callback's user data, so the tool keeps each dispatch's group and step itself.
  - **The SDK's interceptor** calls the callback for every kernel packet, graph replays
    included. AMD fixed a hang of counters on HIP graphs in May 2026 ([rocm-systems e478e2c][hang-fix], on a fix
    branch, not yet on `develop`). SDK 1.3.2
    counted every replayed kernel of 1,000 counter steps without a hang.
  - **Each counted kernel sees a cold L2.** The PyTorch graph demo's counted `FETCH_SIZE` was its
    whole working set every step. So bytes fetched and hit rates from counter steps are
    cold-cache values, an upper bound on what the served kernel moves.
- **Per step: the device counting service,** read at the step's markers.
  - **Its own context:** it cannot share one with dispatch counting.
  - **No serialization:** it does not serialize the program's kernels.
  - **The device lock** wants `CAP_SYS_PERFMON`. Without it the SDK warns that counts may be
    inaccurate, but they matched the counts taken with it.
  - **What a read gives:** the count since the context started; the tool records the difference
    from the previous read. A synchronous read takes about 90 µs, and each read seems to refill
    L2: `FETCH_SIZE` per step grew with the read rate.
  - **Deterministic totals** agree with the dispatch counts to 0.1 %; cache-dependent ones depend
    on the read rate.
- **The Peak TOPS Limiter:** its state cannot be read in ruppell's MI350X container (`amd-smi`
  reports N/A). Configured counting, never started, moved timing within the runs' spread.
- **Over the run:** the device counting service, read by gray-parrot's thread at the rate asked
  (§2.3). `amd-smi`'s activity metrics, a coarser source, are not read.
- **Not used for the run's time series:** SPM.
  - **In SDK 1.3.2** it streams samples within one dispatch, not across the device.
  - **Device-wide SPM** arrives in ROCm 10.2.0, beta.

### 1.5 Records

The contract, field by field: [`records.md`](records.md).

| File | What it holds |
| --- | --- |
| `counters.bin` | `ruppell_counter_rec`, one per counted kernel and counter: a key (the dispatch id), the agent, the step, the group, the counter, the value (double) |
| `counters.tsv` | each (group, counter): the vendor's name, the set, base or derived (with the vendor's formula), how dimensions (XCC, SE, instance) were reduced, the unit |
| `device_counters.bin` | `ruppell_device_counter_rec`, device-wide readings: the interval, the agent, the step for a step reading, the group, the counter, the value; placed on the step timeline by clock pairs |
| `meta.json` | `counters`: `off`, or the version, platform, collector, scope, sets and groups, counter steps, records and drops, a refusal's reason, the device readings |

Values are summed over XCCs, shader engines and instances by default. Per-XCC values are a
switch: on MI350X, 8 XCDs share one dispatch.

### 1.6 Exclusive, and refusing

- **One client counts on a GPU at a time.** Before collecting, gray-parrot checks that it holds
  the GPU's counters: the SDK refuses a client that does not.
  - **Who else may hold them:** `rocprofv3 --pmc`, AMD's RDC, another process's gray-parrot.
  - **Holding them:** the check is made once, not per step. A run that cannot have them
    refuses at start and says who holds them, rather than collecting part of a run.
- **Permissions:**
  - `rocprofv3 --pmc` worked in ruppell's MI350X container options (no privileged mode, no
    added capability).
  - The device counting service's lock wants `CAP_SYS_PERFMON`.
- **One counting context per process.** A second one gets `CONTEXT_CONFLICT`. So
  rocprofv3 cannot count in the process gray-parrot counts in. Measured on MI350X:
  - `rocprofv3 --pmc` around a ruppell run took the context, and gray-parrot's first counter
    step got `CONTEXT_CONFLICT`;
  - that first conflict now refuses counters for the run, and tracing goes on;
  - ruppell tracing under `rocprofv3 --pmc` sees the same dispatch ids, so the witness for
    counters is a separate run; separate runs agree on every deterministic counter.

### 1.7 Analysis

- **The engine:** `report counters`, by kernel and shape, step kind and scope.
- **birdeye:** a `counters` table per kernel and shape: each counter's mean, minimum, maximum
  and number of samples, and the derived metrics.
  - **Derived metrics:** bytes, hit rates, occupancy, utilization, FLOPs by precision.
  - **How they are computed:** from the raw values, in Python, by formulas kept per
    architecture in `python/ruppell/gray_parrot/`, with the vendor's formula cited for each.
- **A roofline position:**
  - **Intensity:** from the counters (FLOPs over bytes), beside the GEMM table's model (2·M·N·K
    and the operands' bytes), with the gap stated.
  - **Rates:** achieved FLOP/s and bandwidth use the same kernel and shape's time from timing
    steps, never from counter steps.
- **The Chrome export:** device counters as counter tracks.

### 1.8 Where the code goes

| Path | What |
| --- | --- |
| `runtime/src/gray_parrot.cpp` | collection, compiled into the tool library; inert until switched on |
| `runtime/src/records.h` | the counter record layouts |
| `python/ruppell/gray_parrot/` | sets per architecture, readers, derived metrics, the report |
| `python/ruppell/birdeye/` | the `counters` table and the roofline position, read through `gray_parrot` |
| `tests/gp/` | the offline tests, the probe checks (`probe_check.py`) and the device service's exit check |

## 2. What is built, and how it is checked

Every part is checked against the vendor's collector, and its cost is measured.

### 2.1 ROCm: counters per kernel

**Built:**
- the counting context and its callback;
- the switches in §1.1;
- `counters.bin` and `counters.tsv`, read by the engine;
- counter steps marked and kept out of timing;
- groups rotated over counter steps.

**How it is checked:**
- **Against rocprofv3** (`--pmc`, on separate runs: §1.6), on the PyTorch graph demo and a kernel
  bench at served shapes:
  - deterministic counters (waves, instructions, MFMA operations, bytes written) are equal;
  - cache-dependent counters (bytes fetched, hit counts) lie within rocprofv3's own spread
    across runs.
  - **Cycle counters** (`GRBM_COUNT`, `SQ_BUSY_CU_CYCLES`, `SQ_WAVE_CYCLES`), on tiny kernels, are
    recorded rather than gated. They count time in GPU clocks, and the start drain idles the GPU
    before each counter step. So on `graph_probe`'s one-wave kernels they sat 10–24% outside
    rocprofv3's spread, more with the drain than without, while every deterministic counter was
    equal and the demo's cycle counters passed.
- **Coverage:** on a served model with graph replays (Qwen3-8B), every kernel of a counter
  step has its counters, replays included, or the report names the kernels without them.
- **Timing steps untouched:** kernel durations in timing steps match a counter-free run within
  the run-to-run spread, the step after each counter step included.
- **Off is off:** with `RUPPELL_COUNTERS` unset, the records equal a build without gray-parrot,
  and the cost table shows no difference.
- **Cost:**
  - one counter step's time against a timing step's;
  - throughput, TPOT and TTFT at C8 and C32 at the default rate, against counters off.

**Risks:**
- **Experimental:** the SDK marks dispatch counting experimental (ROCm 7.2.3, SDK 1.3.2).
- **Graphs:** counters on HIP graphs hung until AMD's May 2026 fix ([rocm-systems e478e2c][hang-fix], on a fix
  branch, not yet on `develop`). On an SDK
  without it, count eager steps only, and say so.
- **The Peak TOPS Limiter:** if configuring counting turns it off and it was on, timing steps of
  a run with counters configured are not those of a run without. Then the comparison run
  configures counting too, and the report says PTL was off.
- **Several passes:** some groups need more than one.
  - **The example:** `FETCH_SIZE` with `WRITE_SIZE` is five TCC counters against four slots, and
    it hung rocprofv3 on gfx950.
  - **The guard:** the start check refuses such a group before any kernel runs.

### 2.2 Sets, derived metrics, birdeye

**Built:**
- **Portable sets** (`memory`, `compute`, `occupancy`, `roofline`) mapped to single-pass groups
  per architecture: gfx942 and gfx950.
  - **Each counter** has its unit (bytes, FLOPs, cycles, percent) and the formula used.
  - **The sets** are versioned in the repository.
  - **Grouping by slots:** on gfx950, SQ 8, TCC 4, TCP 4, TA 2, GRBM 2 per pass. The eight MFMA
    precisions are one group; `FETCH_SIZE` and `WRITE_SIZE` are two.
- **Metrics gray-parrot computes itself** (`gray_parrot/derived.py`). The vendor's sets lack what
  is needed: the SDK's gfx950 set has no L2 hit rate, and its `MfmaFlops` leaves out F8, F6F4, I8
  and XF32. Formulas also change between SDK versions (`FETCH_SIZE` did between 1.1.0 and 1.3.2),
  so each record names the formula it used. On gfx950: bytes by the SDK's own formulas, HBM
  bytes, MFMA FLOPs over all eight precisions, VALU FLOPs, hit rates, intensity.
- **The counters table** (`gray_parrot/table.py`): per kernel, grid and aten op, with the GEMM
  model, rates from timing steps, and percent of peak from an arch file. `ruppell report
  counters RUN --derived [--arch FILE]` prints it, and birdeye's `counters` sheet carries it
  (`birdeye --arch`).
- **`ruppell counters list`:** an architecture's sets, their groups and passes, checked against
  the device.
- **Counter steps record the CPU op tree,** so counted kernels carry their op and shapes.

**gfx950, measured on MI350X:**
- **MFMA FLOPs are the tiles' work:**
  - **At M ≥ 32** (and wherever the tiles fit): 2·M·N·K, bf16 and fp8 alike. A bf16 GEMM 4096³
    reads `SQ_INSTS_VALU_MFMA_MOPS_BF16` × 512 = 2·4096³ exactly.
  - **Elsewhere, the padding is counted:** decode M = 8 reads 2× (16-row tiles), M = 6 2.67×.
  - **The prediction:** 33 of 35 GEMM shapes equal the padding hipBLASLt's macro tile
    (`MT<N-tile>x<M-tile>`, from the kernel's name) predicts, to four decimals. The other two are
    within 0.7%.
- **VALU FLOPs:** `SQ_INSTS_VALU_FLOPS_*` counts a wave's instruction once: x 64 lanes. A mul on
  2^24 elements read 2^18 in fp32, fp16 and bf16.
- **Bytes:**
  - **Elementwise:** HBM bytes equal the tensors' exactly (12 bytes per fp32 element of a mul).
  - **Decode GEMMs:** 1.00–1.06× their operands.
  - **Prefill GEMMs:** 1.5–2.5× (tiles fetched again).
  - **A small kernel's floor:** about 14 KB of HBM traffic.
- **The table equals the raw report:** per kernel and grid, MFMA and HBM totals, 136 of 136 and
  134 of 134 on Qwen3-8B, 168 of 168 and 165 of 165 on Qwen3-30B-A3B TP2.

**How it is checked:**
- **FLOPs from counters equal 2·M·N·K for GEMMs,** wherever the tiles fit.
- **Measured bytes:** beside the GEMM table's model bytes for every GEMM of a served model, with
  the gap.
- **The `counters` table** on served models, its numbers equal to the
  engine's.

### 2.3 Device activity over the run

- **Built:**
  - **Activity:** `RUPPELL_DEVICE_COUNTERS=activity@1kHz` reads the device counting service on its
    own thread. `derived.activity` turns each reading into shader, CU and MFMA busy, HBM read and
    write GB/s, waves per µs and the clock, scaled by the agent's CUs, SIMDs and XCCs (in
    `meta.json`).
  - **Step scope:** `RUPPELL_COUNTER_SCOPE=step` reads the same service once per counter step,
    kernels left concurrent.
- **Totals against dispatch counts,** on MI350X:
  - **The service at 1 kHz** over 2,990 demo steps: `SQ_WAVES`, MFMA busy cycles and DRAM writes
    within 0.03–0.05% of the per-kernel counts.
  - **Step scope:** every deterministic counter equal on all 100 counter steps, on the demo and
    on graph_probe.
  - **Cache and cycle counters differ,** as per-kernel counting serializes.
- **Activity against amd-smi,** on MI350X:
  - **Busy step kinds agree:** decode 97.9% (`gpu_busy_pct`) against amd-smi's 96.0% and the
    trace's 94.7%; mixed 99.9 / 92.8–93.0 / 98.1–99.1.
  - **The clock agrees:** decode 2,120 against 2,103 MHz.
  - **Over time, in 20 ms bins:** busy r = 0.89–0.90, HBM against UMC activity r = 0.96, the
    clock r = 0.95.
  - **Partly idle kinds read high,** from the reads themselves: an idle MI350X reads 20%, 56% and
    91% busy at 100 Hz, 1 kHz and 10 kHz, and amd-smi with it
    ([`../limitations.md`](../limitations.md)). Hence `shader_busy_pct` (below).
- **Cost at 1 kHz:** −0.3% (C8) and 0.0% (C32) of a served Qwen3-8B's throughput, inside the
  spread of the runs without it (0.44%, 0.30%). 10 kHz costs 4.2% and 2.8%; step scope is within
  the spread.
  - **At TP2 the cost follows the rate:** 1 kHz −13.3% (C8) and −11.8% (C32), 100 Hz −1.1% and −1.4%, 10 Hz −0.1%
    and −0.4% (Qwen3-8B, three rounds rotated). A read takes 93 µs on average and up to 4 ms; while one GPU waits on
    it, the other waits at the next collective.
  - **Since 0.13.2 an adapter lowers the rate:** the vLLM and SGLang adapters read at 100 Hz in a process that is
    one of several ranks, unless the rate was given (`ruppell.api.lower_device_rate_for_ranks`).
  - **The reads lower a partly busy GPU's clock** (at 1 kHz, a half-busy matmul phase: 1,734 against 1,964 MHz).
    - **What it costs:** nothing on one GPU, and the full load keeps its clock.
    - **What is not involved:** neither the performance level, which stays `AUTO`, nor the SDK's device lock and
      Peak TOPS Limiter switch.
- **Each process reads the GPUs it uses** (since 0.13.1): a context per GPU, started when the process
  loads a code object on that GPU. At TP2 each worker reads its own GPU; before, every worker read both.
  `RUPPELL_DEVICE_AGENTS=visible` reads every visible GPU from the start.
- **HBM bytes, against bytes known in advance** (8 GiB reads, 4 + 4 GiB copies, 8 GiB writes): 1.000 from the
  device service at 1 kHz, from step scope and per kernel. On cache-resident work per kernel reads more (2.8
  times on a graph demo), because counting per kernel serializes the kernels.
- **Found:**
  - **`cu_busy_pct` had a ×4 too many:** `SQ_BUSY_CU_CYCLES` counts cycles on gfx950. A GEMM
    filling the GPU read 368%; it now reads 92%.
  - **A crash at exit, fixed in 0.12.1:**
    - **The symptom:** a HIP program linking ruppell's marker library (`graph_probe`, and native
      programs that mark steps) died of SIGSEGV after its last step with the device service on.
    - **The cause:** the library's HIP module, finalized at exit, took the HSA runtime down while
      the sampler still read.
    - **The fix:** the sampler now stops from an exit handler registered after the runtimes'.
    - **The check:** `tests/gp/device_exit_check.sh`.
  - **A busy measure the reads do not raise, 0.12.2:**
    - **The candidates:** read per XCC over phases of known shape. `GRBM_GUI_ACTIVE` and
      `GRBM_CP_BUSY` count the reads (an idle GPU 51% and 49% busy at 1 kHz); `GRBM_SPI_BUSY`
      does not (0.2%).
    - **Built:** the activity set reads `GRBM_SPI_BUSY` in GRBM's second slot. It takes no common
      counter (the set files' `no_common`). `shader_busy_pct` is its first metric.
    - **Against the trace:** idle 0.1–0.25% at 100 Hz–10 kHz; matmuls 97 against 99.7%; served
      prefill 4.6 against 5.1%, mixed 92.7 against 98.7%.
    - **Decode reads 78 against 95%:** XCCs left empty while a kernel runs, as the measure
      averages over XCCs.

**Placement and outputs:**
- **Placement:** a step's readings are those inside its kernels' span, else its markers', else
  its CPU window; on the step timeline by clock pairs.
- **Outputs:** `ruppell report counters`, birdeye's `device_activity` sheet, the viewer's activity
  rows and counter tracks in the Chrome export. The reports put `kernel_busy_pct`, the trace's own
  busy share, beside `shader_busy_pct`.

### 2.4 Not built

- **Device-wide SPM,** once an image has ROCm 10.2.0.
- **Coarse device sources:** `amd-smi`'s activity.

## 3. What stays with the vendor's tools

| Need | Use |
| --- | --- |
| PC sampling, stall reasons per instruction | `rocprofv3 --pc-sampling-*` (beta, gfx950: host trap and stochastic) |
| Thread trace | `rocprofv3 --att` |
| Multi-pass sets (rocprof-compute's panels) | rocprof-compute, on a kernel bench at the census shapes |

**PC sampling** is left to rocprofv3.
- **For it:** its stochastic mode exists on gfx950 and does not serialize kernels.
- **Against it:** it cannot run while counters are collected, so it would take steps of its own.
  The newest SDK documentation warns of a hardware freeze.

[hang-fix]: https://github.com/ROCm/rocm-systems/commit/e478e2ccf5d9ce61c774df800a5d81f3d3544515
