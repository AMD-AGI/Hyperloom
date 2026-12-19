# Route: SGLang serving (v0.5.22)

The SGLang adapter (`python/ruppell/adapters/sglang/`) traces SGLang with no change to SGLang. It
has passed `ruppell check` on small models. No operating-point gate has run on SGLang, and
no production model or workload has been profiled with it. Follow [../SKILL.md](../SKILL.md) for
the workflow, with [../new-target.md](../new-target.md), "Same stack, different load", for any
load. Label every number unvalidated until that load's gates have run.

## The target

| | |
| --- | --- |
| framework | SGLang v0.5.22 (`baa9bef`), overlap loop (the default) and normal loop (`--disable-overlap-schedule`) |
| image | `lmsysorg/sglang:v0.5.22-rocm724-mi35x` (MI350X, ROCm 7.2.4) |
| checked | Qwen3-0.6B at TP1 and TP2, Qwen3-8B at TP2, on MI350X: `ruppell check` passes, 99.75–100% of GPU time attributed, greedy outputs within the untraced servers' own spread (0–3 of 33 differ even untraced). Qwen3-8B at TP1, random 1024/1024 at C64, MI350X, traced by an agent from this route alone: `ruppell check` 17 of 17, 0.9999995 attributed, 90 of 90 replays joined, decode coverage 0.990 by module |
| not run | an operating-point gate; a large model; a production workload; MI355X; speculative decoding's fields (EAGLE); DP attention |

What the adapter records, in brief (its module docstring has the detail):
- **Steps:** one engine step per `Scheduler.run_batch`, kinds `decode`, `prefill`, `mixed` and
  `empty`, fields from the `ScheduleBatch`, a fingerprint across TP ranks.
- **Named startup steps:** model load, memory pool, attention backends, graph capture, the HTTP
  server's warmup (`server_warmup`) and health checks (`health_check`).
- **Scopes:** `model.*` for the target, `drafter.*` for a draft model, and `scheduler.<method>`
  for SGLang's own step work.
- **Graph keys:** `role|kind|passN|gM`. Prefill runs eager and decode
  replays one full graph per shape.
- **Collectives:** SGLang's communicators and torch.distributed (`SGLANG_TARGETS`), and AITER's
  custom all-reduce.

## Run

**You launch the server** (`ruppell run`):

```bash
bash runtime/build.sh       # RUPPELL_BUILD=DIR to choose where; also the CPU op tree when this Python has torch
pip install -e '.[analysis]'  # registers both plugins: entry points sglang.srt.plugins and vllm.general_plugins;
                            #   [analysis]: duckdb and pyarrow, for birdeye, sql and the viewer
                            #   (no install: a bare dist-info declaring both on PYTHONPATH; `ruppell env --plugins` writes one)
RUPPELL_SGLANG=1 RUPPELL_DETAIL=5/1000 RUPPELL_DETAIL_KINDS=mixed,prefill \
    python -m ruppell run --out RUN -- python3 -m sglang.launch_server --model-path M --tp N ...
# drive the load (below), then stop with SIGTERM to the launch_server process (never SIGINT):
kill -TERM "$(pgrep -f '[s]glang.launch_server' | head -1)"
python -m ruppell check RUN --expect-ranks N --aiperf client.json --birdeye   # RUN/check.json
```

- **`RUPPELL_SGLANG=1` goes in `ruppell run`'s own environment,** not only the server's: `run`
  reads it to decide the launch workarounds (below).
- **`RUPPELL_DETAIL` and `RUPPELL_DETAIL_KINDS`** work as for vLLM ([../reference.md](../reference.md#running-by-hand)).
- **The analysis extras** (`duckdb`, `pyarrow`): the SGLang images have neither, and `ruppell check`, the
  census, birdeye, `ruppell sql` and the viewer all need them. Without an install:
  `pip install --target /tmp/ruppell-deps duckdb pyarrow`, then that directory on `PYTHONPATH`.

**The load, with SGLang's own client** (`python3 -m sglang.bench_serving`): the check's load criterion
compares the requests each scheduler holds with the client's in-flight count over the measured replays, and
`tests/sgl/bench_phases.py` gives the client's side.

```bash
for r in 1 2 3; do
  curl -sf -X POST http://127.0.0.1:PORT/flush_cache   # same prompts again: without a flush they hit the radix cache
  python3 -m sglang.bench_serving --backend sglang-oai ... --output-file "measured_$r.jsonl"
  echo "measured_$r.jsonl@$(date +%s.%N)" >> replays.txt   # when the client returned, realtime
done
python3 tests/sgl/bench_phases.py $(cat replays.txt) > client.json
```

- **Each replay is a window,** `[END − duration − 0.5 s, END]`, and `aiperf_profiling` holds all of them
  as one phase of several intervals. The criteria read that phase, whatever the client.
- **The client's in-flight count** is its own `concurrency` (the sum of request latencies over the
  duration), over the window.
- **The server's count is the requests each scheduler holds,** not the requests of a step's batch: the
  step's own (`running_requests`), those in its running batch that the step does not run
  (`paused_requests`), and those in its queue (`queued_requests`).
  - **Why:** a prefill batch runs alone. The requests already decoding wait for it, and the rest wait in
    the queue. With long prompts the batch's count read 0.38 of the client's; the count held read 0.99.
  - **Under DP attention** each rank holds its own requests, and the ranks are compared together
    (`ratio` has one key, `all ranks`).
  - **A run recorded before these two fields** has the batch's count only. Its criterion reads "not run",
    with the prefill steps' share of the phase, when its shortfall is within that share: neither
    confirmed nor failed.
- **`--aiperf client.json`'s phases feed the census,** so the two counts cover the same windows, without
  the idle time between replays.
  - **Why:** a census over one window spanning three replays read 0.38 of the client's count. Each step's
    count held across the gaps.
- **Own windows:** `--phase NAME=START:END` given again with one NAME adds an interval.

**A host launches the server itself:** `ruppell env --plugins`
prints the environment `run` would give, and the host applies it.
[`docs/hosts.md`](../../../../docs/hosts.md) has the launch, the build without network, failing open
(`RUPPELL_FAIL_OPEN=1`) and the stop.

## This target's measured cost

Qwen3-8B, BF16, TP1, MI350X, 640 requests per arm. These are cost measurements, not throughput claims.

| mode | ROCm 7.2.4 | ROCm 7.2.0 |
| --- | --- | --- |
| full detail (`RUPPELL_DETAIL=all`) | about −5.6% output tok/s, +0.5 ms per decode step | about −17%, +1.8 ms |
| `RUPPELL_DETAIL=5/1000` | nothing measurable | nothing measurable |
| the above plus `RUPPELL_DETAIL_KINDS=mixed,prefill` | not measured | not measured |
| `5/1000` plus `RUPPELL_DETAIL_KINDS=prefill`, CPU op tree on: random 1024/1024 at C64 | −0.4% tok/s/GPU (traced against untraced, same node), inside the ±0.94% boot-to-boot floor; decode steps about +0.4 ms | not measured |

- **Full detail costs what the profiler SDK's kernel dispatch tracing costs.**
  `rocprofv3 --kernel-trace` alone, with no ruppell, costs the same. The ROCm version sets the size.
- **The CPU op tree (on by default since 0.11.0)** was costed on vLLM
  ([`docs/cpu-ops.md`](../../../../docs/cpu-ops.md)). On SGLang it was on only in the last row, so its
  share of that row's cost is not known.

## Known quirks

- **Stop with SIGTERM.** The schedulers flush their last records on SGLang's graceful exit. On
  SIGINT the schedulers are killed first, and their records read incomplete. A SIGTERM to the
  whole process group is fine: each traced scheduler flushes first (`RUPPELL_SGLANG_SIGTERM_FLUSH`,
  on by default).
- **ROCm turns HIP graph packet capture off.** `ruppell run` sets
  `DEBUG_CLR_GRAPH_PACKET_CAPTURE=0` under the adapter on ROCm 7.2.4 (workaround
  `sglang_graph_packet_capture`), and for any framework on 7.2.0–7.2.2. Kernel dispatch tracing
  crashed graph replays there ([`docs/workarounds.md`](../../../../docs/workarounds.md)).
  - **Untraced baselines:** give them the same variable. Untraced, it cost nothing measurable.
- **On ROCm the tool loads before HIP,** from a Python start-up hook (`python/ruppell/_rocm_early`,
  first on `PYTHONPATH`). Loaded later, dispatch tracing crashed SGLang's decode replays.
  `ruppell run` and `ruppell env` both set it up.
- **`SGLANG_PLUGINS`,** if set, must include `ruppell`, or SGLang skips the plugin.
- **Another SGLang version:** the adapter checks every signature it wraps. On a mismatch it logs
  `sglang adapter NOT active`, switches the process's kernel records off, and `ruppell check` fails
  "adapters attached". Follow the
  [follow-frameworks](../../follow-frameworks/SKILL.md) skill.
  - **v0.5.23:** its symbols were checked by reading only (follow-frameworks' reference), not traced.
- **The TP size and rank** come from SGLang's `runtime_context`. If that lookup moves, the adapter
  silently falls back to TP 1, rank 0. Always pass `--expect-ranks` to `ruppell check`.
- **No tuning pin.** `RUPPELL_TUNING` is not installed for SGLang. Autotuned kernel choices can
  differ between a traced and an untraced server: compare kernel names before comparing times.
- **`torch.compile`'s piecewise graphs are not covered.** Module hooks do not fire inside compiled
  regions. On that path, rank by kernel (and aten op), never by module.
- **Untagged warmups:** vision-language and embedding warmups count as engine steps.
- **Unchecked:**
  - DP attention's IDLE batches count as `empty` steps;
  - the drafter's speculative fields (`spec_rows`);
  - tokenizer worker processes (`tokenizer_worker_num > 1`) seem not to load plugins. They run no
    GPU work.
- **TraceLens:** `ruppell tracelens` writes SGLang's own step labels (`step[EXTEND ...]`, `DECODE`,
  `MIXED`, `VERIFY`). For verify steps TraceLens reads the aggregates as `c_*`, while SGLang
  writes `g_*` (follow-frameworks, "Open").
- **`birdeye`** has run on SGLang runs. Over several replays, give it one `--phase profiling=START:END` per
  replay (the windows in `client.json`): the same NAME given again adds an interval.
