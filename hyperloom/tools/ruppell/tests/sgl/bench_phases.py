# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""SGLang's own client's view of its replays, for the census and `ruppell check`.

    python3 bench_phases.py RESULT_JSONL@END [RESULT_JSONL@END ...] [--slack 0.5] [--name aiperf_profiling]

RESULT_JSONL is one measured replay's ``--output-file`` of ``python3 -m sglang.bench_serving`` (its last line is the
replay); END is the realtime second at which that client returned (``date +%s.%N`` right after it).

- **A replay's window** is ``[END - duration - slack, END]``. The client's ``duration`` spans its requests, from the
  first sent to the last answered; before them it loads the tokenizer, builds the prompts and sends its warmup
  requests, and after them it writes its result. ``slack`` (0.5 s) bounds that last part.
- **In flight, time-weighted over the window:** the client's ``concurrency``, the sum of its request latencies over
  ``duration`` (``completed * mean_e2e_latency_ms`` where an older client lacks it), times ``duration`` over the
  window's length. The census reads its running count over the same window.
- **The phases:** each replay is a phase of its own (``replay_1``, ...), and NAME holds them all as one phase of
  several intervals, with the in-flight count over their union: the census then leaves out the idle time between
  replays. NAME defaults to ``aiperf_profiling``, the phase `ruppell check`'s load and coverage criteria read,
  whatever the client.

- **The median inter-token latency** (``itl_median_ms``) is the client's own ``median_itl_ms`` for each replay, and
  for NAME the one replay's, or the median of the replays' medians when there are several. Left out when a
  replay's result has none (an older client). `ruppell check` holds the decode steps' period to it.

Prints JSON: {"phases": {name: [start, end] or [[start, end], ...]}, "in_flight_time_weighted": {name: x},
"requests": {name: n}, "itl_median_ms": {name: x}, "client": ...}. Give it to ``ruppell check RUN --aiperf FILE``:
its phases feed the census.
"""

import argparse
import json
import statistics
import sys
from pathlib import Path


def replay(path: str):
    lines = [x for x in Path(path).read_text().splitlines() if x.strip()]
    if not lines:
        raise SystemExit(f"{path}: no result")
    r = json.loads(lines[-1])
    dur, done = float(r["duration"]), int(r.get("completed") or 0)
    conc = r.get("concurrency")
    if conc is None:
        conc = done * float(r["mean_e2e_latency_ms"]) / 1000.0 / dur
    itl = r.get("median_itl_ms")
    return dur, done, float(conc), (float(itl) if isinstance(itl, (int, float)) and not isinstance(itl, bool) else None)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("replays", nargs="+", metavar="RESULT_JSONL@END")
    ap.add_argument("--slack", type=float, default=0.5)
    ap.add_argument("--name", default="aiperf_profiling")
    a = ap.parse_args(argv)
    phases, inflight, requests, itl = {}, {}, {}, {}
    busy = span = 0.0
    total = 0
    for i, spec in enumerate(a.replays, 1):
        path, sep, end = spec.rpartition("@")
        if not sep:
            ap.error(f"{spec}: give RESULT_JSONL@END")
        end = float(end)
        dur, done, conc, median_itl = replay(path)
        lo, length = end - dur - a.slack, dur + a.slack
        key = f"replay_{i}"
        phases[key] = [lo, end]
        inflight[key] = conc * dur / length
        requests[key] = done
        itl[key] = median_itl
        busy += conc * dur
        span += length
        total += done
    ivs = [phases[f"replay_{i}"] for i in range(1, len(a.replays) + 1)]
    if any(b[0] < p[1] for p, b in zip(sorted(ivs), sorted(ivs)[1:])):
        print("bench_phases: replay windows overlap; check each END", file=sys.stderr)
        return 2
    phases[a.name] = ivs[0] if len(ivs) == 1 else ivs
    inflight[a.name] = busy / span
    requests[a.name] = total
    out = {"phases": phases, "in_flight_time_weighted": inflight, "requests": requests}
    if all(v is not None for v in itl.values()):
        itl[a.name] = statistics.median(itl.values())
        out["itl_median_ms"] = itl
    json.dump({**out, "client": "sglang.bench_serving", "slack_s": a.slack}, sys.stdout, indent=1)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
