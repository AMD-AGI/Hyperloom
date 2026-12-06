#!/usr/bin/env python3
"""Read a Primus/MaxText training log into the ``result.json`` a Hyperloom training test reads, and measure the
run-to-run spread of a few results before choosing the session's tolerances.

  parse_log.py parse LOG --out result.json --steps 30 [--warmup 10] [--metrics metrics.jsonl] [--grad-norms grad_norms.json]
  parse_log.py noise R1.json R2.json [R3.json ...]
  parse_log.py junit junit.xml --out result.json
  parse_log.py kernels TRACE_DIR --out kernel_times.json

MaxText logs one line per step (``completed step: N, seconds: ..., TFLOP/s/device: ..., Tokens/s/device: ...,
loss: ...``), counting from 0. The result numbers them from 1, as a Megatron run's iterations are, so that iterations 1
and 2 are the two whose loss the first update has not yet moved, or moved once. The throughput is the median of the
steps from ``--warmup`` on: step 0 compiles, and the next few settle. The log rounds the loss to three decimals;
``--metrics`` reads each step's loss, gradient norm, time and throughput at full precision from MaxText's local metrics
file (``metrics_file``) instead. The peak memory is XLA's own estimate of the
compiled step's (``Total estimated memory size``), the global batch the sequences one step trains on
(``global_batch_size_to_train_on``). ``--grad-norms`` adds the gradient norms of step 0 that ``grad_probe.py`` wrote
(``grad_norms``); a run that wrote none is not complete. ``junit`` reads the report of a kernel check's pytest run
into the ``kernel_check`` outcomes; a run whose report is missing or holds no test is not complete. ``kernels`` reads
the JAX profiler's trace of a kernel check's tests into each GPU kernel's launches and median and total time.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import re
import statistics
import sys
from pathlib import Path
from xml.etree import ElementTree

_NUM = r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|nan|inf)"
_STEP = re.compile(r"completed step:\s*(\d+)")
_FIELDS = {
    "seconds": re.compile(rf"seconds:\s*{_NUM}"),
    "tflops": re.compile(rf"TFLOP/s/device:\s*{_NUM}"),
    "tps": re.compile(rf"Tokens/s/device:\s*{_NUM}"),
    "loss": re.compile(rf"\bloss:\s*{_NUM}"),
    "grad_norm": re.compile(rf"raw_grad_norm=\s*{_NUM}"),
}
_MEMORY = re.compile(rf"Total estimated memory size:\s*{_NUM}\s*GB")
_GLOBAL_BATCH = re.compile(r"Config param global_batch_size_to_train_on:\s*(\d+)")
_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def parse_log(path: Path) -> tuple[dict[int, dict], dict]:
    """The fields of each logged step by its iteration number (step + 1), and the run's peak memory and global batch."""

    rows: dict[int, dict] = {}
    run: dict = {}
    for raw in path.read_text(errors="replace").splitlines():
        line = _ANSI.sub("", raw)
        if (found := _MEMORY.search(line)) is not None:
            run["peak_mem_gb"] = max(run.get("peak_mem_gb", 0.0), float(found.group(1)))
        if (found := _GLOBAL_BATCH.search(line)) is not None:
            run["global_batch"] = int(found.group(1))
        match = _STEP.search(line)
        if not match:
            continue
        row = {"iteration": int(match.group(1)) + 1}
        for key, pattern in _FIELDS.items():
            found = pattern.search(line)
            if found:
                row[key] = float(found.group(1))
        rows[row["iteration"]] = row
    return rows, run


#: The metrics file's keys, by the field of a step row each fills.
_METRICS = {
    "seconds": "perf/step_time_seconds",
    "tflops": "perf/per_device_tflops_per_sec",
    "tps": "perf/per_device_tokens_per_sec",
    "loss": "learning/loss",
    "grad_norm": "learning/raw_grad_norm",
}


def read_metrics(path: Path, rows: dict[int, dict]) -> None:
    """Overwrite the logged fields of ``rows`` with the metrics file's full-precision values, step by step."""

    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        row = rows.setdefault(int(record["step"]) + 1, {"iteration": int(record["step"]) + 1})
        row.update({field: float(record[key]) for field, key in _METRICS.items() if key in record})


def summarize(rows: dict[int, dict], run: dict, steps: int, warmup: int) -> dict:
    iterations = sorted(rows)
    steady = [rows[i] for i in iterations if i > warmup]
    tps = [row["tps"] for row in steady if "tps" in row]
    step_ms = [1000.0 * row["seconds"] for row in steady if "seconds" in row]
    tflops = [row["tflops"] for row in steady if "tflops" in row]
    losses = [rows[i].get("loss") for i in iterations]
    return {
        "throughput_unit": "tokens/s/GPU",
        "output_throughput": statistics.median(tps) if tps else 0.0,
        "tps_stdev": statistics.stdev(tps) if len(tps) > 1 else 0.0,
        "step_ms_median": statistics.median(step_ms) if step_ms else None,
        "tflops_median": statistics.median(tflops) if tflops else None,
        "peak_mem_gb": run.get("peak_mem_gb"),
        "global_batch": run.get("global_batch"),
        "train_iters": steps,
        "completed": bool(iterations) and iterations[-1] == steps,
        "skipped_total": 0,
        "nan_total": sum(1 for loss in losses if loss is None or not math.isfinite(loss)),
        "per_iter": {
            "iteration": iterations,
            "loss": losses,
            "grad_norm": [rows[i].get("grad_norm") for i in iterations],
            "step_ms": [1000.0 * rows[i]["seconds"] if "seconds" in rows[i] else None for i in iterations],
            "tps": [rows[i].get("tps") for i in iterations],
        },
    }


def max_loss_gap(first: dict, second: dict) -> float:
    """The largest absolute loss difference over the iterations both results logged; ``inf`` where either is
    missing or not finite."""

    a = dict(zip(first["per_iter"]["iteration"], first["per_iter"]["loss"]))
    b = dict(zip(second["per_iter"]["iteration"], second["per_iter"]["loss"]))
    gaps = [
        abs(a[i] - b[i]) if None not in (a[i], b[i]) and math.isfinite(a[i] - b[i]) else math.inf
        for i in sorted(a.keys() & b.keys())
    ]
    return max(gaps, default=math.inf)


def noise(results: list[dict]) -> dict:
    tps = [result["output_throughput"] for result in results]
    mean = statistics.fmean(tps)
    return {
        "runs": len(results),
        "tps": tps,
        "tps_rsd_pct": 100.0 * statistics.stdev(tps) / mean if len(tps) > 1 else 0.0,
        "tps_range_pct": 100.0 * (max(tps) - min(tps)) / mean,
        "max_abs_loss_gap": max((max_loss_gap(a, b) for a, b in itertools.combinations(results, 2)), default=0.0),
    }


def junit(path: Path) -> dict:
    """The outcomes of the pytest run whose JUnit report is ``path``."""

    if not path.is_file():
        return {"completed": False}
    root = ElementTree.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    count = {key: sum(int(suite.get(key, 0)) for suite in suites) for key in ("tests", "failures", "errors", "skipped")}
    failures = []
    for case in root.iter("testcase"):
        for outcome in (*case.findall("failure"), *case.findall("error")):
            message = " ".join((outcome.get("message") or outcome.text or "").split())[:300]
            failures.append(f"{case.get('classname', '')}::{case.get('name', '')}: {message}")
    passed = count["tests"] - count["failures"] - count["errors"] - count["skipped"]
    return {
        "completed": count["tests"] > 0,
        "kernel_check": {
            "tests": count["tests"],
            "passed": passed,
            "failed": count["failures"],
            "errors": count["errors"],
            "skipped": count["skipped"],
            "failures": failures[:20],
        },
    }


def kernel_times(trace_dir: Path) -> dict:
    """Each GPU kernel of the JAX profiler trace under ``trace_dir`` by name: how many launches, their median and total
    time (us). xprof converts the trace; a kernel is an event on a stream of a GPU's process (its other threads hold the
    XLA ops and modules that launched the kernels)."""

    from xprof.convert import raw_to_tool_data

    pb = sorted(trace_dir.rglob("*.xplane.pb"))
    if not pb:
        return {}
    data, _ = raw_to_tool_data.xspace_to_tool_data(
        [str(pb[-1])], "trace_viewer@", {"trace_viewer_options": {"resolution": "0"}}
    )
    events = json.loads(data if isinstance(data, str) else data.decode()).get("traceEvents", [])
    names = {(e.get("pid"), e.get("tid")): str(e.get("args", {}).get("name", "")) for e in events if e.get("ph") == "M"}
    gpus = {pid for (pid, tid), name in names.items() if tid is None and "/device:GPU" in name}
    streams = {key for key, name in names.items() if key[0] in gpus and name.startswith("Stream #")}
    durations: dict[str, list[float]] = {}
    for event in events:
        if event.get("ph") == "X" and (event.get("pid"), event.get("tid")) in streams:
            durations.setdefault(event["name"], []).append(float(event.get("dur", 0.0)))
    return {
        name: {"calls": len(times), "median_us": statistics.median(times), "total_us": sum(times)}
        for name, times in durations.items()
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    parse = commands.add_parser("parse")
    parse.add_argument("log", type=Path)
    parse.add_argument("--out", type=Path, required=True)
    parse.add_argument("--steps", type=int, required=True)
    parse.add_argument("--warmup", type=int, default=10)
    parse.add_argument("--metrics", type=Path)
    parse.add_argument("--grad-norms", type=Path)
    spread = commands.add_parser("noise")
    spread.add_argument("results", type=Path, nargs="+")
    kernels = commands.add_parser("kernels")
    kernels.add_argument("trace", type=Path)
    kernels.add_argument("--out", type=Path, required=True)
    report = commands.add_parser("junit")
    report.add_argument("report", type=Path)
    report.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if args.command == "kernels":
        args.out.write_text(json.dumps(kernel_times(args.trace), indent=1))
        return 0
    if args.command == "junit":
        outcomes = junit(args.report)
        args.out.write_text(json.dumps(outcomes, indent=1))
        print(json.dumps(outcomes.get("kernel_check", outcomes)))
        return 0 if outcomes["completed"] else 1

    if args.command == "parse":
        rows, run = parse_log(args.log)
        if args.metrics is not None and args.metrics.is_file():
            read_metrics(args.metrics, rows)
        result = summarize(rows, run, args.steps, args.warmup)
        if args.grad_norms is not None:
            if args.grad_norms.is_file():
                result["grad_norms"] = json.loads(args.grad_norms.read_text())
            else:
                result["completed"] = False
                print(f"no gradient norms at {args.grad_norms}: the gradient probe did not run", file=sys.stderr)
        args.out.write_text(json.dumps(result, indent=1))
        brief = ("output_throughput", "step_ms_median", "peak_mem_gb", "global_batch", "completed", "nan_total")
        print(json.dumps({key: result[key] for key in brief}))
        return 0 if result["completed"] else 1
    print(json.dumps(noise([json.loads(path.read_text()) for path in args.results]), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
