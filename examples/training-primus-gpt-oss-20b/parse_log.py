#!/usr/bin/env python3
"""Read a Primus/Megatron training log (``log_interval: 1``) into the ``result.json`` a Hyperloom training test reads,
and measure the run-to-run spread of a few results before choosing the session's tolerances.

  parse_log.py parse LOG --out result.json [--warmup 5] [--grad-norms grad_norms.json]
  parse_log.py noise R1.json R2.json [R3.json ...]
  parse_log.py junit junit.xml --out result.json
  parse_log.py kernels trace.json --out kernel_times.json

The throughput is the median of the instantaneous tokens/s/GPU after the warmup iterations: the log's own averages are
running averages that include the slow first iterations. ``--grad-norms`` adds the gradient norms of iteration 1 that
``grad_probe.py`` wrote (``grad_norms``); a run that wrote none is not complete. ``junit`` reads the report of a
kernel check's pytest run into the ``kernel_check`` outcomes; a run whose report is missing or holds no test is not
complete. ``kernels`` reads a torch profiler trace into each GPU kernel's launches and median and total time.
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
_FIELDS = {
    "step_ms": re.compile(rf"elapsed time per iteration \(ms\):\s*{_NUM}"),
    "loss": re.compile(rf"lm loss:\s*{_NUM}"),
    "grad_norm": re.compile(rf"grad norm:\s*{_NUM}"),
    "skipped": re.compile(r"number of skipped iterations:\s*(\d+)"),
    "nan": re.compile(r"number of nan iterations:\s*(\d+)"),
    "tps": re.compile(rf"tokens/s/GPU inst/harmonic mean:\s*{_NUM}"),
    "tflops": re.compile(rf"compute per GPU \(TFLOP/s/GPU\):\s*{_NUM}"),
    "mem_gb": re.compile(rf"hip mem usage/free/total/usage_ratio:\s*{_NUM}GB"),
    "global_batch": re.compile(r"global batch size:\s*(\d+)"),
}
_ITER = re.compile(r"iteration\s+(\d+)\s*/\s*(\d+)")


def parse_log(path: Path) -> dict[int, dict]:
    """The fields of each logged iteration; a line printed twice (console and file sinks) keeps its last copy."""

    rows: dict[int, dict] = {}
    for line in path.read_text(errors="replace").splitlines():
        match = _ITER.search(line)
        if not match or "lm loss" not in line:
            continue
        row = {"iteration": int(match.group(1)), "train_iters": int(match.group(2))}
        for key, pattern in _FIELDS.items():
            found = pattern.search(line)
            if found:
                row[key] = float(found.group(1))
        rows[row["iteration"]] = row
    return rows


def summarize(rows: dict[int, dict], warmup: int) -> dict:
    iterations = sorted(rows)
    steady = [rows[i] for i in iterations if i > warmup]
    tps = [row["tps"] for row in steady if "tps" in row]
    step_ms = [row["step_ms"] for row in steady if "step_ms" in row]
    tflops = [row["tflops"] for row in steady if "tflops" in row]
    train_iters = rows[iterations[-1]]["train_iters"] if iterations else 0
    return {
        "throughput_unit": "tokens/s/GPU",
        "output_throughput": statistics.median(tps) if tps else 0.0,
        "tps_stdev": statistics.stdev(tps) if len(tps) > 1 else 0.0,
        "step_ms_median": statistics.median(step_ms) if step_ms else None,
        "tflops_median": statistics.median(tflops) if tflops else None,
        "peak_mem_gb": max((row["mem_gb"] for row in rows.values() if "mem_gb" in row), default=None),
        "global_batch": rows[iterations[-1]].get("global_batch") if iterations else None,
        "train_iters": train_iters,
        "completed": bool(iterations) and iterations[-1] == train_iters,
        "skipped_total": int(max((row.get("skipped", 0) for row in rows.values()), default=0)),
        "nan_total": int(max((row.get("nan", 0) for row in rows.values()), default=0)),
        "per_iter": {
            "iteration": iterations,
            "loss": [rows[i].get("loss") for i in iterations],
            "grad_norm": [rows[i].get("grad_norm") for i in iterations],
            "step_ms": [rows[i].get("step_ms") for i in iterations],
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


def kernel_times(path: Path) -> dict:
    """Each GPU kernel of the chrome trace at ``path`` by name: how many launches, their median and total time (us)."""

    events = json.loads(path.read_text()).get("traceEvents", [])
    durations: dict[str, list[float]] = {}
    for event in events:
        if event.get("ph") == "X" and event.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset"):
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
    parse.add_argument("--warmup", type=int, default=5)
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
        result = summarize(parse_log(args.log), args.warmup)
        if args.grad_norms is not None:
            if args.grad_norms.is_file():
                result["grad_norms"] = json.loads(args.grad_norms.read_text())
                scalars = args.grad_norms.parent / "scalars.json"
                if scalars.is_file():
                    result["grad_scalars"] = json.loads(scalars.read_text())
            else:
                result["completed"] = False
                print(f"no gradient norms at {args.grad_norms}: the gradient probe did not run", file=sys.stderr)
        args.out.write_text(json.dumps(result, indent=1))
        brief = ("output_throughput", "step_ms_median", "peak_mem_gb", "completed", "skipped_total", "nan_total")
        print(json.dumps({key: result[key] for key in brief}))
        return 0 if result["completed"] else 1
    print(json.dumps(noise([json.loads(path.read_text()) for path in args.results]), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
