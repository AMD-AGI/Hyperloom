# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Synthetic excerpts of one SGLang profile (equal input and output lengths, graphs replayed node by node) that the
graded mix is checked on.

``data/final_probe_*`` are written by ``data/_make_traces.py``: four consecutive ``step[DECODE bs=64]`` steps, each one
graph replay, and two ``step[EXTEND bs=16 toks=16384]`` prefill steps, each with the launch calls, step annotations and
module frames the readers use. Their step times are chosen so that a wave of the point's workload spends a tenth of its
time in prefill, so paged attention's share of the wave is close to its share of the decode steps and well above what a
window that is half prefill by time would give it.
"""

from __future__ import annotations

import gzip
import json
import shutil
from pathlib import Path
from typing import Any

DATA = Path(__file__).parent / "data"
DECODE_WINDOW = DATA / "final_probe_decode4_window_launch_events.json.gz"
PREFILL_WINDOW = DATA / "final_probe_prefill2_window_launch_events.json.gz"
PAGED_ATTENTION = "paged_attention_ll4mi_QKV_mfma16_kernel"
CK_GEMM = "ck::kernel_gemm_xdl_cshuffle_v3_multi_d_blockscale_b_preshuffle"


_ID_KEYS = ("correlation", "External id")


def window_events(path: Path) -> list[dict[str, Any]]:
    """The trace events of the excerpt at ``path``."""
    return json.loads(gzip.open(path, "rt").read())["traceEvents"]


def _shifted(events: list[dict[str, Any]], ts: float, ids: int) -> list[dict[str, Any]]:
    """``events`` later by ``ts`` microseconds, their correlation and external ids moved by ``ids``."""
    moved = []
    for event in events:
        event = {**event, "ts": event["ts"] + ts} if "ts" in event else dict(event)
        args = event.get("args")
        if isinstance(args, dict):
            event["args"] = {k: (v + ids if k in _ID_KEYS and isinstance(v, int) else v) for k, v in args.items()}
        moved.append(event)
    return moved


def write_profile(root: Path) -> Path:
    """A profile directory under ``root``: the rank trace of the two prefill then the four decode steps, and the graph
    capture beside it, as a server records one. Returns the directory of the rank trace."""
    prefill, decode = window_events(PREFILL_WINDOW), window_events(DECODE_WINDOW)
    after = max(e["ts"] + e.get("dur", 0) for e in prefill if "ts" in e) - min(e["ts"] for e in decode if "ts" in e)
    trace_dir = root / "profile" / "torch_trace"
    trace_dir.mkdir(parents=True)
    with gzip.open(trace_dir / "1700000000.0-TP-0.trace.json.gz", "wt") as handle:
        json.dump({"traceEvents": prefill + _shifted(decode, after + 1000.0, 10_000_000)}, handle)
    install_capture(root / "profile" / "graph_capture_profile")
    return trace_dir


def install_capture(folder: Path) -> None:
    """The graph capture of batch size 64 of that server, in ``folder``, where the decode replays are named by module."""
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy(DATA / "nodewise_capture_bs64_launches.json.gz", folder / "DecodeCudaGraphRunner_bs_64_rank0.json.gz")


def starve_decode_window(target: Path) -> Path:
    """The decode excerpt at ``target`` without the kernels of its graph replays: what a profile that did not record them
    leaves (the host calls and the eager kernels stay, the window's kernels fill a few percent of its span)."""
    events = json.loads(gzip.decompress(DECODE_WINDOW.read_bytes()))["traceEvents"]
    replays = {e["args"]["correlation"] for e in events if e.get("name") == "hipGraphLaunch"}
    kept = [e for e in events if not (e.get("cat") == "kernel" and e["args"].get("correlation") in replays)]
    target.write_bytes(gzip.compress(json.dumps({"traceEvents": kept}).encode("utf-8")))
    return target
