# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The switches' values, checked once where a run is launched (`ruppell run`, `ruppell env`).

Each switch is read where it is used, by code of its own: the adapters in the traced process, the tool in
C++. Several read a value in a way that turns a reasonable spelling into its opposite, and none says so:
RUPPELL_VLLM=true left the adapter off (only "1" turns it on), RUPPELL_COLLECTIVES=off left the records on
(only "0" turns them off), and RUPPELL_DETAIL=0/100 passed the launch and failed the server when it loaded
its model, while the counter rule read it as no detail. A misspelt name was never noticed.

So the launch checks them, before anything starts:
- a value that says on or off in other words (true, yes, on; false, no, off, none) is rewritten to the one
  its reader takes, and the launch says so;
- a value its reader would misread is refused, in one line;
- a RUPPELL_ name nothing reads is said, with the nearest name that is read. It is not refused: a host may
  keep variables of its own under the prefix.

Only the switches below are checked. The others are read as before. A process that sets a switch for
itself, past the launch, gets the reader's own rule; RUPPELL_DETAIL has one reader for all (detail_rate).
"""

from __future__ import annotations

import difflib
from typing import Dict, List, Optional, Tuple

from ruppell.refusal import Refusal

RUPPELL_COLLECTIVES = "RUPPELL_COLLECTIVES"

ON_WORDS = ("true", "yes", "on")
OFF_WORDS = ("false", "no", "off", "none")

#: Read as `== "1"`: anything else leaves the switch off.
ON_IS_1 = (
    "RUPPELL_VLLM",
    "RUPPELL_SGLANG",
    "RUPPELL_DLRM",
    "RUPPELL_FAIL_OPEN",
    "RUPPELL_ALLOW_UNTESTED",
    "RUPPELL_TORCH_PROFILER",
)
#: Read as off when "0" (by the tool also when "none"): anything else leaves the switch on.
OFF_IS_0 = (
    "RUPPELL_DISPATCH",
    "RUPPELL_COPIES",
    "RUPPELL_LAUNCH_CALLBACKS",
    "RUPPELL_VLLM_HOOKS",
    "RUPPELL_SGLANG_HOOKS",
    "RUPPELL_DLRM_HOOKS",
    "RUPPELL_VLLM_COMPILED",
    "RUPPELL_SGLANG_SIGTERM_FLUSH",
)

#: Every RUPPELL_ name in ruppell's code (its switches, and the constants that share the prefix), and the
#: prefixes of the names made at run time. tests/test_switches_offline.py holds the list to the code.
KNOWN = frozenset(
    (
        "RUPPELL_ALLOW_UNTESTED",
        "RUPPELL_ARCH",
        "RUPPELL_BUILD",
        "RUPPELL_BUILD_CPU_OPS",
        "RUPPELL_BUILD_PROBES",
        "RUPPELL_BUILD_STRICT",
        "RUPPELL_CAP_BEGIN",
        "RUPPELL_CAP_END",
        "RUPPELL_CAP_EVENT_RECORD",
        "RUPPELL_CAP_EVENT_WAIT",
        "RUPPELL_CAP_INSTANTIATE",
        "RUPPELL_CAP_KEY",
        "RUPPELL_CAP_LAUNCH",
        "RUPPELL_CAP_OP",
        "RUPPELL_CAP_OP_STREAM",
        "RUPPELL_CLASSES",
        RUPPELL_COLLECTIVES,
        "RUPPELL_COLLECTIVES_TIMING",
        "RUPPELL_COLLECTIVE_MARK",
        "RUPPELL_COPIES",
        "RUPPELL_COPY_MEMCPY",
        "RUPPELL_COPY_MEMSET",
        "RUPPELL_COUNTER",
        "RUPPELL_COUNTERS",
        "RUPPELL_COUNTER_BACKOFF",
        "RUPPELL_COUNTER_DIMS",
        "RUPPELL_COUNTER_DRAIN",
        "RUPPELL_COUNTER_KERNELS",
        "RUPPELL_COUNTER_MAX",
        "RUPPELL_COUNTER_RARE_KINDS",
        "RUPPELL_COUNTER_READINGS",
        "RUPPELL_COUNTER_SCOPE",
        "RUPPELL_COUNTER_STEPS",
        "RUPPELL_COUNTER_THROTTLE",
        "RUPPELL_COUNTER_THROTTLE_EVERY",
        "RUPPELL_CPU_OPS",
        "RUPPELL_CPU_OPS_LIB",
        "RUPPELL_CPU_OPS_SEQ",
        "RUPPELL_DB_DIR",
        "RUPPELL_DB_JOBS",
        "RUPPELL_DB_LOCK_S",
        "RUPPELL_DB_MEMORY",
        "RUPPELL_DB_PART_ROWS",
        "RUPPELL_DB_SLICE_DISPATCHES",
        "RUPPELL_DB_THREADS",
        "RUPPELL_DEF_KERNEL_BASE",
        "RUPPELL_DETAIL",
        "RUPPELL_DETAIL_KINDS",
        "RUPPELL_DETAIL_SKIP",
        "RUPPELL_DEVICE_AGENTS",
        "RUPPELL_DEVICE_COUNTERS",
        "RUPPELL_DEVICE_RATE_DEFAULTED",
        "RUPPELL_DISPATCH",
        "RUPPELL_DLRM",
        "RUPPELL_DLRM_DETAIL",
        "RUPPELL_DLRM_HOOKS",
        "RUPPELL_EXT_COLL_AT_BASE",
        "RUPPELL_EXT_MARKER_BIT",
        "RUPPELL_FAIL_OPEN",
        "RUPPELL_FLUSH_S",
        "RUPPELL_HIP_API",
        "RUPPELL_INDEX_DB",
        "RUPPELL_INDUCTOR",
        "RUPPELL_LAUNCH_CALLBACKS",
        "RUPPELL_MARKER_BEGIN",
        "RUPPELL_MARKER_END",
        "RUPPELL_MARKER_LIB",
        "RUPPELL_MODE",
        "RUPPELL_NCCL",
        "RUPPELL_NCCL_CHANNELS",
        "RUPPELL_NCCL_KERNEL_CH",
        "RUPPELL_NVTX",
        "RUPPELL_NVTX_DOMAINS",
        "RUPPELL_OP_ATEN",
        "RUPPELL_OP_SCOPE",
        "RUPPELL_OP_SEQ",
        "RUPPELL_OUT",
        "RUPPELL_PLATFORM",
        "RUPPELL_RANGE_MARK",
        "RUPPELL_RANGE_PUSH",
        "RUPPELL_RANGE_START",
        "RUPPELL_RECORD_FORMAT",
        "RUPPELL_RECORD_VERSION",
        "RUPPELL_ROCM_EARLY_INIT",
        "RUPPELL_ROCTX_PRELOAD",
        "RUPPELL_SGLANG",
        "RUPPELL_SGLANG_HOOKS",
        "RUPPELL_SGLANG_SIGTERM_FLUSH",
        "RUPPELL_STREAM_OF",
        "RUPPELL_TOOL_ABI",
        "RUPPELL_TOOL_COMMIT",
        "RUPPELL_TOOL_INFO_IMPL",
        "RUPPELL_TOOL_JSON",
        "RUPPELL_TOOL_LIB",
        "RUPPELL_TOOL_MARK",
        "RUPPELL_TOOL_STR",
        "RUPPELL_TOOL_STR2",
        "RUPPELL_TOOL_VERSION",
        "RUPPELL_TORCH_PROFILER",
        "RUPPELL_TRACEBACK",
        "RUPPELL_TRACE_API_SERVER",
        "RUPPELL_TUNING",
        "RUPPELL_UNTIMED_AFTER_COUNTER",
        "RUPPELL_VERSIONS",
        "RUPPELL_VIEW_LIB",
        "RUPPELL_VIEW_USER",
        "RUPPELL_VLLM",
        "RUPPELL_VLLM_COMPILED",
        "RUPPELL_VLLM_HOOKS",
        "RUPPELL_WA_HIP_GRAPH_PACKET_CAPTURE",
        "RUPPELL_WA_REPLAY_RECORRELATION",
        "RUPPELL_WA_SGLANG_GRAPH_PACKET_CAPTURE",
        "RUPPELL_WITNESS_ENGINE",
        "RUPPELL_WORKAROUNDS",
    )
)
PREFIXES = (
    "RUPPELL_COUNTER_GROUPS_",
    "RUPPELL_DEVICE_COUNTER_GROUPS_",
)


def _word(value: str) -> str:
    return value.strip().lower()


def detail_rate(value: Optional[str]) -> Optional[Tuple[int, int]]:
    """RUPPELL_DETAIL, read one way everywhere: None for every step ("all", or unset), else (K, N) for
    kernel detail in K of every N engine steps. 0/N is refused: no detail at all is RUPPELL_DISPATCH=0."""
    v = (value or "").strip()
    if v in ("", "all"):
        return None
    k, _, n = v.partition("/")
    if not (k.strip().isdigit() and n.strip().isdigit() and 0 < int(k) <= int(n)):
        raise Refusal(
            f"RUPPELL_DETAIL={value}: want all, or K/N with 0 < K <= N (kernel detail for K of every N engine steps)"
        )
    return int(k), int(n)


def check(env: Dict[str, str]) -> List[str]:
    """Check the switches in ``env`` (a launch's environment) and rewrite in place the values that say on or
    off in other words. Returns what to tell the user, a line each; raises Refusal for a value its reader
    would misread."""
    said: List[str] = []

    def rewrite(name: str, to: str) -> None:
        said.append(f"{name}={env[name]} is read as {name}={to}")
        env[name] = to

    for name in ON_IS_1:
        v = env.get(name)
        if v is None or v in ("", "0", "1"):
            continue
        if _word(v) in ON_WORDS:
            rewrite(name, "1")
        elif _word(v) in OFF_WORDS:
            rewrite(name, "0")
        else:
            raise Refusal(f"{name}={v}: want 1 (on) or 0 (off)")
    for name in OFF_IS_0:
        v = env.get(name)
        if v is None or v in ("", "0", "1"):
            continue
        if _word(v) in OFF_WORDS:
            rewrite(name, "0")
        elif _word(v) in ON_WORDS:
            rewrite(name, "1")
        else:
            raise Refusal(f"{name}={v}: want 0 (off) or 1 (on)")
    v = env.get("RUPPELL_COLLECTIVES")
    if v is not None and v not in ("", "0", "1", "time"):
        if _word(v) in OFF_WORDS:
            rewrite(RUPPELL_COLLECTIVES, "0")
        elif _word(v) in ON_WORDS:
            rewrite(RUPPELL_COLLECTIVES, "1")
        else:
            raise Refusal(
                f"RUPPELL_COLLECTIVES={v}: want 1 (the calls recorded), 0 (not), or time (timed, not recorded)"
            )
    detail_rate(env.get("RUPPELL_DETAIL"))
    for name in sorted(env):
        if name.startswith("RUPPELL_") and name not in KNOWN and not name.startswith(PREFIXES):
            near = difflib.get_close_matches(name, sorted(KNOWN), n=1, cutoff=0.8)
            said.append(f"{name} is not a name ruppell reads" + (f" (did you mean {near[0]}?)" if near else ""))
    return said
