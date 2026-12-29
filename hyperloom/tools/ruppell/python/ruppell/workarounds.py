# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""ruppell's workarounds for other software's bugs: each one switchable, decided by version, and recorded.

[`docs/workarounds.md`](../../docs/workarounds.md) says what each works around and why. Each entry here has:
- **A switch,** one environment variable: `on`, `off` or `auto` (the default), plus the values it already took
  before this registry (`RUPPELL_NCCL_KERNEL_CH=1` still means channel events on, so that workaround off).
- **The versions it is known for:** `bad` (ranges where the bug was seen), `good` (versions seen without
  it), and what `auto` does on a version in neither, or an unknown one (`unknown`: apply or skip).
- **Where it acts:** `launch` (`ruppell run` sets the traced command's environment), `runtime` (inside the
  traced process) or `analysis` (when the records are read).

`RUPPELL_WORKAROUNDS=off` turns every workaround off that its own switch does not force on, to check whether a
newer stack still needs them; `=on` applies every one. `ruppell run` records each decision in `run.json`
(`workarounds`), and `ruppell workarounds` prints them for the current environment.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from ruppell import versions as _v
from ruppell.refusal import Refusal

Version = Tuple[int, ...]
Range = Tuple[Version, Version]  # [from, to)

ON, OFF, AUTO = "on", "off", "auto"

# Where a workaround acts: `ruppell run` sets the traced command's environment, inside the traced process, or
# when the records are read.
AT_LAUNCH, AT_RUNTIME, AT_ANALYSIS = "launch", "runtime", "analysis"

# The platform a workaround is for unless its entry says another, and the one decide() and to_env() take when
# they are given none.
ROCM_PLATFORM = "rocm"

# The versions entries a workaround decides by (versions.at_launch's keys): the ROCm release's, the profiler
# SDK's and RCCL's.
VERSION_OF_ROCM, VERSION_OF_SDK, VERSION_OF_RCCL = "rocm", "rocprofiler_sdk", "rccl"

# The profiler SDK as a component, the software whose bug a workaround is for (what the decisions' table prints).
PROFILER_SDK = "rocprofiler-sdk"


def _ver(release: str) -> Version:
    """A release as the registry writes it: "7.2.3" is (7, 2, 3)."""
    return tuple(int(part) for part in release.split("."))


# The profiler SDK 1.3.2 and no other release, [1.3.2, 1.3.3): where the bug of each of the three counter
# workarounds was seen.
SDK_1_3_2_ONLY: Range = (_ver("1.3.2"), _ver("1.3.3"))


@dataclass(frozen=True)
class Workaround:
    name: str
    component: str  # the software whose bug it works around
    problem: str  # one line
    evidence: str  # where it was seen
    switch: str  # the environment variable that decides it
    where: str  # launch | runtime | analysis
    version_of: Optional[str] = None  # the versions entry it decides by (versions.at_launch's keys)
    bad: Tuple[Range, ...] = ()
    good: Tuple[Version, ...] = ()
    unknown: str = "apply"  # auto, on a version in neither list: apply | skip
    fixed_upstream: str = ""
    # the switch's older values: value -> on/off for the workaround
    legacy: Dict[str, str] = field(default_factory=dict)
    platform: str = ROCM_PLATFORM
    # the variable that turns an adapter on (RUPPELL_SGLANG): the workaround is that adapter's, and applies
    # only when it is 1
    adapter: Optional[str] = None


def _wa(*args, **kw) -> Workaround:
    return Workaround(*args, **kw)


REGISTRY: Dict[str, Workaround] = {
    w.name: w
    for w in (
        _wa(
            "hip_graph_packet_capture",
            "HIP (CLR)",
            "with HIP graph packet capture on, kernel dispatch tracing crashes graph replays, or slows them down "
            "several times; turn it off (DEBUG_CLR_GRAPH_PACKET_CAPTURE=0)",
            "ROCm 7.2.0: SGLang 0.5.21 crashes, traced by ruppell, and under rocprofv3 --kernel-trace alone. "
            "ROCm 7.2.3 (SDK 1.1.0): a decode step of vLLM 0.27.1 takes 27.0 ms, 8.5 with it off, 6.6 untraced",
            "RUPPELL_WA_HIP_GRAPH_PACKET_CAPTURE",
            AT_LAUNCH,
            VERSION_OF_ROCM,
            bad=((_ver("7.2.0"), _ver("7.2.4")),),
            unknown="skip",
            fixed_upstream="reported, ROCm/rocm-systems#14586. On 7.2.4 only with deep queues "
            "(about 100,000 kernels unsynchronized), never in SGLang (sglang_graph_packet_capture)",
        ),
        _wa(
            "sglang_graph_packet_capture",
            "HIP (CLR), under the SGLang adapter",
            "on ROCm 7.2.4, kernel dispatch tracing with graph packet capture on fails once about 100,000 kernels "
            "are queued unsynchronized. SGLang's steps stay far below that, but packet capture off costs its "
            "serving nothing measurable, so the SGLang adapter turns it off there too (DEBUG_CLR_GRAPH_PACKET_CAPTURE=0)",
            "ROCm 7.2.4: a graph replay probe with about 100,000 kernels queued; SGLang with it off: "
            "-5.9 % at full detail against -3.8 to -5.6 % with it on. Applied under the SGLang adapter only",
            "RUPPELL_WA_SGLANG_GRAPH_PACKET_CAPTURE",
            AT_LAUNCH,
            VERSION_OF_ROCM,
            bad=((_ver("7.2.4"), _ver("7.2.5")),),
            unknown="skip",
            fixed_upstream="reported, ROCm/rocm-systems#14586",
            adapter="RUPPELL_SGLANG",
        ),
        _wa(
            "sdk_early_init",
            "rocprofiler-sdk / ROCr",
            "load the profiler SDK before HIP (a Python start-up hook): loaded when HSA loaded, its dispatch "
            "tracing crashed SGLang's decode graph replays in ROCr's InterceptQueue",
            "SGLang 0.5.22, ROCm 7.2.4, MI350X",
            "RUPPELL_ROCM_EARLY_INIT",
            AT_LAUNCH,
            VERSION_OF_SDK,
            legacy={"1": ON, "0": OFF},
        ),
        _wa(
            "counter_drain_stop",
            PROFILER_SDK,
            "wait for the device before counting stops: stopping with counted kernels queued hung the GPU",
            "SDK 1.3.2, MI350X: the HIP graph probe and the PyTorch graph demo, every other step counted",
            "RUPPELL_COUNTER_DRAIN",
            AT_RUNTIME,
            VERSION_OF_SDK,
            bad=(SDK_1_3_2_ONLY,),
            legacy={"1": ON, "both": ON, "stop": ON, "start": OFF, "0": OFF, "none": OFF},
            platform="any",
        ),  # the Python API has always drained before a stop
        _wa(
            "counter_drain_start",
            PROFILER_SDK,
            "wait for the device before counting starts: starting with kernels in flight hung a served model's "
            "first counter step",
            "Qwen3-8B served, SDK 1.3.2, MI350X",
            "RUPPELL_COUNTER_DRAIN",
            AT_RUNTIME,
            VERSION_OF_SDK,
            bad=(SDK_1_3_2_ONLY,),
            legacy={"1": ON, "both": ON, "start": ON, "stop": OFF, "0": OFF, "none": OFF},
        ),
        # decided inside the tool (gray_parrot.cpp, decide_throttle) by this same rule
        _wa(
            "counter_throttle",
            PROFILER_SDK,
            "while counting, wait for the device every N kernel launches (RUPPELL_COUNTER_THROTTLE_EVERY, default 16): "
            "with thousands of dispatches queued while it counts, the SDK's dispatch counting stalls",
            "SDK 1.3.2, MI350X: rocprofv3 --pmc alone hangs from 6,000 kernels per sync; an eager training step's "
            "counter step stalled",
            "RUPPELL_COUNTER_THROTTLE",
            AT_RUNTIME,
            VERSION_OF_SDK,
            bad=(SDK_1_3_2_ONLY,),
            fixed_upstream="not yet reported upstream",
            legacy={"1": ON, "0": OFF},
        ),
        _wa(
            "rccl_channel_events_off",
            "RCCL",
            "do not ask RCCL for kernel channel events: RCCL 2.27 then uploads proxy ops from two threads at once "
            "when eager collectives run between graph replays, and fails a collective",
            "DeepSeek V4.1 Flash served at TP4, MI355X, RCCL 2.27.7",
            "RUPPELL_NCCL_KERNEL_CH",
            AT_LAUNCH,
            VERSION_OF_RCCL,
            bad=((_ver("2.27"), _ver("2.28")),),
            fixed_upstream="ROCm/rccl#2194 (a lock, for ROCm 7.2); later RCCL posts channel events without proxy ops",
            # the switch names the events, not the workaround: 1 = events on = workaround off
            legacy={"1": OFF, "0": ON},
        ),
        _wa(
            "replay_recorrelation",
            PROFILER_SDK,
            "repair a graph replay whose second-queue kernels the SDK tagged with a concurrent call's correlation "
            "id, under a strict guard",
            "SDK 1.3.2: 4 kernels in 17,503 replays of a served DeepSeek V4.1 Flash",
            "RUPPELL_WA_REPLAY_RECORRELATION",
            AT_ANALYSIS,
            VERSION_OF_SDK,
            fixed_upstream="not reported yet (docs/upstream.md)",
        ),
        _wa(
            "roctx_preload",
            "PyTorch (roctracer's libroctx64)",
            "preload the SDK's ROCTX library: PyTorch's ROCTX calls go to roctracer's libroctx64 and never reach "
            "the SDK",
            "MI350X: 0 ranges without it",
            "RUPPELL_ROCTX_PRELOAD",
            AT_LAUNCH,
            None,
            legacy={"1": ON, "0": OFF},
        ),
    )
}


@dataclass
class Decision:
    name: str
    applied: bool
    by: str  # auto | switch | all (RUPPELL_WORKAROUNDS) | n/a
    why: str
    switch: str
    value: Optional[str]

    def as_dict(self) -> Dict[str, Any]:
        return {"applied": self.applied, "by": self.by, "why": self.why, "switch": self.switch, "value": self.value}


def _in(v: Version, r: Range) -> bool:
    lo, hi = r
    return lo <= v[: len(lo)] and v[: len(hi)] < hi


def _forced(w: Workaround, env: Dict[str, str]) -> Optional[str]:
    """on / off when the switch forces it, None for auto (or unset)."""
    raw = env.get(w.switch)
    if raw is None or raw.strip().lower() in ("", AUTO):
        return None
    val = raw.strip().lower()
    if val in w.legacy:
        return w.legacy[val]
    if val in (ON, "true", "yes"):
        return ON
    if val in (OFF, "false", "no"):
        return OFF
    raise Refusal(
        f"{w.switch}={raw}: expected on, off or auto"
        + (f", or one of {', '.join(sorted(w.legacy))}" if w.legacy else "")
    )


def _auto(w: Workaround, found: Dict[str, Dict[str, Any]]) -> Tuple[bool, str]:
    if not w.version_of:
        return True, "no version decides it"
    e = found.get(w.version_of) or {}
    v = _v.parse(e.get("version"))
    name = f"{w.version_of} {e.get('version')}" if v else f"{w.version_of} unknown"
    if v is not None:
        for r in w.bad:
            if _in(v, r):
                return True, f"{name}: affected"
        for g in w.good:
            if v[: len(g)] == g:
                return False, f"{name}: seen without the bug"
    if w.unknown == "apply":
        return True, f"{name}: not known to be fixed"
    return False, f"{name}: not known to be affected"


def decide(
    name: str, env: Dict[str, str], found: Optional[Dict[str, Dict[str, Any]]] = None, platform: str = ROCM_PLATFORM
) -> Decision:
    """One workaround's decision, from its switch, RUPPELL_WORKAROUNDS and the versions found."""
    w = REGISTRY[name]
    value = env.get(w.switch)
    if w.platform not in ("any", platform):
        return Decision(name, False, "n/a", f"only on {w.platform}", w.switch, value)
    if w.adapter and env.get(w.adapter) != "1":
        return Decision(name, False, "n/a", f"only with {w.adapter}=1", w.switch, value)
    forced = _forced(w, env)
    if forced:
        return Decision(name, forced == ON, "switch", f"{w.switch}={value}", w.switch, value)
    every = env.get("RUPPELL_WORKAROUNDS", AUTO).strip().lower()
    if every in (ON, OFF):
        return Decision(name, every == ON, "all", f"RUPPELL_WORKAROUNDS={every}", w.switch, value)
    applied, why = _auto(w, found if found is not None else from_env(env))
    return Decision(name, applied, "auto", why, w.switch, value)


def decide_all(env: Dict[str, str], found: Dict[str, Dict[str, Any]], platform: str) -> Dict[str, Decision]:
    return {n: decide(n, env, found, platform) for n in REGISTRY}


# `ruppell run` hands the versions it found, and the platform, to the traced process, so runtime decisions
# need not look again
VERSIONS_ENV = "RUPPELL_VERSIONS"
PLATFORM_ENV = "RUPPELL_PLATFORM"


def to_env(env: Dict[str, str], found: Dict[str, Dict[str, Any]], platform: str = ROCM_PLATFORM) -> None:
    env[VERSIONS_ENV] = json.dumps({k: e.get("version") for k, e in found.items()}, sort_keys=True)
    env[PLATFORM_ENV] = platform


def from_env(env: Optional[Dict[str, str]] = None) -> Dict[str, Dict[str, Any]]:
    raw = (env if env is not None else os.environ).get(VERSIONS_ENV)
    try:
        return {k: {"version": v, "source": VERSIONS_ENV} for k, v in json.loads(raw).items()} if raw else {}
    except (ValueError, AttributeError):
        return {}


def on(name: str, env: Optional[Dict[str, str]] = None) -> bool:
    """Inside the traced process: whether a runtime workaround applies (its switch, RUPPELL_WORKAROUNDS,
    and the versions `ruppell run` passed on)."""
    e = env if env is not None else os.environ
    return decide(name, dict(e), from_env(e), e.get(PLATFORM_ENV) or _platform_here()).applied


def _platform_here() -> str:
    """The platform of this process, for one started without `ruppell run`."""
    return ROCM_PLATFORM


def table(decisions: Dict[str, Decision]) -> List[str]:
    rows = []
    for n, d in decisions.items():
        w = REGISTRY[n]
        state = "on " if d.applied else "off"
        rows.append(f"{state} {n:26s} [{d.by}] {d.why}  ({w.switch}; {w.component})")
    return rows
