# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The serving steps a trace records, and the phase each GPU event of the trace belongs to.

A serving framework annotates each forward step it profiles (a ``user_annotation`` span on the scheduler's thread):

* SGLang ``step[EXTEND bs=17 toks=16384 ...]``, ``step[DECODE bs=64 ...]``, ``step[DRAFT ...]``, ``step[VERIFY ...]``;
  an older draft worker ``draft`` / ``draft_extend`` with no batch size, which drafts for its neighbour step's batch;
* vLLM ``execute_[N_]context_C(sq... )_generation_G(sq... )`` (``detailed_trace_annotation``), whose ``sq`` sums are the
  step's prompt and generated query tokens;
* ATOM ``prefill[bs=1 tok=5 ...]``, ``decode[bs=48 ...]``, ``eager_decode[bs=...]``.

A step is **prefill** when it runs only prompt tokens, **mixed** when it runs prompt and generated tokens together, and
**decode** otherwise (a draft and a verify step are decode). A GPU event belongs to the step in whose interval its launch
call was made, from that step's start to the next step's: a step's graph replay and its sampling kernels both fall in it,
and a kernel launched before the first step or after the last one ended belongs to none. Every step of the trace is read;
the profile's window already starts after the server's warm-up.

A step's GPU span runs to the next step's first event, unless its annotation says how long it was on the GPU
(``args.gpu_us``). In a trace that holds a sample of the steps, a step also says how long after it the GPU was not recorded
(``args.unrecorded_us``); that time is not idle.
"""

from __future__ import annotations

import bisect
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, NamedTuple

from .kernel_shares import GpuEvent

PREFILL, MIXED, DECODE = "prefill", "mixed", "decode"
PHASES = (PREFILL, MIXED, DECODE)
_SGLANG = re.compile(r"^step\[(\w+)(.*)\]$")
_VLLM = re.compile(r"^execute_(?:\d+_)?context_(\d+)\(([^)]*)\)_generation_(\d+)\(([^)]*)\)")
_ATOM = re.compile(r"^(prefill|decode|eager_decode|mixed)\[(.*)\]$")
_DRAFT_SPANS = frozenset({"draft", "draft_extend"})
_BS = re.compile(r"\bbs=(\d+)")
_TOKENS = re.compile(r"\btoks?=(\d+)")
#: The context (prompt) tokens SGLang's detailed annotation writes on every extend-shaped step; ``toks=`` is on EXTEND only.
_CONTEXT_TOKENS = re.compile(r"\bc_sq=(\d+)")
_SQ = re.compile(r"\bsq(\d+)")
_SGLANG_PREFILL = frozenset({"EXTEND", "PREFILL"})
_SGLANG_DRAFT = "DRAFT"
_UNKNOWN = -1


@dataclass(frozen=True)
class Step:
    """One forward step: its span on the host, its phase, its batch size, its prompt tokens (0 when unknown) and whether it
    is a speculative draft for the target step it precedes."""

    start: float
    end: float
    phase: str
    batch_size: int
    tokens: int
    draft: bool = False
    verify: bool = False  # whether it verifies drafts
    gpu_us: float | None = None  # where the trace says it
    unrecorded_us: float = 0.0  # after it, on the GPU


class _StepKind(NamedTuple):
    """What a step annotation names: the step's phase, batch size, prompt tokens and whether it is a draft."""

    phase: str
    batch_size: int
    tokens: int
    draft: bool = False
    verify: bool = False  # whether it verifies drafts


def _number(pattern: re.Pattern[str], text: str) -> int:
    found = pattern.search(text)
    return int(found.group(1)) if found else 0


def _sglang(mode: str, rest: str) -> _StepKind:
    """SGLang names every draft-model step ``DRAFT`` and writes ``toks=`` on EXTEND-mode steps only: a ``DRAFT`` step
    with ``toks=`` is the drafter's prefill after a target EXTEND; every other one, the draft-extend after each VERIFY
    (``c_sq=`` only) included, is decode."""
    if mode == _SGLANG_DRAFT:
        prefill = _number(_TOKENS, rest)
        return _StepKind(PREFILL if prefill else DECODE, _number(_BS, rest), prefill, draft=True)
    tokens = _number(_TOKENS, rest) or _number(_CONTEXT_TOKENS, rest)
    phase = PREFILL if mode in _SGLANG_PREFILL else MIXED if mode == "MIXED" else DECODE
    return _StepKind(phase, _number(_BS, rest), tokens if phase != DECODE else 0, verify=mode == "VERIFY")


def _vllm(found: re.Match[str]) -> _StepKind:
    context, generation = int(found.group(1)), int(found.group(3))
    phase = (MIXED if generation else PREFILL) if context else DECODE
    prompt = _number(_SQ, found.group(2)) or context
    return _StepKind(phase, context + generation, prompt if context else 0)


def _atom(mode: str, rest: str) -> _StepKind:
    phase = PREFILL if mode == "prefill" else MIXED if mode == "mixed" else DECODE
    return _StepKind(phase, _number(_BS, rest), _number(_TOKENS, rest) if phase != DECODE else 0)


def _classify(name: str) -> _StepKind | None:
    """The phase, batch size and prompt tokens of a step annotation; ``None`` when ``name`` is not one."""
    if found := _SGLANG.match(name):
        return _sglang(found.group(1), found.group(2))
    if found := _VLLM.match(name):
        return _vllm(found)
    if found := _ATOM.match(name):
        return _atom(found.group(1), found.group(2))
    if name in _DRAFT_SPANS:
        return _StepKind(DECODE, _UNKNOWN, 0, draft=True)
    return None


def read_steps(raw: Iterable[Any]) -> list[Step]:
    """The steps a trace's ``raw`` events annotate, by start; a draft span nested in a step is that step's."""
    steps = []
    for event in raw:
        if not isinstance(event, dict) or event.get("cat") != "user_annotation":
            continue
        start, duration = event.get("ts"), event.get("dur")
        kind = _classify(str(event.get("name", "")))
        if kind is None or not isinstance(start, (int, float)) or not isinstance(duration, (int, float)):
            continue
        args = event.get("args") or {}
        named = {"gpu_us": args.get("gpu_us"), "unrecorded_us": args.get("unrecorded_us", 0.0)}
        steps.append(Step(float(start), float(start) + float(duration), *kind, **named))
    steps.sort(key=lambda s: (s.start, -s.end))
    flat: list[Step] = []
    for step in steps:
        if flat and step.start < flat[-1].end and step.end <= flat[-1].end:
            continue
        flat.append(step)
    return _sized_drafts(flat)


def _sized_drafts(steps: list[Step]) -> list[Step]:
    """A draft span names no batch size: it drafts for the batch of the nearest step that names one."""
    sized = [i for i, step in enumerate(steps) if step.batch_size != _UNKNOWN]
    if len(sized) == len(steps):
        return steps
    out = list(steps)
    for i, step in enumerate(steps):
        if step.batch_size == _UNKNOWN:
            nearest = min(sized, key=lambda j: abs(j - i), default=None)
            size = steps[nearest].batch_size if nearest is not None else 0
            out[i] = Step(step.start, step.end, step.phase, size, 0, step.draft)
    return out


@dataclass(frozen=True)
class StepWindows:
    """The events of a trace split by the phase of the step they belong to, and what the steps hold. A draft step's events
    and span are its phase's, but only target steps are counted, so a step is one draft-and-verify iteration."""

    events: Mapping[str, list[GpuEvent]]
    spans_us: Mapping[str, float]
    steps: Mapping[str, int]
    tokens: Mapping[str, int]
    batch_sizes: Mapping[str, Counter[int]]
    unstepped: list[GpuEvent]


def step_windows(events: Iterable[GpuEvent], steps: list[Step], launch_ts: Mapping[int, float]) -> StepWindows:
    """Each event of ``events`` under the phase of the step in whose interval its launch call (``launch_ts`` by
    correlation id) was made; an event whose launch call is not in the trace or falls outside every step is unstepped."""
    starts = [step.start for step in steps]
    by_phase: dict[str, list[GpuEvent]] = {phase: [] for phase in PHASES}
    reach: dict[int, tuple[float, float]] = {}
    unstepped: list[GpuEvent] = []
    for event in events:
        index = step_index(steps, starts, launch_ts.get(event.correlation) if event.correlation is not None else None)
        if index is None:
            unstepped.append(event)
            continue
        by_phase[steps[index].phase].append(event)
        low, high = reach.get(index, (event.start, event.end))
        reach[index] = (min(low, event.start), max(high, event.end))
    # A step's GPU span runs from its first event to the next step's first: a stretch the step left empty (a graph replay
    # whose kernels the trace lost) stays in its span, and the other phase's steps never do.
    spans: dict[str, float] = dict.fromkeys(PHASES, 0.0)
    ordered = sorted(reach)
    for at, index in enumerate(ordered):
        low, high = reach[index]
        end = reach[ordered[at + 1]][0] if at + 1 < len(ordered) else high
        own = steps[index].gpu_us
        spans[steps[index].phase] += max(end, low) - low if own is None else own
    targets = [s for s in steps if not s.draft]
    return StepWindows(
        events=by_phase,
        spans_us=spans,
        steps={phase: sum(1 for s in targets if s.phase == phase) for phase in PHASES},
        tokens={phase: sum(s.tokens for s in targets if s.phase == phase) for phase in PHASES},
        batch_sizes={phase: Counter(s.batch_size for s in targets if s.phase == phase) for phase in PHASES},
        unstepped=unstepped,
    )


def step_index(steps: list[Step], starts: list[float], at: float | None) -> int | None:
    """The step whose interval holds the host time ``at`` (``starts`` are the steps' starts); ``None`` when none does."""
    index = bisect.bisect_right(starts, at) - 1 if at is not None else -1
    if index < 0 or (index == len(steps) - 1 and at > steps[index].end):
        return None
    return index


def launch_times(raw: Iterable[Any]) -> dict[int, float]:
    """When the host call that launched each correlation id was made (``cuda_runtime`` and ``cuda_driver`` events)."""
    times: dict[int, float] = {}
    for event in raw:
        if isinstance(event, dict) and event.get("cat") in ("cuda_runtime", "cuda_driver"):
            args = event.get("args")
            correlation = args.get("correlation") if isinstance(args, dict) else None
            if isinstance(correlation, int) and isinstance(event.get("ts"), (int, float)):
                times.setdefault(correlation, float(event["ts"]))
    return times


__all__ = [
    "DECODE",
    "MIXED",
    "PHASES",
    "PREFILL",
    "Step",
    "StepWindows",
    "launch_times",
    "read_steps",
    "step_index",
    "step_windows",
]
