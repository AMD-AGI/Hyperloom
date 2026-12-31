# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A sweep of a kernel knob (:mod:`hyperloom.common.outside_facts.kernel_knob`): one build per value, each key's
instance timed on the GPU against the build of the pinned commit as it is, and a value recommended for a key only
where it is faster beyond the noise of the measurement.

Every key's instance is compiled once per build, so a build forcing value ``v`` on every key of the sweep times ``v``
on all of them at once; the keys are independent instances, so the winner of each is chosen on its own, and the patch
handed back forces each key's winner and leaves the others to upstream. The builds are the session's
(:class:`~hyperloom.measure.runner.native.session.NativeBuildSession` through its caller), keyed by their patch: one
already built is reused, and they run ``parallel`` at a time on the build CPUs.

Each key is timed over the caller's weight shapes (``m`` x ``k``) by ``test-backend-ops``
(:mod:`hyperloom.measure.runner.native.backend_ops`), one process per arm per round. A case multiplies ``copies``
weights of its shape in one launch: a model's decode step reads far more weight than a GPU's last-level cache holds,
and one weight that fits there would time the cache instead. A round holds the GPU once
(``hold``: the caller's lock or lease, released between rounds) and runs every arm in an order rotated each round,
the default build twice, so slow drift spreads over all arms and the two default runs measure what no change makes
(the A/A gap); a first round, whose times are not kept, warms every build up. A key's time in a round is the sum over
its shapes; an arm's time is the median over the rounds. The
noise of a comparison is the larger of the A/A gap and three standard errors of the difference of two medians (from
the median absolute deviation of each arm); a gain within it is refused as a winner. The winners' builds are then
checked against the CPU backend on the same cases, and a key whose case does not match is refused too.

The times are a microbenchmark: advice to the caller, never a measurement a gate reads. The patch goes through the
normal integration and test path, and only its test says whether it helps the model.
"""

from __future__ import annotations

import difflib
import itertools
import logging
import math
import re
import statistics
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any, ContextManager

from hyperloom.common.outside_facts import LLAMACPP_BACKEND_OPS, kernel_knobs
from hyperloom.common.outside_facts.kernel_knob import KernelKnobSpec, KnobKey, KnobSpecError
from hyperloom.measure.runner.native.backend_ops import CHECK_OK, BackendOpsError, MulMatCase, case_file
from hyperloom.measure.runner.native.session_builds import TreeBuild

__all__ = [
    "DEFAULT_COPIES",
    "SweepError",
    "SweepHooks",
    "SweepPlan",
    "SweepResult",
    "SweepTiming",
    "plan_sweep",
    "run_sweep",
]

logger = logging.getLogger(__name__)

_DEFAULT_ARM = "default"
_REPLICA_ARM = "default#2"
_MAD_TO_SIGMA = 1.4826
#: The standard error of a median is this many times that of a mean of normal samples.
_MEDIAN_SE = 1.2533
_Z = 3.0
_CASES_FILE = "cases.txt"
#: Fewer rounds give no spread to judge the noise by; more only hold the GPU longer.
_MIN_ROUNDS, _MAX_ROUNDS = 3, 15
_MAX_COPIES = 64
#: Four copies put a 5120 x 17408 Q8_0 weight (95 MB) at 380 MB, past the last-level cache of the GPUs swept (96 MB on
#: a W7900).
DEFAULT_COPIES = 4
_MAX_SHAPES = 16
_BENCH_FAILED = "bench_failed"
_TIMED = "timed"
_ADVICE = (
    "The times are test-backend-ops microbenchmarks of the knob's kernel instances on one GPU: advice, not a "
    "measurement the gate reads. Hand the patch to the normal integration path and run a test: only its result says "
    "whether the model gets faster."
)


class SweepError(RuntimeError):
    """The sweep cannot be measured: the build of the pinned commit failed, or so did its timing, or no value was
    timed."""


class Verdict(str, Enum):
    """How a value compares with the default on a key, beyond the noise or within it; or refused by the check."""

    FASTER = "faster"
    SLOWER = "slower"
    WITHIN_NOISE = "within_noise"
    CHECK_FAILED = "check_failed"


@dataclass(frozen=True)
class SweepPlan:
    """What to sweep: the knob, the keys and values of it, the weight shapes (``m``, ``k``) each key is timed at, and
    the rounds."""

    name: str
    knob: KernelKnobSpec
    keys: tuple[KnobKey, ...]
    values: tuple[str, ...]
    shapes: tuple[tuple[int, int], ...]
    rounds: int
    copies: int


@dataclass(frozen=True)
class SweepTiming:
    """How each key is timed: the weight shapes (``m``, ``k``), the rounds, and the copies of a weight in a launch."""

    shapes: Sequence[tuple[int, int]]
    rounds: int
    copies: int


@dataclass(frozen=True)
class SweepHooks:
    """What a sweep runs through: ``build`` builds a git patch over the pinned commit (``b""`` for the commit as it is)
    and lays its executables
    (:meth:`~hyperloom.measure.runner.native.session_builds.SessionNativeBuilds.build_patch`); ``hold`` holds the GPU
    for one round and gives the environment its processes run in; ``time`` and ``check`` are
    :func:`~hyperloom.measure.runner.native.backend_ops.time_cases` and
    :func:`~hyperloom.measure.runner.native.backend_ops.check_cases` with their timeout bound."""

    build: Callable[[bytes], TreeBuild]
    hold: Callable[[], ContextManager[Mapping[str, str]]]
    time: Callable[..., dict[str, float]]
    check: Callable[..., dict[str, str]]


@dataclass(frozen=True)
class SweepResult:
    """The sweep's answer: its JSON ``document`` and the patch forcing each key's winning value (empty when no value
    beat the default beyond the noise)."""

    document: Mapping[str, Any]
    patch: bytes


def _declared_knobs() -> str:
    """Every knob the rule pack declares, as a refusal lists them: its component, its axes with their values, and the
    values a key may be given."""
    return "; ".join(
        f"{name} of {knob.component}, axes "
        + ", ".join(f"{axis} {list(held)}" for axis, held in knob.axes)
        + f", values {list(knob.values)}"
        for name, knob in sorted(kernel_knobs().items())
    )


def plan_sweep(name: str, where: Mapping[str, Sequence[str]], values: Sequence[str], timing: SweepTiming) -> SweepPlan:
    """The sweep of the knob ``name`` over the keys whose axes hold the values ``where`` names (an axis it does not name
    takes all of its values), forcing ``values`` (all of the knob's when empty), timed as ``timing`` says.

    Raises:
        KnobSpecError: The knob, an axis, a value or a shape is not one the knob holds, or the rounds or the copies are
            out of range.
    """
    knob = kernel_knobs().get(name)
    if knob is None:
        raise KnobSpecError(f"no kernel knob {name!r}; the knobs are: {_declared_knobs()}")
    axes = dict(knob.axes)
    if unknown := sorted(set(where) - set(axes)):
        raise KnobSpecError(f"{name} has the axes {sorted(axes)}, not {unknown}")
    picked = {axis: tuple(str(value) for value in where.get(axis) or held) for axis, held in axes.items()}
    keys = tuple(knob.key_of(dict(zip(picked, combo, strict=True))) for combo in itertools.product(*picked.values()))
    chosen = tuple(str(value) for value in values) or knob.values
    if stray := [value for value in chosen if value not in knob.values]:
        raise KnobSpecError(f"{name} takes the values {list(knob.values)}, not {stray}")
    if not 0 < len(timing.shapes) <= _MAX_SHAPES or any(m < 1 or k < 1 for m, k in timing.shapes):
        raise KnobSpecError(f"a sweep is timed at 1 to {_MAX_SHAPES} weight shapes m x k of positive sizes")
    if not _MIN_ROUNDS <= timing.rounds <= _MAX_ROUNDS:
        raise KnobSpecError(f"a sweep runs {_MIN_ROUNDS} to {_MAX_ROUNDS} rounds, not {timing.rounds}")
    if not 1 <= timing.copies <= _MAX_COPIES:
        raise KnobSpecError(f"a case multiplies 1 to {_MAX_COPIES} copies of a weight, not {timing.copies}")
    return SweepPlan(name, knob, keys, chosen, tuple(timing.shapes), timing.rounds, timing.copies)


def knob_patch(knob: KernelKnobSpec, source: str, settings: Mapping[KnobKey, str]) -> bytes:
    """A git patch of ``knob``'s file over the pinned ``source`` that forces ``settings``; empty for none."""
    if not settings:
        return b""
    after = knob.apply(source, settings)
    path = knob.file
    lines = difflib.unified_diff(
        source.splitlines(keepends=True), after.splitlines(keepends=True), f"a/{path}", f"b/{path}"
    )
    return (f"diff --git a/{path} b/{path}\n" + "".join(lines)).encode()


@dataclass
class _Arm:
    """One build of the sweep and its times: the pinned commit as it is (``value`` ``None``: the default, and its
    replica, which is the same build timed again) or with ``value`` forced on every key. ``samples`` are the times of
    each kept round, by case; ``detail`` says why its timing was given up."""

    name: str
    value: str | None
    build: TreeBuild
    samples: list[dict[str, float]] = field(default_factory=list)
    detail: str = ""

    @property
    def executable(self) -> Path | None:
        """The microbenchmark of this arm's build; ``None`` for a build that failed."""
        return self.build.bin and self.build.bin / LLAMACPP_BACKEND_OPS["executable"]

    def totals(self, cases: Sequence[MulMatCase]) -> list[float]:
        """The time of one key in each kept round: the sum over the key's ``cases``."""
        return [sum(sample[case.name] for case in cases) for sample in self.samples]

    def document(self) -> dict[str, Any]:
        build = self.build
        status = build.status.value if build.bin is None else _BENCH_FAILED if self.detail else _TIMED
        return {
            "arm": self.name,
            "value": self.value,
            "status": status,
            "build_key": build.key,
            "rounds": len(self.samples),
            "detail": self.detail or build.detail,
        }


@dataclass(frozen=True)
class _Baseline:
    """What the two timings of the pinned commit say of one key: its median time, the gap between the two (A/A) and
    the relative spread of its rounds."""

    median_us: float
    gap: float
    sigma: float


@dataclass(frozen=True)
class _Row:
    key: KnobKey
    value: str
    median_us: float
    gain: float
    noise: float
    verdict: Verdict


@dataclass(frozen=True)
class _Bench:
    """The microbenchmark of one sweep: its cases by key, the file that holds them all, and what runs it."""

    cases: Mapping[KnobKey, Sequence[MulMatCase]]
    file: Path
    hooks: SweepHooks

    def names(self, keys: Sequence[KnobKey]) -> list[str]:
        return [case.name for key in keys for case in self.cases[key]]

    def time_rounds(self, arms: Sequence[_Arm], rounds: int) -> None:
        """One round that warms every build up, its times not kept, then ``rounds`` kept ones: each holds the GPU once
        and times the arms in an order rotated from the round before."""
        for kept in range(-1, rounds):
            shift = max(kept, 0) % len(arms)
            with self.hooks.hold() as env:
                for arm in (*arms[shift:], *arms[:shift]):
                    sample = self._sample(arm, env)
                    if sample is not None and kept >= 0:
                        arm.samples.append(sample)

    def _sample(self, arm: _Arm, env: Mapping[str, str]) -> dict[str, float] | None:
        """One timing of ``arm``; ``None`` for an arm that is not built or whose timing failed, now or in a round before."""
        if arm.detail or arm.executable is None:
            return None
        try:
            return self.hooks.time(arm.executable, self.file, self.names(tuple(self.cases)), env)
        except BackendOpsError as failed:
            if arm.value is None:
                raise SweepError(f"the build of the pinned commit could not be timed: {failed}") from None
            logger.warning("the sweep drops %s, whose timing failed: %s", arm.name, failed)
            arm.detail = str(failed)
            return None

    def baseline(self, default: _Arm, replica: _Arm, key: KnobKey) -> _Baseline:
        totals = default.totals(self.cases[key])
        median = statistics.median(totals)
        gap = abs(statistics.median(replica.totals(self.cases[key])) / median - 1)
        return _Baseline(median, gap, _sigma(totals))

    def rows(self, plan: SweepPlan, forced: Sequence[_Arm], baselines: Mapping[KnobKey, _Baseline]) -> list[_Row]:
        """How each value that was timed compares with the default on each key, by key and then by value."""
        rows = []
        for key, arm in itertools.product(plan.keys, forced):
            if arm.detail or not arm.samples:
                continue
            base, totals = baselines[key], arm.totals(self.cases[key])
            median = statistics.median(totals)
            gain = base.median_us / median - 1
            noise = max(base.gap, _Z * _MEDIAN_SE * math.hypot(base.sigma, _sigma(totals)) / math.sqrt(plan.rounds))
            verdict = Verdict.FASTER if gain > noise else Verdict.SLOWER if gain < -noise else Verdict.WITHIN_NOISE
            rows.append(_Row(key, str(arm.value), median, gain, noise, verdict))
        return rows

    def refused(self, forced: Sequence[_Arm], winners: Mapping[KnobKey, _Row]) -> dict[KnobKey, str]:
        """Each winner's cases checked against the CPU backend on its own build: the reason of each key that failed."""
        failed: dict[KnobKey, str] = {}
        for value in sorted({row.value for row in winners.values()}):
            keys = [key for key, row in winners.items() if row.value == value]
            names = self.names(keys)
            executable = next(arm.executable for arm in forced if arm.value == value)
            with self.hooks.hold() as env:
                try:
                    verdicts = self.hooks.check(executable, self.file, names, env)
                except BackendOpsError as unchecked:
                    logger.warning("the check of value=%s against the CPU did not run: %s", value, unchecked)
                    verdicts = dict.fromkeys(names, f"not checked: {unchecked}")
            for key in keys:
                bad = [
                    f"{case.name}: {verdicts[case.name]}" for case in self.cases[key] if verdicts[case.name] != CHECK_OK
                ]
                if bad:
                    failed[key] = "; ".join(bad)
        return failed


def _sigma(totals: Sequence[float]) -> float:
    """The relative spread of one arm's per-round totals: its median absolute deviation, as a standard deviation."""
    middle = statistics.median(totals)
    return _MAD_TO_SIGMA * statistics.median(abs(total - middle) for total in totals) / middle


def _pct(share: float) -> float:
    return round(100 * share, 2)


def _bench(plan: SweepPlan, read_source: Callable[[str], str], workdir: Path, hooks: SweepHooks) -> _Bench:
    """The cases of ``plan``, written to the case file below ``workdir`` by the enums of the pinned tree's header."""
    cases = {}
    for key in plan.keys:
        bench = plan.knob.bench_case(key)
        stem = re.sub(r"[^A-Za-z0-9_.-]", "_", "_".join(key))
        cases[key] = [
            MulMatCase(f"{stem}_{m}x{k}", bench["type_a"], m, k, int(bench["n"]), plan.copies) for m, k in plan.shapes
        ]
    workdir.mkdir(parents=True, exist_ok=True)
    found = _Bench(cases, workdir / _CASES_FILE, hooks)
    every = [case for listed in cases.values() for case in listed]
    found.file.write_text(case_file(every, read_source(LLAMACPP_BACKEND_OPS["enum_header"])), encoding="utf-8")
    return found


def _built(plan: SweepPlan, patches: Sequence[bytes], build: Callable[[bytes], TreeBuild], parallel: int) -> list[_Arm]:
    """The arms, built ``parallel`` at a time, in the order the first round times them: the default, each value, and
    the default's replica."""
    with ThreadPoolExecutor(max_workers=parallel) as pool:
        base, *forced = pool.map(build, patches)
    if base.bin is None:
        raise SweepError(f"the build of the pinned commit failed ({base.status.value}): {base.detail}")
    values = [_Arm(f"value={value}", value, found) for value, found in zip(plan.values, forced, strict=True)]
    return [_Arm(_DEFAULT_ARM, None, base), *values, _Arm(_REPLICA_ARM, None, base)]


def run_sweep(
    plan: SweepPlan, read_source: Callable[[str], str], workdir: Path, hooks: SweepHooks, *, parallel: int = 2
) -> SweepResult:
    """Sweep ``plan`` over the pinned tree whose files ``read_source`` reads, through ``hooks`` (see the module).

    Raises:
        SweepError: The pinned commit did not build or could not be timed, or no value was timed (the message names
            each value's failure).
        KnobSpecError: The knob's anchor is not in the pinned source exactly once.
        BackendOpsError: The pinned tree's enum header does not name a type or the operation of a case.
    """
    source = read_source(plan.knob.file)
    patches = [b"", *(knob_patch(plan.knob, source, dict.fromkeys(plan.keys, value)) for value in plan.values)]
    bench = _bench(plan, read_source, workdir, hooks)
    default, *forced, replica = arms = _built(plan, patches, hooks.build, parallel)
    bench.time_rounds(arms, plan.rounds)
    baselines = {key: bench.baseline(default, replica, key) for key in plan.keys}
    rows = bench.rows(plan, forced, baselines)
    if not rows:
        errors = "; ".join(f"{arm['arm']} {arm['status']}: {arm['detail']}" for arm in map(_Arm.document, forced))
        raise SweepError(f"no value was timed: {errors}")
    winners: dict[KnobKey, _Row] = {}
    for row in rows:
        if row.verdict is Verdict.FASTER and (row.key not in winners or row.gain > winners[row.key].gain):
            winners[row.key] = row
    refused = bench.refused(forced, winners)
    rows = [
        replace(row, verdict=Verdict.CHECK_FAILED) if row.key in refused and winners[row.key] is row else row
        for row in rows
    ]
    chosen = {key: row.value for key, row in winners.items() if key not in refused}
    patch = knob_patch(plan.knob, source, chosen)
    measured = _measured(plan, [default, *forced], baselines, rows)
    return SweepResult({**measured, **_recommended(plan, chosen, refused, patch)}, patch)


def _measured(
    plan: SweepPlan, arms: Sequence[_Arm], baselines: Mapping[KnobKey, _Baseline], rows: Sequence[_Row]
) -> dict[str, Any]:
    gaps = [baselines[key].gap for key in plan.keys]
    ranked = sorted(rows, key=lambda row: (plan.keys.index(row.key), -row.gain))
    return {
        "knob": plan.name,
        "file": plan.knob.file,
        "values": list(plan.values),
        "shapes": [{"m": m, "k": k} for m, k in plan.shapes],
        "rounds": plan.rounds,
        "copies": plan.copies,
        "arms": [arm.document() for arm in arms],
        "noise": {
            "aa_gap_median_pct": _pct(statistics.median(gaps)),
            "aa_gap_max_pct": _pct(max(gaps)),
            "round_sigma_median_pct": _pct(statistics.median(baselines[key].sigma for key in plan.keys)),
        },
        "table": [
            {
                "key": plan.knob.label(row.key),
                "value": row.value,
                "default_us": round(baselines[row.key].median_us, 2),
                "median_us": round(row.median_us, 2),
                "gain_pct": _pct(row.gain),
                "noise_pct": _pct(row.noise),
                "verdict": row.verdict.value,
            }
            for row in ranked
        ],
    }


def _recommended(
    plan: SweepPlan, chosen: Mapping[KnobKey, str], refused: Mapping[KnobKey, str], patch: bytes
) -> dict[str, Any]:
    label = plan.knob.label
    return {
        "winners": {label(key): value for key, value in chosen.items()},
        "refused": {label(key): reason for key, reason in refused.items()},
        "no_winner": [label(key) for key in plan.keys if key not in chosen],
        "patch": patch.decode(),
        "advice": _ADVICE,
    }
