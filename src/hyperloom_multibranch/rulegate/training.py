# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The training rule: a tokens/s/GPU gain of at least :data:`MIN_GAIN_PCT` (or twice the root's spread, when that is
larger), settled by a retest, and a loss-parity run that stays on the baseline's.

A training test's throughput run reports no loss worth comparing (it runs the recipe as shipped, with forced load
balancing on synthetic data); the loss-parity run of a test that ran its "accuracy" round does: a short run on real data
whose per-iteration loss is held to the baseline's curve (:func:`loss_matches`) and whose gradient fingerprint, the norm
of iteration 1's reduced gradient of each parameter group, is held to the baseline's (:func:`gradients_match`). An
explore runs no loss-parity run; the confirming retest of a gain does, so a candidate commits only when its gain, its
curve and its gradients hold. The confirming retest of a candidate that changes kernel code runs a kernel check too:
the framework's own tests of the kernels it changed, against its code (forward and backward, against reference
implementations); a gain whose kernel check failed is blocked whatever its loss did.

The fingerprint is a tripwire for gross breakage of the gradients, which ten iterations of loss can miss when the
broken part barely moves the early loss: a detached tensor, a reduction dropped or applied twice, an expert's gradients
zeroed. It cannot judge a kernel: a correct alternative kernel's BF16 rounding, amplified by the backward pass, moves
the norms by percents (switching GPT-OSS-20B's attention backend moved one group by 8.6%), as much as a subtly wrong
backward pass does (a SwiGLU backward missing its derivative term moved none past 1.5%, one with its gradient halves
swapped none past 6.8%). The kernel check judges kernels.

The tolerances were measured on GPT-OSS-20B BF16 pretraining on one MI325X node, ten iterations with the learning rate
ramping to 3e-4: three baseline runs differ by at most 0.006 in loss (iterations 1-2 bit-identical), a legitimate
reordering of the gradient accumulation (micro batch 2 for 4) by 0.030 and 0.017% at iterations 1-2, a different seed by
0.162 and 0.061%, and a 6% change of the initialisation's standard deviation by 0.133 and 0.098%. On Mixtral 8x7B BF16
(same node, schedule and length) the loss spikes at iteration 9, where three identical runs spread over 0.061 while
every other iteration stays within 0.002, while three baseline runs of a session can span as little as 0.024 there: an
iteration where the baseline runs disagree is judged against five times their range, so the legitimate switch to
aiter's assembly attention backward (+0.10 against a 0.024 range, +0.13 against 0.032, within 0.011 elsewhere) passes
and a different seed (0.61, and 0.27% at iteration 1) still fails. The same tolerances hold for MaxText (JAX) on one
MI355X node: on Mixtral 8x7B, whose loss spikes at iteration 4 under the same schedule, identical runs differ by at most
0.016 (iterations 1-2 bit-identical), full rematerialization by 0.018 and expert parallelism traded for FSDP by 0.024,
while a different seed moves iteration 1 by 0.24%.
"""

from __future__ import annotations

import logging
import math
import re
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from hyperloom.common.gain_math import gain_pct
from hyperloom.common.perf_metric import GRADED_OUTPUT
from hyperloom.contracts.measurement import KernelCheck, LossCurve, Purpose, TestResult, Validity
from hyperloom_multibranch.contracts.blackboard.interfaces import CommitQuery, GateRecords
from hyperloom_multibranch.contracts.blackboard.records import BaselineRecord, TestRecord
from hyperloom_multibranch.contracts.judgement import AccuracyVerdict, Judgement, Verdict
from hyperloom_multibranch.rulegate.accuracy import BaselineAccuracyError
from hyperloom_multibranch.rulegate.inferencex import (
    GAIN_BELOW_THRESHOLD,
    GAIN_NOT_CONFIRMED,
    MIN_BASELINES,
    NOISE_MULTIPLE,
    DispersionThreshold,
)
from hyperloom_multibranch.rulegate.readings import UnreadableResult

logger = logging.getLogger(__name__)

#: The least gain a candidate must show over its parent, however quiet the root's measurements are.
MIN_GAIN_PCT = 2.0
#: The largest difference in loss from the baseline's curve at any compared iteration, unless the baseline runs
#: themselves spread wider there: then :data:`LOSS_SPREAD_MULTIPLE` times their range at that iteration.
LOSS_ABS_TOL = 0.06
LOSS_SPREAD_MULTIPLE = 5.0
#: The largest relative difference in loss at the first :data:`EARLY_ITERATIONS`, before the optimizer has moved far:
#: what the forward and backward passes alone compute.
EARLY_LOSS_REL_TOL = 0.0004
EARLY_ITERATIONS = 2
#: PRELUDE measures the root this many times; the bar needs :data:`MIN_BASELINES` of them.
BASELINE_TESTS = 3
#: The refusals that say only that the candidate is not faster than its parent (the integrator reads these names).
SPEED_GATES = frozenset({GAIN_BELOW_THRESHOLD, GAIN_NOT_CONFIRMED})
#: The largest relative difference of a parameter group's iteration-1 gradient norm from the baseline's: about three
#: times the largest a legitimate change moved one on GPT-OSS-20B BF16 (8.6%, the attention backend switch; reruns and
#: recompute stayed under 0.04%).
GRAD_REL_TOL = 0.25
#: The defects a failed accuracy check is named by in a judgement's refusals.
LOSS_DIVERGED = "loss_diverged"
GRADIENTS_DIVERGED = "gradients_diverged"
#: One of a gain's two tests failed an accuracy check the other passed.
ACCURACY_NOT_REPRODUCED = "accuracy_not_reproduced"
#: The confirming retest's kernel check failed: a test of the kernels the candidate changed failed against its code.
KERNEL_CHECK_FAILED = "kernel_check_failed"
#: The candidate's run trained another global batch (sequences per step) than the baselines': not the same workload,
#: whatever its tokens/s/GPU. A framework whose candidates may change the per-device batch (MaxText: it and gradient
#: accumulation make the global batch) is held to the baselines' this way; the bench script reports it.
GLOBAL_BATCH_CHANGED = "global_batch_changed"
#: The measure round's metric, and the baseline record's value, holding the global batch.
GLOBAL_BATCH = "global_batch"
#: The baseline's curve and gradient fingerprint are kept in its record's values under these prefixes.
LOSS_KEY_PREFIX = "loss@"
#: The range of the baseline runs' loss at an iteration, kept beside the median curve.
LOSS_SPREAD_PREFIX = "lossspread@"
GRAD_KEY_PREFIX = "gnorm@"
_MEASURE = "measure"


def loss_key(iteration: int) -> str:
    return f"{LOSS_KEY_PREFIX}{iteration}"


def loss_matches(baseline: Mapping[int, float], spread: Mapping[int, float], curve: LossCurve) -> bool:
    """Whether ``curve`` stays on the ``baseline`` curve (loss by iteration): it logged every baseline iteration with a
    finite loss, counted none skipped or NaN, and its loss is within :data:`LOSS_ABS_TOL` (or :data:`LOSS_SPREAD_MULTIPLE`
    times the baseline runs' ``spread`` at that iteration, where they disagree more) everywhere and within
    :data:`EARLY_LOSS_REL_TOL` of the baseline's at the first :data:`EARLY_ITERATIONS`."""

    if not baseline or curve.skipped_iterations or curve.nan_iterations:
        return False
    logged = dict(zip(curve.iterations, curve.loss))
    for iteration, expected in baseline.items():
        loss = logged.get(iteration)
        allowed = max(LOSS_ABS_TOL, LOSS_SPREAD_MULTIPLE * spread.get(iteration, 0.0))
        if loss is None or abs(loss - expected) > allowed:
            return False
        if iteration <= EARLY_ITERATIONS and abs(loss - expected) > EARLY_LOSS_REL_TOL * abs(expected):
            return False
    return True


def gradients_match(baseline: Mapping[str, float], curve: LossCurve) -> bool:
    """Whether ``curve``'s gradient fingerprint is the ``baseline``'s: the same parameter groups, each norm within
    :data:`GRAD_REL_TOL` of the baseline's, the experts' routers and the single-element groups left out.

    A single-element group's gradient (a scale on a layer's output) sums the products of every token and channel, which
    nearly cancel, and every layer above it moves it: on Inkling Large, the dense layers' ``mlp.global_scale`` stayed
    within 0.4% of an fp32-activation reference on the root, while Primus-Turbo's FP8 grouped GEMM alone moved it 10%
    over 4 MoE layers and a set of such changes by 0.43 to 2.8 times at 66, the loss within its runs' spread and 500
    iterations converging with the root's. A defect that breaks a gradient moves the weight matrices beside it too."""

    left_out = set(curve.scalar_groups)
    gradients = {
        _expert_neutral(key): norm
        for key, norm in dict(curve.gradients).items()
        if not _ROUTER.search(key) and key not in left_out
    }
    expected = {
        _expert_neutral(key): norm for key, norm in baseline.items() if not _ROUTER.search(key) and key not in left_out
    }
    if not expected or gradients.keys() != expected.keys():
        return False
    return all(abs(gradients[key] - norm) <= GRAD_REL_TOL * abs(norm) for key, norm in expected.items())


#: The experts of a layer as Megatron's sequential experts name them (``mlp.experts.local_experts.linear_fc1.weight``)
#: and as a grouped GEMM does (``mlp.experts.linear_fc1.weight``, ``weights`` in Primus-Turbo's): the same parameters,
#: so a candidate that changes how the experts run is compared group for group.
_EXPERT_KEY = re.compile(r"\.experts\.(?:local_experts\.)?(\w+)\.weights?$")


#: The routers of the expert layers, which the fingerprint leaves out: their iteration-1 gradient is mostly the
#: auxiliary load-balancing loss's, which is computed per micro batch and per expert-parallel group, so a legitimate
#: layout change moves it (GPT-OSS-20B on MI355X, expert parallelism 4 for 8: one router by 159%, the loss within 1e-4
#: at iterations 1-2) while the loss check and the other groups still see the router's effect on training. Megatron
#: names a router ``mlp.router.weight``, MaxText ``MoeBlock_0/gate/kernel`` (Mixtral) or ``moe_block/gate/kernel``
#: (Qwen3).
_ROUTER = re.compile(r"(?:^|/)mlp\.router\.|(?:^|/)(?:MoeBlock_\d+|moe_block)/gate/")


def _expert_neutral(key: str) -> str:
    return _EXPERT_KEY.sub(r".experts.\1.weight", key)


@dataclass(frozen=True)
class TrainingReading:
    """One training test: its tokens/s/GPU, the global batch it trained when its bench script reports one, and, when it
    ran them, its loss curve and its kernel check."""

    throughput: float
    curve: LossCurve | None = None
    kernel_check: KernelCheck | None = None
    global_batch: float | None = None

    def __post_init__(self) -> None:
        if not (math.isfinite(self.throughput) and self.throughput > 0):
            raise ValueError(f"a throughput must be positive and finite, got {self.throughput!r}")


@dataclass(frozen=True)
class TrainingBaseline:
    """What every candidate is held to: the bar on its gain, the baseline's loss by iteration, its gradient fingerprint
    and the global batch its runs trained (``None`` when the bench script reports none)."""

    bar_pct: float
    curve: Mapping[int, float]
    spread: Mapping[int, float]
    gradients: Mapping[str, float]
    global_batch: float | None = None

    def batch_changed(self, reading: TrainingReading) -> bool:
        """Whether ``reading`` trained another global batch than the baselines'."""
        return None not in (self.global_batch, reading.global_batch) and reading.global_batch != self.global_batch

    def diverged(self, curve: LossCurve) -> tuple[str, ...]:
        """The accuracy checks ``curve`` fails, by their refusal names; empty when it passes them all."""
        return tuple(
            name
            for name, ok in (
                (LOSS_DIVERGED, loss_matches(self.curve, self.spread, curve)),
                (GRADIENTS_DIVERGED, gradients_match(self.gradients, curve)),
            )
            if not ok
        )

    def accuracy_ok(self, curve: LossCurve) -> bool:
        return not self.diverged(curve)

    @classmethod
    def of_runs(cls, curves: Sequence[LossCurve], global_batch: float | None) -> TrainingBaseline:
        """The baseline of the root's loss-parity runs ``curves``, outside a session's gate: the per-iteration median
        curve and its range, the median fingerprint, and the root's ``global_batch``; the bar is the floor,
        :data:`MIN_GAIN_PCT` (a harness that measures throughput sets its own)."""

        if len(curves) < 2:
            raise BaselineAccuracyError(f"a baseline needs at least two loss runs, got {len(curves)}")
        curve, spread = _baseline_curve(curves)
        return cls(MIN_GAIN_PCT, curve, spread, _median_gradients(curves), global_batch)

    def to_document(self) -> dict[str, object]:
        return {
            "bar_pct": self.bar_pct,
            "curve": {str(it): loss for it, loss in self.curve.items()},
            "spread": {str(it): width for it, width in self.spread.items()},
            "gradients": dict(self.gradients),
            "global_batch": self.global_batch,
        }

    @classmethod
    def from_document(cls, document: Mapping[str, Any]) -> TrainingBaseline:
        batch = document.get("global_batch")
        return cls(
            float(document["bar_pct"]),
            {int(it): float(loss) for it, loss in document["curve"].items()},
            {int(it): float(width) for it, width in document["spread"].items()},
            {str(key): float(norm) for key, norm in document["gradients"].items()},
            None if batch is None else float(batch),
        )


def training_reading(result: TestResult) -> TrainingReading:
    """The reading of a succeeded training test: the mean ``output_throughput`` of its measure rounds and its curve."""

    if result.validity is not Validity.SUCCEEDED:
        raise UnreadableResult(f"{result.request_id} is {result.validity.value}, not a measurement")
    rounds = [r for r in result.rounds if r.phase == _MEASURE]
    if not rounds or any(GRADED_OUTPUT not in r.metrics for r in rounds):
        raise UnreadableResult(f"{result.request_id} reports no {GRADED_OUTPUT} in a measure round")
    batches = {r.metrics[GLOBAL_BATCH] for r in rounds if GLOBAL_BATCH in r.metrics}
    try:
        throughput = statistics.fmean(r.metrics[GRADED_OUTPUT] for r in rounds)
        batch = batches.pop() if len(batches) == 1 else None
        return TrainingReading(throughput, result.loss_curve, result.kernel_check, batch)
    except ValueError as error:
        raise UnreadableResult(f"{result.request_id}: {error}") from error


def _gain(throughput: float, parent: Mapping[str, float]) -> float:
    gain = gain_pct(throughput, parent[GRADED_OUTPUT])
    if gain is None:
        raise ValueError(f"cannot compare {throughput!r} against a parent record of {parent[GRADED_OUTPUT]!r}")
    return gain


def _loss_verdict(baseline: TrainingBaseline, curve: LossCurve | None) -> AccuracyVerdict:
    return AccuracyVerdict.NOT_MEASURED if curve is None else AccuracyVerdict.measured(baseline.accuracy_ok(curve))


def compare(
    reading: TrainingReading, baseline: TrainingBaseline, parent: Mapping[str, float], request_id: str
) -> Judgement:
    """The first measurement against the parent's record: past the bar it waits for the retest, which runs the loss
    check; below it, flat or regressed. A first measurement that ran its loss check and failed it says so in its
    accuracy, and the retest settles it. One that trained another global batch than the baselines' is flat, refused as
    :data:`GLOBAL_BATCH_CHANGED`, whatever its gain."""

    gain, bar = _gain(reading.throughput, parent), baseline.bar_pct
    accuracy = _loss_verdict(baseline, reading.curve)
    recorded = {GRADED_OUTPUT: reading.throughput}
    if baseline.batch_changed(reading):
        return Judgement(Verdict.FLAT, gain, bar, (request_id,), recorded, accuracy, (GLOBAL_BATCH_CHANGED,))
    if gain > bar:
        return Judgement(Verdict.NEEDS_CONFIRM, gain, bar, (request_id,), recorded, accuracy)
    verdict = Verdict.REGRESSED if gain < -bar else Verdict.FLAT
    return Judgement(verdict, gain, bar, (request_id,), recorded, accuracy, (GAIN_BELOW_THRESHOLD,))


def confirm(
    first: Judgement, reading: TrainingReading, baseline: TrainingBaseline, parent: Mapping[str, float], request_id: str
) -> Judgement:
    """Settles a provisional gain with a retest that ran the loss check. The record is the mean of both throughputs.

    A gain holds when the mean clears the bar and the retest alone is still a gain. One that holds is improved when
    both the loss and the gradients stayed on the baseline's in every check that ran, blocked when the retest's checks
    and the first's (the retest's alone when the first ran none) both failed, naming what the retest failed, and
    inconclusive when only one of two tests failed. A gain whose retest ran a kernel check that failed is blocked.
    """

    if first.verdict is not Verdict.NEEDS_CONFIRM:
        raise ValueError(f"only a provisional judgement is retested, not a {first.verdict.value} one")
    if reading.curve is None:
        raise ValueError(f"the retest {request_id} ran no loss check, which settling a gain needs")
    bar = baseline.bar_pct
    recorded = {GRADED_OUTPUT: (first.recorded_value[GRADED_OUTPUT] + reading.throughput) / 2.0}
    gain = _gain(recorded[GRADED_OUTPUT], parent)
    request_ids = (*first.request_ids, request_id)
    if baseline.batch_changed(reading):
        accuracy = _loss_verdict(baseline, reading.curve)
        return Judgement(Verdict.FLAT, gain, bar, request_ids, recorded, accuracy, (GLOBAL_BATCH_CHANGED,))
    diverged = baseline.diverged(reading.curve)
    retest_ok = not diverged
    first_ok = retest_ok if first.accuracy is AccuracyVerdict.NOT_MEASURED else first.accuracy is AccuracyVerdict.PASSED
    kernels_ok = reading.kernel_check is None or reading.kernel_check.ok
    accuracy = AccuracyVerdict.measured(retest_ok and first_ok and kernels_ok)
    if gain > bar and _gain(reading.throughput, parent) > 0:
        if not kernels_ok:
            refusals = (KERNEL_CHECK_FAILED, *diverged)
            return Judgement(Verdict.BLOCKED, gain, bar, request_ids, recorded, accuracy, refusals)
        if not retest_ok and not first_ok:
            return Judgement(Verdict.BLOCKED, gain, bar, request_ids, recorded, accuracy, diverged)
        if retest_ok != first_ok:
            refusals = (ACCURACY_NOT_REPRODUCED,)
            return Judgement(Verdict.INCONCLUSIVE, gain, bar, request_ids, recorded, accuracy, refusals)
        return Judgement(Verdict.IMPROVED, gain, bar, request_ids, recorded, accuracy)
    verdict = Verdict.REGRESSED if gain < -bar else Verdict.FLAT
    return Judgement(verdict, gain, bar, request_ids, recorded, accuracy, (GAIN_NOT_CONFIRMED,))


def _median_gradients(curves: Sequence[LossCurve]) -> dict[str, float]:
    """The baseline fingerprint: each parameter group's median norm, over the groups every curve reports."""

    reported = [dict(curve.gradients) for curve in curves]
    common = set.intersection(*(set(one) for one in reported))
    return {key: statistics.median(one[key] for one in reported) for key in sorted(common)}


def _baseline_curve(curves: Sequence[LossCurve]) -> tuple[dict[int, float], dict[int, float]]:
    """The baseline curve and its spread: the median and the range of the loss at every iteration all of ``curves``
    logged a finite loss at."""

    logged = [dict(zip(curve.iterations, curve.loss)) for curve in curves]
    common = sorted(set.intersection(*({it for it, loss in one.items() if loss is not None} for one in logged)))
    median = {it: statistics.median(one[it] for one in logged) for it in common}
    spread = {it: max(one[it] for one in logged) - min(one[it] for one in logged) for it in common}
    return median, spread


def training_bar_pct(threshold: DispersionThreshold) -> float:
    """The gain a candidate must show over the root, in percent: :data:`MIN_GAIN_PCT`, or :data:`NOISE_MULTIPLE` times
    the spread of the root's throughputs where they disagree more."""

    return max(MIN_GAIN_PCT, NOISE_MULTIPLE * threshold.spread_pct)


async def write_training_baseline(
    store: GateRecords, root_commit: str, baselines: Sequence[TestRecord]
) -> BaselineRecord:
    """The bar from the root tests' throughputs, as InferenceX reads it but never below :data:`MIN_GAIN_PCT`, the
    baseline curve, the per-iteration median of their loss curves, and the baseline fingerprint, the median of their
    gradient norms. Fewer than two baselines, a baseline without a curve, or a baseline whose curve or fingerprint
    leaves the medians' fails PRELUDE: no candidate's could be judged."""

    readings = [training_reading(_root_result(record, root_commit)) for record in baselines]
    throughputs = tuple(reading.throughput for reading in readings)
    threshold = DispersionThreshold(throughputs)
    curves = [reading.curve for reading in readings]
    if any(curve is None for curve in curves):
        raise BaselineAccuracyError("every training baseline must run its loss check")
    median, spread = _baseline_curve(curves)
    # The baselines themselves are held to the plain tolerance: their spread widens a candidate's, not their own.
    if not median or not all(loss_matches(median, {}, curve) for curve in curves):
        raise BaselineAccuracyError(
            f"the baselines' loss curves disagree beyond the loss check's tolerance: {curves!r}"
        )
    gradients = _median_gradients(curves)
    if not gradients or not all(gradients_match(gradients, curve) for curve in curves):
        raise BaselineAccuracyError(
            "the baselines' gradient fingerprints disagree beyond the gradient check's tolerance: "
            f"{[dict(curve.gradients) for curve in curves]!r}"
        )
    batches = {reading.global_batch for reading in readings}
    if len(batches) > 1:
        raise BaselineAccuracyError(f"the baselines trained different global batches: {sorted(map(str, batches))}")
    batch = batches.pop()
    bar = training_bar_pct(threshold)
    logger.info("training baseline %s tok/s/GPU, spread %.2f%%, bar %.2f%%", throughputs, threshold.spread_pct, bar)
    record = BaselineRecord(
        root_commit,
        values={
            GRADED_OUTPUT: statistics.fmean(threshold.kept),
            **{loss_key(it): v for it, v in median.items()},
            **{LOSS_SPREAD_PREFIX + str(it): v for it, v in spread.items()},
            **{GRAD_KEY_PREFIX + key: v for key, v in gradients.items()},
            **({} if batch is None else {GLOBAL_BATCH: batch}),
        },
        dispersion_pct={GRADED_OUTPUT: threshold.spread_pct},
        threshold_pct={GRADED_OUTPUT: bar},
        request_ids=tuple(record.request_id for record in baselines),
    )
    await store.write_baseline(record)
    return record


async def read_training_baseline(store: CommitQuery) -> TrainingBaseline:
    current = await store.baseline()
    curve = {
        int(key[len(LOSS_KEY_PREFIX) :]): value
        for key, value in current.values.items()
        if key.startswith(LOSS_KEY_PREFIX)
    }
    spread = {
        int(key[len(LOSS_SPREAD_PREFIX) :]): value
        for key, value in current.values.items()
        if key.startswith(LOSS_SPREAD_PREFIX)
    }
    gradients = {
        key[len(GRAD_KEY_PREFIX) :]: value for key, value in current.values.items() if key.startswith(GRAD_KEY_PREFIX)
    }
    return TrainingBaseline(
        current.threshold_pct[GRADED_OUTPUT],
        dict(sorted(curve.items())),
        spread,
        gradients,
        current.values.get(GLOBAL_BATCH),
    )


def _root_result(record: TestRecord, root_commit: str) -> TestResult:
    if record.request.purpose is not Purpose.BASELINE or record.request.parent_commit != root_commit:
        raise ValueError(f"{record.request_id} is not a baseline test of the root {root_commit}")
    if record.result is None:
        raise UnreadableResult(f"{record.request_id} has no result yet")
    return record.result


__all__ = [
    "ACCURACY_NOT_REPRODUCED",
    "BASELINE_TESTS",
    "EARLY_ITERATIONS",
    "EARLY_LOSS_REL_TOL",
    "GLOBAL_BATCH",
    "GLOBAL_BATCH_CHANGED",
    "GRADIENTS_DIVERGED",
    "GRAD_KEY_PREFIX",
    "GRAD_REL_TOL",
    "KERNEL_CHECK_FAILED",
    "LOSS_ABS_TOL",
    "LOSS_DIVERGED",
    "LOSS_SPREAD_MULTIPLE",
    "MIN_BASELINES",
    "MIN_GAIN_PCT",
    "SPEED_GATES",
    "TrainingBaseline",
    "TrainingReading",
    "compare",
    "confirm",
    "gradients_match",
    "loss_key",
    "loss_matches",
    "read_training_baseline",
    "training_bar_pct",
    "training_reading",
    "write_training_baseline",
]
