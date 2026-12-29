# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The decision procedure: run the validator, apply the gate, emit a verdict.

WHAT AN ITERATION DECLARES and WHAT HAPPENS TO IT are two different things, and
they live apart: ``arbor.measure.intents`` owns the first (WIN / FIX /
FIX-CORRECTNESS / FIX-STABILITY / LEARN, one row each, chosen before the
measurement) and this module owns the second. Every per-intent rule the gate
applies is read off that row, so a new intent is a new row rather than a new
branch here. The one input a row cannot carry is FIX-STABILITY's evidence, the
failure on the kept tree and its absence from the candidate's run, which the
harness reads from the logs (arbor/measure/stability.py) and passes in.

Three verdicts, and only two of them touch the tree. ``NOT_MEASURED`` is the
important one: a bench that never ran, a server that never came up, a 404 from
the wrong wire name, a missing metric key — none of these say anything about
the change. They used to be reported as REVERT, which discarded working code,
incremented ``null_streak``, and drove tier escalation off manufactured
evidence. NOT-MEASURED means the counters do not move; the driver puts the tree back
to the last one kept and notes the change for a revisit (arbor/execute/kept.py).

``GateResult.decision`` keeps emitting the legacy
``KEEP``/``REVERT``/``PROBE``/``INVALID`` vocabulary, derived from the
(intent, verdict) pair. That is not a transitional shim: everything downstream
reads it, including readers of ``session.json`` that count
``l["decision"] == "KEEP"`` straight out of it.

A pack that never declares an intent gets ``WIN`` for everything — the
strictest bar — and a pack that configures no secondary metric gets the old
single-axis behaviour.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

from arbor import outcome as oc
from arbor.measure.intents import (
    DEFAULT_CORRECTNESS_CAP_PCT,
    DEFAULT_NOISE_BAND_PCT,
    KEEP,
    NOT_MEASURED,
    REGISTRY,
    REVERT,
    Intent,
    legacy_decision,
    resolve,
    tolerance,
)

# Re-exported: these were part of this module's surface before the split, and
# the correctness cap is now reached through the registry's tolerance lookup
# rather than read here directly.
__all__ = [
    "GateResult",
    "run_gate",
    "CLAIM_CLASSES",
    "Reading",
    "Kept",
    "Claim",
    "Evidence",
    "DEFAULT_NOISE_BAND_PCT",
    "DEFAULT_CORRECTNESS_CAP_PCT",
]

# Every legacy class name, for callers that still validate against a list.
CLAIM_CLASSES = tuple(sorted({a for i in REGISTRY for a in i.aliases}))

# Correctness-check errors that describe the harness, not the model. A 404 for
# the wrong wire name and an unreachable server are infrastructure; a 200 whose
# body has no content is a real correctness failure and must still REVERT.

# `correctness inconclusive` is the general form, emitted by a validator that
# ran but could not ADJUDICATE — a reasoning model that spent its whole token
# budget thinking, a reply too long to judge, a crashed adjudicator. Without it
# the specific markers below only catch the cases that happen to name an HTTP
# code in their message, and a truncated reply reverts a tree the gate never
# judged. That is the failure class this whole list exists to prevent.
_INFRA_CORRECTNESS_MARKERS = (
    "correctness inconclusive",
    "server unreachable",
    "does not exist",
    "model_not_found",
    "http 404",
    "http 500",
    "http 502",
    "http 503",
    "http 000",
    "non-json",
    # An eval dataset that cannot be loaded (no egress, an offline cache without it): the
    # Hub's own errors, for a validator that reports lm_eval's log tail as it is. The packs'
    # scripts say "correctness inconclusive" for it themselves (seen under a host).
    "couldn't reach",
    "offlinemodeisenabled",
    "datasetnotfounderror",
    "localentrynotfounderror",
    # The GSM8K packs' line for an lm_eval that ended without a score (a module missing from the image, a crash): the
    # eval failed, not the change. After a server the harness saw healthy, the lost-server probe still tells a server
    # that died under the eval (the change's) from an eval that broke (the harness's).
    "lm_eval produced no gsm8k score",
)


#: A WIN reverted by the metric rule on a reading within this many noise bands under its bar is inconclusive: one more
#: sample could reach the bar (the pack's ``objective.measurement.inconclusive_bands`` overrides it; 0 turns it off).
INCONCLUSIVE_BANDS = 2.0
#: A metric's direction when more is better.
_MAX = "max"
_PCT = 100.0
#: Decimal places of the percentages a result records.
_DIGITS = 3
_FIX_STABILITY = "FIX-STABILITY"
_UNKNOWN = "unknown"


@dataclass
class GateResult:
    # KEEP | REVERT | NOT_MEASURED — what happens to the tree, and nothing else.
    verdict: str
    metric_value: float
    best: float | None
    delta_pct: float
    correctness_passed: bool
    integrity_ok: bool
    reason: str
    # What the iteration declared it was buying. The row, not a string.
    intent: Intent = field(default_factory=lambda: resolve(None))
    # Whether the caller should `git revert` the tree. False for INVALID: the
    # measurement failed, not the change; the driver then restores the kept
    # tree and notes the change for a revisit (arbor/execute/kept.py).
    revert_tree: bool = True
    # True only when the change cleared `threshold_rel` — i.e. it is a claimed
    # win, not merely worth keeping. Drives escalation, not retention.
    booked: bool = False
    # Second axis, when the pack configures one.
    secondary_value: float | None = None
    secondary_best: float | None = None
    secondary_delta_pct: float | None = None
    # Set when the change improves one axis beyond noise and degrades the other
    # beyond noise: a new point on the frontier rather than a strict advance.
    frontier: bool = False
    # Set on a REVERT the SECOND axis decided alone: the primary stayed inside
    # its noise band and the secondary did not. Says nothing about this
    # iteration on its own -- one is ordinary. It exists so the state machine
    # can count a RUN of them across unrelated changes, which is evidence about
    # the secondary incumbent rather than about any of the changes. See
    # state.SECONDARY_SUSPECT_STREAK.
    secondary_decided: bool = False
    # What the gate saw (arbor/outcome.py ``SYMPTOMS``): ``judged`` when it measured the arm and applied its rules,
    # else why no measurement can be booked; and for those, what the one classifier made of it (its cause, whose fault).
    symptom: str = oc.JUDGED
    outcome: "oc.Outcome | None" = None
    # A REVERT by the metric rule whose reading is within ``inconclusive_bands`` noise bands under the bar: the
    # reading, the band and the bar. The sample settles nothing (``symptom`` is then ``inconclusive``).
    inconclusive: dict | None = None
    # A REVERT by the metric rule alone of a claim that read above the kept tree's: faster, and too little for the
    # bar. The reading, the bar and the band, for what collects such changes (a kernel lane's S5, arbor/stages/).
    under_bar: dict | None = None

    # ── Legacy views ────────────────────────────────────────────────────────
    # Derived, never stored, so they cannot drift from the pair above. Kept
    # because everything downstream still reads them — including
    # readers of session.json that count l["decision"] == "KEEP"
    # straight out of it.

    @property
    def decision(self) -> str:
        """KEEP | REVERT | PROBE | INVALID — the pre-split vocabulary."""
        return legacy_decision(self.intent, self.verdict)

    @property
    def claim_class(self) -> str:
        """A | A-CORRECTNESS | B | PROBE — the pre-split intent name."""
        return self.intent.aliases[0]


@dataclass(frozen=True)
class _Axis:
    """How one measured axis moved against its incumbent.

    ``gain``  — improved past ``threshold``; a real, claimable advance.
    ``ok``    — did not regress past the noise band.
    ``delta`` — signed percent, positive = better. ``None`` when this axis is
                not configured or has no incumbent to compare against.

    An axis the pack does not configure is ``gain=False, ok=True``: it can
    never win and never blocks, which makes every rule below collapse to the
    single-axis behaviour without a special case.
    """

    gain: bool
    ok: bool
    delta: float | None
    key: str | None = None

    @property
    def configured(self) -> bool:
        return self.delta is not None

    def note(self) -> str:
        return f", {self.key} {self.delta:+.1f}%" if self.configured else ""


NEUTRAL_AXIS = _Axis(gain=False, ok=True, delta=None)


def _is_better(value: float, best: float, direction: str, threshold: float) -> bool:
    if direction == _MAX:
        return value > best * threshold
    return value < best / threshold


def _within_noise(value: float, best: float, direction: str, band_pct: float) -> bool:
    """True when ``value`` has not regressed past the noise band."""
    if direction == _MAX:
        return value >= best * (1.0 - band_pct / _PCT)
    return value <= best * (1.0 + band_pct / _PCT)


def _delta_pct(value: float, best: float, direction: str) -> float:
    if not best:
        return 0.0
    if direction == _MAX:
        return (value - best) / best * _PCT
    return (best - value) / best * _PCT


@dataclass(frozen=True)
class _Rule:
    """One axis's rule, as the objective states it: which way is better, the gain a WIN must clear, the noise band a
    reading may fall within, and the bench's key for the metric."""

    direction: str
    threshold: float
    band_pct: float
    key: str | None


def _measure_axis(value, best, rule: _Rule) -> _Axis:
    """Score one axis by its rule, or return NEUTRAL_AXIS when there is nothing to score.

    ``best`` is compared with ``is None`` rather than truthiness on purpose: a
    legitimate incumbent of 0.0 is falsy and would silently disable the axis.
    """
    if value is None or best is None:
        return NEUTRAL_AXIS
    return _Axis(
        gain=_is_better(value, best, rule.direction, rule.threshold),
        ok=_within_noise(value, best, rule.direction, rule.band_pct),
        delta=_delta_pct(value, best, rule.direction),
        key=rule.key,
    )


@dataclass(frozen=True)
class Reading:
    """What this iteration measured: the bench's result, the correctness check's, and whether the validator's files
    are still the ones pinned at the start (a changed instrument means no measurement can be trusted)."""

    bench_result: dict[str, Any]
    correctness_result: dict[str, Any]
    integrity_ok: bool


@dataclass(frozen=True)
class Kept:
    """The kept tree's readings, which the bars are made from: the metric's, and the second axis's when the pack
    configures one. ``best`` None is a first measurement, accepted as the baseline."""

    best: float | None
    secondary_best: float | None = None


@dataclass(frozen=True)
class Claim:
    """What the change claims. ``claim_class`` and ``intent`` are the same declaration under both vocabularies;
    either may be given, and an unknown or absent one resolves to WIN, the strictest bar. ``final``: this is the
    change's second sample (a revisit), so a reading close under the bar is no longer inconclusive: it decides."""

    claim_class: str | Intent | None = None
    intent: str | Intent | None = None
    final: bool = False


@dataclass(frozen=True)
class Evidence:
    """What the harness's other checks found, each None when its check did not run, and what is known of the server
    and the node.

    The checks. ``arm``: the live server's comparison with the arm's claim (arbor/measure/armcheck.py), given only
    when the pack enforces it. ``bundle``: a declared bundle's check (arbor/measure/bundles.py), given only when the
    pack allows bundles. ``accuracy``: the full-set eval of a numerics change (arbor/measure/accuracy.py), given only
    when the pack's accuracy gate is on; absent, the gate is what it was. ``stability``: a FIX-STABILITY candidate's
    evidence (arbor/measure/stability.py): without a failure on record before it, the candidate is gated as a FIX.
    ``guards``: a host's guards checked against the kept tree (arbor/measure/guards.py): one broken is a REVERT.
    ``matched`` (arbor/measure/matched.py ``compare``): a second axis that is a per-request metric with a matched
    reading is judged on the requests both runs completed: the bar times the candidate's ratio to the kept tree on
    them. The raw reading is still what the row books.

    The server and the node. ``lost``: the server the harness saw healthy this iteration stopped answering (hung or
    died; the loop's ``_server_lost``): then a correctness check that could not reach the model, a bench that did
    not run and a bench with no traffic are the change's, a REVERT, not NOT MEASURED. ``asked``: the server was asked
    for one token. ``node``: what the node has shown about serving (``clean_ever``, ``clean_gap``), and its
    ``control`` when one was run (the loop's ``_serving_evidence``): a server that stopped answering is the change's
    only on a node that just served cleanly, or whose kept tree serves when asked again."""

    arm: dict | None = None
    bundle: dict | None = None
    accuracy: dict | None = None
    stability: dict | None = None
    guards: dict | None = None
    lost: dict | None = None
    matched: dict | None = None
    asked: bool = False
    node: dict | None = None


#: A change that declares nothing (a WIN, on its first sample), and an iteration none of whose other checks ran.
UNDECLARED = Claim()
NO_EVIDENCE = Evidence()


@dataclass(frozen=True)
class _Frame:
    """What every result of one gate call carries: the kept tree's reading, the intent, and what the result says of
    the correctness check."""

    best: float | None
    intent: Intent
    correctness_passed: Any


def _not_measured(
    reason: str, frame: _Frame, integrity_ok=True, symptom: str = oc.BENCH_FAILED, outcome: "oc.Outcome | None" = None
) -> GateResult:
    """Not measured. The change is untouched and the counters must not move. ``symptom`` is what the gate saw, which
    the one classifier books (arbor/outcome.py): a symptom it books otherwise is a programming error, never a
    verdict."""
    if outcome is None:
        phase = "measure" if "measure" in oc.WHERE[symptom] else oc.WHERE[symptom][-1]
        outcome = oc.classify(oc.Obs(phase, symptom, liveness=oc.UNASKED if symptom in oc.SERVING else oc.NO_SERVER))
    if oc.booked(outcome) != NOT_MEASURED:
        raise ValueError(f"the gate's {symptom} is booked {oc.booked(outcome)}, not {NOT_MEASURED}")
    return GateResult(
        NOT_MEASURED,
        0.0,
        frame.best,
        0.0,
        frame.correctness_passed,
        integrity_ok,
        reason,
        frame.intent,
        revert_tree=False,
        symptom=symptom,
        outcome=outcome,
    )


def _serving(symptom: str, frame: _Frame, evidence: Evidence, *, broke: str, unmeasured: str) -> GateResult:
    """A failure a lost server would explain (``symptom``, one of ``oc.SERVING``): the classifier says whose it is by
    whether the server still answers, and, when it does not, by what the node has shown (``evidence``'s ``lost``,
    ``asked`` and ``node``). The change's REVERT (``broke`` names what failed), or NOT MEASURED (``unmeasured``)."""
    lost, asked, node = evidence.lost, evidence.asked, evidence.node
    liveness = oc.SILENT if lost else oc.ANSWERS if asked else oc.UNASKED
    out = oc.classify(oc.Obs("measure", symptom, liveness=liveness, **(node or {})))
    if out != oc.NEEDS_CONTROL and oc.booked(out) == REVERT:
        return GateResult(
            REVERT,
            0.0,
            frame.best,
            0.0,
            frame.correctness_passed,
            True,
            lost_reason(broke, lost or {}),
            frame.intent,
            symptom=symptom,
            outcome=out,
        )
    return _not_measured(unmeasured, frame, symptom=symptom, outcome=None if out == oc.NEEDS_CONTROL else out)


def _correctness_is_infrastructure(error: str) -> bool:
    e = (error or "").lower()
    return any(m in e for m in _INFRA_CORRECTNESS_MARKERS)


def lost_reason(what: str, lost: dict) -> str:
    """The REVERT reason for a server that hung or died under the change (``lost``, the loop's ``_server_lost``)."""
    probes = ", ".join(str(c) if c else "no answer" for c in lost.get("probe") or [])
    why = (
        f"the server hung or died under this change ({what}): the harness saw it healthy this iteration, and "
        f"one-token requests then got {probes or 'no answer'}"
    )
    if lost.get("alive") is False:
        why += "; its process is gone"
    if lost.get("signals"):
        why += f"; its log: {lost['signals'][0]}"
    return why


@dataclass(frozen=True)
class _Rules:
    """The objective's rules for one gate call, read once and in the order the gate has always read them: an
    objective without a key fails at the same one."""

    metric_key: str
    direction: str
    measurement: dict
    threshold: float
    noise_band: float
    kind: str
    sec_key: str | None
    sec_direction: str
    sec_noise: float
    sec_threshold: float


def _rules(objective: dict) -> _Rules:
    metric_key = objective["metric"]
    direction = objective["direction"]
    measurement = objective.get("measurement", {})
    threshold = measurement.get("threshold_rel", 1.01)
    noise_band = measurement.get("noise_band_pct", DEFAULT_NOISE_BAND_PCT)
    kind = objective["kind"]
    # Second axis. Absent → NEUTRAL_AXIS below, i.e. exactly the old behaviour.
    return _Rules(
        metric_key,
        direction,
        measurement,
        threshold,
        noise_band,
        kind,
        sec_key=measurement.get("secondary_metric"),
        sec_direction=measurement.get("secondary_direction", _MAX),
        sec_noise=measurement.get("secondary_noise_band_pct", noise_band),
        sec_threshold=measurement.get("secondary_threshold_rel", threshold),
    )


@dataclass(frozen=True)
class _Case:
    """One gate call once its claim is resolved: the rules, what the caller handed in, and what every result of the
    call carries (``frame``). What a result says of the correctness check has three forms, as the results always
    carried them: the check's own value where a return hands it on (``frame``), False where the check failed
    (``failed``), and True in the results made after it passed that never took its value (``passed``)."""

    rules: _Rules
    reading: Reading
    kept: Kept
    evidence: Evidence
    final: bool
    intent_tolerance: float
    frame: _Frame

    @property
    def intent(self) -> Intent:
        return self.frame.intent

    @property
    def failed(self) -> _Frame:
        return replace(self.frame, correctness_passed=False)

    @property
    def passed(self) -> _Frame:
        return replace(self.frame, correctness_passed=True)


def _untrusted(case: _Case) -> GateResult | None:
    """Not measured, whatever the change did: the instrument moved, the arm differed from its claim, or a bundle
    is not the bundle it names."""
    frame, arm, bundle = case.frame, case.evidence.arm, case.evidence.bundle
    # A changed validator instrument means no measurement from this iteration
    # can be trusted. That is a statement about the harness, not the change.
    if not case.reading.integrity_ok:
        return _not_measured(
            "validator integrity check failed — measurement not trustworthy, iteration NOT counted",
            frame,
            integrity_ok=False,
            symptom=oc.INSTRUMENT_MOVED,
        )

    # The same for the arm: a server that ran without what the arm claims
    # measured some other change. A capture that could not read the server is
    # "unknown" and passes; only a read that shows the difference refuses.
    if arm and arm.get("status") == "mismatch":
        return _not_measured(
            f"arm differed from claim: {arm.get('reason', '')} — iteration NOT counted",
            frame,
            symptom=oc.ARM_MISMATCH,
        )

    # A bundle is gated as one change only when it is the bundle it names: every
    # member set and live. Otherwise the number belongs to some other set.
    if bundle and not bundle.get("ok"):
        return _not_measured(
            f"{bundle.get('reason', 'bundle not proven')} — iteration NOT counted", frame, symptom=oc.BUNDLE_UNPROVEN
        )
    return None


def _readonly_probe(case: _Case) -> GateResult | None:
    """A read-only LEARN skips the server run entirely, so it also skips correctness — there is no serving path to
    check. The caller is responsible for only marking one read-only when the diff is confined to inert paths; see
    _probe_is_readonly in the loop."""
    if case.intent.skips_server_when_readonly and case.reading.bench_result.get("status") == "skipped":
        return GateResult(
            KEEP,
            0.0,
            case.kept.best,
            0.0,
            True,
            True,
            "read-only probe — no server run required",
            case.intent,
        )
    return None


def _incorrect(case: _Case) -> GateResult | None:
    """The correctness check failed: the change's REVERT, or, where the check could not reach the model, whatever
    the server's state says of it."""
    if case.frame.correctness_passed:
        return None
    err = case.reading.correctness_result.get("error", _UNKNOWN)
    if _correctness_is_infrastructure(err):
        # A server the harness saw healthy this iteration that answers nothing now hung or died under the
        # change: the change's failure, as a server that never came up is. One that answers was never reachable
        # under the name the check used (a 404 for a model path against a frontend that only knows the HF name,
        # say), or the check itself could not judge: no evidence about the change.
        return _serving(
            oc.EVAL_UNREACHABLE,
            case.failed,
            case.evidence,
            broke=f"correctness: {err}",
            unmeasured=f"correctness could not reach the model ({err}) — harness failure, iteration NOT counted",
        )
    return GateResult(
        REVERT,
        0.0,
        case.kept.best,
        0.0,
        False,
        True,
        f"correctness failed: {err}",
        case.intent,
    )


def _inaccurate(case: _Case) -> GateResult | None:
    """Accuracy. A change that can move numerics is held to the full eval set against the baseline's own score: the
    per-iteration check is only a floor, and a throughput number cannot see a drop (numerics-knobs.md §0). A score
    below the bar is a result about the change; an eval that could not produce one is not."""
    accuracy, passed = case.evidence.accuracy, case.passed
    if not (accuracy and accuracy.get("triggered")):
        return None
    score, gold = accuracy.get("score"), accuracy.get("golden")
    if accuracy.get("error") and not score:
        return _not_measured(
            f"accuracy eval did not run ({accuracy['error']}) — iteration NOT counted",
            passed,
            symptom=oc.ACCURACY_UNMEASURED,
        )
    if not accuracy.get("measurable", True) or not isinstance(score, (int, float)):
        return _not_measured(
            "this pack cannot measure accuracy: its correctness output has no score — iteration NOT counted",
            passed,
            symptom=oc.ACCURACY_UNMEASURED,
        )
    if gold is None:
        return _not_measured(
            f"accuracy: {accuracy.get('source', 'no golden score')} to compare {score} with — iteration NOT counted",
            passed,
            symptom=oc.ACCURACY_UNMEASURED,
        )
    tol = float(accuracy.get("tolerance") or 0.0)
    if score < gold - tol:
        by = ", ".join(accuracy.get("by") or [])
        return GateResult(
            REVERT,
            0.0,
            case.kept.best,
            0.0,
            False,
            True,
            f"accuracy: {score} < {gold} − {tol} ({accuracy.get('source', '')}; full GSM8K, for {by})",
            case.intent,
        )
    return None


@dataclass(frozen=True)
class _Scored:
    """A measured iteration against the kept tree: its case, the readings, how each axis moved, and the two numbers
    of the rules that a result quotes (``bands``: how many noise bands under the bar a single sample may read and
    a second still reach the bar, 0 when that is off; ``bar_pct``: the bar as a percentage)."""

    case: _Case
    metric_value: float
    sec_value: float | None
    sec_match: dict | None
    pri: _Axis
    sec: _Axis
    bands: float
    bar_pct: float

    @property
    def both_ok(self) -> bool:
        return self.pri.ok and self.sec.ok

    @property
    def is_frontier(self) -> bool:
        return (self.pri.gain and not self.sec.ok) or (self.sec.gain and not self.pri.ok)


def _score(case: _Case) -> _Scored:
    """Both axes of a bench that can be judged, against the kept tree's readings."""
    rules, bench_result, matched = case.rules, case.reading.bench_result, case.evidence.matched
    best, secondary_best, sec_key = case.kept.best, case.kept.secondary_best, rules.sec_key
    metric_value = bench_result[rules.metric_key]
    sec_value = bench_result.get(sec_key) if sec_key else None
    if not isinstance(sec_value, (int, float)) or isinstance(sec_value, bool):
        sec_value = None

    # A per-request second axis on the requests both runs completed (arbor/measure/matched.py): a change that reorders
    # which requests complete in the window moves the raw p50 without moving any request. The decision reads the bar
    # times the candidate's matched ratio to the kept tree; the row still books the raw reading.
    sec_for_gate, sec_match = sec_value, (matched or {}).get(sec_key) if sec_key else None
    if (
        sec_match
        and sec_match.get("used")
        and sec_value is not None
        and isinstance(secondary_best, (int, float))
        and not isinstance(secondary_best, bool)
    ):
        sec_for_gate = secondary_best * float(sec_match["ratio"])
    else:
        sec_match = None

    pri = _measure_axis(metric_value, best, _Rule(rules.direction, rules.threshold, rules.noise_band, rules.metric_key))
    sec = _measure_axis(
        sec_for_gate, secondary_best, _Rule(rules.sec_direction, rules.sec_threshold, rules.sec_noise, sec_key)
    )

    # How many noise bands under the bar a single sample may read and a second still reach the bar. 0 turns it off.
    bands = 0.0 if case.final else float(rules.measurement.get("inconclusive_bands", INCONCLUSIVE_BANDS))
    bar_pct = (rules.threshold - 1) * 100
    return _Scored(case, metric_value, sec_value, sec_match, pri, sec, bands, bar_pct)


def _result(s: _Scored, decision: str, reason: str, *, booked: bool = False, frontier: bool = False) -> GateResult:
    """A judged result: the readings and both axes' movement on it, whatever the decision."""
    kept, pri, sec = s.case.kept, s.pri, s.sec
    return GateResult(
        decision,
        s.metric_value,
        kept.best,
        pri.delta or 0.0,
        True,
        True,
        reason,
        s.case.intent,
        revert_tree=True,
        booked=booked,
        secondary_value=s.sec_value,
        secondary_best=kept.secondary_best,
        secondary_delta_pct=sec.delta,
        frontier=frontier,
        # Computed here rather than at each REVERT branch so it cannot be
        # forgotten by one of them. `pri.ok and not sec.ok` is exactly "the
        # primary had no objection and the secondary did".
        secondary_decided=(decision == REVERT and pri.ok and not sec.ok),
    )


def _metric_revert(s: _Scored, reason: str) -> GateResult:
    """A REVERT by the metric rule alone, with what its one sample does and does not show."""
    res = _result(s, REVERT, reason)
    intent, pri, sec, bands, bar_pct = s.case.intent, s.pri, s.sec, s.bands, s.bar_pct
    noise_band, sec_noise = s.case.rules.noise_band, s.case.rules.sec_noise
    # A claim the metric rule alone reverted, on a reading above the kept tree's with no objection from the
    # second axis: the change is faster, by less than the bar. Said in data whatever the bands below say.
    if intent.requires_bar and pri.delta is not None and pri.delta > 0 and (sec.delta is None or sec.ok):
        res.under_bar = {
            "delta_pct": round(pri.delta, _DIGITS),
            "bar_pct": round(bar_pct, _DIGITS),
            "band_pct": noise_band,
        }
    # The metric rule alone reverted a claim of a gain, on one sample that is no further below the kept tree's
    # reading than ``bands`` noise bands on either axis. That is not evidence that the change hurts.
    # - Within ``bands`` bands under the bar: one more sample could reach it. It is reverted, and measured once
    #   more before the idea closes (``inconclusive``).
    # - Further under the bar: a second sample could not make it a KEEP, so the idea closes on this one. Its
    #   reason says what the sample showed: no gain at this bar.
    if (
        bands > 0
        and intent.requires_bar
        and pri.delta is not None
        and pri.delta > -bands * noise_band
        and (sec.delta is None or sec.delta > -bands * sec_noise)
    ):
        if pri.delta >= bar_pct - bands * noise_band - 1e-9:
            res.inconclusive = {
                "delta_pct": round(pri.delta, _DIGITS),
                "band_pct": noise_band,
                "bands": bands,
                "bar_pct": round(bar_pct, _DIGITS),
            }
            res.symptom = oc.INCONCLUSIVE
            res.outcome = oc.classify(oc.Obs("judge", oc.INCONCLUSIVE))
            res.reason = (
                f"{reason} [within {bands:g}x the {noise_band:g}% noise band of the {bar_pct:g}% bar: "
                f"one sample settles nothing, and a second decides at the revisit]"
            )
        else:
            res.reason = (
                f"{reason} [one sample, too far under the {bar_pct:g}% bar for a second to reach it: "
                f"no gain at this bar, which is not evidence that the change hurts]"
            )
    return res


def _frontier_reason(s: _Scored) -> str:
    won, lost = (s.pri, s.sec) if s.pri.gain else (s.sec, s.pri)
    return f"frontier point: {won.key} {won.delta:+.1f}% bought at {lost.key} {lost.delta:+.1f}%"


def _over_cap(s: _Scored, delta_s: str) -> str | None:
    """The cap on what a frontier trade may spend: the reason of the REVERT when the second axis lost more than
    the trade earned, else None."""
    measurement, pri, sec = s.case.rules.measurement, s.pri, s.sec
    # `secondary_noise_band_pct` does NOT bound a frontier point: once the
    # primary clears `threshold_rel`, is_frontier fires and the band is never
    # consulted, so a +1% primary win could be kept at ANY secondary cost.
    # That is the right default for a genuine Pareto curve — the frontier
    # branch exists because a single-axis gate cannot see one — but it is
    # unbounded, and an unbounded trade is
    # indistinguishable from a broken measurement.

    # The budget is EARNED, not flat. A trade may spend

    #     allowed_loss = min(secondary_regression_cap_pct,
    #                        secondary_exchange_rate * primary_gain_pct)

    # so the size of the primary win sets how much of the second axis it may
    # buy, and an absolute ceiling still bounds the whole thing. A flat cap
    # gets this wrong in both directions at once: set low enough to refuse a
    # marginal win that spends several times what it gained, it also refuses
    # a decisive win spending the same, which is a real point on the frontier.

    # `secondary_exchange_rate` defaults to 1.0 when a cap is set: never give
    # up more percent of the second axis than you gained on the first. Set it
    # >1 to allow a primary-favouring trade, <1 to demand the primary win
    # dominate. The absolute cap is what still catches the pathological shape —
    # at C4, output_throughput == sum(OSL)/duration/4 exactly, so a large
    # divergence between the axes means the run served a different token total,
    # and the first suspect is the DRAW, not the code.

    # Absent (None), behaviour is exactly as before, so packs that do not set a
    # cap are unaffected.

    # NOTE ON WHAT THIS IS NOT: it is not a per-iteration allowance. Both bars
    # are HIGH-WATER MARKS (state.record_keep takes max()), so every accepted
    # tree is scored against the best secondary ever seen, and cumulative drift
    # is bounded by the cap rather than accumulating cap% per iteration.
    sec_cap = measurement.get("secondary_regression_cap_pct")
    sec_rate = measurement.get("secondary_exchange_rate", 1.0)
    sec_allowed = None
    if sec_cap is not None:
        sec_allowed = abs(float(sec_cap))
        if pri.gain and pri.delta is not None and pri.delta > 0:
            sec_allowed = min(sec_allowed, abs(float(sec_rate)) * pri.delta)
    if not (sec_allowed is not None and sec.delta is not None and sec.delta < -sec_allowed):
        return None
    return (
        f"{delta_s} — {sec.key} regressed beyond the "
        f"{abs(float(sec_cap)):.1f}% cap on a frontier trade; a "
        f"primary gain does not license an unbounded secondary loss. "
        f"Check the draw fingerprint before re-running."
    )


def _fix(s: _Scored, delta_s: str) -> GateResult:
    """A correctness or stability fix carries no performance claim on EITHER axis, so it is not judged on one and
    the Pareto shape never decides it. Only its cap refuses it."""
    case, intent, stability = s.case, s.case.intent, s.case.evidence.stability
    intent_tolerance = case.intent_tolerance
    what = "stability" if intent.name == _FIX_STABILITY else "correctness"
    cures = f"; iter-{stability['before']['iteration']}'s failure is gone" if what == "stability" else ""
    if _within_noise(s.metric_value, case.kept.best, case.rules.direction, intent_tolerance):
        return _result(
            s,
            KEEP,
            f"{what} fix ships regardless of throughput ({delta_s}, cap {intent_tolerance:.1f}%{cures})",
            booked=intent.books and s.pri.gain,
        )
    return _result(s, REVERT, f"{delta_s} — beyond the {intent_tolerance:.1f}% cap even for a {what} fix")


def _probe(s: _Scored, delta_s: str, over: str | None) -> GateResult:
    """A probe makes no metric claim. It only has to not leave the tree worse, and a frontier trade is not "worse"
    — it is a different point. ``over``: the cap's reason, where the trade spent more than it may."""
    noise_band = s.case.rules.noise_band
    if s.both_ok:
        return _result(s, KEEP, f"probe recorded, {delta_s} (within {noise_band:.1f}% noise band)")
    if s.is_frontier:
        if over:
            return _result(s, REVERT, over)
        return _result(s, KEEP, f"probe recorded, {_frontier_reason(s)}", frontier=True)
    return _result(s, REVERT, f"probe regressed {delta_s} — beyond the {noise_band:.1f}% noise band")


def _claim(s: _Scored, delta_s: str, over: str | None) -> GateResult:
    """A change that books, by the shape of its two axes: a frontier trade, a gain past the bar, a neutral reading,
    or a regression. ``over``: the cap's reason, where a frontier trade spent more than it may."""
    intent, pri, sec = s.case.intent, s.pri, s.sec
    threshold, noise_band = s.case.rules.threshold, s.case.rules.noise_band
    if s.is_frontier:
        if over:
            return _result(s, REVERT, over)
        return _result(s, KEEP, _frontier_reason(s), frontier=True)

    if s.both_ok and (pri.gain or sec.gain):
        return _result(s, KEEP, f"{delta_s} — cleared the bar ({threshold}x)", booked=intent.books and pri.gain)

    if s.both_ok:
        # Neutral. Work that ships on evidence is kept; a metric claim is not,
        # because it made a claim it did not meet.
        if not intent.requires_bar:
            return _result(s, KEEP, f"neutral ({delta_s}) — class A ships on evidence")
        # Two different shapes reach here and they are not the same news. A
        # move that cleared the noise band but not the bar is a real upward
        # reading that this campaign declines to buy; calling that "inside the
        # noise band" misreports the measurement and reads as a null. ONE bar
        # keeps and books (see the module docstring), so the honest sentence is
        # that it fell short of the bar, not that nothing happened.
        if pri.delta is not None and pri.delta > noise_band:
            return _metric_revert(s, f"{delta_s} — short of the {threshold}x bar; one bar both keeps and books")
        return _metric_revert(s, f"{delta_s} — inside the noise band, no measurable gain on either axis")

    return _metric_revert(s, f"{delta_s} — regressed beyond the noise band with no compensating gain")


def _judge(s: _Scored) -> GateResult:
    """The measured decision: a witness, a first measurement, a host's guard, then the intent's own rule."""
    case, pri, sec = s.case, s.pri, s.sec
    intent, guards, stability = case.intent, case.evidence.guards, case.evidence.stability
    if case.rules.kind == "find_witness":
        if s.metric_value > 0:
            return _result(s, KEEP, "witness found", booked=True)
        return _result(s, REVERT, "no witness")

    if case.kept.best is None:
        return _result(s, KEEP, "first measurement — accepted as baseline", booked=True)

    # ── Pareto shape, computed once and shared by every class ───────────────
    # A serving leaderboard is a throughput-vs-interactivity CURVE. A change
    # that buys one axis by spending the other is a new point on the
    # frontier, not a failure — a single-axis gate cannot see that and
    # would revert it.
    delta_s = f"{pri.delta:+.1f}%{sec.note()}"
    if s.sec_match:
        delta_s += f" [{case.rules.sec_key} on {s.sec_match['n']} matched requests; raw {s.sec_value:g}]"

    # A host's guards (arbor/measure/guards.py): a KEEP the host would refuse on one of them is a REVERT here,
    # whatever the intent, with no retest.
    if guards and guards.get("broken"):
        return _result(s, REVERT, f"{delta_s} — a host's guard broke: {guards['broken'][0]}")

    over = _over_cap(s, delta_s)

    # A stability fix whose own run shows the failure it fixes has fixed nothing.
    if intent.name == _FIX_STABILITY and (stability or {}).get("own"):
        return _result(s, REVERT, f"{delta_s} — the failure it fixes shows in its own run: {stability['own'][0]}")

    if intent.pareto_exempt:
        return _fix(s, delta_s)
    if not intent.books:
        return _probe(s, delta_s, over)
    return _claim(s, delta_s, over)


def run_gate(
    objective: dict, reading: Reading, kept: Kept, claim: Claim = UNDECLARED, evidence: Evidence = NO_EVIDENCE
) -> GateResult:
    """Pure gate logic. Callers provide the raw results; this decides the outcome. Each value's own docstring says
    what it holds. A bench that cannot be judged is answered here and not in a stage, so that the bench's own
    output goes into the reason in this frame, as deep a value as it always could."""
    rules = _rules(objective)
    intent = resolve(claim.intent if claim.intent is not None else claim.claim_class)
    stability = evidence.stability
    # A stability fix earns its cap only with the failure on record before it: without it, it is a FIX, and says so.
    if intent.name == _FIX_STABILITY and not (stability or {}).get("before"):
        why = (stability or {}).get("why") or "the harness's check did not run"
        # Gated again as a FIX, as this call was always made: the same reading and kept tree, the claim named a FIX
        # by its intent alone, and the stability evidence left out.
        res = run_gate(
            objective,
            reading,
            kept,
            replace(claim, claim_class=None, intent=resolve("FIX")),
            replace(evidence, stability=None),
        )
        res.reason = f"{res.reason} [FIX-STABILITY with no failure on record ({why}): gated as a FIX]"
        return res
    # How far THIS intent may regress. For a correctness fix that is the
    # catastrophe cap, for everything else the noise band — the one thing that
    # distinguishes FIX-CORRECTNESS from FIX.
    intent_tolerance = tolerance(intent, rules.measurement)
    correctness_passed = reading.correctness_result.get("passed", False)
    case = _Case(
        rules, reading, kept, evidence, claim.final, intent_tolerance, _Frame(kept.best, intent, correctness_passed)
    )
    early = _untrusted(case) or _readonly_probe(case) or _incorrect(case) or _inaccurate(case)
    if early:
        return early

    bench_result, metric_key = reading.bench_result, rules.metric_key
    if bench_result.get("status") != "ok":
        broke = f"bench: {bench_result.get('error', _UNKNOWN)}"
        unmeasured = f"bench did not run ({bench_result.get('error', _UNKNOWN)}) — iteration NOT counted"
        return _serving(oc.BENCH_FAILED, case.frame, evidence, broke=broke, unmeasured=unmeasured)
    if metric_key not in bench_result:
        return _not_measured(
            f"bench output missing metric key '{metric_key}' — validator script is broken, iteration NOT counted",
            case.passed,
        )
    metric_value = bench_result[metric_key]
    if not isinstance(metric_value, (int, float)) or isinstance(metric_value, bool):
        return _not_measured(
            f"metric '{metric_key}' is not numeric: {metric_value!r} — iteration NOT counted", case.passed
        )
    # Zero is a broken bench for a perf campaign, but it is the ORDINARY
    # negative result for find_witness ("no reproducer this time"), which must
    # stay a REVERT rather than being retried forever as not-measured.
    if metric_value <= 0 and rules.kind != "find_witness":
        n_ok = bench_result.get("num_requests_successful", -1)
        detail = f"num_requests_successful={n_ok}" if n_ok >= 0 else "no traffic"
        broke = f"bench: {metric_key}={metric_value}, {detail}"
        unmeasured = f"metric '{metric_key}'={metric_value} — bench returned no traffic ({detail}), "
        return _serving(
            oc.BENCH_FAILED, case.frame, evidence, broke=broke, unmeasured=unmeasured + "iteration NOT counted"
        )
    return _judge(_score(case))
