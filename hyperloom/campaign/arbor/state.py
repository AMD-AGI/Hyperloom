# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Resumable campaign state with enforced escalation.

Serialized as ``session.json`` — backward-compatible with ``evals/collect.py``.
Escalation rules are deterministic code, not prompt suggestions.

``SECONDARY_SUSPECT_STREAK``

WHY THIS COUNTER EXISTS. `best_secondary` is a high-water mark over
single-replay measurements, so it is an UPWARD-BIASED estimator: each ratchet
keeps whichever draw happened to be high, and the bias grows with the number
of ratchet events. A few ratchets can put the bar above its own
matched-draw cohort by most of the secondary band before any real effect,
and later iterations are then REVERTED on the secondary axis alone -- a
BYTE-IDENTICAL tree included.

The inference is statistical, not about any one change: several UNRELATED
changes reading null on the primary and failing only on the secondary is far
better explained by a high secondary incumbent than by that many real
secondary-only regressions. One such iteration is ordinary; three is a
statement about the instrument.

It deliberately does NOT auto-correct the bar. Moving an incumbent without a
measurement is how a campaign talks itself into a number no tree produces.
What it does is make the situation VISIBLE and mandate the cheap experiment
that settles it -- a null re-bench of the unchanged tree, which nothing
else in the harness asks for.

The BARREN knob (``BARREN_NOTICE``, ``BARREN_ACT``), in short

`null_streak` is wired to three consumers that want different things —
escalation, the LEARN mandate, and a reset from LEARN-with-findings. That
third wire is correct (without it a campaign can sit at a long null_streak
with unresolved findings and never probe) but it makes the
counter unable to answer "are we converting effort into wins?". A campaign
can go many iterations without moving either bar while `null_streak` reads
0, when a REVERT raises it to 1 and the next LEARN — closing genuine
findings — resets it to 0. It never reaches ESCALATE_NULL_STREAK, so
nothing is rendered into the prompt.

So: one counter per question. `null_streak` keeps its meaning ("is this tier
dry?"), which foundation work legitimately answers. `barren_streak` answers
"is the campaign's picture of where the cost is still correct?", and NOTHING
resets it but a real advance.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from arbor.measure import rebaseline

#: Three: several thresholds below are each three and mean different things.
_THREE = 3
#: A node's gap of clean serves counts no further than this.
_CLEAN_GAP_CAP = 3
#: The legacy decision that meant a KEEP whose intent was a probe.
_LEGACY_PROBE = "PROBE"
#: The intent of an iteration that buys knowledge.
_PROBE_INTENT = "PROBE"
#: The first tier a campaign works in, and the first of the default levels.
_CONFIG_TIER = "config"
#: Eight: a threshold and three of the policy's defaults are each eight and mean different things.
_EIGHT = 8
#: Four: a threshold and two of the policy's defaults are each four and mean different things.
_FOUR = 4
#: An objective's direction: higher is better.
_MAXIMIZE = "max"
#: An objective's direction: lower is better.
_MINIMIZE = "min"
#: The verdicts' words as a row writes them; arbor/measure/intents.py owns them and is imported late.
_REVERT = "REVERT"
_KEEP = "KEEP"

if TYPE_CHECKING:
    from collections.abc import Sequence

    from arbor.measure.intents import Intent

DEFAULT_LEVELS = [_CONFIG_TIER, "framework", "kernel", "feature"]

# Escalation thresholds — these are hard rules, not suggestions.
CONFIG_MAX_ITERS = _THREE
ESCALATE_NULL_STREAK = _THREE

# A PROBE buys knowledge, not throughput. Capping consecutive probes keeps the
# loop from converting an optimization campaign into a survey: after this many
# in a row the next iteration must carry a real change.
MAX_CONSECUTIVE_PROBES = 2

# When the loop has produced this many nulls in a row AND has no tier left to
# escalate into, it does not know what to do next — which is precisely when it
# should buy knowledge rather than guess again. At that point a probe is
# MANDATED, not merely permitted: otherwise a campaign on the terminal tier
# with unresolved ledger findings never probes, because every counter it can
# see treats probing as failure.
PROBE_MANDATE_NULL_STREAK = _THREE

# Consecutive not-measured iterations that mean the harness, not the campaign,
# is broken. The loop stops rather than burning an allocation retrying.
MAX_CONSECUTIVE_INVALID = _THREE

# Consecutive REVERTs decided by the SECOND axis alone -- primary inside its
# noise band, secondary past its band -- that mean the secondary incumbent is
# suspect rather than the changes.
# The module's docstring says why this counter exists.
SECONDARY_SUSPECT_STREAK = _THREE

# ── The BARREN knob ─────────────────────────────────────────────────────────
# Iterations since the last BOOKED advance on either axis. See docs/barren-and-learn-design.md for the full
# argument; the module's docstring has the short version.
BARREN_NOTICE = _EIGHT
BARREN_ACT = 16

# The one wire between the two knobs. A drought WIDENS the LEARN budget rather than tightening it, which is the
# correction: today the system rations exploration hardest at the moment exploitation has proven least productive (a
# probe budget exhausted deep into a drought). A LEARN touching only `eval/` and the ledger skips the server run, so
# this is nearly free in wall-clock.
#
# It is not circular: LEARN resets `null_streak` but NEVER `barren_streak`, so a campaign can spend every granted LEARN
# while the drought counter keeps climbing. Exploration is made cheap, never self-justifying.
LEARN_BUDGET_BARREN = _FOUR


@dataclass
class Policy:
    """Every pace threshold in one place, overridable per pack.

    Defaults are the module constants above, so a pack that declares nothing
    behaves exactly as before. Persisted into session.json so a resume
    reproduces the regime it started under and the monitor can report which
    regime a run was on — five of the six pre-existing thresholds were the
    integer 3 meaning five unrelated things, none of them configurable.
    """

    config_max_iters: int = CONFIG_MAX_ITERS
    escalate_null_streak: int = ESCALATE_NULL_STREAK
    max_consecutive_probes: int = MAX_CONSECUTIVE_PROBES
    probe_mandate_null_streak: int = PROBE_MANDATE_NULL_STREAK
    max_consecutive_invalid: int = MAX_CONSECUTIVE_INVALID
    secondary_suspect_streak: int = SECONDARY_SUSPECT_STREAK
    barren_notice: int = BARREN_NOTICE
    barren_act: int = BARREN_ACT
    learn_budget_barren: int = LEARN_BUDGET_BARREN
    # Map rounds (arbor/directions/, which documents them); map_rounds 0 turns them off.
    map_rounds: int = 1
    map_worked_flag: int = _FOUR
    map_update_max_iters: int = _EIGHT
    map_bootstrap_waiver: int = 2
    map_round_additions: int = _THREE
    map_profile_wait_iters: int = _EIGHT
    # A kernel lane inside the campaign (arbor/stretch/, which documents them and reads them from the config's
    # and the pack's policy by name): "off" or "turns"; a stretch's length; the iterations between two stretches.
    kernel_lane: str = "off"
    kernel_lane_iterations: int = _FOUR
    kernel_lane_every: int = _EIGHT
    # A forge for a kernel lane's S2 and S3 (arbor/forge.py, which documents it and reads it from the config's and
    # the pack's policy by name): "off" or "auto".
    kernel_forge: str = "off"
    # Sub-floor ideas and their memory (arbor/directions/subfloor.py); 0 is off.
    count_memory: int = 0
    mem_gain_pct_per_gib: float = 0.0
    subfloor_bundle_pct: float = 0.0
    # Does the gate hold the live server to the arm's claim (arbor/measure/armcheck.py):
    # "off", "record" (shown to the agent and the critic; the verdict stands) or "enforce"
    # (a mismatch is NOT_MEASURED).
    arm_check: str = "record"
    # May the agent claim a catalogued bundle (serving-playbook knobs.json) as one change,
    # with `BUNDLE: <id>` (arbor/measure/bundles.py)? Off: a declared bundle is gated as an
    # ordinary change.
    bundles: bool = False
    # Is a change to a numerics knob (knobs.json), or one the agent marks `NUMERICS: yes`,
    # held to the full GSM8K set against the baseline's score minus the tolerance
    # (arbor/measure/accuracy.py)? 0.015 is about 2 sigma at n = 1319.
    accuracy_gate: bool = False
    accuracy_tolerance: float = 0.015
    # Whose fault a serving failure is when this node has not just served cleanly (arbor/outcome.py): "auto" serves
    # the kept tree again to ask the node (a control, one server start); "off" never does, and such a failure is
    # NOT_MEASURED, undetermined.
    control: str = "auto"

    @classmethod
    def from_raw(cls, raw: Any) -> "Policy":
        """Build from a dict, ignoring unknown keys. Accepts a Policy or None.

        Each value is cast to its field's type, so a pack's `"6"` is an int and
        its `"enforce"` stays a string.
        """
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, dict):
            return cls()
        fields = cls.__dataclass_fields__
        return cls(**{k: _cast(fields[k].default, v) for k, v in raw.items() if k in fields and v is not None})


def _cast(default: Any, value: Any) -> Any:
    if isinstance(default, bool):  # before int: a bool is an int
        return value if isinstance(value, bool) else str(value).strip().lower() in ("1", "true", "yes", "on")
    return type(default)(value)


#: The most a wall clock is taken to step while an iteration runs: within it, the monotonic clock's reading of the
#: iteration's length is believed over the wall clock's (``CampaignState._lesson``).
CLOCK_STEP_S = 5.0


@dataclass(frozen=True)
class Recorded:
    """What a caller says of one iteration, for the record functions of ``CampaignState``.

    ``None`` is "not said". Each record function fills its own default for a field it takes, refuses by name a
    field it does not take when one is set, so a call that meant something is not dropped in silence, and refuses
    by name a field it needs that was not said, as it refused a call without that argument.
    """

    iteration: int
    change: str
    tier: str
    metric: float | None = None  # keep, revert: needed; probe: 0.0 when not said; not measured: not taken
    reason: str | None = None  # revert, not measured: needed; probe: "" when not said; keep: not taken
    claim_class: str | None = None  # keep, revert, not measured: "B" when not said; probe: not taken
    findings: Sequence[str] | None = None  # all four; a list, as it goes into the row
    advanced_metric: bool | None = None  # keep: True when not said
    secondary: float | None = None  # keep
    frontier: bool | None = None  # keep: False when not said
    secondary_decided: bool | None = None  # revert: False when not said
    no_candidate: bool | None = None  # revert, not measured: False when not said


#: In one function's reading of ``Recorded``: a field the function does not take.
_NOT_TAKEN: Any = object()
#: In one function's reading of ``Recorded``: a field the function needs said.
_NEEDED: Any = object()
#: The claim class of an iteration whose caller names none.
_CLASS_UNSAID = "B"


@dataclass(frozen=True)
class _Reading:
    """How one record function reads the fields of ``Recorded`` beyond the three every function needs: its own
    default for a field a caller may leave unsaid (``None`` where it has none), ``_NEEDED`` for one the caller must
    say, or ``_NOT_TAKEN`` for one it refuses."""

    function: str
    metric: Any = None
    reason: Any = None
    claim_class: Any = None
    findings: Any = None
    advanced_metric: Any = None
    secondary: Any = None
    frontier: Any = None
    secondary_decided: Any = None
    no_candidate: Any = None


_KEEP_READS = _Reading(
    "record_keep",
    metric=_NEEDED,
    claim_class=_CLASS_UNSAID,
    advanced_metric=True,
    frontier=False,
    reason=_NOT_TAKEN,
    secondary_decided=_NOT_TAKEN,
    no_candidate=_NOT_TAKEN,
)
_REVERT_READS = _Reading(
    "record_revert",
    metric=_NEEDED,
    reason=_NEEDED,
    claim_class=_CLASS_UNSAID,
    secondary_decided=False,
    no_candidate=False,
    advanced_metric=_NOT_TAKEN,
    secondary=_NOT_TAKEN,
    frontier=_NOT_TAKEN,
)
_PROBE_READS = _Reading(
    "record_probe",
    metric=0.0,
    reason="",
    claim_class=_NOT_TAKEN,
    advanced_metric=_NOT_TAKEN,
    secondary=_NOT_TAKEN,
    frontier=_NOT_TAKEN,
    secondary_decided=_NOT_TAKEN,
    no_candidate=_NOT_TAKEN,
)
_INVALID_READS = _Reading(
    "record_invalid",
    reason=_NEEDED,
    claim_class=_CLASS_UNSAID,
    no_candidate=False,
    metric=_NOT_TAKEN,
    advanced_metric=_NOT_TAKEN,
    secondary=_NOT_TAKEN,
    frontier=_NOT_TAKEN,
    secondary_decided=_NOT_TAKEN,
)


def _read_by(said: Recorded, reading: _Reading) -> Recorded:
    """``said`` as one record function reads it: the function's default where a field was not said. A field the
    function does not take is refused by name, as a keyword it never had was; so is a field it needs and was not
    given, as a call without that argument was."""
    extra, missing, unsaid = [], [], {}
    for name in (f.name for f in fields(Recorded) if f.default is None):
        how, value = getattr(reading, name), getattr(said, name)
        if how is _NOT_TAKEN:
            if value is not None:
                extra.append(name)
        elif value is None and how is _NEEDED:
            missing.append(name)
        elif value is None and how is not None:
            unsaid[name] = how
    if extra:
        raise TypeError(f"{reading.function}() does not take {', '.join(extra)}")
    if missing:
        raise TypeError(f"{reading.function}() needs {', '.join(missing)}")
    return replace(said, **unsaid) if unsaid else said


def _as_record_reads(said: Recorded) -> Recorded:
    """``said`` with the defaults of ``CampaignState.record`` itself for what was not said."""
    return replace(
        said,
        # `is None`, not truthiness: 0.0 is a legitimate reading and a
        # falsy test would silently rewrite it.
        metric=0.0 if said.metric is None else said.metric,
        reason="" if said.reason is None else said.reason,
        findings=said.findings or [],
        advanced_metric=True if said.advanced_metric is None else said.advanced_metric,
        frontier=False if said.frontier is None else said.frontier,
    )


def _verdict_and_intent(verdict: str, said: Recorded) -> tuple[str, Any]:
    """The verdict in the words of ``CampaignState.record``'s table, and the intent ``said`` names."""
    from arbor.measure.intents import KEEP, NOT_MEASURED, VERDICTS

    # Accept the legacy spellings, whose meaning is unambiguous, and REFUSE
    # anything else. An unrecognised verdict used to fall through to the
    # REVERT branch, which would silently discard a working tree on a typo
    # — the exact failure class NOT_MEASURED was introduced to stop. A
    # programming error must be loud and leave the tree alone.
    verdict = (verdict or "").strip().upper()
    intent = said.claim_class
    if verdict == "INVALID":
        verdict = NOT_MEASURED
    elif verdict == _LEGACY_PROBE:
        # The legacy `decision` PROBE carried BOTH axes at once: it meant
        # KEEP *and* it meant the intent was a probe. Mapping only the
        # verdict half would let `record("PROBE", ...)` with class B ratchet
        # best_metric on a survey — the one thing record_probe exists to
        # prevent ("Deliberately does NOT touch best_metric"). Restore both
        # halves, and ignore any conflicting intent rather than honouring
        # it, because the caller spelled the intent in the verdict.
        verdict, intent = KEEP, _PROBE_INTENT
    if verdict not in VERDICTS:
        raise ValueError(f"unknown verdict {verdict!r}; expected one of {VERDICTS}")
    if said.no_candidate and verdict == KEEP:
        raise ValueError("an iteration with no candidate keeps nothing")
    return verdict, intent


@dataclass
class CampaignState:
    identity: str = ""
    pack_name: str = ""
    goal: str = ""
    baseline: float | None = None
    best_metric: float | None = None
    # Second Pareto axis (e.g. p90_interactivity). None when the pack declares
    # no secondary metric, in which case every gate path is single-axis.
    baseline_secondary: float | None = None
    best_secondary: float | None = None
    # The kept tree's readings of a host's band guards (arbor/measure/guards.py), taken at every measured KEEP and
    # PROBE; empty without guards. An older session.json loads without it.
    guard_ref: dict[str, float] = field(default_factory=dict)
    # The kept tree's per-request records, for guards on matched requests (arbor/measure/matched.py): the run whose
    # bench they are (``dir``: an iteration's directory, or the root baseline's, by its name in the session) and its
    # raw readings of the per-request metrics (``readings``), with the lesson count when it was taken (``row``): a bar
    # row or a retraction after it retires it. Set at the root baseline and with guard_ref; empty while the kept tree's
    # run left no records (a frozen baseline record has none).
    request_ref: dict = field(default_factory=dict)
    iteration: int = 0
    tier: str = _CONFIG_TIER
    null_streak: int = 0
    tier_iters: int = 0
    # The map round whose start set the tier (arbor/directions/, start_tier): "<round>@<its start>", so a round's
    # start sets it once, and a resume does not set it again.
    map_tier_key: str = ""
    probe_streak: int = 0
    probe_iters: int = 0
    invalid_streak: int = 0
    # The furthest step that failed in the unmeasured streak, as an index into arbor/outcome.py ``PHASES``: only
    # an iteration that got at least that far starts the streak again (``_streak_starts_again``). 0 so an older
    # session.json loads unchanged: any iteration whose turn ran starts its streak again, as before.
    invalid_streak_step: int = 0
    invalid_iters: int = 0
    # Consecutive REVERTs the SECOND axis decided on its own. See
    # SECONDARY_SUSPECT_STREAK. Defaults to 0 so an older session.json loads
    # unchanged and starts counting from where it resumes.
    secondary_only_streak: int = 0
    # Iterations since the last BOOKED advance on either axis. See the BARREN
    # block above. Defaults to 0 so an older session.json loads unchanged and
    # starts counting from where it resumes.
    barren_streak: int = 0
    # When the iteration being recorded started (set by run_iteration, used once by
    # _lesson): every gate row carries its own wall time, which the map sums per
    # direction (arbor/directions/). 0 when nothing set it.
    iteration_started: float = 0.0
    # What the iteration being recorded adds to its row (the arm check, ...), set by
    # run_iteration and used once by _lesson, like iteration_started.
    iteration_notes: dict[str, Any] = field(default_factory=dict)
    current_env: dict[str, str] = field(default_factory=dict)
    current_flags: list[str] = field(default_factory=list)
    current_patches: list[str] = field(default_factory=list)
    lessons: list[dict[str, Any]] = field(default_factory=list)
    validator_digests: dict[str, str] = field(default_factory=dict)
    start_epoch: float = field(default_factory=time.time)
    metric_name: str = ""
    metric_direction: str = _MAXIMIZE
    secondary_name: str = ""
    secondary_direction: str = _MAXIMIZE
    metric_unit: str = ""
    workload_kind: str = ""
    policy: Policy = field(default_factory=Policy)
    # "standalone" or "component" (arbor/component.py): set at init from the config,
    # so a resume keeps it; the driver refuses a config whose mode differs. A session
    # from before modes recorded none: it loads as standalone, and the driver records
    # whichever mode first resumes it.
    mode: str = "standalone"
    # The human's approval at the review gate (arbor/cli/review.py): who, when, the note and the
    # files changed since the request. Empty when the campaign started without the gate.
    review: dict[str, Any] = field(default_factory=dict)
    # What this node has shown about serving, which says whose fault a serving failure is (arbor/outcome.py):
    # ``container`` (its id: another container is another node, and starts over), ``since`` (the first iteration
    # on it), ``iteration`` (the one under way), ``clean_ever``, ``clean_at`` (the last iteration that served and
    # measured, or whose control passed) and ``clean_gap`` (serving failures since).
    node: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path) -> CampaignState:
        p = Path(path)
        if not p.exists():
            return cls()
        raw = json.loads(p.read_text())
        if "best_tput" in raw and "best_metric" not in raw:
            raw["best_metric"] = raw.pop("best_tput")
        known = {f.name for f in cls.__dataclass_fields__.values()}
        kw = {k: v for k, v in raw.items() if k in known}
        # Serialized as a plain dict by asdict(); rebuild it rather than
        # letting a bare dict reach the threshold accessors.
        kw["policy"] = Policy.from_raw(kw.get("policy"))
        return cls(**kw)

    @classmethod
    def from_campaign(cls, campaign) -> CampaignState:
        """Create initial state from a campaign. The only way to start a new campaign."""
        obj = campaign.pack.objective
        return cls(
            identity=campaign.identity,
            pack_name=campaign.pack.name,
            goal=campaign.goal,
            metric_name=obj.get("metric", ""),
            metric_direction=obj.get("direction", _MAXIMIZE),
            secondary_name=obj.get("measurement", {}).get("secondary_metric", ""),
            secondary_direction=obj.get("measurement", {}).get("secondary_direction", _MAXIMIZE),
            metric_unit=obj.get("unit", ""),
            workload_kind=campaign.pack.workload.get("kind", ""),
            # Config wins over pack, pack wins over the module defaults, so a
            # single campaign can be re-regimed without editing a shared pack.
            policy=Policy.from_raw(
                {
                    **(getattr(campaign.pack, "policy", None) or {}),
                    **(campaign.config.get("policy") or {}),
                }
            ),
            mode=getattr(campaign, "mode", "standalone"),
        )

    def record_baseline(self, metric: float) -> None:
        """Record the baseline measurement. Must be called before any iterations."""
        self.baseline = metric
        self.best_metric = metric
        self.lessons.append(
            {
                "iteration": 0,
                "decision": "BASELINE",
                "metric": metric,
                "change": "baseline measurement",
                "tier": self.tier,
                "ts": time.time(),
            }
        )

    def node_at(self, container_id: str, iteration: int) -> None:
        """An iteration starts on this node. Another container than the last one's has shown nothing yet."""
        if self.node.get("container") != container_id:
            self.node = {
                "container": container_id,
                "since": iteration,
                "clean_ever": False,
                "clean_at": 0,
                "clean_gap": 0,
            }
        self.node["iteration"] = iteration

    def node_evidence(self) -> dict[str, Any]:
        """``clean_ever`` and ``clean_gap`` as the classifier takes them: a node that never served cleanly has no gap
        to count, and a gap past three says no more than three."""
        ever = bool(self.node.get("clean_ever"))
        return {
            "clean_ever": ever,
            "clean_gap": min(int(self.node.get("clean_gap") or 0), _CLEAN_GAP_CAP) if ever else 0,
        }

    def node_note(self, clean: bool = False, fault: bool = False) -> None:
        """What the iteration under way showed: a clean serve (it served and measured, or its control passed), or a
        serving failure."""
        if clean:
            self.node.update(clean_ever=True, clean_gap=0, clean_at=self.node.get("iteration", self.iteration))
        elif fault:
            self.node["clean_gap"] = int(self.node.get("clean_gap") or 0) + 1

    def node_suspects(self) -> list[dict[str, Any]]:
        """The rows reverted as the change's serving failure on this node since it last served cleanly: suspect once
        the kept tree fails there too (the classifier's ``alarm``)."""
        first = max(int(self.node.get("since") or 0), int(self.node.get("clean_at") or 0) + 1)
        return [
            r
            for r in self.lessons
            if r.get("verdict") == _REVERT and r.get("cause") == "broke" and (r.get("iteration") or 0) >= first
        ]

    def save(self, path: str | Path) -> None:
        """Write session.json atomically: a temp file beside it, then a rename.

        Other processes read this file while a campaign runs (a launcher,
        rebase_bar, the dashboards). A plain write_text lets them
        see a half-written file and fail on JSONDecodeError.
        """
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(asdict(self), indent=2) + "\n")
        os.replace(tmp, p)

    def check_escalation(self, levels: list[str] | None = None) -> str | None:
        """Return the tier the campaign MUST move to, or None if no escalation needed.

        This is deterministic code — the agent cannot override it.
        """
        levels = levels or DEFAULT_LEVELS
        idx = levels.index(self.tier) if self.tier in levels else 0

        # Config tier is warmup — force out after CONFIG_MAX_ITERS iterations
        if self.tier == _CONFIG_TIER and self.tier_iters >= self.policy.config_max_iters:
            if idx + 1 < len(levels):
                return levels[idx + 1]

        # Any tier: consecutive failures force escalation
        if self.null_streak >= self.policy.escalate_null_streak:
            if idx + 1 < len(levels):
                return levels[idx + 1]

        return None

    def apply_escalation(self, new_tier: str) -> None:
        """Force-move to a new tier. Resets streak counters."""
        self.tier = new_tier
        self.null_streak = 0
        self.tier_iters = 0
        self.lessons.append(
            {
                "iteration": self.iteration,
                "decision": "ESCALATE",
                "change": f"forced escalation to {new_tier}",
                "tier": new_tier,
                "ts": time.time(),
            }
        )

    def apply_map_tier(self, tier: str, direction: str, key: str) -> None:
        """A map round starts at the tier its top-ranked open direction works at (arbor/directions/, start_tier):
        up or down the ladder, its counter at zero. Escalation then runs from it as from any tier."""
        before = self.tier
        self.map_tier_key = key
        self.tier = tier
        self.tier_iters = 0
        self.lessons.append(
            {
                "iteration": self.iteration,
                "decision": "NOTE",
                "change": (
                    f"the map's start: tier {tier}, where its top-ranked open direction {direction} works"
                    + (f" (was {before})" if before != tier else "")
                ),
                "tier": tier,
                "ts": time.time(),
            }
        )

    def apply_map_round(self, round_no: int, phase: str, change: str) -> None:
        """A map-round event (arbor/directions/), as an annotation row.

        ``start`` begins a new map like a new campaign: the streaks that measure
        how long this map has gone without an advance start again. The tier,
        the not-measured streak and the secondary-only streak carry on: they
        describe the harness and the incumbent, not the map.
        """
        if phase == "start":
            self.null_streak = 0
            self.barren_streak = 0
            self.probe_streak = 0
        self.lessons.append(
            {
                "iteration": self.iteration,
                "decision": "MAP_ROUND",
                "map_round": round_no,
                "phase": phase,
                "change": change,
                "tier": self.tier,
                "ts": time.time(),
            }
        )

    # ── The recorder ────────────────────────────────────────────────────────

    def record(self, verdict: str, said: Recorded) -> None:
        """Record one iteration's outcome. See the table below. ``said`` is what the caller says of the
        iteration; its ``claim_class`` names the intent. ``said.no_candidate``: the iteration produced nothing to
        judge; ``verdict`` (REVERT or NOT_MEASURED) is the column it is counted in, and its row says NO_CANDIDATE.

        One iteration, one call. What varies is (intent, verdict), and the four
        named methods below are thin wrappers that name a common pair.

        THE ASYMMETRIES ARE REAL — this table is the specification, and three of
        its cells are the whole reason this is not a for-loop over a dict:

                           KEEP(books)   REVERT    KEEP(probe)   NOT_MEASURED
          invalid_streak   = 0 *         = 0 *     = 0 *         += 1
            * only from an iteration that got as far as the step that failed (_streak_starts_again)
          null_streak      0 if advanced += 1      0 if findings  UNTOUCHED
          probe_streak     = 0           = 0       += 1           UNTOUCHED
          tier             set           NOT SET   set            set
          tier_iters       += 1          += 1      += 1           NOT INCREMENTED
          best_metric      ratcheted     —         —              —
          lesson metric    value         value     value          None

        NOT_MEASURED freezing every counter is deliberate and load-bearing (see
        record_invalid's docstring). REVERT not assigning `tier` is NOT obviously
        deliberate — every caller passes the tier the campaign is already on, so
        it has never mattered — but it is preserved verbatim here. Changing
        behaviour inside a refactor is how a "cleanup" silently moves a verdict.

        NO_CANDIDATE is not a fifth column. An iteration that produced no candidate
        (arbor/outcome.py) is counted in the REVERT column (the agent's own empty
        turn, a commit that changes nothing served) or the NOT_MEASURED one (an
        agent that could not run, a stop before the commit), with that column's
        legacy `decision`; only the row's `verdict` says NO_CANDIDATE.
        """
        from arbor.measure.intents import KEEP, NO_CANDIDATE, NOT_MEASURED, legacy_decision, resolve

        verdict, intent = _verdict_and_intent(verdict, said)
        says = NO_CANDIDATE if said.no_candidate else verdict

        intent_row = resolve(intent)
        decision = legacy_decision(intent_row, verdict)
        said = _as_record_reads(said)
        self._streaks_before_the_row(verdict, said, intent_row)

        if verdict == NOT_MEASURED:
            self._record_not_measured(said, intent_row, decision, says)
        elif verdict == KEEP and not intent_row.books:
            self._record_probe(said, intent_row, decision)
        elif verdict == KEEP:
            self._record_keep(said, intent_row, decision)
        else:
            self._record_revert(said, intent_row, decision, says)

    def _streaks_before_the_row(self, verdict: str, said: Recorded, intent_row: "Intent") -> None:
        """The two streaks ``record`` moves before a row is written: the one of REVERTs the second axis decided
        alone, and the barren one. ``said`` is as ``record`` reads it, so its metric is a number."""
        from arbor.measure.intents import KEEP, NOT_MEASURED, REVERT

        # A run of secondary-only REVERTs is evidence about the INCUMBENT, so
        # it must survive only while that evidence is uninterrupted. A KEEP
        # means the bar was beaten and the suspicion is answered; a REVERT the
        # primary decided breaks the chain. NOT_MEASURED leaves it alone,
        # because nothing was learned either way -- the same rule every other
        # counter follows.
        if verdict == KEEP:
            self.secondary_only_streak = 0
        elif verdict == REVERT:
            self.secondary_only_streak = self.secondary_only_streak + 1 if said.secondary_decided else 0

        # ── The BARREN knob ──────────────────────────────────────────────
        # Only a real advance clears it. A LEARN that closed a dozen findings does not, which is the entire point:
        # `null_streak` already credits that, and crediting it twice would let a campaign stay barren for dozens of
        # iterations while every visible counter read zero.
        # FIX-CORRECTNESS and FIX-STABILITY are EXEMPT (not merely reset-proof): a correctness or stability fix that
        # costs throughput is still the right move, and counting it as drought would pressure the agent away from fixing
        # bugs. The row's ``pareto_exempt`` says which. NOT_MEASURED freezes it, as it freezes every other counter —
        # nothing was learned about the candidate either way.
        if verdict != NOT_MEASURED and not intent_row.pareto_exempt:
            # THE RATCHET IS AUTHORITATIVE, not `advanced_metric`. A neutral KEEP normally reads below the incumbent and
            # is a drought iteration, but it CAN set a new high-water: one iteration shipped `booked=False` and still
            # moved both bars slightly, because _record_keep ratchets whatever it is handed. Calling that barren would
            # have the prompt assert "no advance in N iterations" while the monitor showed the bar moving more recently.
            # The drought is a statement about THE BARS; if a bar moved, it is over.
            booked = bool(
                verdict == KEEP
                and intent_row.books
                and (said.frontier or self._would_ratchet(said.metric, said.secondary))
            )
            self.barren_streak = 0 if booked else self.barren_streak + 1

    def _would_ratchet(self, metric: float | None, secondary: float | None) -> bool:
        """Would this reading move EITHER high-water bar?

        Called BEFORE the bars are mutated, so it must not be moved below the
        _record_* dispatch. Either axis counts: the two peak at different
        iterations, and
        tying them together would lose every second-axis-only advance.
        """

        def better(v, best, direction):
            if v is None:
                return False
            if best is None:
                return True
            return v < best if direction == _MINIMIZE else v > best

        return better(metric, self.best_metric, self.metric_direction) or better(
            secondary, self.best_secondary, self.secondary_direction or _MAXIMIZE
        )

    def _lesson(self, **kw) -> None:
        kw["ts"] = time.time()
        # Stamp the regime on every row so a drought is legible after the fact
        # from session.json alone, without re-deriving it from the bars.
        kw.setdefault("barren", self.barren_streak)
        # And the factors that put this row's numbers on the campaign's first node's
        # scale (arbor/measure/rebaseline.py): a rolling chunk rebases the bar on its node, and
        # the dashboard reads every row on one scale. The collector ships to the login
        # node as one ssh command, with no room left to compute them there.
        kw["scale"], kw["secondary_scale"] = rebaseline.current(self.lessons)
        # The iteration's wall time, start to verdict. Used once: a row recorded by a
        # path that set no start (a CLI gate, a test) carries none, never a stale one.
        if self.iteration_started:
            wall = kw["ts"] - self.iteration_started
            # Where this process started the iteration, its length is the monotonic clock's: a wall clock that
            # steps back (a virtual machine's, by most of a second every half minute) put the end of a short
            # iteration before its start, and its row then carried no wall time at all. Taken only when the two
            # clocks agree to within such a step, so a stamp from another boot is never believed.
            mono = getattr(self, "iteration_started_mono", None)
            if isinstance(mono, (int, float)):
                by_mono = time.monotonic() - mono
                if by_mono >= 0 and abs(by_mono - wall) <= CLOCK_STEP_S:
                    wall = by_mono
            if wall >= 0:
                kw["started"] = round(kw["ts"] - wall, 1)
                kw["wall_s"] = round(wall, 1)
        self.iteration_started = 0.0
        self.iteration_started_mono = None
        for k, v in self.iteration_notes.items():
            kw.setdefault(k, v)
        self.iteration_notes = {}
        self._step = None  # a row that moved no streak must not leave its step for the next one
        self.lessons.append(kw)

    #: How far the iteration about to be recorded got (arbor/outcome.py ``step``), set by the loop where it has the
    #: outcome; None for a booking that does not say (an integration's, a start's). Not a field: it is not saved.
    _step = None

    def _streak_starts_again(self) -> None:
        """The unmeasured streak after an iteration that was not one of its failures: it starts again only when the
        iteration got at least as far as the furthest step that failed in the streak, and through it.

        One that stopped earlier says nothing about that step. A finding with no change, an empty turn and a
        commit that changes nothing served all stop before any server starts: counted as evidence, they let a
        check that could not reach the model fail at every served iteration for as long as such turns lay between
        the failures. A booking that does not say how far it got starts the streak again, as every one did."""
        got, self._step = self._step, None
        if self.invalid_streak and got is not None and got < self.invalid_streak_step:
            return
        self.invalid_streak = 0
        self.invalid_streak_step = 0

    def _streak_plus(self) -> None:
        """One more iteration that could not be measured, and the step it failed at when the loop said it."""
        got, self._step = self._step, None
        if not self.invalid_streak:
            self.invalid_streak_step = 0  # a streak that starts (also after one cleared by hand) has no step yet
        self.invalid_streak += 1
        if got is not None:
            self.invalid_streak_step = max(self.invalid_streak_step, got)

    def _record_keep(self, said: Recorded, intent: "Intent", decision: str) -> None:
        metric, secondary, frontier = said.metric, said.secondary, said.frontier
        self._streak_starts_again()
        if self.baseline is None:
            self.baseline = metric
        # A frontier point trades one axis for the other, so it must NOT ratchet EITHER bar. Ratcheting only the axis
        # that won would leave the next change competing against a composite point that no single configuration ever
        # achieved, and the bar would drift out of reach one trade at a time.
        # A correctness or stability fix REBASES both bars to its own reading, the other way too: the tree no longer
        # holds the faster, wrong (or failing) result, so a later change is held to what the fixed tree measures, as
        # after a retraction. Kept at the pre-fix best, every later WIN first had to win back the fix's cost (a later
        # split-K gain could not clear a bar the fix had left above the tree).
        rebase = intent.pareto_exempt and not frontier
        if self.best_metric is None or (rebase and metric is not None):
            self.best_metric = metric
        elif frontier:
            pass
        elif self.metric_direction == _MINIMIZE:
            self.best_metric = min(self.best_metric, metric)
        else:
            self.best_metric = max(self.best_metric, metric)
        if secondary is not None and not frontier:
            if self.baseline_secondary is None:
                self.baseline_secondary = secondary
            if self.best_secondary is None or rebase:
                self.best_secondary = secondary
            elif (self.secondary_direction or _MAXIMIZE) == _MINIMIZE:
                self.best_secondary = min(self.best_secondary, secondary)
            else:
                self.best_secondary = max(self.best_secondary, secondary)
        # A class-A KEEP that landed NEUTRAL shipped on evidence, not on the
        # metric — so it is not progress against the objective and must not
        # reset the escalation counter. Otherwise a campaign can ship neutral
        # foundation steps indefinitely and never escalate, which is exactly
        # the stuck state null_streak exists to detect. record_probe already
        # takes this care; class A needs it too.
        if said.advanced_metric:
            self.null_streak = 0
        else:
            self.null_streak += 1
        self.probe_streak = 0
        self.iteration = said.iteration
        self.tier = said.tier
        self.tier_iters += 1
        self._lesson(
            iteration=said.iteration,
            decision=decision,
            verdict=_KEEP,
            metric=metric,
            secondary=secondary,
            frontier=frontier,
            booked=said.advanced_metric,
            change=said.change,
            tier=said.tier,
            claim_class=intent.aliases[0],
            intent=intent.name,
            findings=said.findings,
        )

    def _record_revert(self, said: Recorded, intent: "Intent", decision: str, verdict: str = _REVERT) -> None:
        self._streak_starts_again()
        self.null_streak += 1
        self.probe_streak = 0
        self.iteration = said.iteration
        # NOTE: `self.tier` is deliberately NOT assigned here; see the table
        # above. Preserved from the pre-split implementation.
        self.tier_iters += 1
        self._lesson(
            iteration=said.iteration,
            decision=decision,
            verdict=verdict,
            metric=said.metric,
            change=said.change,
            tier=said.tier,
            reason=said.reason,
            claim_class=intent.aliases[0],
            intent=intent.name,
            findings=said.findings,
        )

    def _record_probe(self, said: Recorded, intent: "Intent", decision: str) -> None:
        self._streak_starts_again()
        if said.findings:
            self.null_streak = 0
        else:
            self.null_streak += 1
        self.probe_streak += 1
        self.probe_iters += 1
        self.iteration = said.iteration
        self.tier = said.tier
        self.tier_iters += 1
        self._lesson(
            iteration=said.iteration,
            decision=decision,
            verdict=_KEEP,
            metric=said.metric,
            change=said.change,
            tier=said.tier,
            reason=said.reason,
            claim_class=intent.aliases[0],
            intent=intent.name,
            findings=said.findings,
        )

    def _record_not_measured(
        self, said: Recorded, intent: "Intent", decision: str, verdict: str = "NOT_MEASURED"
    ) -> None:
        self._streak_plus()
        self.invalid_iters += 1
        self.iteration = said.iteration
        self.tier = said.tier
        self._lesson(
            iteration=said.iteration,
            decision=decision,
            verdict=verdict,
            metric=None,
            change=said.change,
            tier=said.tier,
            reason=said.reason,
            claim_class=intent.aliases[0],
            intent=intent.name,
            findings=said.findings,
        )

    # ── Named wrappers ──────────────────────────────────────────────────────
    # Each names one (intent, verdict) pair, fills its own default for what ``said`` leaves unsaid, and refuses a
    # field it does not take.

    def record_keep(self, said: Recorded) -> None:
        """A KEEP: the change stays and its reading may move the bars."""
        self.record(_KEEP, _read_by(said, _KEEP_READS))

    def record_revert(self, said: Recorded) -> None:
        """A REVERT: the change was measured and does not stay."""
        self.record(_REVERT, _read_by(said, _REVERT_READS))

    def record_probe(self, said: Recorded) -> None:
        """A probe resolves an uncertainty; it does not claim the metric.

        Deliberately does NOT touch ``best_metric``. ``probe_streak`` is what
        bounds probing.

        It DOES reset ``null_streak`` when it closed at least one ledger
        finding. The original rule — never reset — was written to stop a
        campaign surveying forever, but combined with the probe cap it made
        every visible counter treat probing as failure: probe_streak is a
        limit, null_streak kept climbing, best_metric could not move. A
        campaign then stops probing early and accumulates unresolved
        findings while sitting at a long null_streak. A probe that
        closes a real uncertainty IS progress; a probe that closes nothing is
        still counted as a null, and MAX_CONSECUTIVE_PROBES still bounds the
        survey.
        """
        self.record(_KEEP, replace(_read_by(said, _PROBE_READS), claim_class=_PROBE_INTENT))

    def record_retraction(
        self,
        iteration: int,
        retracts: dict,
        change: str,
        bar: float | None = None,
        secondary_bar: float | None = None,
    ) -> None:
        """A KEEP of this campaign taken back, its change reverted (arbor/records/retraction.py).

        ``retracts`` is ``{iteration, keep, finding}``: the KEEP's iteration, its number in
        the KEEP count, and the ledger record that found it invalid. The row is a KEEP, so a
        host counting KEEPs sees it, under FIX-CORRECTNESS, the intent of a correctness fix
        that costs throughput. It claims no metric and moves no counter. ``bar`` and
        ``secondary_bar``, when known, are where the bars stood before the retracted KEEP:
        the tree no longer holds what that KEEP measured.
        """
        from arbor.measure.intents import resolve

        if bar is not None:
            self.best_metric = bar
        if secondary_bar is not None:
            self.best_secondary = secondary_bar
        intent = resolve("FIX-CORRECTNESS")
        self._lesson(
            iteration=iteration,
            decision=_KEEP,
            verdict=_KEEP,
            metric=None,
            booked=False,
            change=change,
            tier=self.tier,
            claim_class=intent.aliases[0],
            intent=intent.name,
            findings=[retracts["finding"]],
            retracts=dict(retracts),
        )

    def record_invalid(self, said: Recorded) -> None:
        """The iteration was NOT MEASURED. Nothing about the change is known.

        A bench that never ran, a server that never came up, a 404 from the
        wrong wire name, a pinned instrument that moved — none of these are
        evidence about the candidate. Reporting them as REVERT discarded
        working code, incremented ``null_streak``, and drove tier escalation
        off manufactured nulls. Such REVERTs can make up most of a campaign's,
        and can reject a correct change again and again.

        So: ``null_streak`` does NOT move and the tier counters do NOT move.
        The driver puts the tree back to the last one kept and notes the change
        for a revisit once the directions are done (arbor/execute/kept.py). Only ``invalid_streak``
        advances, so a systemically broken harness still stops the loop.
        """
        self.record("NOT_MEASURED", _read_by(said, _INVALID_READS))

    def secondary_bar_suspect(self, limit: int | None = None) -> bool:
        """True when a run of REVERTs the second axis decided alone says the
        SECONDARY INCUMBENT is more likely wrong than the changes are.

        Deliberately not a correction. The only honest way to move an incumbent
        is to measure it: bench the CURRENT tree unchanged and compare. That
        run is cheap relative to what it settles: a byte-identical tree can
        read well below the incumbent.
        """
        n = self.policy.secondary_suspect_streak if limit is None else limit
        return n > 0 and self.secondary_only_streak >= n

    def harness_broken(self) -> bool:
        """True when consecutive not-measured iterations mean: stop and look."""
        return self.invalid_streak >= self.policy.max_consecutive_invalid

    # ── The BARREN knob ─────────────────────────────────────────────────────

    def barren_stage(self) -> str:
        """``"clear"`` | ``"notice"`` | ``"act"`` — the drought regime.

        A threshold of 0 disables its stage, so a pack can opt out of either
        half without the harness growing a second switch.
        """
        p = self.policy
        if p.barren_act > 0 and self.barren_streak >= p.barren_act:
            return "act"
        if p.barren_notice > 0 and self.barren_streak >= p.barren_notice:
            return "notice"
        return "clear"

    def learn_budget(self) -> int:
        """Consecutive LEARNs allowed right now.

        THE ONE WIRE between the two knobs. A drought WIDENS this rather than
        tightening it. That is counterintuitive and it is the correction: the
        system's only existing answer to no-progress is pressure to ship,
        which is an exploitation signal, and if N iterations of exploitation
        produced nothing then more exploitation pressure is exactly wrong.
        """
        p = self.policy
        return p.learn_budget_barren if self.barren_stage() != "clear" else p.max_consecutive_probes

    def probes_exhausted(self) -> bool:
        """True when the next iteration must carry a real change, not a probe."""
        return self.probe_streak >= self.learn_budget()

    def probe_mandated(self, levels: list[str] | None = None) -> bool:
        """True when the loop should buy knowledge instead of guessing again.

        ``levels`` is accepted and ignored, for call-site compatibility. It
        used to gate this on ALSO sitting at the terminal tier, on the theory
        that escalation is the loop's normal answer to being stuck and the
        mandate is for when that answer is exhausted. In practice every live
        pack declares ``space.levels: None``, so the tier half rarely fired and
        the mandate was mostly dead code. The streak half carries the rule.
        """
        if self.probes_exhausted():
            return False
        return self.null_streak >= self.policy.probe_mandate_null_streak

    def diagnose(self) -> str:
        """One line naming the regime, for the prompt header and the monitor.

        A long drought stays invisible while every counter anyone looks at
        faithfully reports a low `null_streak`.

        The line says what it counts. ``self.iteration`` is the last iteration
        booked (a verdict or NOT MEASURED), one below the iteration the prompt
        is for (its ``## Iteration N`` heading), so it is never labelled "the
        iteration".
        """
        n = self.iteration
        return (
            f"{n} iteration{'' if n == 1 else 's'} booked | tier {self.tier} | "
            f"barren {self.barren_streak} ({self.barren_stage()}) | "
            f"null {self.null_streak} | "
            f"LEARN {self.probe_streak}/{self.learn_budget()} | "
            f"secondary-only {self.secondary_only_streak}"
        )
