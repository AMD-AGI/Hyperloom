# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""An iteration's outcome, decided in one place.

Whatever sees an iteration stop (the agent's turn, the server's start, the bench, the correctness check, the gate, the
critic) reports **what it saw**: a symptom from a closed list (``SYMPTOMS``), with where it was seen and the evidence
the attribution reads (``Obs``). ``classify`` is the only place that turns an observation into an outcome:

- ``verdict``: what happened to the candidate. KEEP and REVERT judge it; NOT_MEASURED is a candidate with no evidence
  about it; NO_CANDIDATE is an iteration that produced none to measure;
- ``cause``: the symptom, refined (``broke``, ``bench_failed+answers``);
- ``by``: whose fault it is (``BY``). Only ``change`` ever reverts a candidate for good; a REVERT that is nobody's
  (``inconclusive``: a reading close under the bar) takes the change out of the tree and measures it once more later;
- ``streak``: what it does to the unmeasured streak, which ends a run that cannot measure: ``PLUS`` (a harness, agent
  or node failure), ``RESET`` (any evidence), ``HOLD`` (a deliberate stop, which says nothing about the next
  iteration; and a stop of the run itself);
- ``stop``: no iteration can be measured until a person acts, so the run ends now and waits for none more to fail
  the same way (a pinned validator that moved stays moved; a server of Arbor's that did not stop keeps the cards).

The text an observer saw (a log line, an error) is evidence for the row's reason, never the input of the verdict.

**A serving fault** (``SERVING``: the server did not start, or stopped doing its job) says a server failed, not whose
fault that is. In order: a server that still answers a one-token request is not what failed (the bench or the check
did); a kept tree whose own serves show the failure is an unstable base; a control (the kept tree served again on the
node) decides when one was run; without one, the change is to blame only when the node served cleanly last time, and
a control is needed otherwise (``NEEDS_CONTROL``).

**The unmeasured streak** (``step``): an outcome raises it, holds it, or starts it again. It starts again only
from an iteration that got at least as far as the step that failed, and through it. An iteration that stopped
earlier (a finding with no change, an empty turn, a commit that changes nothing served, a rule that refused it
before any GPU time) says nothing about a failure in serving or measuring: counted as evidence, it let the same
failure of every served iteration go on for as long as such turns lay between them.

**The row and the counters** (``booked``): a row's ``verdict`` is the outcome's. The counters know three, so an
iteration with no candidate is counted as the REVERT or the NOT MEASURED it was before rows could say NO_CANDIDATE,
and its row keeps that one's legacy ``decision``.

**The page** (``docs/iteration-states.md``, arbor/outcome_page.py) is rendered from this file. A new symptom needs its
words there, one line in ``SEEN`` and one entry in ``FAILURES``, and then ``python3 -m arbor.outcome_page --write``:
arbor/tests/test_outcome_page.py fails until it has them.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

#: An iteration's phases, in order (PHASES).
_PROPOSE = "propose"
_ADMIT = "admit"
_SERVE = "serve"
_MEASURE = "measure"
_JUDGE = "judge"
#: The control that was not run: the first of CONTROLS.
_NO_CONTROL = "none"

# ── the vocabulary ──────────────────────────────────────────────────────────────────────────────────────────────────

KEEP, REVERT, NOT_MEASURED, NO_CANDIDATE = "KEEP", "REVERT", "NOT_MEASURED", "NO_CANDIDATE"
VERDICTS = (KEEP, REVERT, NOT_MEASURED, NO_CANDIDATE)

#: Whose fault a failure is. Only CHANGE ever reverts a candidate.
CHANGE = "change"              # evidence about the candidate: it regressed, answered wrong, broke serving, broke a rule
HARNESS = "harness"            # Arbor's instruments: the bench, the check, the validators, the arm's identity
AGENT = "agent"                # the agent's model or CLI could not run a turn
ENVIRONMENT = "environment"    # the node: another process holds it, or the kept tree fails on it too
OUTSIDE = "outside"            # stopped from outside the iteration: SIGTERM, a pause, the deadline, a death
UNDETERMINED = "undetermined"  # a serving fault with no evidence either way, and no control could be run
NOBODY = "nobody"              # no fault: a KEEP, a finding, the agent's own empty turn
BY = (CHANGE, HARNESS, AGENT, ENVIRONMENT, OUTSIDE, UNDETERMINED, NOBODY)

#: What an outcome does to the unmeasured streak.
PLUS, RESET, HOLD = "+1", "reset", "hold"

#: Where an iteration stopped: the agent's turn, the rules before any GPU time, the server's start, the bench and the
#: checks after it, the gate and what follows it at a KEEP.
PHASES = (_PROPOSE, _ADMIT, _SERVE, _MEASURE, _JUDGE)

# The symptoms.
STOPPED, DEADLINE = "stopped", "deadline"   # a deliberate stop: SIGTERM or a pause, handled; a deadline that cut it
#: A host's hand-off time cut it (``component.handoff``): the campaign goes on in the next job, so this is no end. It
#: is classified as the deadline's cut is, under its own name: a row that says ``deadline`` is the campaign's last.
HANDOFF = "handoff"
OUTSIDE_STOPS = (STOPPED, DEADLINE, HANDOFF)
INTERRUPTED = "interrupted"                 # the process died without a word; found at the next start
HARNESS_ERROR = "harness_error"             # Arbor's own code raised during the iteration
AGENT_UNREACHABLE, AGENT_FAILED, AGENT_TURN_CAP = "agent_unreachable", "agent_failed", "agent_turn_cap"
AGENT_FAULTS = (AGENT_UNREACHABLE, AGENT_FAILED, AGENT_TURN_CAP)
#: The proposing turn ended with an owed skill unused, after it was held and told so (arbor/lifecycle/owed.py): its change is
#: not taken. The agent's doing, as its faults are, though its turn ran.
SKILL_UNPAID = "skill_unpaid"
NO_CHANGE = "no_change"                     # the agent ran and changed nothing
NO_SERVED_CHANGE = "no_served_change"       # its commit changes nothing the server runs: no server, no bench
LEARNED = "learned"                         # a LEARN that changed nothing and recorded a finding: its deliverable
RULE = "rule"                               # a hard rule refused the candidate: before any GPU time, or at a KEEP
INSTRUMENT_MOVED, ARM_MISMATCH, ARM_CHANGED = "instrument_moved", "arm_mismatch", "arm_changed"
BUNDLE_UNPROVEN, MEASUREMENT_BROKEN = "bundle_unproven", "measurement_broken"
#: The bench says it ran at another tensor-parallel size than the server did: its per-GPU figures are divided by a
#: GPU count that is not the launch's (arbor/measure/scope.py).
BENCH_DIVISOR = "bench_divisor"
#: Not this candidate's number: a pinned validator moved, another arm was served, a bundle is not the bundle, the run
#: itself was broken, the bench divided by another GPU count than the server ran on.
IDENTITY = (INSTRUMENT_MOVED, ARM_MISMATCH, ARM_CHANGED, BUNDLE_UNPROVEN, MEASUREMENT_BROKEN, BENCH_DIVISOR)
NODE_BUSY = "node_busy"                     # another process holds the cards or the host memory
NODE_TMP = "node_tmp"                       # the node's temporary directory cannot be written: no agent can start
SERVER_STUCK = "server_stuck"               # a server Arbor started did not stop, and still holds the cards
# A kernel lane's forge (arbor/forge.py), run by the harness before the agent's turn at S2 and S3.
FORGE_FAILED = "forge_failed"               # it ended without a report the stage can be judged by
FORGE_TIMEOUT = "forge_timeout"             # it ran past its bound and was stopped
FORGE_STUCK = "forge_stuck"                 # it did not act on its stop, and still holds its card
FORGE = (FORGE_FAILED, FORGE_TIMEOUT, FORGE_STUCK)
#: The campaign's own work shared the node with the bench (arbor/measure/company.py): a process of the campaign's
#: beside the server it measures, with a card outside the lease in use. The reading is not the tree's.
BENCH_SHARED = "bench_shared"
#: The change edited the sources of a library and built nothing (arbor/execute/builds.py ``unbuilt``): the server
#: loaded the kept point's binaries, so its bench read the kept tree, and a KEEP would credit a change that never
#: ran.
CHANGE_UNBUILT = "change_unbuilt"
#: After the proposing turn a submodule of an editable tree holds other content than Arbor recorded
#: (arbor/execute/trees.py). No commit of the tree holds a submodule's content: the harness can neither keep such a
#: change nor take it out.
CHANGE_UNCARRIED = "change_uncarried"
INCONCLUSIVE = "inconclusive"               # judged short of its bar, close enough for a second sample to reach it
TURN_CAP = "turn_cap"                       # the server turn ran past its cap (not yet read by the server's state)
EVAL_BROKEN, EVAL_WRONG_NAME, ACCURACY_UNMEASURED = "eval_broken", "eval_wrong_name", "accuracy_unmeasured"
#: The check failed with the server answering: the instrument, not the change.
INSTRUMENT = (EVAL_BROKEN, EVAL_WRONG_NAME, ACCURACY_UNMEASURED)
START_FAILED = "start_failed"               # the candidate's server never came up healthy
SERVER_LOST, BENCH_FAILED = "server_lost", "bench_failed"
EVAL_UNREACHABLE, EVAL_TIMEOUT = "eval_unreachable", "eval_timeout"
#: The server did not do its job; the evidence rule says whose fault.
SERVING = (START_FAILED, SERVER_LOST, BENCH_FAILED, EVAL_UNREACHABLE, EVAL_TIMEOUT)
JUDGED = "judged"                           # the iteration reached the gate; ``judgement`` is its verdict
SYMPTOMS = (*OUTSIDE_STOPS, INTERRUPTED, HARNESS_ERROR, *AGENT_FAULTS, SKILL_UNPAID, NO_CHANGE, NO_SERVED_CHANGE,
            LEARNED, RULE, *IDENTITY, NODE_BUSY, NODE_TMP, *FORGE, SERVER_STUCK, BENCH_SHARED, CHANGE_UNBUILT,
            CHANGE_UNCARRIED, INCONCLUSIVE, TURN_CAP, *INSTRUMENT, *SERVING, JUDGED)

#: Where each symptom can be seen. ``classify`` is total on exactly these pairs.
WHERE: dict[str, tuple[str, ...]] = {
    **dict.fromkeys((*OUTSIDE_STOPS, INTERRUPTED, HARNESS_ERROR), PHASES),
    # At the judge: the critic's turn. A KEEP it could not review does not land.
    AGENT_UNREACHABLE: (_PROPOSE, _SERVE, _MEASURE, _JUDGE),
    AGENT_FAILED: (_PROPOSE, _SERVE, _MEASURE, _JUDGE),
    AGENT_TURN_CAP: (_PROPOSE, _JUDGE),
    SKILL_UNPAID: (_PROPOSE,),
    NO_CHANGE: (_PROPOSE,),
    LEARNED: (_PROPOSE,),
    NO_SERVED_CHANGE: (_ADMIT,),
    RULE: (_ADMIT, _JUDGE),
    INSTRUMENT_MOVED: (_JUDGE,), ARM_MISMATCH: (_JUDGE,), BUNDLE_UNPROVEN: (_JUDGE,),
    MEASUREMENT_BROKEN: (_JUDGE,),
    ARM_CHANGED: (_MEASURE,),
    BENCH_DIVISOR: (_MEASURE,),            # after the candidate's bench, before its checks and its judgement
    BENCH_SHARED: (_MEASURE,),             # before the bench starts, or while the harness waits for it
    CHANGE_UNBUILT: (_MEASURE,),           # after the candidate's bench, before its reading is judged
    CHANGE_UNCARRIED: (_PROPOSE,),         # after the proposing turn, before anything is committed
    NODE_BUSY: (_SERVE, _JUDGE),          # at the start; at a KEEP's own serves (its switches served on)
    NODE_TMP: (_PROPOSE,),                 # before the agent's turn: the probe of the directory its CLI needs
    SERVER_STUCK: (_SERVE, _MEASURE, _JUDGE),   # wherever Arbor stops a server of its own and starts another
    FORGE_FAILED: (_PROPOSE,), FORGE_TIMEOUT: (_PROPOSE,), FORGE_STUCK: (_PROPOSE,),   # before the agent's turn
    TURN_CAP: (_SERVE,),
    EVAL_BROKEN: (_MEASURE,), EVAL_WRONG_NAME: (_MEASURE,), ACCURACY_UNMEASURED: (_MEASURE,),
    START_FAILED: (_SERVE,),
    SERVER_LOST: (_MEASURE,), BENCH_FAILED: (_MEASURE,),
    EVAL_UNREACHABLE: (_MEASURE,), EVAL_TIMEOUT: (_MEASURE,),
    JUDGED: (_JUDGE,),
    INCONCLUSIVE: (_JUDGE,),
}
#: The candidate's server after a serving symptom, asked for one token: it answers, it does not, it was not asked
#: (a failure the probe is not run for yet), or there is none to ask (it never started).
ANSWERS, SILENT, UNASKED, NO_SERVER = "answers", "silent", "unasked", "n/a"
LIVENESS = (ANSWERS, SILENT, UNASKED, NO_SERVER)
CONTROLS = (_NO_CONTROL, "pass", "fail", "unavailable")
#: The symptoms seen before any candidate is committed.
BEFORE_COMMIT = _PROPOSE


@dataclass(frozen=True)
class Obs:
    """What the harness knows when an iteration stops: where, what, and the evidence the attribution reads."""

    phase: str
    symptom: str
    candidate: bool = True       # a candidate was committed (False in the agent's turn)
    liveness: str = NO_SERVER    # after a serving symptom: does the candidate's server answer one token?
    clean_ever: bool = True      # this node has served cleanly in this session
    clean_gap: int = 0           # serving faults on this node since its last clean serve
    base_unstable: bool = False  # the kept tree's own serves show this failure
    control: str = _NO_CONTROL        # the kept tree served again for this fault: not run, passed, failed, unavailable
    judgement: str | None = None  # the gate's verdict (KEEP or REVERT) when the symptom is JUDGED


@dataclass(frozen=True)
class Outcome:
    verdict: str                 # KEEP | REVERT | NOT_MEASURED | NO_CANDIDATE
    cause: str                   # the symptom, refined
    by: str                      # whose fault, one of BY
    streak: str                  # PLUS | RESET | HOLD on the unmeasured streak
    revisit: bool = False        # the candidate goes to the revisit queue
    stop: bool = False           # nothing can be measured until a person acts: the run ends now
    clean: bool = False          # this iteration is a clean serve of the node
    fault: bool = False          # a serving fault on the node
    alarm: bool = False          # the kept tree failed a control: REVERTs since the last clean serve are suspect
    #: Where the iteration stopped (``Obs.phase``), set by ``classify``: what ``step`` reads. No part of what an
    #: outcome is, so two outcomes that differ only here are equal.
    phase: str = field(default="", compare=False)


#: ``classify``'s answer when only a control (the kept tree served again) can decide.
NEEDS_CONTROL = "NEEDS_CONTROL"


def valid(o: Obs) -> bool:
    """The observations the machine can produce: the symptom where it can be seen, and evidence consistent with it."""
    if o.symptom not in SYMPTOMS or o.phase not in WHERE[o.symptom]:
        return False
    if o.liveness not in LIVENESS or o.control not in CONTROLS:
        return False
    if o.candidate == (o.phase == BEFORE_COMMIT):
        return False                                  # a candidate exists exactly from the commit on
    if (o.symptom == JUDGED) != (o.judgement in (KEEP, REVERT)):
        return False
    serving = o.symptom in SERVING
    if not serving and (o.liveness != NO_SERVER or o.control != _NO_CONTROL or o.base_unstable):
        return False                                  # liveness, controls and stability are read for serving faults
    if o.symptom == START_FAILED and o.liveness != NO_SERVER:
        return False                                  # no server came up to ask
    if serving and o.symptom != START_FAILED and o.liveness == NO_SERVER:
        return False                                  # it was healthy this iteration, so there is one to ask
    if o.clean_gap and not o.clean_ever:
        return False
    return 0 <= o.clean_gap <= 3


def classify(o: Obs) -> Outcome | str:
    """The outcome of an iteration that stopped at ``o``; NEEDS_CONTROL when a control must be run first.
    ValueError for an observation the machine cannot produce: a programming error, never a verdict."""
    out = _classified(o)
    return replace(out, phase=o.phase) if isinstance(out, Outcome) else out


def _classified(o: Obs) -> Outcome | str:
    if not valid(o):
        raise ValueError(f"not an observation the iteration machine produces: {o}")
    s = o.symptom
    # Each family answers for its own symptoms and says None for any other; they are asked in the order the
    # symptoms were always tested in (`INSTRUMENT_MOVED` before `IDENTITY`, which names it too).
    for family in (_before_the_agent, _forge_left_nothing, _agents_turn, _not_this_candidates):
        found = family(o, s)
        if found is not None:
            return found
    if s in SERVING:
        return _serving(o)
    if o.judgement == KEEP:
        return Outcome(KEEP, s, NOBODY, RESET, clean=True)
    return Outcome(REVERT, s, CHANGE, RESET, clean=True)


def _before_the_agent(o: Obs, s: str) -> Outcome | None:
    """What ended the iteration from outside its work: a stop, a death, Arbor's own code, the node."""
    # A deliberate stop: nothing was learned, about the change or about the harness.
    if s in OUTSIDE_STOPS:
        return _nothing(o, s, OUTSIDE, HOLD)
    # A death no handler saw, or Arbor's own code raising: nothing about the change, but three in a row say the run
    # cannot measure.
    if s == INTERRUPTED:
        return _nothing(o, s, OUTSIDE, PLUS)
    if s == HARNESS_ERROR:
        return _nothing(o, s, HARNESS, PLUS)
    # The node's temporary directory cannot be written (a preempted job's /tmp loses its source before the job's
    # grace ends): no agent turn can start there, in this iteration or the next. The node's doing, not the agent's,
    # and no later iteration can be measured there, so the run ends at this one and goes on on another node.
    if s == NODE_TMP:
        return Outcome(NOT_MEASURED if o.candidate else NO_CANDIDATE, s, ENVIRONMENT, HOLD,
                       revisit=bool(o.candidate), stop=True)
    return None


def _forge_left_nothing(o: Obs, s: str) -> Outcome | None:
    """A kernel lane's forge that failed, ran past its bound, or does not act on its stop."""
    # A kernel lane's forge left nothing to judge: it failed, or ran past its bound and was stopped. Nothing is
    # known of the stage, which has no attempt, and the agent's turn did not run. The tool's, which the harness
    # runs: it counts as the harness's faults do. What keeps a forge that fails every time from ending a campaign,
    # or from being run for its whole life, is the lane's: after two for one item the agent does that stage itself
    # (arbor/stages/ ``forge_item``).
    if s in (FORGE_FAILED, FORGE_TIMEOUT):
        return _nothing(o, s, HARNESS, PLUS)
    # The forge does not act on its stop and keeps its card. As for a server: nothing harder is sent, nothing more
    # can be measured beside it, and the run ends for a person to clear it.
    if s == FORGE_STUCK:
        return Outcome(NOT_MEASURED if o.candidate else NO_CANDIDATE, s, UNDETERMINED, HOLD,
                       revisit=bool(o.candidate), stop=True)
    return None


def _agents_turn(o: Obs, s: str) -> Outcome | None:
    """What the agent's turn came to before any server: it could not run, left a skill unused, changed nothing,
    learned without a change, or met a hard rule."""
    # The agent could not run its turn.
    if s in AGENT_FAULTS:
        return _nothing(o, s, AGENT, PLUS)
    # The agent ran its turn and left an owed skill unused: what it proposed is not taken, and it counts as its faults
    # do, so three in a row end the run.
    if s == SKILL_UNPAID:
        return _nothing(o, s, AGENT, PLUS)
    # The agent ran and changed nothing, or nothing the server runs: no candidate to measure, a null for the pace.
    if s in (NO_CHANGE, NO_SERVED_CHANGE):
        return Outcome(NO_CANDIDATE, s, NOBODY, RESET)
    # A LEARN's finding with no change: kept, as a probe is.
    if s == LEARNED:
        return Outcome(KEEP, s, NOBODY, RESET)
    # A hard rule refused the candidate.
    if s == RULE:
        return Outcome(REVERT, s, CHANGE, RESET)
    return None


def _not_this_candidates(o: Obs, s: str) -> Outcome | None:
    """A candidate whose reading would not be its own, or that could not be read: the instrument, the node, the
    server, the bench or the change's build stood in the way."""
    # A pinned validator moved, and stays moved: every later iteration would fail the same way. The run ends at this
    # one, for a person to restore the file or pin it again.
    if s == INSTRUMENT_MOVED:
        return Outcome(NOT_MEASURED, s, HARNESS, HOLD, revisit=True, stop=True)
    # The number would not be this candidate's.
    if s in IDENTITY:
        return Outcome(NOT_MEASURED, s, HARNESS, PLUS, revisit=True)
    # A server Arbor started does not act on its stop and keeps the cards. Arbor never kills one harder (a kill skips
    # the server's cleanup, and the cards' memory can stay held after it exits), so nothing more can be served: the
    # run ends for a person to clear it.
    # Whether the change or the node hung it is not known.
    if s == SERVER_STUCK:
        return Outcome(NOT_MEASURED, s, UNDETERMINED, HOLD, revisit=True, stop=True)
    # Short of its bar, on a reading too close to the kept tree's to say the change does not help. The tree goes
    # back, as after any REVERT, but nothing is learned against the change: one more sample decides, at the revisit.
    if s == INCONCLUSIVE:
        return Outcome(REVERT, s, NOBODY, RESET, revisit=True, clean=True)
    # The campaign's own work ran beside the bench: the reading says nothing about the change. The agent's doing
    # (its turn started it, or left it running), so it counts as its faults do and three in a row end the run.
    if s == BENCH_SHARED:
        return Outcome(NOT_MEASURED, s, AGENT, PLUS, revisit=True)
    # The change was never built: nothing of it ran, so there is nothing to measure. The agent's doing. It is
    # measured at its revisit, where the package's libraries are removed first so that it is built.
    if s == CHANGE_UNBUILT:
        return Outcome(NOT_MEASURED, s, AGENT, PLUS, revisit=True)
    # The turn left content where no commit can hold it: a submodule of an editable tree. Nothing is committed or
    # benched. The content stays in the tree, since the harness holds nothing to put back, and every later server
    # would load it and credit it to whatever was measured next. So, as when a tree cannot be put back, the run ends
    # at this iteration, until a person has put the submodule back. Whose doing is not known: the look is taken
    # after the proposing turn only, so what that turn left and what a server's build or another turn left since the
    # last look are found together. It can say the agent once a look before the turn tells them apart.
    if s == CHANGE_UNCARRIED:
        return Outcome(NOT_MEASURED if o.candidate else NO_CANDIDATE, s, UNDETERMINED, HOLD, stop=True)
    # Another process holds the node.
    if s == NODE_BUSY:
        return Outcome(NOT_MEASURED, s, ENVIRONMENT, PLUS, revisit=True)
    # The server turn ran out of time: nothing is known of the candidate.
    if s == TURN_CAP:
        return Outcome(NOT_MEASURED, s, HARNESS, PLUS, revisit=True)
    # The check failed while the server answers: the instrument, not the change.
    if s in INSTRUMENT:
        return Outcome(NOT_MEASURED, s, HARNESS, PLUS, revisit=True, clean=True)
    return None


def _nothing(o: Obs, cause: str, by: str, streak: str) -> Outcome:
    """No evidence about the candidate: NOT_MEASURED when there is one (it is revisited), else NO_CANDIDATE."""
    if o.candidate:
        return Outcome(NOT_MEASURED, cause, by, streak, revisit=True)
    return Outcome(NO_CANDIDATE, cause, by, streak)


def _serving(o: Obs) -> Outcome | str:
    """The candidate's server failed to start, or something failed while serving it (the module's docstring)."""
    if o.symptom != START_FAILED and o.liveness in (ANSWERS, UNASKED):
        return Outcome(NOT_MEASURED, f"{o.symptom}+{o.liveness}", HARNESS, PLUS, revisit=True,
                       clean=o.liveness == ANSWERS)
    if o.base_unstable:
        return Outcome(NOT_MEASURED, "base_unstable", ENVIRONMENT, PLUS, revisit=True, fault=True)
    if o.control == "pass":
        return Outcome(REVERT, "broke", CHANGE, RESET, fault=True)
    if o.control == "fail":
        return Outcome(NOT_MEASURED, "environment", ENVIRONMENT, PLUS, revisit=True, fault=True, alarm=True)
    if o.control == "unavailable":
        return Outcome(NOT_MEASURED, "undetermined", UNDETERMINED, PLUS, revisit=True, fault=True)
    if o.clean_ever and o.clean_gap == 0:
        return Outcome(REVERT, "broke", CHANGE, RESET, fault=True)
    return NEEDS_CONTROL


def booked(out: Outcome) -> str:
    """How the counters take ``out``, and which legacy ``decision`` its row keeps: KEEP, REVERT or NOT_MEASURED. An
    outcome's own verdict, except NO_CANDIDATE, which the row says and the counters do not know: the agent's own
    empty turn, and a commit that changes nothing served, count as a REVERT does (a null for the pace), and an
    iteration that produced no candidate for any other reason as a NOT MEASURED one (the unmeasured streak alone)."""
    if out.verdict != NO_CANDIDATE:
        return out.verdict
    return REVERT if out.cause in (NO_CHANGE, NO_SERVED_CHANGE) else NOT_MEASURED


def step(out: Outcome) -> int | None:
    """How far the iteration got, for the unmeasured streak: an index into ``PHASES``. None for an outcome that
    holds the streak, and for one whose phase is not known (it was not ``classify``'s).

    - **An outcome that raises the streak:** the step that failed.
    - **One that starts it again:** the step the iteration stopped in, which it got through. When that step is
      what failed and the change is to blame (a serve the change broke), the step before it.

    The streak starts again only from an iteration that got at least as far as the furthest step that failed in
    it (arbor/state.py ``_streak_starts_again``)."""
    if out.streak == HOLD or out.phase not in PHASES:
        return None
    at = PHASES.index(out.phase)
    return at if out.streak == PLUS or not out.fault else at - 1


def causes() -> tuple[str, ...]:
    """Every ``cause`` an outcome can carry, so every one a row or an exit record can: a symptom as it is, or refined
    by what the attribution read (``broke``, ``bench_failed+answers``, ``base_unstable``). Not ``SYMPTOMS``: a serving
    fault is never a cause by its own name."""
    found = {out.cause for out in map(classify, observations()) if out != NEEDS_CONTROL}
    return tuple(sorted(found))


def observations() -> list[Obs]:
    """Every observation the machine can produce (``valid``), for the checks that hold ``classify`` to its rules."""
    from itertools import product
    found = []
    for symptom in SYMPTOMS:
        for phase in WHERE[symptom]:
            serving = symptom in SERVING
            for liveness, control, unstable, (ever, gap), judgement in product(
                    LIVENESS if serving else (NO_SERVER,), CONTROLS if serving else (_NO_CONTROL,),
                    (False, True) if serving else (False,), ((True, 0), (True, 1), (True, 3), (False, 0)),
                    (KEEP, REVERT) if symptom == JUDGED else (None,)):
                o = Obs(phase, symptom, phase != BEFORE_COMMIT, liveness, ever, gap, unstable, control, judgement)
                if valid(o):
                    found.append(o)
    return found
