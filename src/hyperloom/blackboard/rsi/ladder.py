# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""How a new playbook is judged: on the scheduling replay of the archive, and on the sessions that played it.

Authoring holds a new playbook to the scheduling replay of :mod:`rsi.replay` (:func:`r1_reading`), no LLM and no GPU:
a change to a number the replay plays (:data:`~hyperloom.blackboard.rsi.replay.REPLAYED_NUMBERS`) is read beside the
champion across the archived sessions both ways beyond the data, :data:`MIN_REPLAYED_SESSIONS` of them at least,
since the interval is bootstrapped over sessions.

R3, :func:`r3`, reads the challenger sessions, each recorded at CLOSE as a :class:`Trial` with its task
(:func:`session_task`) and its decision measures (:func:`session_measures`), and paired with the champion's session of
its task that started nearest it (:func:`pairs`): the run entry runs the two side by side. A playbook is crowned once
at least :data:`MIN_TRIALS` pairs beat the champion's sessions on the measure it named, on average, by more than the
noise band, while their gain per GPU hour stays within the band; it is retired once :data:`MAX_TRIALS` of its sessions
have not. The noise band of a measure is its spread within a task over the champion's sessions of the pairs' tasks
(:func:`noise_band`), the repeats the run entry runs to measure it: until there are :data:`MIN_TRIALS` of one task,
nothing is crowned. A challenger session that broke the safety envelope played the champion from then on: it pairs
with nothing, and once its playbook is crowned no pair, noise band or measure reads it as a session of the champion.

At every CLOSE the replay reruns over the archive with the session's tree in it, against the champion
(:func:`replay_standing`), and says which of its conclusions moved since the last CLOSE (:func:`moved`). No session is
spent on a playbook that cannot win: CLOSE retires one the latest standing reads worse both ways beyond the data, which
takes :data:`MIN_REPLAYED_SESSIONS` archived sessions at least, or one aiming at a measure the champion's sessions of
the task never varied in (:func:`measured`), which R3 could never read; authoring holds a new one to the same two tests
(:func:`r1_reading`).
"""

from __future__ import annotations

import dataclasses
import math
import statistics
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from hyperloom.common.agentx_objective import AgentXObjective
from hyperloom_common.kb_store import MODEL_LABEL as MODEL
from hyperloom.contracts.blackboard.vocab import LineageKind
from hyperloom.blackboard.rsi.archive import SearchTree, session_record_path
from hyperloom.blackboard.rsi.history import first_commit_minutes
from hyperloom.blackboard.rsi.lessons import publish_record, published_records
from hyperloom.blackboard.rsi.playbook import (
    Crowned,
    Playbook,
    PlaybookNumbers,
    PlaybookPool,
    PlaybookRule,
    Retired,
    changes,
)
from hyperloom.blackboard.rsi.replay import (
    OPTIMISTIC,
    PESSIMISTIC,
    REPLAYED_NUMBERS,
    PolicyRow,
    SchedulingComparison,
    compare_both_ways,
    variants,
)
from hyperloom.blackboard.rsi.similarity import (
    AGENTX,
    OBJECTIVE,
    WORKLOAD,
    agentx_objective,
    model_name,
    prompt_dataset_of,
    workload_kind,
)
from hyperloom.blackboard.rsi.stops import StopAudit

#: Asks the LLM with a system prompt and a prompt, and returns its answer.
Complete = Callable[[str, str], Awaitable[str]]
TRIAL_FORMAT = "multibranch.scheduling-playbook-trial"
#: Each decision measure, and whether more of it is better (1) or less (-1).
DIRECTION: Mapping[str, int] = {
    "early_stops": -1,
    "probation_commits": -1,
    "stop_value": 1,
    "first_commit_minutes": -1,
    "opened_committed": 1,
}
#: The whole-session measure every trial must not lose on.
GAIN_PER_GPU_HOUR = "gain_per_gpu_hour"
MIN_TRIALS = 3
MAX_TRIALS = 6
#: How far apart a challenger session and the champion's session it pairs with may start: the two run side by side.
PAIR_SECONDS = 48 * 3600.0
#: The labels and sizes of one task beside its workload's kind: the model, the GPU, the framework and its version,
#: which the image fixes, the precision, the parallelism, the concurrency and the sequence lengths.
TASK_LABELS = (MODEL, "gpu", "framework", "framework_version", "precision")
TASK_SIZES = ("tp", "conc", "isl", "osl")
#: How many runs a session gets when CLOSE reruns the scheduling replay, fewer than a study's so CLOSE stays short.
CLOSE_REPLAY_RUNS = 50
#: The fewest archived sessions R1 and a standing read the replay's interval over, as many as R3 pairs: it is
#: bootstrapped over sessions, so over one its ends are that session's mean, and over two its low end is the smaller of
#: their means.
MIN_REPLAYED_SESSIONS = MIN_TRIALS
STANDING_FORMAT = "multibranch.scheduling-replay-standing"
BETTER = "better"
WORSE = "worse"
UNCLEAR = "unclear"
_TRIALS = "trials"
_REPLAYS = "replays"
_MINUTE = 60.0


@dataclass(frozen=True)
class Rung:
    """What one rung said of a playbook: ``passed``, or why not; ``skipped`` when it cannot judge that playbook."""

    rung: str
    passed: bool
    reason: str
    skipped: bool = False


def _beside(
    candidate: Playbook, champion: Playbook, trees: Sequence[SearchTree], runs: int
) -> tuple[PolicyRow, PolicyRow]:
    """``candidate``'s row of the scheduling replay of ``trees`` beside ``champion``, with ``h(k)`` optimistic beyond
    the data, then pessimistic."""

    pair = {champion.label: champion, candidate.label: candidate}
    found = compare_both_ways(trees, pair, runs, champion.label)
    held, dropped = (next(row for row in comparison.rows if row.label == candidate.label) for comparison in found)
    return held, dropped


@dataclass(frozen=True)
class Trial:
    """One session under ``played``, with ``champion`` the champion it played beside: the ``task`` it ran
    (:func:`session_task`), when it started, whether it ``fell_back`` to the champion on a breach of the safety
    envelope, and its decision measures and gain per GPU hour; a measure is missing where the session gave it nothing
    to count."""

    session_id: str
    played: str
    champion: str
    task: str = ""
    started_at: float | None = None
    fell_back: bool = False
    measures: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class Pair:
    """A challenger session and the champion's session of its task it is read against."""

    challenger: Trial
    champion: Trial

    def difference(self, measure: str) -> float | None:
        """How much better the challenger did on ``measure``, by :data:`DIRECTION` (more gain per GPU hour is
        better); ``None`` when either session did not measure it."""

        ours, theirs = self.challenger.measures.get(measure), self.champion.measures.get(measure)
        if ours is None or theirs is None:
            return None
        return DIRECTION.get(measure, 1) * (ours - theirs)


def session_task(tree: SearchTree) -> str:
    """The task ``tree`` ran, as one key: its workload's kind, an AgentX one's objective, its :data:`TASK_LABELS` and
    :data:`TASK_SIZES`, its budget and the prompt dataset it sent, if any. Two sessions pair only when their keys are
    one: gains on different objectives measure different metrics, and gains on different prompts different requests."""

    labels, sizes = tree.task.labels, tree.task.sizes
    kind = workload_kind(tree.task)
    objective = [f"{OBJECTIVE}={agentx_objective(tree.task).value}"] if kind == AGENTX else []
    named = [
        f"{key}={model_name(labels[key]) if key == MODEL else labels[key].lower()}"
        for key in TASK_LABELS
        if key in labels
    ]
    sized = [f"{key}={sizes[key]:g}" for key in TASK_SIZES if key in sizes]
    dataset = [f"dataset={prompt_dataset_of(tree.task)}"] if prompt_dataset_of(tree.task) else []
    budget = f"budget={tree.budget_seconds / _MINUTE:g}m"
    return " ".join([f"{WORKLOAD}={kind}", *objective, *named, *sized, budget, *dataset])


def session_measures(tree: SearchTree, audit: StopAudit) -> dict[str, float]:
    """The decision measures of ``tree``: its judge's early stops, the share of its probations that committed, what
    its stops were worth, a new branch's median minutes to its first commit, the share of new branches that
    committed, and its best gain per GPU hour."""

    opened = [branch for branch in tree.branches if branch.steered and branch.origin is not LineageKind.ROOT]
    firsts = [minutes for minutes in map(first_commit_minutes, opened) if minutes is not None]
    gpu_hours = sum(branch.gpu_seconds for branch in tree.branches if branch.steered) / 3600.0
    found: dict[str, float] = {"early_stops": float(audit.early_stops)}
    if audit.probations:
        found["probation_commits"] = sum(1 for item in audit.probations if item.committed) / len(audit.probations)
    if audit.stop_value is not None:
        found["stop_value"] = audit.stop_value
    if firsts:
        found["first_commit_minutes"] = statistics.median(firsts)
    if opened:
        found["opened_committed"] = len(firsts) / len(opened)
    if gpu_hours > 0:
        found[GAIN_PER_GPU_HOUR] = tree.final_gain_pct / gpu_hours
    return found


def _keep(folder: Path, session_id: str, fmt: str, record: object) -> bool:
    return publish_record(session_record_path(folder, session_id), fmt, record)


def record_trial(pool: PlaybookPool, trial: Trial) -> bool:
    """Keep ``trial`` beside the pool's playbooks, once a session; ``False`` when it was kept already."""

    return _keep(pool.root / _TRIALS, trial.session_id, TRIAL_FORMAT, trial)


def _with_objective(task: str) -> str:
    kind, _, rest = task.partition(" ")
    if kind != f"{WORKLOAD}={AGENTX}" or rest.startswith(f"{OBJECTIVE}="):
        return task
    return " ".join([kind, f"{OBJECTIVE}={AgentXObjective.P50_INTERACTIVITY.value}", rest])


def trials(pool: PlaybookPool) -> tuple[Trial, ...]:
    """The trials kept beside ``pool``. An AgentX trial kept before sessions chose an objective has none in its task
    and was graded on P50 interactivity, so it is read as one."""

    return tuple(
        dataclasses.replace(item, task=_with_objective(item.task))
        for item in published_records(pool.root / _TRIALS, Trial, TRIAL_FORMAT, "trial")
    )


def pairs(candidate: str, champion: str, kept: Sequence[Trial]) -> tuple[Pair, ...]:
    """Each session that played ``candidate`` against ``champion`` and kept to it, beside the session that kept to
    ``champion`` on its task and started nearest it, within :data:`PAIR_SECONDS`; a champion session pairs once at
    most, and the challenger sessions take theirs in the order they started."""

    started = {trial.session_id: trial.started_at for trial in kept if trial.started_at is not None}

    def gap(first: Trial, second: Trial) -> float:
        return abs(started[first.session_id] - started[second.session_id])

    mine = [
        trial
        for trial in kept
        if trial.session_id in started
        and trial.played == candidate
        and trial.champion == champion
        and not trial.fell_back
    ]
    free = [trial for trial in kept if trial.session_id in started and trial.played == champion and not trial.fell_back]
    found = []
    for trial in sorted(mine, key=lambda item: started[item.session_id]):
        near = [item for item in free if item.task == trial.task and gap(item, trial) <= PAIR_SECONDS]
        if near:
            partner = min(near, key=lambda item: gap(item, trial))
            free.remove(partner)
            found.append(Pair(trial, partner))
    return tuple(found)


def noise_band(sessions: Sequence[Trial], measure: str) -> float | None:
    """The spread of ``measure`` within a task over ``sessions``: the standard deviation pooled over their tasks, so a
    difference between tasks is no noise; ``None`` with less to go on than :data:`MIN_TRIALS` sessions of one task."""

    by_task: dict[str, list[float]] = {}
    for trial in sessions:
        if measure in trial.measures:
            by_task.setdefault(trial.task, []).append(trial.measures[measure])
    groups = [values for values in by_task.values() if len(values) > 1]
    freedom = sum(len(values) - 1 for values in groups)
    if freedom < MIN_TRIALS - 1:
        return None
    return math.sqrt(sum((len(values) - 1) * statistics.variance(values) for values in groups) / freedom)


def _untimed(task: str) -> str:
    return task.rsplit(" budget=", 1)[0]


def measured(kept: Sequence[Trial], champion: str, task: str) -> frozenset[str] | None:
    """The decision measures the sessions that kept to ``champion`` on ``task`` recorded with a spread, one value
    differing from another; ``None`` while fewer than two of them were kept, when nothing can be told yet. The task is
    read without its budget: an older trial carries the time its blackboard spanned instead of the configured budget."""

    alike = [
        trial
        for trial in kept
        if trial.played == champion and not trial.fell_back and _untimed(trial.task) == _untimed(task)
    ]
    if len(alike) < 2:
        return None
    found = set()
    for measure in DIRECTION:
        values = [trial.measures[measure] for trial in alike if measure in trial.measures]
        if len(values) > 1 and max(values) > min(values):
            found.add(measure)
    return frozenset(found)


def _fell(sessions: Sequence[Trial], label: str) -> str:
    count = sum(1 for trial in sessions if trial.played == label and trial.fell_back)
    return f"; {count} of its sessions fell back to the champion" if count else ""


def r3(candidate: Playbook, champion: Playbook, kept: Sequence[Trial]) -> Rung:
    """R3: ``candidate``'s sessions paired with ``champion``'s (:func:`pairs`), on the measure it named and on gain per
    GPU hour, each against its noise band over the sessions that kept to ``champion`` on the pairs' tasks."""

    measure = candidate.measure
    if measure not in DIRECTION:
        return Rung("R3", False, f"{candidate.label} names no decision measure")
    differences = [
        (pair.challenger.task, pair.difference(measure), pair.difference(GAIN_PER_GPU_HOUR))
        for pair in pairs(candidate.label, champion.label, kept)
    ]
    measured = [(task, gain, rate) for task, gain, rate in differences if gain is not None and rate is not None]
    fell = _fell(kept, candidate.label)
    if len(measured) < MIN_TRIALS:
        return Rung("R3", False, f"{len(measured)} of its {MIN_TRIALS} paired sessions so far{fell}", skipped=True)
    tasks = {task for task, _, _ in measured}
    theirs = [trial for trial in kept if trial.played == champion.label and not trial.fell_back and trial.task in tasks]
    band, floor_band = noise_band(theirs, measure), noise_band(theirs, GAIN_PER_GPU_HOUR)
    if band is None or floor_band is None:
        return Rung(
            "R3", False, f"too few repeats of {champion.label} on these tasks to know the noise band", skipped=True
        )
    better = statistics.fmean(gain for _, gain, _ in measured)
    rate = statistics.fmean(rate for _, _, rate in measured)
    passed = better > band and rate >= -floor_band
    said = (
        f"{measure} better by {better:.3g} over {len(measured)} paired sessions, band {band:.3g}; "
        f"gain per GPU hour {rate:+.3g}, band {floor_band:.3g}{fell}"
    )
    return Rung("R3", passed, said)


def _unfit(
    candidate: Playbook, champion: Playbook, standing: ReplayStanding | None, readable: frozenset[str] | None
) -> str:
    """Why ``candidate`` cannot win against ``champion``: ``standing`` reads it worse both ways beyond the data in a
    row that replayed its numbers and rules, or it aims at a measure outside ``readable``; ``""`` when neither is
    known. A row of its label that replayed other numbers or rules, such as a default variant's, says nothing of it."""

    if standing is not None and standing.champion == champion.label:
        row = next((item for item in standing.rows if item.label == candidate.label and item.replays(candidate)), None)
        if row is not None and row.reading == WORSE:
            return (
                f"the scheduling replay at the CLOSE of {standing.session_id} reads it worse both ways: {row.spans()}"
            )
    if readable is not None and candidate.measure not in readable:
        return f"{candidate.measure} does not vary in the {champion.label} sessions of its task, so R3 cannot read it"
    return ""


def settle(pool: PlaybookPool, now: float, task: str = "") -> tuple[str, ...]:
    """Crown the oldest playbook on trial that passes R3, or retire those whose :data:`MAX_TRIALS` sessions did not,
    and those that cannot win (:func:`_unfit`), the measures read on ``task``, the closing session's; what was done, a
    line each."""

    kept, champion, done = trials(pool), pool.champion(), []
    latest = standings(pool)[-1] if standings(pool) else None
    readable = measured(kept, champion.label, task) if task else None
    for candidate in pool.on_trial():
        unfit = _unfit(candidate, champion, latest, readable)
        if unfit:
            pool.retire(Retired(candidate.label, now, unfit))
            done.append(f"retired {candidate.label}: {unfit}")
            continue
        verdict = r3(candidate, champion, kept)
        played = sum(1 for trial in kept if trial.played == candidate.label)
        if verdict.passed:
            pool.crown(Crowned(candidate.label, now, verdict.reason))
            done.append(f"crowned {candidate.label}: {verdict.reason}")
            break
        if played >= MAX_TRIALS:
            pool.retire(Retired(candidate.label, now, verdict.reason))
            done.append(f"retired {candidate.label}: {verdict.reason}")
    return tuple(done)


def trial_of(tree: SearchTree, audit: StopAudit, played: str, champion: str, *, fell_back: bool = False) -> Trial:
    task, measures = session_task(tree), session_measures(tree, audit)
    return Trial(tree.session_id, played, champion, task, tree.started_at, fell_back, measures)


@dataclass(frozen=True)
class Difference:
    """A playbook's mean paired difference in best gain from the champion, and its interval's ends."""

    mean: float
    low: float
    high: float

    @classmethod
    def of(cls, row: PolicyRow) -> Difference:
        return cls(row.gain_difference, row.difference_low, row.difference_high)


@dataclass(frozen=True)
class StandingRow:
    """One playbook's paired difference from the champion with h(k) optimistic and pessimistic beyond the data, the
    ``numbers`` and ``rules`` it replayed, and how many archived ``sessions`` it was read over; a row kept before rows
    held them has no ``numbers``, and one kept before they held their sessions no ``sessions``."""

    label: str
    optimistic: Difference
    pessimistic: Difference
    numbers: PlaybookNumbers | None = None
    rules: tuple[PlaybookRule, ...] = ()
    sessions: int | None = None

    def replays(self, playbook: Playbook) -> bool:
        """Whether this row replayed ``playbook``'s numbers and rules."""

        return self.numbers is not None and (self.numbers, self.rules) == (playbook.numbers, playbook.rules)

    def replayed_as(self, other: StandingRow) -> bool:
        """Whether this row and ``other`` replayed the same numbers and rules."""

        return (self.numbers, self.rules) == (other.numbers, other.rules)

    @property
    def reading(self) -> str:
        """:data:`BETTER` when both intervals sit above 0, :data:`WORSE` when both sit below, :data:`UNCLEAR`
        otherwise, and whenever they were read over fewer than :data:`MIN_REPLAYED_SESSIONS` sessions; a row without
        its ``sessions`` reads on its intervals alone."""

        if self.sessions is not None and self.sessions < MIN_REPLAYED_SESSIONS:
            return UNCLEAR
        if self.optimistic.low > 0 and self.pessimistic.low > 0:
            return BETTER
        if self.optimistic.high < 0 and self.pessimistic.high < 0:
            return WORSE
        return UNCLEAR

    def spans(self) -> str:
        """Its two paired differences, each with its interval, in points of best gain."""

        return "; ".join(
            f"{beyond} {found.mean:+.2f} ({found.low:+.2f} to {found.high:+.2f})"
            for beyond, found in ((OPTIMISTIC, self.optimistic), (PESSIMISTIC, self.pessimistic))
        )


@dataclass(frozen=True)
class ReplayStanding:
    """What the scheduling replay said at the CLOSE of ``session_id``, at ``at``: each playbook against ``champion``
    over the ``sessions`` archived then, ``runs`` runs each."""

    session_id: str
    at: float
    champion: str
    sessions: int
    runs: int
    rows: tuple[StandingRow, ...] = ()

    def readings(self) -> dict[str, str]:
        return {row.label: row.reading for row in self.rows}


def _standing_row(
    label: str, held: PolicyRow, dropped: PolicyRow, playbook: Playbook | None, sessions: int
) -> StandingRow:
    """``label``'s row of the standing over ``sessions`` archived sessions, with the numbers and rules it replayed when
    a playbook is behind it; the archived sessions' own row has none."""

    numbers, rules = (playbook.numbers, playbook.rules) if playbook is not None else (None, ())
    return StandingRow(label, Difference.of(held), Difference.of(dropped), numbers, rules, sessions)


def replay_standing(
    trees: Sequence[SearchTree], pool: PlaybookPool, *, session_id: str, at: float
) -> tuple[ReplayStanding, tuple[SchedulingComparison, ...]]:
    """The scheduling replay of ``trees`` against ``pool``'s champion, both ways beyond the data: the default variants
    (H0 and the old rule among them) and the playbooks on trial. The standing it comes to, and the comparisons."""

    champion = pool.champion()
    playbooks = {**variants(), **{playbook.label: playbook for playbook in pool.on_trial()}, champion.label: champion}
    found = compare_both_ways(trees, playbooks, CLOSE_REPLAY_RUNS, champion.label)
    held, dropped = ({row.label: row for row in comparison.rows} for comparison in found)
    rows = tuple(
        _standing_row(label, row, dropped[label], playbooks.get(label), len(trees))
        for label, row in held.items()
        if label != champion.label
    )
    return ReplayStanding(session_id, at, champion.label, len(trees), CLOSE_REPLAY_RUNS, rows), found


def r1_reading(candidate: Playbook, champion: Playbook, trees: Sequence[SearchTree]) -> StandingRow | None:
    """R1 as CLOSE reads a new playbook: ``candidate`` beside ``champion`` in the scheduling replay of ``trees``, both
    ways beyond the data, :data:`UNCLEAR` over fewer than :data:`MIN_REPLAYED_SESSIONS` of them; ``None`` for a change
    the replay does not play, or without a tree to replay."""

    changed = changes(champion, candidate)
    if not trees or not changed or any(name not in REPLAYED_NUMBERS for name in changed):
        return None
    held, dropped = _beside(candidate, champion, trees, CLOSE_REPLAY_RUNS)
    return _standing_row(candidate.label, held, dropped, candidate, len(trees))


def record_standing(pool: PlaybookPool, standing: ReplayStanding) -> bool:
    """Keep ``standing`` beside the pool's playbooks, once a session; ``False`` when it was kept already."""

    return _keep(pool.root / _REPLAYS, standing.session_id, STANDING_FORMAT, standing)


def standings(pool: PlaybookPool) -> tuple[ReplayStanding, ...]:
    """The standings kept beside ``pool``, the earliest first."""

    kept = published_records(pool.root / _REPLAYS, ReplayStanding, STANDING_FORMAT, "replay standing")
    return tuple(sorted(kept, key=lambda item: item.at))


def moved(previous: ReplayStanding | None, current: ReplayStanding) -> tuple[str, ...]:
    """The readings of ``current`` that moved since ``previous`` against the same champion, a line each; a label
    whose row replayed other numbers or rules in ``previous`` has no earlier reading to move from."""

    if previous is None or previous.champion != current.champion:
        return ()
    before = {row.label: row for row in previous.rows}
    return tuple(
        f"{row.label}: {before[row.label].reading} -> {row.reading}"
        for row in current.rows
        if row.label in before and before[row.label].replayed_as(row) and before[row.label].reading != row.reading
    )


def standing_report(
    standing: ReplayStanding, comparisons: Sequence[SchedulingComparison], previous: ReplayStanding | None
) -> str:
    """The rerun as CLOSE writes it: what replays better and worse than the champion both ways beyond the data, what
    moved since ``previous``, and the comparisons."""

    readings = standing.readings()
    lines = [
        f"Scheduling replay at the CLOSE of {standing.session_id}, over {standing.sessions} archived sessions, "
        f"{standing.runs} runs each, against the champion {standing.champion}:",
        "",
        *(
            f"- {reading} both ways: {', '.join(label for label, found in readings.items() if found == reading) or 'none'}"
            for reading in (BETTER, WORSE, UNCLEAR)
        ),
        "",
    ]
    if previous is None or previous.champion != standing.champion:
        lines.append(f"No earlier CLOSE read the replay against {standing.champion}.")
    else:
        shifted = moved(previous, standing)
        lines.append(f"Since the CLOSE of {previous.session_id}: {'; '.join(shifted) or 'no reading moved'}.")
    return "\n".join([*lines, *(f"\n{comparison.render()}" for comparison in comparisons)])


__all__ = [
    "BETTER",
    "CLOSE_REPLAY_RUNS",
    "DIRECTION",
    "GAIN_PER_GPU_HOUR",
    "MAX_TRIALS",
    "MIN_REPLAYED_SESSIONS",
    "MIN_TRIALS",
    "PAIR_SECONDS",
    "STANDING_FORMAT",
    "TASK_LABELS",
    "TASK_SIZES",
    "TRIAL_FORMAT",
    "UNCLEAR",
    "WORSE",
    "Complete",
    "Difference",
    "Pair",
    "ReplayStanding",
    "Rung",
    "StandingRow",
    "Trial",
    "measured",
    "moved",
    "noise_band",
    "pairs",
    "r1_reading",
    "r3",
    "record_standing",
    "record_trial",
    "replay_standing",
    "session_measures",
    "session_task",
    "settle",
    "standing_report",
    "standings",
    "trial_of",
    "trials",
]
