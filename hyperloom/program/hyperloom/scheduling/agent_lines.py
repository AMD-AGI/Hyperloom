# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Which branches each component agent's work went through, kept by a session for the runs that take it up.

A session taken up again opens new agent branches, and asks its peers first what each component agent goes on
with (:mod:`hyperloom.specialist.warm_start`). The question names, for each agent, the branches its work went
through, the newest first. The roster does not say which agent a branch was opened for, so the session records it
as it opens them, in a file of its own under its agent plans (:data:`OPENINGS`):

- **where the lines start,** the boundary of what a later run may use. A new round (:func:`begin_round`) and a change
  to the map or the dossier the user gave (:func:`begin_map`) start new lines, and nothing else does. Earlier
  openings stay in the journal; the roster counts branches across all rounds.
- **the agents' branches,** which EXPLORE opens at its start, one for each agent in the order it is given them:
  the record says how many agents' branches the roster held before, and which of the session's agents each is
  for, by the agent's index (:func:`note_agents`). The branches the roster got after that, in its own order, are
  those agents', up to the next record: a branch the roster refused is the last of its batch, since EXPLORE
  stops opening at the first refusal;
- **a mapping branch's shares,** which the fork desk admits by name: the record says the branch and its place
  (:func:`note_share`), and the plan the split wrote for that place, which the run that takes the session up
  gives to an agent whose share never started (:func:`first_shares`).

A place is a component agent's position among the session's component agents, in the agents' order. Which of the
session's agents are component agents is not asked when a branch opens, which would fetch their sources: the run
that takes the session up knows it, and says so when it reads the lines (:func:`lines`). Nothing is guessed from
the order of branches alone, so two agents never go on from one branch's work.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from hyperloom_common.shared_storage import make_shared_dirs, write_shared_text
from hyperloom.scheduling.made_map import WARM_DIR
from hyperloom.scheduling.review import digests
from hyperloom.scheduling.roster import BranchEntry, BranchOrigin

#: The record, in the session's :data:`WARM_DIR`, where a warm start writes its plans too: one JSON line an opening.
OPENINGS = "openings.jsonl"
_UTF8 = "utf-8"
_BEFORE, _AGENTS, _BRANCH, _PLACE = "before", "agents", "branch", "place"
_PLAN, _GIVEN = "plan", "given"


def given_files(directions: str, dossier: str) -> dict[str, str]:
    """What the user gave the agents, the map ``directions`` and the ``dossier`` with it, as a review compares them
    (:func:`~hyperloom.scheduling.review.digests`); empty when no map was given."""

    return digests(Path(directions), Path(dossier) if dossier else None) if directions else {}


def begin_round(directory: Path) -> None:
    """Start new lines for a round of the session; the first round has none before it."""

    if (directory / OPENINGS).is_file():
        _append(directory, {_GIVEN: {}})


def begin_map(directory: Path, given: Mapping[str, str]) -> None:
    """Start new lines when the agents open on other files than the current lines did; the lines go on otherwise,
    also when every agent opens as at the session's start."""

    if not same_given(directory, given):
        _append(directory, {_GIVEN: dict(given)})


def same_given(directory: Path, given: Mapping[str, str]) -> bool:
    """Whether the files the user gave (:func:`given_files`) are what the current lines started from."""

    current = _current(directory)
    return (current[0].get(_GIVEN, {}) if current else {}) == given


def _current(directory: Path) -> list[dict]:
    """The latest start of the lines and the openings recorded since."""

    rows = _read(directory)
    for index in reversed(range(len(rows))):
        if _GIVEN in rows[index]:
            return rows[index:]
    return rows


def agents_before(entries: Sequence[BranchEntry]) -> int:
    """How many agents' branches the roster ``entries`` hold, for :func:`note_agents`."""
    return sum(1 for entry in entries if entry.origin is BranchOrigin.AGENT)


def note_agents(directory: Path, before: int, agents: Sequence[int]) -> None:
    """Record that EXPLORE is about to open one agent's branch for each of ``agents``, in that order, the roster
    holding ``before`` agents' branches already. An agent is named by its index among the session's agents.
    Nothing is recorded for an opening of no agent."""

    if agents:
        _append(directory, {_BEFORE: before, _AGENTS: list(agents)})


def note_share(directory: Path, branch: str, place: int, plan: str = "") -> None:
    """Record that the share branch ``branch`` is the component agent ``place``'s, and the ``plan`` the split
    wrote for that place when it wrote one. A share the fork desk refused has no branch (``""``): its plan is
    recorded all the same, and nothing is when it has none. A plan inside the session's agent plans, which hold
    ``directory``, is recorded by its path from there, so the record holds for a session read at another path."""

    row: dict[str, object] = {_BRANCH: branch} if branch else {}
    if plan:
        row[_PLAN] = _from(directory.parent, plan)
    if row:
        _append(directory, {**row, _PLACE: place})


def first_shares(plans_dir: Path, agents: Sequence[str], component: Iterable[int]) -> tuple[str, ...]:
    """Each of ``agents``' plan, for a run that takes up a session whose map a mapping branch made and opens an
    agent as at the session's start. A component agent (``component``: their indexes among the agents) gets the
    plan the last split recorded for its place (:func:`note_share`) when that file is still there, so it opens on
    its own share of the map that was reviewed and maps nothing again. ``""`` for any other agent, for a place
    whose last share was recorded with no plan (a later split that wrote none clears an earlier one's), and for
    a plan that is gone: such an agent maps for itself, as with no record."""

    recorded = _recorded_shares(plans_dir)
    shares = [""] * len(agents)
    for place, agent in enumerate(sorted(component)):
        if recorded.get(place) and agent < len(shares) and (plans_dir / recorded[place]).is_file():
            shares[agent] = str((plans_dir / recorded[place]).absolute())  # absolute, as a split gives a plan
    return tuple(shares)


def handed_out(plans_dir: Path, places: int) -> bool:
    """Whether a mapping branch handed a map out to all of the session's ``places`` component agents, and what the
    split wrote for each is still there: the plan of its place, or none for a map that was not split."""

    recorded = _recorded_shares(plans_dir)
    return places > 0 and all(
        place in recorded and (not recorded[place] or (plans_dir / recorded[place]).is_file())
        for place in range(places)
    )


def _recorded_shares(plans_dir: Path) -> dict[int, str]:
    """The plan last recorded for each place of a share, ``""`` for one recorded with none."""

    recorded: dict[int, str] = {}
    for row in _current(plans_dir / WARM_DIR):
        place, plan = row.get(_PLACE), row.get(_PLAN)
        if isinstance(place, int):  # a share's row: the rows of the agents' own branches name no place
            recorded[place] = plan if isinstance(plan, str) else ""
    return recorded


def _from(home: Path, plan: str) -> str:
    """``plan`` as the record keeps it: by its path from ``home`` when it lies inside, else as it is. The two are
    set side by side as absolute paths, since a split gives absolute plans whatever way the session's folder was
    given."""

    try:
        return Path(plan).absolute().relative_to(home.absolute()).as_posix()
    except ValueError:
        return plan


def lines(directory: Path, entries: Sequence[BranchEntry], component: Sequence[int]) -> list[list[str]]:
    """For each component agent, in their order: the branches its work went through, the newest first, as the
    record in ``directory`` and the roster ``entries`` say. ``component`` names the session's component agents by
    their indexes among its agents, in order; a branch opened for any other agent is in no line, and an agent with
    no branch recorded has an empty line."""

    rows = _current(directory)
    named = {entry.branch: entry for entry in entries}
    theirs = [entry for entry in entries if entry.origin is BranchOrigin.AGENT]
    batches = [row for row in rows if _BEFORE in row]
    places = {agent: place for place, agent in enumerate(component)}
    placed: list[list[BranchEntry]] = [[] for _ in component]
    for index, batch in enumerate(batches):
        start = int(batch[_BEFORE])
        ends = int(batches[index + 1][_BEFORE]) if index + 1 < len(batches) else len(theirs)
        for entry, agent in zip(theirs[start:ends], batch[_AGENTS]):
            if agent in places:
                placed[places[agent]].append(entry)
    for row in rows:
        entry = named.get(str(row.get(_BRANCH)))
        if entry is not None and int(row[_PLACE]) < len(placed):
            placed[int(row[_PLACE])].append(entry)
    return [[entry.branch for entry in sorted(line, key=_opened, reverse=True)] for line in placed]


def _opened(entry: BranchEntry) -> float:
    return entry.opened_at


def _read(directory: Path) -> list[dict]:
    try:
        text = (directory / OPENINGS).read_text(encoding=_UTF8)
    except FileNotFoundError:
        return []
    rows = []
    for line in text.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue  # a line a killed run left half written says nothing
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _append(directory: Path, row: dict) -> None:
    """Add ``row`` to the record, written whole as a file of the session's: a later leg, maybe another account of
    the group, reads it and writes it again."""

    rows = [*_read(directory), row]
    make_shared_dirs(directory)
    write_shared_text(directory / OPENINGS, "".join(json.dumps(each) + "\n" for each in rows))


__all__ = [
    "OPENINGS",
    "WARM_DIR",
    "agents_before",
    "begin_map",
    "begin_round",
    "first_shares",
    "given_files",
    "handed_out",
    "lines",
    "note_agents",
    "note_share",
    "same_given",
]
