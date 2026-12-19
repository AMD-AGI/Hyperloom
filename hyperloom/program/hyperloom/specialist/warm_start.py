# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a session taken up again gives its component agents: the work their branches before it left open.

A session that goes on in a new leg opens new agent branches from the integration head; a component agent's own
session is not taken up again. Opened with nothing, each new branch would map its directions from the start, and with
the user's map it would get the closed directions again. So the session asks here first (:func:`warm_start`), and
says for each component agent which branches its work went through, the newest first. What an agent goes on with is
read from the newest of those branches that holds a branch run's map:

- **the open directions of that map,** made a plan by the agent's own split (``split_directions``,
  :mod:`~hyperloom.specialist.component_agent`) into one share, which leaves the closed ones out. The split runs
  in that branch's own checkout, so the map is read by the version that wrote it.

When the split gives no plan, what follows depends on the run:

- **given its directions, and done:** a run that was given a plan (the agent's ``plan_file`` is in its checkout) and
  left its word that it closed all of it (the agent's ``done_file`` in its session) gets **no branch**: its work is
  done, as a share's that ended inside a leg is;
- **given its directions, and not done:** a run that was cut, or whose map cannot be split for any other reason,
  goes on with **the plan it was given**. That deals it the directions it closed again, and loses none;
- **mapped for itself:** the agent opens **with no plan** and maps again, as it does between two rounds of its own;
  a run cut while its first map still waited to start is the common case.

An agent whose line holds no branch run with a map goes on with the plan its newest branch was given, when one got
as far as its checkout. With not even that, there is nothing here to go on from, and the caller opens the agent as
the session did at its start.

Whatever an agent goes on with, the dossier is that same branch's, its own or the copy it was given.

An agent's line is the caller's to keep: nothing here guesses from the order of branches which one stood in whose
place. A branch opened on a plan of a warm start says in its own session directory which branch it went on from
(:func:`note_line`, :func:`went_on_from`), so the line of a new branch is that branch's with the new one before it.
A branch that held a dossier pass's session and no branch run's is passed over; a workspace may hold both, and the
run's is what is read.

Two agents' plans are disjoint because each one's map began as its own share, and a run that is given its directions
works those alone. An agent that opens with no plan maps the whole workload, as it did at the session's start.

A direction that was in work when its run was cut is still open, and is started over. One that the run closed in its
last iteration may be dealt again too, when the agent settles a close only at its next iteration; the notes a branch
is given say what the session merged.

When no agent has anything to go on from, the session opens its agents as it does at its start.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from hyperloom.specialist.agent_onboarding import SOURCE_DIR
from hyperloom.specialist.autonomous_session import AGENT_DIR
from hyperloom.specialist.component_agent import BRANCH_RUN, ComponentAgent, SplitFailed, adapter_for
from hyperloom_common.shared_storage import make_shared_dirs, write_shared_text

logger = logging.getLogger(__name__)

#: In a branch's session directory: which branch it went on from, and the plan it was opened on.
LINE_FILE = "agent-line.json"
ENCODING = "utf-8"
#: The plan of an agent that opens as at the session's start, with none.
NO_PLAN = ""


@dataclass(frozen=True)
class WarmStart:
    """What the component agents of a session taken up again start with, one entry each, in the agents' order.

    ``plans``: what the caller hands on as the plan of an agent's new branch: the path of a plan, :data:`NO_PLAN` for
    an agent that opens with none and maps for itself, or ``None``. ``branches``: the name of the branch gone on from.
    An agent with ``None`` for a plan and a branch gets no new branch: its work is done. One with ``None`` and ``""``
    had nothing to go on from, and is the caller's to open as the session opened it at its start. ``dossiers``: the
    dossier of the branch gone on from, ``None`` when it holds none or the agent gets no branch."""

    plans: tuple[str | None, ...]
    dossiers: tuple[Path | None, ...]
    branches: tuple[str, ...]


#: What a session's peers give it to ask with, by :func:`warm_start`'s arguments; they keep each plan's dossier and
#: its line for the branch that is opened on it.
WarmStartCall = Callable[[Sequence[Sequence[Path]], Path], Awaitable[WarmStart | None]]


@dataclass(frozen=True)
class _Left:
    """What a branch of an earlier leg left of an agent's run: the ``branch``'s name, the ``agent`` whose it is, the
    agent's ``source`` checkout there, the run's ``session`` in it, the ``map`` it holds (``None`` for a run that set
    none), and the plan it was ``given`` (``None`` for a run that mapped for itself)."""

    branch: str
    agent: ComponentAgent
    source: Path
    session: Path
    map: Path | None
    given: Path | None


async def warm_start(lines: Sequence[Sequence[Path]], out: Path) -> WarmStart | None:
    """What each component agent of a session taken up again starts with. ``lines`` has one entry for each agent, in
    the agents' order: the session directories of the branches that agent's work went through, the newest first, each
    as ``<the branch's directory>/<its session directory>``. The plans are written under ``out``, which must lie in
    the session's directory: a branch on another node reads its plan by that path, and the caller hands each plan on
    unchanged, since its dossier and its line are kept by it.

    ``None`` when no agent has a branch to go on from: the agents open as at the session's start. It raises nothing
    for what an earlier leg left unreadable; the log says what was passed over and why."""

    lefts = await asyncio.to_thread(lambda: [_newest(line) for line in lines])
    if not any(left is not None for left in lefts):
        logger.info("no warm start: no earlier branch of %d component agent(s) left a map or a plan", len(lefts))
        return None
    plans: list[str | None] = []
    for left in lefts:
        plans.append(None if left is None else await _goes_on_with(left, out))
    dossiers = await asyncio.to_thread(
        lambda: [None if left is None or plan is None else _dossier(left) for left, plan in zip(lefts, plans)]
    )
    branches = tuple("" if left is None else left.branch for left in lefts)
    going = [branch for branch, plan in zip(branches, plans) if plan is not None]
    logger.info("warm start: %d of %d component agent(s) go on, from %s", len(going), len(lefts), ", ".join(going))
    return WarmStart(tuple(plans), tuple(dossiers), branches)


def note_line(workspace: Path, after: str, plan: str) -> None:
    """Say in the branch's session directory ``workspace`` that the branch was opened on ``plan``, a warm start's,
    and so goes on from the branch ``after``."""

    make_shared_dirs(workspace)
    write_shared_text(workspace / LINE_FILE, json.dumps({"after": after, "plan": plan}))


def went_on_from(workspace: Path) -> str:
    """The branch that the branch whose session directory is ``workspace`` went on from (:func:`note_line`); ``""``
    for a branch opened any other way, or whose note cannot be read."""

    try:
        document = json.loads((workspace / LINE_FILE).read_text(encoding=ENCODING))
    except (OSError, UnicodeDecodeError, ValueError):
        return ""
    after = document.get("after") if isinstance(document, dict) else None
    return after if isinstance(after, str) else ""


async def _goes_on_with(left: _Left, out: Path) -> str | None:
    """What the agent of ``left`` goes on with (the module's docstring): the open directions of its map as a plan
    under ``out``, in a directory named for the branch, so a later take-up from another branch does not replace the
    plan a branch was opened on (one from the same branch writes the same plan again: its map no longer changes);
    else, by what the run was and said, the plan it was given, :data:`NO_PLAN`, or ``None``."""

    if left.map is None:
        logger.info("%s set no map: its agent goes on with the plan it was given", left.branch)
        return str(left.given)
    share = out / left.branch
    try:
        make_shared_dirs(share)
        (plan,) = await left.agent.split_directions(left.source, left.map, 1, share)
    except (SplitFailed, OSError) as error:
        return _without_a_split(left, error)
    return str(plan.absolute())


def _without_a_split(left: _Left, error: Exception) -> str | None:
    """What the agent of ``left`` goes on with when its map gives no plan, for ``error``."""

    if left.given is None:
        logger.warning("%s left no direction to go on with, so its agent maps again: %s", left.branch, error)
        return NO_PLAN
    if left.agent.done_file and (left.session / left.agent.done_file).is_file():
        logger.info("%s closed every direction it was given: its agent gets no new branch", left.branch)
        return None
    logger.warning(
        "%s's map gives no plan and its run left no word that it was done, so its agent goes on with the plan it"
        " was given, the closed directions among them: %s",
        left.branch,
        error,
    )
    return str(left.given)


def _newest(line: Sequence[Path]) -> _Left | None:
    """What the agent of ``line`` goes on from: the first workspace, newest first, that holds a branch run with a
    map; without one, the first that holds a plan a run was given."""

    lefts = [left for workspace in line if (left := _left(workspace)) is not None]
    return next((left for left in lefts if left.map is not None), next(iter(lefts), None))


def _left(workspace: Path) -> _Left | None:
    """What the branch's session directory ``workspace`` holds of a component agent's branch run: its map, the plan
    it was given, or both; ``None`` for another agent's branch, for one that holds a dossier pass's session alone,
    and for a run that left neither."""

    source = workspace / AGENT_DIR / SOURCE_DIR
    session = source / BRANCH_RUN.session_dir
    try:
        agent = adapter_for(source) if source.is_dir() else None
        if agent is None:
            return None
        held = session / agent.map_file
        given = source / agent.plan_file if agent.plan_file else None
        map_file = held if held.is_file() else None
        given = given if given is not None and given.is_file() else None
    except OSError as error:
        logger.warning("%s is passed over for a warm start: %s", workspace, error)
        return None
    if map_file is None and given is None:
        return None
    return _Left(workspace.parent.name, agent, source, session, map_file, given)


def _dossier(left: _Left) -> Path | None:
    """The dossier the branch of ``left`` holds, as its agent finds it; ``None`` when it holds none that can be
    read."""

    try:
        return left.agent.pass_dossier(left.source, left.session)
    except OSError as error:
        logger.warning("the dossier of %s cannot be read, so its agent goes on without one: %s", left.branch, error)
        return None


__all__ = ["LINE_FILE", "NO_PLAN", "WarmStart", "WarmStartCall", "note_line", "warm_start", "went_on_from"]
