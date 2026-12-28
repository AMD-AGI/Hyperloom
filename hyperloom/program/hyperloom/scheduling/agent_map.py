# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The agent map as the scheduler deals it: each direction of the session's map, the share it was split into, and the
agent branch that share went to.

A session's agent map is split into one share per component agent (:mod:`agent_plans`), and a share branch works the
open directions of its share. The scheduler keeps the map on the blackboard
(:meth:`~hyperloom.contracts.blackboard.Blackboard.write_agent_map`), each direction with the branch its
share was dealt to, and that record is what the open areas, the specialists' briefs, the menu and the judge read: a
direction is held while its branch runs, and the ones the map closed (``done``, ``killed``, ``below_floor``,
``plan``) are its verdicts, each with why. What stays here is which share each direction is in, which the record does
not carry, so that the branch a share is dealt to can be named as its directions' holder.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from hyperloom.contracts.blackboard.records import MAP_OPEN, BlackboardSnapshot, MapDirection
from hyperloom.scheduling.review import directions

_TITLE_CHARS = 160
_WHY_CHARS = 300
#: The judge's rule for the map, the one the specialists' brief binds them to.
JUDGE_RULE = (
    "The agent map: the directions the session's agent branches work, and those the map set aside. Open no branch on "
    "a direction a running agent branch holds, nor focus one on its ops; it is free again once that branch stops. Open "
    "none on a set-aside direction unless its focus answers the reason given, and say how."
)


@dataclass(frozen=True)
class SharedMap:
    """The session's map, its ``directions`` in the map's order, and ``shares``, the plan file of the share each
    direction was split into, by its id; a direction in no share is not in it."""

    directions: tuple[MapDirection, ...]
    shares: Mapping[str, str]

    @classmethod
    def read(cls, map_file: Path, plans: Sequence[str]) -> SharedMap:
        """The map in ``map_file`` and the share of ``plans``, plan files, each direction is in, no holder yet; an empty
        map when the file cannot be read, and only directions with an id, the first of each."""

        listed: dict[str, MapDirection] = {}
        for entry in directions(map_file):
            found = MapDirection(
                id=str(entry.get("id") or ""),
                title=" ".join(str(entry.get("title") or "").split())[:_TITLE_CHARS],
                status=str(entry.get("status") or MAP_OPEN),
                why=" ".join(str(entry.get("why") or "").split())[:_WHY_CHARS],
                ops=tuple(str(op) for op in entry.get("ops") or () if str(op)),
            )
            if found.id:
                listed.setdefault(found.id, found)
        return cls.for_plans(tuple(listed.values()), plans)

    @classmethod
    def for_plans(cls, recorded: Sequence[MapDirection], plans: Sequence[str]) -> SharedMap:
        """Bind the session's directions to the plans about to open. Each launch sets its own holder."""

        listed = tuple(replace(item, holder="") if item.holder else item for item in recorded)
        known = {item.id for item in listed}
        shares = {str(entry.get("id", "")): plan for plan in plans if plan for entry in directions(Path(plan))}
        return cls(listed, {key: plan for key, plan in shares.items() if key in known})

    def dealt(self, plan: str, branch: str) -> SharedMap:
        """The map with the directions of the share ``plan`` held by ``branch``, the branch it was dealt to."""

        held = tuple(
            replace(item, holder=branch) if self.shares.get(item.id) == plan else item for item in self.directions
        )
        return replace(self, directions=held)


def render_map(snapshot: BlackboardSnapshot) -> str:
    """The map ``snapshot`` keeps, for the judge's prompt: each direction held by its running agent branch, open, or
    set aside with why, as the specialists' brief words them; ``""`` for a session without a map."""

    if not snapshot.agent_map:
        return ""
    holders = snapshot.map_holders()
    lines = [JUDGE_RULE]
    for item in snapshot.agent_map:
        if not item.open:
            lines += [f"- {item.id} (set aside, {item.status}): {item.title}", f"  why: {item.why or 'not given'}"]
            continue
        holder = holders.get(item.id)
        lines.append(
            f"- {item.id} ({f'held by {holder}' if holder else 'open, held by no running branch'}): {item.title}"
        )
    return "\n".join(lines)


__all__ = ["JUDGE_RULE", "SharedMap", "render_map"]
