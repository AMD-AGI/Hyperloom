# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""How a mapping branch's dossier pass ended, kept by a session for the runs that take it up.

A mapping branch runs the dossier pass of its first component agent and then hands the map out as share branches
(:mod:`hyperloom.specialist.map_session`). The two need not fit into one leg of a session that runs in legs: a pass
may take all the time it is allowed, and a share opens only while it would run one iteration of a component agent.
What a pass made is the session's, not its leg's. So the session records how the pass ended as soon as it has
(:meth:`PassRecord.note_pass`), in a file of its own under its agent plans (:data:`PASS`), before the map is reviewed
or split; and that the map was handed out, once its shares were asked of the fork desk
(:meth:`PassRecord.note_split`).

A mapping branch that opens later, in a run that takes the session up, asks the record first
(:meth:`PassRecord.kept`). While the last pass has ended and its map was not handed out, it runs no
pass and hands out what that one left: the pass's map, or one generated from the root's shares when the pass made
none. A leg that holds a share and not the pass before it then opens the shares at once, and a review of that map
which a person decided between two legs is the one the session reads (:func:`hyperloom.scheduling.review.standing`).
A mapping branch restarted after its pass had ended does the same. A further map round (:mod:`.map_rounds`) keeps a
record of its own, in the directory of its round.

The record names the map and the dossier by their paths from the session's directory where they lie inside it, so it holds for a session read
at another path. A record whose map or dossier is no longer there says nothing: the pass then runs again, as it does
with no record. Once the map was handed out the record says nothing either: a mapping branch that opens after that
maps again. The dossier it names stays the session's (:meth:`PassRecord.dossier`): a share that opens in another run
than the pass is given it as one in the pass's own run is.

One pass is not recorded: a pass that the end of EXPLORE in its run cut below its allowance and that set no map.
It made nothing, and with its whole allowance it may: the run that takes the session up runs it again. A pass so
cut that did set its map is recorded like any other, since its map is made; and so is a pass that had its whole
allowance and made no map, after which the session splits a map generated from the root's shares. Once a person is
asked to review that generated map, a cut pass is recorded too, whatever ended it: the decision is about the map that
stands in for the pass's, and a pass run again would ask for another.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from hyperloom_common.shared_storage import make_shared_dirs, write_shared_text

if TYPE_CHECKING:
    from hyperloom.specialist.dossier_pass import DossierOutcome

#: The directory, under a session's agent plans, of what a run that takes the session up needs to know of its agents.
WARM_DIR = "warm"
#: The record in it: one JSON object, the last pass's.
PASS = "pass.json"
_UTF8 = "utf-8"
_MAP, _DOSSIER, _REASON, _SPLIT = "map", "dossier", "reason", "split"


@dataclass(frozen=True)
class PassEnded:
    """How a dossier pass of an earlier run ended, as the record gives it back: ``map``, the directions it set, and
    ``dossier``, the dossier it wrote, each ``None`` without; and ``reason``, the pass's own."""

    map: Path | None
    dossier: Path | None
    reason: str


@dataclass(frozen=True)
class PassRecord:
    """A session's record of how its last dossier pass ended: ``directory`` holds it, and ``home`` is the session's
    own directory, which the paths in it are kept from."""

    directory: Path
    home: Path

    def note_pass(self, outcome: DossierOutcome) -> None:
        """Record that the dossier pass ended with ``outcome``, and that its map is not handed out yet. It replaces
        what an earlier pass left."""

        row = {
            _MAP: self._kept(outcome.map),
            _DOSSIER: self._kept(outcome.dossier),
            _REASON: outcome.reason,
            _SPLIT: False,
        }
        self._write(row)

    def note_split(self) -> None:
        """Record that the map of the pass on record was handed out: its shares were asked of the fork desk. Nothing
        is recorded when no pass is on record."""

        row = self._read()
        if row.get(_SPLIT) is False:
            self._write({**row, _SPLIT: True})

    def kept(self) -> PassEnded | None:
        """How the last dossier pass ended, while its map is still to be handed out and what it left is still there;
        ``None`` otherwise: with no record, once the map was handed out, and when the map or the dossier it names is
        gone."""

        row = self._read()
        if row.get(_SPLIT) is not False:
            return None
        map_file, dossier = self._found(row.get(_MAP)), self._found(row.get(_DOSSIER))
        if map_file is not None and not map_file.is_file() or dossier is not None and not dossier.is_dir():
            return None
        return PassEnded(map_file, dossier, str(row.get(_REASON) or ""))

    def dossier(self) -> Path | None:
        """The dossier of the pass on record, whether its map was handed out or not; ``None`` when it wrote none, or it
        is gone."""

        dossier = self._found(self._read().get(_DOSSIER))
        return dossier if dossier is not None and dossier.is_dir() else None

    def _kept(self, path: Path | None) -> str | None:
        """``path`` as the record keeps it: by its path from the session's directory when it lies inside, else
        whole."""

        if path is None:
            return None
        lies, home = path.absolute(), self.home.absolute()
        return lies.relative_to(home).as_posix() if lies.is_relative_to(home) else str(lies)

    def _found(self, kept: object) -> Path | None:
        """The path the record keeps as ``kept``, whole, as a pass gives its paths; ``None`` for none."""

        return (self.home / kept).absolute() if isinstance(kept, str) and kept else None

    def _read(self) -> dict[str, object]:
        """The record; empty without one, or when it cannot be read, and the pass then runs again."""

        try:
            row = json.loads((self.directory / PASS).read_text(encoding=_UTF8))
        except (OSError, ValueError):
            return {}
        return row if isinstance(row, dict) else {}

    def _write(self, row: dict[str, object]) -> None:
        """Write the record whole, as a file of the session's: a later leg, maybe another account of the group,
        reads it and writes it again."""

        make_shared_dirs(self.directory)
        write_shared_text(self.directory / PASS, json.dumps(row, indent=2, sort_keys=True) + "\n")


__all__ = ["PASS", "WARM_DIR", "PassEnded", "PassRecord"]
