# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The record of how a session's dossier pass ended (:mod:`hyperloom.scheduling.made_map`)."""

from __future__ import annotations

import json
from pathlib import Path

from hyperloom.scheduling.made_map import PASS, WARM_DIR, PassEnded, PassRecord
from hyperloom.specialist.dossier_pass import DossierOutcome

REASON = "mapped"


def _session(tmp_path: Path, name: str = "session") -> tuple[PassRecord, Path, Path]:
    """A session's record, and the map and the dossier a pass left in a branch's checkout inside the session."""

    home = tmp_path / name
    checkout = home / "MB-branches" / "b01" / "agent"
    dossier = checkout / "docs" / "dossier"
    dossier.mkdir(parents=True)
    (dossier / "index.md").write_text("# dossier\n")
    map_file = checkout / "directions.json"
    map_file.write_text(json.dumps({"directions": [{"id": "m-attn"}]}))
    return PassRecord(home / "MB-agent-plans" / WARM_DIR, home), map_file, dossier


def test_a_pass_that_ended_is_kept_for_its_round_until_its_map_is_handed_out(tmp_path: Path) -> None:
    record, map_file, dossier = _session(tmp_path)
    assert record.kept(0) is None  # no record

    record.note_pass(0, DossierOutcome(map_file, dossier, REASON))

    assert record.kept(0) == PassEnded(map_file, dossier, REASON)
    assert record.kept(1) is None, "another map round's branch runs its own pass"

    record.note_split()

    assert record.kept(0) is None, "once the map was handed out, a mapping branch that opens later maps again"


def test_the_dossier_on_record_is_the_session_s_before_and_after_its_map_is_handed_out(tmp_path: Path) -> None:
    record, map_file, dossier = _session(tmp_path)
    assert record.dossier() is None

    record.note_pass(0, DossierOutcome(map_file, dossier, REASON))
    assert record.dossier() == dossier
    record.note_split()
    assert record.dossier() == dossier
    (dossier / "index.md").unlink()
    dossier.rmdir()
    assert record.dossier() is None, "one that is gone is given to nobody"

    record.note_pass(0, DossierOutcome(map_file, None, REASON))
    assert record.dossier() is None


def test_a_pass_that_made_no_map_is_kept_too(tmp_path: Path) -> None:
    record, _map_file, dossier = _session(tmp_path)

    record.note_pass(0, DossierOutcome(None, dossier, "it set no map by its deadline and was stopped"))

    assert record.kept(0) == PassEnded(None, dossier, "it set no map by its deadline and was stopped")


def test_a_later_pass_replaces_the_record_and_a_split_with_no_record_writes_none(tmp_path: Path) -> None:
    record, map_file, dossier = _session(tmp_path)
    record.note_split()
    assert not (record.directory / PASS).exists()

    record.note_pass(0, DossierOutcome(map_file, dossier, REASON))
    record.note_split()
    record.note_pass(1, DossierOutcome(map_file, None, REASON))

    assert record.kept(1) == PassEnded(map_file, None, REASON) and record.kept(0) is None


def test_the_record_holds_for_a_session_read_at_another_path(tmp_path: Path) -> None:
    record, map_file, dossier = _session(tmp_path)
    record.note_pass(0, DossierOutcome(map_file, dossier, REASON))
    kept = json.loads((record.directory / PASS).read_text())
    assert (kept["map"], kept["dossier"]) == (
        "MB-branches/b01/agent/directions.json",
        "MB-branches/b01/agent/docs/dossier",
    )

    moved = tmp_path / "elsewhere"
    record.home.rename(moved)
    there = PassRecord(moved / "MB-agent-plans" / WARM_DIR, moved)

    assert there.kept(0) == PassEnded(
        moved / "MB-branches" / "b01" / "agent" / "directions.json",
        moved / "MB-branches" / "b01" / "agent" / "docs" / "dossier",
        REASON,
    )


def test_a_file_outside_the_session_is_kept_by_its_whole_path(tmp_path: Path) -> None:
    record, _map_file, _dossier = _session(tmp_path)
    outside = tmp_path / "pass" / "directions.json"
    outside.parent.mkdir()
    outside.write_text("{}")

    record.note_pass(0, DossierOutcome(outside, None, REASON))

    assert record.kept(0) == PassEnded(outside, None, REASON)


def test_a_record_whose_map_or_dossier_is_gone_or_that_cannot_be_read_says_nothing(tmp_path: Path) -> None:
    record, map_file, dossier = _session(tmp_path)
    record.note_pass(0, DossierOutcome(map_file, dossier, REASON))
    (dossier / "index.md").unlink()
    dossier.rmdir()
    assert record.kept(0) is None

    record.note_pass(0, DossierOutcome(map_file, None, REASON))
    map_file.unlink()
    assert record.kept(0) is None

    (record.directory / PASS).write_text('{"round": 0, "map"')  # a killed run left it half written
    assert record.kept(0) is None
    (record.directory / PASS).write_text("[]")
    assert record.kept(0) is None
