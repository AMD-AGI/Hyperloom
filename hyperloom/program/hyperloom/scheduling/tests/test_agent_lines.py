# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The record of which of a session's agents each agent's branch was opened for, and the lines read back from it."""

from __future__ import annotations

from pathlib import Path

import pytest

from hyperloom.scheduling import agent_lines
from hyperloom.scheduling.roster import BranchEntry, BranchOrigin
from hyperloom.session.settings import BranchKind

ROOT = "c0"
#: A session of two agents, both component agents, by their indexes; and one of three whose second is none.
BOTH, FIRST_AND_THIRD = (0, 1), (0, 2)


def _entry(branch: str, origin: BranchOrigin, opened_at: float) -> BranchEntry:
    return BranchEntry(branch, BranchKind.SPECIALIST, origin, ROOT, 8, opened_at)


def _agents(*branches: str, at: float = 0.0) -> list[BranchEntry]:
    return [_entry(branch, BranchOrigin.AGENT, at + index) for index, branch in enumerate(branches)]


def test_the_agents_branches_of_an_opening_are_theirs_in_the_order_they_were_opened(tmp_path: Path) -> None:
    agent_lines.note_agents(tmp_path, 0, [0, 1, 2])
    entries = _agents("b01", "b02", "b03")

    assert agent_lines.lines(tmp_path, entries, FIRST_AND_THIRD) == [["b01"], ["b03"]], "b02 is no component agent's"
    assert agent_lines.agents_before(entries) == len(entries)


def test_a_later_opening_puts_its_branches_before_the_older_ones_of_each_line(tmp_path: Path) -> None:
    agent_lines.note_agents(tmp_path, 0, [0, 1])
    first = _agents("b01", "b02")
    agent_lines.note_agents(tmp_path, agent_lines.agents_before(first), [1])  # the first agent's work was done
    entries = [*first, *_agents("b03", at=100.0)]

    assert agent_lines.lines(tmp_path, entries, BOTH) == [["b01"], ["b03", "b02"]]


def test_a_failed_read_cannot_replace_the_opening_history(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    agent_lines.note_agents(tmp_path, 0, BOTH)
    record = tmp_path / agent_lines.OPENINGS
    original = record.read_bytes()

    def unreadable(*_args, **_kwargs):
        raise OSError("temporary read failure")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_text", unreadable)
        with pytest.raises(OSError, match="temporary read failure"):
            agent_lines.note_agents(tmp_path, 2, [1])
    assert record.read_bytes() == original


def test_only_a_change_to_what_the_user_gave_starts_new_lines_within_a_round(tmp_path: Path) -> None:
    given, dossier, warm = tmp_path / "map.json", tmp_path / "dossier", tmp_path / agent_lines.WARM_DIR
    dossier.mkdir()
    given.write_text("{}")
    (dossier / "index.md").write_text("as reviewed")

    def files() -> dict[str, str]:
        return agent_lines.given_files(str(given), str(dossier))

    agent_lines.begin_map(warm, files())
    agent_lines.note_agents(warm, 0, BOTH)
    entries = _agents("b01", "b02")
    agent_lines.begin_map(warm, files())
    assert agent_lines.same_given(warm, files())
    assert agent_lines.lines(warm, entries, BOTH) == [["b01"], ["b02"]]

    for edited in (dossier / "index.md", dossier / "added.md", given):
        edited.write_text("edited")
        assert not agent_lines.same_given(warm, files()), edited.name
        agent_lines.begin_map(warm, files())
        assert agent_lines.lines(warm, entries, BOTH) == [[], []]


def test_a_new_round_starts_new_lines_and_shares_but_keeps_the_roster_offset(tmp_path: Path) -> None:
    warm = tmp_path / agent_lines.WARM_DIR
    agents = ("engine", "engine")
    share = tmp_path / "old.json"
    share.write_text("{}")
    agent_lines.note_agents(warm, 0, BOTH)
    agent_lines.note_share(warm, "b03", 0, str(share))
    agent_lines.note_share(warm, "b04", 1, str(share))
    entries = _agents("b01", "b02")
    entries.extend(_entry(name, BranchOrigin.SHARE, 5) for name in ("b03", "b04"))
    assert agent_lines.handed_out(tmp_path, 2)

    agent_lines.begin_round(warm)
    assert not agent_lines.handed_out(tmp_path, 2)
    assert agent_lines.first_shares(tmp_path, agents, BOTH) == ("", "")
    assert agent_lines.lines(warm, entries, BOTH) == [[], []]
    agent_lines.note_agents(warm, agent_lines.agents_before(entries), [1])
    assert agent_lines.lines(warm, [*entries, *_agents("b05", at=10)], BOTH) == [[], ["b05"]]


def test_an_opening_that_opened_fewer_branches_than_it_asked_takes_none_of_the_next_one(tmp_path: Path) -> None:
    agent_lines.note_agents(tmp_path, 0, [0, 1])  # the roster refused the second: one branch opened
    first = _agents("b01")
    agent_lines.note_agents(tmp_path, agent_lines.agents_before(first), [1, 0])
    entries = [*first, *_agents("b02", "b03", at=100.0)]

    assert agent_lines.lines(tmp_path, entries, BOTH) == [["b03", "b01"], ["b02"]]


def test_an_opening_of_no_agent_is_not_recorded_and_a_branch_opened_beside_an_opening_is_nobody_s(
    tmp_path: Path,
) -> None:
    agent_lines.note_agents(tmp_path, 0, [])
    assert not (tmp_path / agent_lines.OPENINGS).exists()

    agent_lines.note_agents(tmp_path, 0, [0])
    entries = [*_agents("b01"), _entry("b02", BranchOrigin.AGENT, 50.0)]  # b02: a mapping branch a round opened

    assert agent_lines.lines(tmp_path, entries, (0,)) == [["b01"]]


def test_a_share_is_its_agent_s_by_its_name_whatever_order_the_shares_opened_in(tmp_path: Path) -> None:
    agent_lines.note_share(tmp_path, "b03", 0)
    agent_lines.note_share(tmp_path, "b02", 1)
    agent_lines.note_share(tmp_path, "b09", 1)  # asked for and never opened: the roster holds no such branch
    agent_lines.note_share(tmp_path, "", 0)  # a share the fork desk refused has no branch, and no line
    assert len((tmp_path / agent_lines.OPENINGS).read_text(encoding="utf-8").splitlines()) == 3
    entries = [
        _entry("b01", BranchOrigin.AGENT, 0.0),  # the mapping branch
        _entry("b02", BranchOrigin.SHARE, 10.0),
        _entry("b03", BranchOrigin.SHARE, 20.0),
        _entry("b04", BranchOrigin.FIRST_BATCH, 30.0),
    ]

    assert agent_lines.lines(tmp_path, entries, BOTH) == [["b03"], ["b02"]]


def test_with_no_record_every_line_is_empty_and_a_half_written_line_says_nothing(tmp_path: Path) -> None:
    assert agent_lines.lines(tmp_path, _agents("b01"), BOTH) == [[], []]

    agent_lines.note_agents(tmp_path, 0, [0])
    with (tmp_path / agent_lines.OPENINGS).open("a", encoding="utf-8") as record:
        record.write('{"before": 1, "age')

    assert agent_lines.lines(tmp_path, _agents("b01"), (0,)) == [["b01"]]


def test_a_share_s_plan_is_read_back_for_its_agent_and_the_lines_are_as_they_were(tmp_path: Path) -> None:
    plans, warm = tmp_path / "plans", tmp_path / "plans" / agent_lines.WARM_DIR
    shares = [plans / "shares" / name for name in ("share-1.json", "share-2.json")]
    for share in shares:
        share.parent.mkdir(parents=True, exist_ok=True)
        share.write_text("{}", encoding="utf-8")
    agents = ("/agents/component", "/agents/other", "/agents/component")
    assert agent_lines.first_shares(plans, agents, FIRST_AND_THIRD) == ("", "", ""), "no split recorded any"

    agent_lines.note_share(warm, "b02", 0, str(shares[0]))
    agent_lines.note_share(warm, "", 1, str(shares[1]))  # the fork desk refused it: no branch, and its plan is kept

    assert agent_lines.first_shares(plans, agents, FIRST_AND_THIRD) == (str(shares[0]), "", str(shares[1]))
    assert '"shares/share-1.json"' in (warm / agent_lines.OPENINGS).read_text(encoding="utf-8"), (
        "a plan inside the agent plans is kept by its path from there"
    )
    entries = [_entry("b01", BranchOrigin.AGENT, 0.0), _entry("b02", BranchOrigin.SHARE, 10.0)]
    assert agent_lines.lines(warm, entries, BOTH) == [["b02"], []], "a refused share's row is nobody's line"

    shares[0].unlink()
    assert agent_lines.first_shares(plans, agents, FIRST_AND_THIRD) == ("", "", str(shares[1])), "a plan that is gone"


def test_a_later_split_s_plan_is_the_one_read_and_a_plan_kept_elsewhere_is_recorded_as_it_is(tmp_path: Path) -> None:
    plans, elsewhere = tmp_path / "plans", tmp_path / "elsewhere.json"
    warm = plans / agent_lines.WARM_DIR
    elsewhere.write_text("{}", encoding="utf-8")
    agent_lines.note_share(warm, "b02", 0, str(plans / "gone.json"))
    agent_lines.note_share(warm, "b03", 1)  # a split that gave no plan: the row is as it always was

    agent_lines.note_share(warm, "b05", 0, str(elsewhere))

    assert agent_lines.first_shares(plans, ("/agents/component",) * 2, BOTH) == (str(elsewhere), "")
    assert '{"branch": "b03", "place": 1}' in (warm / agent_lines.OPENINGS).read_text(encoding="utf-8")


def test_a_later_split_that_wrote_no_plan_for_a_place_clears_the_earlier_one(tmp_path: Path) -> None:
    plans, warm = tmp_path / "plans", tmp_path / "plans" / agent_lines.WARM_DIR
    share = plans / "shares" / "share-1.json"
    share.parent.mkdir(parents=True)
    share.write_text("{}", encoding="utf-8")
    agent_lines.note_share(warm, "b02", 0, str(share))
    assert agent_lines.first_shares(plans, ("/agents/component",), (0,)) == (str(share),)

    agent_lines.note_share(warm, "b07", 0)  # a second mapping branch's map could not be split: each maps its own

    assert agent_lines.first_shares(plans, ("/agents/component",), (0,)) == ("",), "the first split's share is stale"


def test_a_plan_is_kept_by_its_path_from_the_agent_plans_however_the_session_s_folder_was_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    share = tmp_path / "plans" / "shares" / "share-1.json"
    share.parent.mkdir(parents=True)
    share.write_text("{}", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    plans = Path("plans")  # the session's folder given as a relative path; the split's plans are absolute

    agent_lines.note_share(plans / agent_lines.WARM_DIR, "b02", 0, str(share))

    record = (plans / agent_lines.WARM_DIR / agent_lines.OPENINGS).read_text(encoding="utf-8")
    assert '"plan": "shares/share-1.json"' in record
    [given] = agent_lines.first_shares(plans, ("/agents/component",), (0,))
    assert Path(given).is_absolute() and Path(given) == share, "given as a split gives a plan: an absolute path"


def test_a_map_is_handed_out_once_each_agent_s_share_is_recorded_and_while_its_plan_is_there(tmp_path: Path) -> None:
    plans, directory = tmp_path / "plans", tmp_path / "plans" / agent_lines.WARM_DIR
    shares = [plans / "shares" / f"share-{place + 1}.json" for place in range(2)]
    shares[0].parent.mkdir(parents=True)
    for share in shares:
        share.write_text("{}", encoding="utf-8")
    assert not agent_lines.handed_out(plans, 2) and not agent_lines.handed_out(plans, 0)

    agent_lines.note_agents(directory, 0, [0, 1])
    agent_lines.note_share(directory, "b02", 0, str(shares[0]))
    assert not agent_lines.handed_out(plans, 2), "a run killed between two shares has not handed the map out"

    agent_lines.note_share(directory, "b03", 1, str(shares[1]))
    assert agent_lines.handed_out(plans, 2)

    shares[1].unlink()
    assert not agent_lines.handed_out(plans, 2), "a share that is gone cannot be opened again"

    agent_lines.note_share(directory, "b05", 1)
    assert agent_lines.handed_out(plans, 2), "a map that was not split gave its agent no plan"
