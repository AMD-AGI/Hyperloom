# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The review's state and page, as the session writes them and a person decides on them."""

from __future__ import annotations

import json
import os
import shlex
import stat
from pathlib import Path

import pytest

from hyperloom.scheduling import review
from hyperloom.scheduling.review import (
    APPROVED,
    PENDING,
    POLL_SECONDS,
    REJECTED,
    REVIEW_FILE,
    REVIEW_PAGE,
    _time_left,
    decide,
    load,
    Reviewed,
    renew,
    request,
    show,
    standing,
    wait,
)

NOW = 1793500000.0


def _mode(path: Path) -> int:
    return stat.S_IMODE(os.lstat(path).st_mode)


@pytest.fixture(autouse=True)
def _a_umask_that_keeps_group_write_off() -> None:
    with open("/proc/self/status", encoding="ascii") as status:
        umask = next(int(line.split()[1], 8) for line in status if line.startswith("Umask:"))
    assert umask & 0o020, "the test needs a umask that keeps group write off what a plain create makes"


@pytest.fixture
def shared(tmp_path: Path) -> Path:
    """``tmp_path`` set up to be shared: setgid, group-writable, closed to others."""
    tmp_path.chmod(0o2775)
    if not tmp_path.stat().st_mode & stat.S_ISGID:
        pytest.skip("this filesystem does not keep the setgid bit for the test user")
    return tmp_path


def _map_and_dossier(tmp_path: Path) -> tuple[Path, Path]:
    map_file = tmp_path / "pass" / "directions.json"
    map_file.parent.mkdir(parents=True)
    map_file.write_text(json.dumps({"directions": [{"id": "m-attn", "status": "open", "title": "attention | decode"}]}))
    dossier = tmp_path / "pass" / "docs" / "dossier" / "qwen3-8b"
    dossier.mkdir(parents=True)
    (dossier / "README.md").write_text("# dossier\n")
    (dossier / "07-profile.md").write_text("profile\n")
    return map_file, dossier


def test_a_request_writes_the_page_and_a_pending_state(tmp_path: Path) -> None:
    map_file, dossier = _map_and_dossier(tmp_path)
    directory, session = tmp_path / "session" / "MB-review", tmp_path / "session"

    state = request(directory, session, Reviewed(map_file, dossier, "dossier pass"), NOW)

    assert state == load(directory)
    assert (state["status"], state["map"], state["dossier"], state["made_by"]) == (
        PENDING,
        str(map_file),
        str(dossier),
        "dossier pass",
    )
    assert set(state["requested_digests"]) == {
        str(map_file),
        str(dossier / "07-profile.md"),
        str(dossier / "README.md"),
    }
    page = (directory / REVIEW_PAGE).read_text()
    assert "| `m-attn` | open | attention / decode |" in page
    assert f"hyperloom review --session {session} approve" in page and "07-profile.md, README.md" in page


def test_review_json_and_review_md_are_group_writable_so_another_account_can_decide(shared: Path) -> None:
    map_file, dossier = _map_and_dossier(shared)
    directory, session = shared / "session" / "MB-review", shared / "session"

    request(directory, session, Reviewed(map_file, dossier, "dossier pass"), NOW)

    assert _mode(directory) == 0o2775
    assert _mode(directory / REVIEW_FILE) == 0o664
    assert _mode(directory / REVIEW_PAGE) == 0o664

    assert decide(directory, True, "alice", "looks right", NOW + 60) == []

    assert _mode(directory / REVIEW_FILE) == 0o664


async def _unslept(seconds: float) -> None:
    raise AssertionError(f"the review was decided, yet the wait slept {seconds} s")


async def test_an_approval_records_who_and_why_and_the_session_names_the_files_the_review_changed(
    tmp_path: Path,
) -> None:
    map_file, dossier = _map_and_dossier(tmp_path)
    directory = tmp_path / "MB-review"
    request(directory, tmp_path, Reviewed(map_file, dossier, "dossier pass"), NOW)
    (dossier / "07-profile.md").write_text("profile, corrected\n")

    assert decide(directory, True, "alice", "looks right", NOW + 60) == []

    state = load(directory)
    assert state is not None
    assert (state["status"], state["by"], state["note"], state["changed"]) == (APPROVED, "alice", "looks right", [])
    assert state["decided_at_iso"] == "2026-11-01T02:27:40Z"
    assert decide(directory, False, "bob", "", NOW + 90) == ["the review is already approved"]
    assert show(directory) is not None and "Status: approved by alice" in str(show(directory))
    decided = await wait(directory, _unslept)
    assert decided["changed"] == [str(dossier / "07-profile.md")] and load(directory) == decided


async def test_a_decision_from_a_machine_that_sees_none_of_the_session_s_files_changes_none_of_them(
    tmp_path: Path,
) -> None:
    map_file, dossier = _map_and_dossier(tmp_path)
    directory = tmp_path / "MB-review"
    request(directory, tmp_path, Reviewed(map_file, dossier, "dossier pass"), NOW)
    (tmp_path / "pass").rename(tmp_path / "mounted-elsewhere")

    assert decide(directory, True, "alice", "", NOW + 60) == []

    (tmp_path / "mounted-elsewhere").rename(tmp_path / "pass")
    decided = await wait(directory, _unslept)
    assert (decided["status"], decided["changed"]) == (APPROVED, [])


def test_a_decision_with_no_review_pending_is_refused(tmp_path: Path) -> None:
    assert decide(tmp_path / "MB-review", True, "alice", "", NOW) == [
        f"no review is pending in {tmp_path / 'MB-review'}"
    ]
    assert show(tmp_path / "MB-review") is None


def test_a_review_with_no_map_says_each_component_agent_maps_its_own(tmp_path: Path) -> None:
    request(tmp_path / "MB-review", tmp_path, Reviewed(None, None, "generated from the root's shares"), NOW)

    page = (tmp_path / "MB-review" / REVIEW_PAGE).read_text()
    assert "none was made: each component agent maps its own" in page and "**Dossier:** none" in page
    assert "The pause does not count against --max-hours" in page and "## The clock" not in page
    assert str(show(tmp_path / "MB-review")).endswith("Status: pending\n")


def test_a_review_in_explore_shows_its_clock_and_show_says_how_long_is_left_until_it_is_decided(tmp_path: Path) -> None:
    map_file, dossier = _map_and_dossier(tmp_path)
    directory = tmp_path / "MB-review"
    shown = Reviewed(map_file, dossier, "dossier pass", explore_end=NOW + 3 * 3600, open_by=NOW + 80 * 60)

    state = request(directory, tmp_path, shown, NOW)

    assert (state["open_by_iso"], state["explore_end_iso"]) == ("2026-11-01T03:46:40Z", "2026-11-01T05:26:40Z")
    page = (directory / REVIEW_PAGE).read_text()
    assert "**The session does not pause for this review:**" in page and "it opens none and goes on" in page
    assert "- **Asked:** 2026-11-01T02:26:40Z" in page
    assert "- **Decide by about:** 2026-11-01T03:46:40Z, 80 min after it was asked." in page
    assert "- **EXPLORE ends:** 2026-11-01T05:26:40Z, whenever you decide." in page
    assert "--max-hours" not in page and f"review --session {tmp_path} approve" in page
    pending = load(directory) or {}
    assert _time_left(pending, NOW + 20 * 60) == (
        "Now 2026-11-01T02:46:40Z: 60 min left to decide, until 2026-11-01T03:46:40Z\n"
    )
    late = _time_left(pending, NOW + 90 * 60)
    assert late.startswith("Now 2026-11-01T03:56:40Z: past 2026-11-01T03:46:40Z;")
    assert "no share branch opens in this run" in late
    for said in (page, late):
        assert "A later decision is read by the run that takes the session up" in said
    assert "\nStatus: pending\nNow " in str(show(directory))  # one of the two, whenever this runs
    decide(directory, True, "alice", "", NOW + 90 * 60)
    assert _time_left(load(directory) or {}, NOW + 95 * 60) == "" and "Now " not in str(show(directory))


def test_the_page_s_commands_quote_a_session_path_a_shell_would_split(tmp_path: Path) -> None:
    session = tmp_path / "MB session"
    request(session / "MB-review", session, Reviewed(None, None, "dossier pass", explore_end=NOW + 3600), NOW)

    page = (session / "MB-review" / REVIEW_PAGE).read_text()
    quoted = shlex.quote(str(session))
    assert quoted == f"'{session}'"
    assert all(f"review --session {quoted} {action}" in page for action in ("approve --note", "reject --note", "show`"))


def test_a_review_in_explore_whose_shares_open_whatever_the_time_has_no_time_to_decide_by(tmp_path: Path) -> None:
    map_file, dossier = _map_and_dossier(tmp_path)
    shown = Reviewed(map_file, dossier, "dossier pass", explore_end=NOW + 3 * 3600)

    state = request(tmp_path / "MB-review", tmp_path, shown, NOW)

    page = (tmp_path / "MB-review" / REVIEW_PAGE).read_text()
    assert "## The clock" in page and "Decide by" not in page and state["open_by_iso"] is None
    assert _time_left(state, NOW) == "" and str(show(tmp_path / "MB-review")).endswith("Status: pending\n")


async def test_the_wait_ends_once_a_person_decides(tmp_path: Path) -> None:
    map_file, dossier = _map_and_dossier(tmp_path)
    directory = tmp_path / "MB-review"
    request(directory, tmp_path, Reviewed(map_file, dossier, "dossier pass"), NOW)
    slept: list[float] = []

    async def sleep(seconds: float) -> None:
        slept.append(seconds)
        if len(slept) == 3:
            decide(directory, False, "alice", "wrong directions", NOW)

    decided = await wait(directory, sleep)

    assert decided["status"] == REJECTED and slept == [POLL_SECONDS] * 3 and decided["changed"] == []
    assert json.loads((directory / REVIEW_FILE).read_text())["note"] == "wrong directions"


async def test_a_decision_stands_while_the_files_are_what_the_session_read_when_it_took_it(tmp_path: Path) -> None:
    map_file, dossier = _map_and_dossier(tmp_path)
    directory, shown = tmp_path / "MB-review", Reviewed(map_file, dossier, "dossier pass")
    assert standing(directory, shown) is None, "no review was asked for"

    asked = request(directory, tmp_path, shown, NOW)
    assert standing(directory, shown) == asked, "a pending review stands"
    (dossier / "07-profile.md").write_text("profile, corrected\n")
    decide(directory, True, "alice", "", NOW + 60)
    assert standing(directory, shown) == load(directory), "an edit made before a run read the decision is the review's"

    taken = await wait(directory, _unslept)
    assert taken["changed"] == [str(dossier / "07-profile.md")] and standing(directory, shown) == taken
    assert await wait(directory, _unslept) == taken, "a later run reads the same decision and changes nothing"

    map_file.write_text(json.dumps({"directions": []}))
    assert standing(directory, shown) is None, "the map changed since a run read the decision"


def test_a_review_of_something_else_does_not_stand(tmp_path: Path) -> None:
    map_file, dossier = _map_and_dossier(tmp_path)
    directory = tmp_path / "MB-review"
    request(directory, tmp_path, Reviewed(map_file, dossier, "dossier pass"), NOW)

    assert standing(directory, Reviewed(dossier / "README.md", dossier, "dossier pass")) is None
    assert standing(directory, Reviewed(map_file, None, "dossier pass")) is None
    assert standing(directory, Reviewed(map_file, dossier, "given by --agent-directions")) is None


@pytest.mark.parametrize("approve", [True, False])
def test_a_decision_no_run_has_read_does_not_stand_for_a_map_edited_after_it(tmp_path: Path, approve: bool) -> None:
    map_file, dossier = _map_and_dossier(tmp_path)
    directory, shown = tmp_path / "MB-review", Reviewed(map_file, dossier, "dossier pass")
    request(directory, tmp_path, shown, NOW)
    decide(directory, approve, "alice", "", NOW + 60)
    assert standing(directory, shown) == load(directory)

    map_file.write_text(json.dumps({"directions": []}))

    assert standing(directory, shown) is None


@pytest.mark.parametrize("unseen", ["pass", "pass/docs"])
def test_a_decision_from_a_machine_that_does_not_read_the_files_stands_for_them_as_the_session_finds_them(
    tmp_path: Path, unseen: str
) -> None:
    map_file, dossier = _map_and_dossier(tmp_path)
    directory, shown = tmp_path / "MB-review", Reviewed(map_file, dossier, "dossier pass")
    request(directory, tmp_path, shown, NOW)
    (tmp_path / unseen).rename(tmp_path / "mounted-elsewhere")
    decide(directory, True, "alice", "", NOW + 60)
    (tmp_path / "mounted-elsewhere").rename(tmp_path / unseen)

    map_file.write_text(json.dumps({"directions": []}))

    assert standing(directory, shown) == load(directory)


def test_a_pending_review_does_not_stand_once_a_file_its_page_shows_changed(tmp_path: Path) -> None:
    map_file, dossier = _map_and_dossier(tmp_path)
    directory, shown = tmp_path / "MB-review", Reviewed(map_file, dossier, "dossier pass")
    request(directory, tmp_path, shown, NOW)

    map_file.write_text(json.dumps({"directions": []}))

    assert standing(directory, shown) is None


def test_a_pending_review_asked_anew_has_this_run_s_page_and_clock_and_what_was_first_asked(tmp_path: Path) -> None:
    map_file, dossier = _map_and_dossier(tmp_path)
    directory, shown = tmp_path / "MB-review", Reviewed(map_file, dossier, "dossier pass", NOW + 7200, NOW + 3600)
    asked = request(directory, tmp_path, shown, NOW)
    map_file.write_text(json.dumps({"directions": [{"id": "m-moe"}]}))
    later = Reviewed(map_file, dossier, "dossier pass", NOW + 17200, NOW + 13600)

    state = renew(directory, tmp_path, later, NOW + 10000)

    clock = {"open_by_iso": "2026-11-01T06:13:20Z", "explore_end_iso": "2026-11-01T07:13:20Z"}
    assert state == {**asked, **clock} == load(directory)
    page = (directory / REVIEW_PAGE).read_text()
    assert "m-moe" in page and "2026-11-01T06:13:20Z" in page and "m-attn" not in page


def test_only_a_pending_review_of_the_same_map_is_asked_anew(tmp_path: Path) -> None:
    map_file, dossier = _map_and_dossier(tmp_path)
    directory, shown = tmp_path / "MB-review", Reviewed(map_file, dossier, "dossier pass")
    assert renew(directory, tmp_path, shown, NOW) is None and load(directory) is None

    request(directory, tmp_path, shown, NOW)
    assert renew(directory, tmp_path, Reviewed(map_file, None, "dossier pass"), NOW + 60) is None
    decide(directory, False, "alice", "", NOW + 60)
    decided = load(directory)

    assert renew(directory, tmp_path, shown, NOW + 120) is None and load(directory) == decided


def test_a_decision_taken_while_the_page_is_written_anew_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    map_file, dossier = _map_and_dossier(tmp_path)
    directory, shown = tmp_path / "MB-review", Reviewed(map_file, dossier, "dossier pass")
    request(directory, tmp_path, shown, NOW)
    write = review.write_shared_text

    def decided_meanwhile(path: Path, text: str) -> None:
        write(path, text)
        if path.name == REVIEW_PAGE:
            assert decide(directory, True, "alice", "read it", NOW + 60) == []

    monkeypatch.setattr(review, "write_shared_text", decided_meanwhile)

    state = renew(directory, tmp_path, shown, NOW + 60)

    assert state == load(directory) and state is not None and (state["status"], state["by"]) == (APPROVED, "alice")
