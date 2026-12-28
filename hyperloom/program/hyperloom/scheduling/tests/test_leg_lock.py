# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The lock of a session that runs in legs (:mod:`hyperloom.scheduling.leg_lock`): a lock names the leg that holds
it, the leg that is told that name as the one before it takes the lock over, and any other lock is refused as it
always was."""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

import pytest

from hyperloom.scheduling import leg_lock
from hyperloom.scheduling.close import SessionBusy
from hyperloom.scheduling.leg_lock import LEG_BEFORE_ENV, LEG_ENV
from hyperloom.scheduling.resumption import held_lock, refuse_held
from hyperloom.session.layout import SessionLayout

FIRST, SECOND = "job-1041", "job-1042"


def test_a_lock_names_the_pid_that_holds_it_and_the_leg_when_the_run_is_one() -> None:
    assert leg_lock.lock_text({}) == f"{os.getpid()}\n", "a run that is no leg writes what it always wrote"
    assert leg_lock.lock_text({LEG_ENV: f" {FIRST} "}) == f"{os.getpid()}\n{FIRST}\n"
    assert (LEG_ENV, LEG_BEFORE_ENV) == ("HYPERLOOM_LEG", "HYPERLOOM_LEG_BEFORE")


@pytest.mark.parametrize("name", ["a leg", "leg/1", "../up", "-first", "a:b"])
def test_a_name_that_is_not_letters_digits_dots_dashes_and_underscores_is_refused(name: str) -> None:
    for variable, read in ((LEG_ENV, leg_lock.leg), (LEG_BEFORE_ENV, leg_lock.leg_before)):
        with pytest.raises(ValueError, match=f"{variable}=.* is no leg's name"):
            read({variable: name})


def test_the_holder_of_a_lock_is_the_leg_it_names_and_none_for_a_run_that_is_no_leg(tmp_path: Path) -> None:
    lock = tmp_path / "MB-final-only.lock"
    assert leg_lock.holder(lock) == "", "no lock"
    lock.write_text("4242\n")
    assert leg_lock.holder(lock) == ""
    lock.write_text(f"4242\n{FIRST}\n")
    assert leg_lock.holder(lock) == FIRST


def test_the_leg_told_the_name_a_lock_names_takes_it_over_and_no_other_does(tmp_path: Path) -> None:
    lock = tmp_path / "MB-final-only.lock"
    lock.write_text(f"4242\n{FIRST}\n")

    assert not leg_lock.take_over(lock, {}), "a run that is told no leg before it"
    assert not leg_lock.take_over(lock, {LEG_BEFORE_ENV: SECOND}), "a leg that is told another name"
    assert lock.read_text() == f"4242\n{FIRST}\n"

    assert leg_lock.take_over(lock, {LEG_ENV: SECOND, LEG_BEFORE_ENV: FIRST})
    [aside] = tmp_path.glob(f"MB-final-only.lock.left-by-{FIRST}.*")
    assert not lock.exists() and aside.read_text() == f"4242\n{FIRST}\n", "set aside under a name that says whose"
    assert not leg_lock.take_over(lock, {LEG_BEFORE_ENV: FIRST}), "a second run told the same name finds none"


def test_of_two_runs_told_the_same_name_one_takes_the_lock_over_and_the_other_leaves_it_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The second run has read the leftover when the first takes it over and makes a lock of its own."""
    lock = tmp_path / "MB-final-only.lock"
    lock.write_text(f"4242\n{FIRST}\n")
    told = {LEG_ENV: SECOND, LEG_BEFORE_ENV: FIRST}

    def after_the_first(*args: object) -> int:
        monkeypatch.undo()
        assert leg_lock.take_over(lock, told)
        lock.write_text(f"4243\n{SECOND}\n")
        return os.open(*args)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "open", after_the_first)

    assert not leg_lock.take_over(lock, told)
    assert lock.read_text() == f"4243\n{SECOND}\n", "the first run holds the session"


def test_a_name_whose_leftover_was_taken_over_before_is_taken_over_again_when_it_left_another(tmp_path: Path) -> None:
    """What starts the legs may start a killed one again under its name."""
    lock, told = tmp_path / "MB-final-only.lock", {LEG_BEFORE_ENV: FIRST}
    for written in (1, 2):
        lock.write_text(f"4242\n{FIRST}\n")
        os.utime(lock, ns=(written, written))
        assert leg_lock.take_over(lock, told) and not lock.exists()


def test_a_lock_of_a_run_that_is_no_leg_is_taken_over_by_nobody(tmp_path: Path) -> None:
    lock = tmp_path / "MB-final-only.lock"
    lock.write_text("4242\n")

    assert not leg_lock.take_over(lock, {LEG_BEFORE_ENV: FIRST}) and lock.exists()


def test_a_run_over_a_session_is_refused_by_a_lock_unless_the_leg_before_it_left_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    layout = SessionLayout(tmp_path)
    lock = layout.final_only_lock
    lock.write_text(f"4242\n{FIRST}\n")

    with pytest.raises(SessionBusy) as busy:
        refuse_held(layout)
    assert str(busy.value) == held_lock(lock)
    assert f"is held, by the leg {FIRST} and the pid it names" in str(busy.value)
    assert f"told {FIRST} is the leg before it ({LEG_BEFORE_ENV}) takes it over" in str(busy.value)

    monkeypatch.setenv(LEG_BEFORE_ENV, SECOND)
    with pytest.raises(SessionBusy):
        refuse_held(layout)

    monkeypatch.setenv(LEG_BEFORE_ENV, FIRST)
    refuse_held(layout)
    assert lock.exists(), "the check changes nothing: the lock is taken over when this leg takes it"

    lock.write_text("4242\n")
    with pytest.raises(SessionBusy, match="is held, by the pid it names; delete it if that run is gone"):
        refuse_held(layout)


def test_a_lock_is_taken_over_where_no_hard_link_to_it_can_be_made(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refused(*_: object, **__: object) -> None:
        raise PermissionError("hard links to another account's files are protected")

    lock = tmp_path / "MB-final-only.lock"
    lock.write_text(f"4242\n{FIRST}\n")
    monkeypatch.setattr(os, "link", refused)

    assert leg_lock.take_over(lock, {LEG_ENV: SECOND, LEG_BEFORE_ENV: FIRST}) and not lock.exists()


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() != 0, reason="only root can act as two accounts")
def test_another_account_of_the_group_takes_over_the_lock_a_killed_leg_left() -> None:
    session, group, before, after = Path(tempfile.mkdtemp()), 54321, 54322, 54323
    try:
        os.chown(session, before, group)
        session.chmod(0o2775)
        lock = session / "MB-final-only.lock"
        lock.write_text(f"4242\n{FIRST}\n")
        os.chown(lock, before, group)
        lock.chmod(0o755)
        child = os.fork()
        if not child:
            took = False
            try:
                os.setgroups([group])
                os.setgid(group)
                os.setuid(after)
                took = leg_lock.take_over(lock, {LEG_ENV: SECOND, LEG_BEFORE_ENV: FIRST})
            finally:
                os._exit(0 if took else 1)
        assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 0 and not lock.exists()
    finally:
        shutil.rmtree(session)
