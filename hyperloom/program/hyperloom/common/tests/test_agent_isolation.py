# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``common/agent_isolation``: when isolation is required, the order of the tiers, which bubblewrap is probed, the
refusal, the unconfined fallback and how it is said, and the launch command line.

No sandbox is made here: the account tier's test and bubblewrap's probe are stand-ins (the real probe and sandboxes
are ``hyperloom_common/tests/test_bwrap*.py``; a confinement launched for real is ``test_confined_launch.py``)."""

from __future__ import annotations

import dataclasses
import logging
import threading
from pathlib import Path

import pytest

from hyperloom.common.isolation.bwrap import NO_JOIN, BwrapPolicy, BwrapProbe

from hyperloom.common.isolation import agent_isolation
from hyperloom.common.isolation.agent_isolation import (
    SANDBOX_ACCOUNT,
    TEST_ACCOUNT,
    AccountIsolation,
    BwrapIsolation,
    IsolationRefused,
    NoIsolation,
    bwrap_isolation,
    choose_agent_isolation,
    choose_sandbox_isolation,
    choose_test_isolation,
    isolation_required,
    unconfined_launch,
)
from hyperloom.common.env_safety import SPECIALIST_USER_ENV, RunAs, RunAsError

ACCOUNT = RunAs(user="hl-specialist", uid=1500, gid=1500, groups=(1500,), home="/home/hl", drop_tool="/usr/bin/setpriv")
ELSEWHERE = "/opt/tools/bin/bwrap"
ON_PATH = BwrapProbe("/usr/bin/bwrap", (0, 13, 1), ())
DENIED = BwrapProbe("/usr/bin/bwrap", (0, 11, 1), ("bwrap: setting up uid map: Permission denied",))
MISSING = BwrapProbe(None, None, ("bubblewrap: not found on PATH",))
NO_ANSWER = BwrapProbe(ELSEWHERE, (0, 13, 1), (f"bubblewrap at {ELSEWHERE}: no answer in 10 s",), transient=True)
NOT_SET = f"running them as an account: {SPECIALIST_USER_ENV} is not set"
#: A bubblewrap where only ``unshare --user`` gives it a mount tree it can bind (an app that is not root).
IN_OWN_USERNS = BwrapProbe(
    ELSEWHERE,
    (0, 13, 1),
    (),
    prefix=(
        "/opt/tools/bin/unshare",
        "--user",
        "--map-current-user",
        "--mount",
        "--propagation",
        "private",
        "--",
    ),
    joins=False,
)


class Probes:
    """A stand-in for ``bwrap_probe``, put in its place for every test: answers ``answer`` and records the path each
    call asked about; with no answer set, bubblewrap must not be probed at all."""

    def __init__(self) -> None:
        self.answer: BwrapProbe | None = None
        self.asked: list[str | None] = []

    def __call__(self) -> BwrapProbe:
        self.asked.append(None)
        if self.answer is None:
            raise AssertionError("bubblewrap must not be probed here")
        return self.answer


@pytest.fixture(autouse=True)
def probe(monkeypatch: pytest.MonkeyPatch) -> Probes:
    """The module's ``bwrap_probe``, replaced: no test here probes the real one."""
    stand_in = Probes()
    monkeypatch.setattr(agent_isolation, "bwrap_probe", stand_in)
    return stand_in


@pytest.fixture(autouse=True)
def fresh_process(monkeypatch: pytest.MonkeyPatch) -> None:
    """A process that has logged nothing yet, with no specialist account configured."""
    monkeypatch.setattr(agent_isolation, "_STATE", agent_isolation._Process())
    monkeypatch.delenv(SPECIALIST_USER_ENV, raising=False)


@pytest.fixture
def account(monkeypatch: pytest.MonkeyPatch):
    """``HYPERLOOM_SPECIALIST_USER`` names an account that resolves; the setter's argument is the capabilities this
    process lacks."""
    monkeypatch.setenv(SPECIALIST_USER_ENV, ACCOUNT.user)
    monkeypatch.setattr(agent_isolation, "resolve_run_as", lambda name: ACCOUNT if name == ACCOUNT.user else None)

    def missing(names: list[str]) -> None:
        monkeypatch.setattr(agent_isolation, "missing_launch_capabilities", lambda: list(names))

    missing([])
    return missing


# ---- a local run: bubblewrap where it works, else unconfined and said so ----


def test_a_local_launch_without_an_account_runs_under_the_bubblewrap_on_path(probe):
    probe.answer = ON_PATH
    assert choose_agent_isolation() == BwrapIsolation(ON_PATH, (NOT_SET,))
    assert probe.asked == [None], "the bubblewrap on PATH"
    assert not isolation_required()


def test_a_local_launch_where_neither_tier_works_runs_unconfined_naming_both(probe):
    probe.answer = DENIED
    found = choose_agent_isolation()
    assert found == NoIsolation(
        (NOT_SET, "bubblewrap (/usr/bin/bwrap, 0.11.1): bwrap: setting up uid map: Permission denied")
    )
    assert found.why == "; ".join(found.reasons)


def test_a_probe_line_that_names_bubblewrap_is_kept_verbatim(probe):
    probe.answer = MISSING
    assert choose_agent_isolation().reasons == (NOT_SET, "bubblewrap: not found on PATH")


def test_a_local_probe_that_gave_no_answer_runs_this_launch_unconfined_never_refused(probe):
    probe.answer = NO_ANSWER
    assert choose_agent_isolation().reasons == (NOT_SET, *NO_ANSWER.problems)


@pytest.mark.parametrize("value", ["", "   "])
def test_a_blank_account_is_no_account(monkeypatch, value, probe):
    monkeypatch.setenv(SPECIALIST_USER_ENV, value)
    probe.answer = DENIED
    assert isinstance(choose_agent_isolation(), NoIsolation)
    assert not isolation_required()


# ---- unshare --user ----


def test_a_local_run_under_unshare_user_runs_joined_sandboxes_unconfined_as_without_bubblewrap(probe):
    probe.answer = dataclasses.replace(IN_OWN_USERNS, path="/usr/bin/bwrap")
    found = choose_sandbox_isolation()
    assert isinstance(found, NoIsolation) and found.reasons[1].endswith(NO_JOIN)
    assert isinstance(choose_agent_isolation(), BwrapIsolation)


# ---- the order of the tiers ----


def test_a_usable_account_is_the_first_tier(account):
    assert choose_agent_isolation() == AccountIsolation(ACCOUNT)
    assert isolation_required()


def test_an_account_that_does_not_resolve_falls_to_bubblewrap_and_warns_once(account, monkeypatch, caplog, probe):
    def refuse(name: str) -> RunAs:
        raise RunAsError(f"{SPECIALIST_USER_ENV}={name!r}: no such user")

    monkeypatch.setattr(agent_isolation, "resolve_run_as", refuse)
    probe.answer = ON_PATH
    with caplog.at_level(logging.INFO, logger=agent_isolation.__name__):
        found = choose_agent_isolation()
        choose_agent_isolation()
    note = f"running them as an account: {SPECIALIST_USER_ENV}='hl-specialist': no such user"
    assert found == BwrapIsolation(ON_PATH, (note,))
    assert [(r.levelno, r.getMessage()) for r in caplog.records] == [
        (logging.WARNING, f"agents run under bubblewrap: {note}")
    ]


def test_an_account_this_process_cannot_signal_falls_to_bubblewrap(account, probe):
    account(["CAP_KILL"])
    probe.answer = ON_PATH
    assert choose_agent_isolation().notes == (
        "running them as an account: running a specialist as another user needs root or CAP_KILL",
    )


def test_no_account_configured_logs_no_warning_when_bubblewrap_is_used(caplog, probe):
    probe.answer = ON_PATH
    with caplog.at_level(logging.WARNING, logger=agent_isolation.__name__):
        choose_agent_isolation()
    assert caplog.records == []


def test_a_configured_account_where_neither_tier_works_refuses(account, probe):
    account(["CAP_SETUID", "CAP_KILL"])
    probe.answer = MISSING
    with pytest.raises(IsolationRefused) as refused:
        choose_agent_isolation()
    assert refused.value.reasons == (
        "running them as an account: running a specialist as another user needs root or CAP_SETUID, CAP_KILL",
        "bubblewrap: not found on PATH",
    )


def test_an_explicit_user_wins_over_the_environment(account, probe):
    probe.answer = DENIED
    assert isinstance(choose_agent_isolation(""), NoIsolation)


# ---- sandboxes and the compile's second tier ----


def test_a_local_sandbox_is_never_refused_even_with_an_account_configured(account, probe):
    probe.answer = DENIED
    found = choose_sandbox_isolation()
    assert isinstance(found, NoIsolation)
    assert found.reasons[0] == f"running them as an account: {SANDBOX_ACCOUNT}"


def test_a_local_test_sandbox_is_bubblewrapped_where_it_works_and_never_refused_even_with_an_account_configured(
    account, probe
):
    probe.answer = ON_PATH
    assert choose_test_isolation() == BwrapIsolation(ON_PATH, (f"running them as an account: {TEST_ACCOUNT}",))
    probe.answer = DENIED
    found = choose_test_isolation()
    assert isinstance(found, NoIsolation) and found.reasons == (
        f"running them as an account: {TEST_ACCOUNT}",
        "bubblewrap (/usr/bin/bwrap, 0.11.1): bwrap: setting up uid map: Permission denied",
    )


@pytest.mark.parametrize("choose", [choose_sandbox_isolation, choose_test_isolation])
def test_an_answer_the_caller_already_has_is_decided_as_a_fresh_probe_s_and_probes_nothing(probe, choose):
    failed = BwrapProbe(ELSEWHERE, (0, 13, 1), ("the sandbox's own paths cannot be bound safely",))
    found = choose(known=failed)
    assert isinstance(found, NoIsolation) and found.reasons[1:] == (
        f"bubblewrap ({ELSEWHERE}, 0.13.1): the sandbox's own paths cannot be bound safely",
    )
    assert probe.asked == [], "the answer given, not a probe of the module's"


def test_an_answer_the_caller_has_that_would_launch_is_never_taken(probe):
    """A ``known`` answer only ever says why a launch cannot be confined: one that would launch is not taken, and the
    probe of the bubblewrap this process may use decides."""
    elsewhere = BwrapProbe("/usr/local/bin/bwrap", (0, 13, 1), ())
    probe.answer = DENIED
    found = choose_test_isolation(known=elsewhere)
    assert isinstance(found, NoIsolation), "the probe's answer, not the one given, decides"
    assert probe.asked == [None]


@pytest.mark.parametrize("choose", [choose_agent_isolation, choose_sandbox_isolation, choose_test_isolation])
def test_a_local_launch_whose_probe_gave_no_answer_runs_unconfined_for_that_launch_only(probe, choose):
    probe.answer = NO_ANSWER
    found = choose()
    assert isinstance(found, NoIsolation) and found.transient is True
    probe.answer = DENIED
    found = choose()
    assert isinstance(found, NoIsolation) and found.transient is False


def test_a_sandbox_runs_under_bubblewrap_where_it_works(account, probe):
    probe.answer = ON_PATH
    assert choose_sandbox_isolation() == BwrapIsolation(ON_PATH, (f"running them as an account: {SANDBOX_ACCOUNT}",))


def test_bubblewrap_alone_names_its_probe_s_reasons_where_it_finds_a_problem(probe):
    probe.answer = DENIED
    assert bwrap_isolation() == NoIsolation(
        ("bubblewrap (/usr/bin/bwrap, 0.11.1): bwrap: setting up uid map: Permission denied",)
    )
    probe.answer = MISSING
    assert bwrap_isolation() == NoIsolation(("bubblewrap: not found on PATH",))
    probe.answer = NO_ANSWER
    assert bwrap_isolation() == NoIsolation((f"bubblewrap at {ELSEWHERE}: no answer in 10 s",), transient=True), (
        "a probe that gave no answer in time is not a final answer"
    )
    probe.answer = ON_PATH
    assert bwrap_isolation() == BwrapIsolation(ON_PATH)


# ---- an unconfined launch says so ----


def test_an_unconfined_launch_warns_once_then_says_a_new_reason_at_info(caplog, probe: Probes):
    unconfined = "agents run unconfined on this host, as before: they can read this account's files and credentials"
    with caplog.at_level(logging.INFO, logger=agent_isolation.__name__):
        probe.answer = MISSING
        first = choose_agent_isolation()
        unconfined_launch(first)
        unconfined_launch(first)
        probe.answer = NO_ANSWER
        later = choose_agent_isolation()
        assert isinstance(later, NoIsolation) and later.why != first.why
        unconfined_launch(later)
    said = [(r.levelno, r.getMessage()) for r in caplog.records if r.getMessage().startswith("agents run unconfined")]
    assert said == [
        (logging.WARNING, f"{unconfined} ({first.why})"),
        (logging.INFO, f"{unconfined} ({later.why})"),
    ]


# ---- the launch command line ----


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    (tmp_path / "rw" / "ro").mkdir(parents=True)
    return tmp_path


def test_a_launch_moves_the_marks_into_the_sandbox_and_out_of_bubblewraps_environment(tree):
    policy = BwrapPolicy(read_only=(str(tree),))
    env = {"PATH": "/usr/bin", "HYPERLOOM_REAP_MARK": "m-1", "OTHER": "kept"}
    argv, child_env = BwrapIsolation(ON_PATH).launch(["claude", "-p"], policy, env, marks=("HYPERLOOM_REAP_MARK",))
    assert argv[0] == "/usr/bin/bwrap" and argv[-3:] == ["--", "claude", "-p"]
    assert argv[argv.index("--setenv") : argv.index("--setenv") + 3] == ["--setenv", "HYPERLOOM_REAP_MARK", "m-1"]
    assert child_env == {"PATH": "/usr/bin", "OTHER": "kept"}
    assert env["HYPERLOOM_REAP_MARK"] == "m-1", "the caller's mapping is not changed"
    assert "--die-with-parent" in argv, "kept on the main thread"


def test_a_launch_off_the_main_thread_leaves_out_die_with_parent(tree):
    found: list[list[str]] = []
    worker = threading.Thread(
        target=lambda: found.append(
            BwrapIsolation(ON_PATH).launch(["true"], BwrapPolicy(read_only=(str(tree),)), {})[0]
        )
    )
    worker.start()
    worker.join(10)
    assert found and "--die-with-parent" not in found[0]


def test_a_launch_refuses_a_policy_its_bubblewrap_must_not_run(tree):
    policy = BwrapPolicy(read_only=(str(tree / "rw" / "ro"),), writable=(str(tree / "rw"),))
    BwrapIsolation(ON_PATH).launch(["true"], policy, {})
    with pytest.raises(IsolationRefused) as refused:
        BwrapIsolation(BwrapProbe("/usr/bin/bwrap", (0, 11, 1), ())).launch(["true"], policy, {})
    assert "needs bubblewrap 0.12.0 (this is 0.11.1)" in str(refused.value)


def test_a_mark_with_a_secret_shaped_name_never_reaches_the_command_line(tree):
    with pytest.raises(ValueError, match="never a secret: GH_TOKEN"):
        BwrapIsolation(ON_PATH).launch(
            ["true"], BwrapPolicy(read_only=(str(tree),)), {"GH_TOKEN": "x"}, marks=("GH_TOKEN",)
        )
