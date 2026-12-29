# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""How a session's launches are recorded: from the function the agent runner launches a specialist with, and in each
case (a run with and without bubblewrap) as a command each path really starts can reach this process: the record says
unconfined exactly when the command reaches it."""

from __future__ import annotations

import logging
import os
import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from hyperloom.common.tests._bwrap_host import usable_bwrap
from hyperloom.blackboard.codec import decode, encode
from hyperloom.common.isolation import bwrap, agent_isolation
from hyperloom.common.isolation.bwrap import BwrapProbe
from hyperloom.common.isolation.agent_isolation import (
    ACCOUNT,
    BWRAP,
    NONE,
    REFUSED,
    AccountIsolation,
    AgentIsolation,
    BwrapIsolation,
    IsolationRefused,
    NoIsolation,
)
from hyperloom.common.env_safety import SPECIALIST_USER_ENV, RunAs, RunAsError
from hyperloom.measure.local_templates import launch_env, local_runner_template
from hyperloom.specialist.launch import agent_runner
from hyperloom.specialist.launch.launch_env import LaunchPlace, prepare_launch, resolve_launch_isolation
from hyperloom.sandbox.card_occupancy import CardGuard
from hyperloom.contracts.toolbox import BranchLease
from hyperloom.session import launch_isolation as launch_isolation_module
from hyperloom.session.launch_isolation import (
    LaunchIsolation,
    announce_launch_isolation,
    launch_isolation,
)
from hyperloom.session.local_peers import branch_sandboxes
from hyperloom.specialist import agent_watch, dev_sandbox
from hyperloom.specialist.agent_sandbox import FrameworkProtection
from hyperloom.toolbox import local_hosted
from hyperloom.toolbox.local_hosted import LocalOptions

ACCOUNT_RUN_AS = RunAs(user="hl-specialist", uid=1500, gid=1500, groups=(1500,), home="/home/hl", drop_tool="setpriv")
ON_PATH_PROBE = BwrapProbe("/usr/bin/bwrap", (0, 13, 1), ())
#: Why a specialist runs unconfined where no account is named and no bubblewrap works.
SPECIALIST_WHY = (f"running them as an account: {SPECIALIST_USER_ENV} is not set", "no bwrap")
#: A shell line that prints whether it can read this test process's environment, as an unconfined command can.
REACHES = "if cat /proc/{pid}/environ >/dev/null 2>&1; then echo reached; else echo fenced; fi"
#: Why a sandbox on this host runs unconfined, as the choosers say it.
SANDBOX_WHY = ("running them as an account: an agent sandbox runs its commands as the app's own account", "no bwrap")
#: Why a test on this host runs unconfined, as the choosers say it.
TEST_WHY = ("running them as an account: a test sandbox runs as the app's own account", "no bwrap")


@pytest.fixture(autouse=True)
def unmarked(monkeypatch: pytest.MonkeyPatch) -> None:
    """A process that has probed nothing yet, with no specialist account configured."""

    monkeypatch.setattr(agent_isolation, "_STATE", agent_isolation._Process())
    monkeypatch.setattr(bwrap, "_PROBES", {})
    monkeypatch.delenv(SPECIALIST_USER_ENV, raising=False)


def _runner_gives(monkeypatch: pytest.MonkeyPatch, answer: AgentIsolation | RunAsError) -> None:
    def resolve() -> AgentIsolation:
        if isinstance(answer, RunAsError):
            raise answer
        return answer

    monkeypatch.setattr(launch_isolation_module, "resolve_launch_isolation", resolve)


def test_a_specialist_is_recorded_by_the_function_the_agent_runner_launches_it_with() -> None:
    assert launch_isolation_module.resolve_launch_isolation is agent_runner.resolve_launch_isolation


def test_a_specialist_the_runner_starts_as_an_account_is_recorded_so(monkeypatch: pytest.MonkeyPatch) -> None:
    _runner_gives(monkeypatch, AccountIsolation(ACCOUNT_RUN_AS))

    assert launch_isolation().specialists == ACCOUNT


def test_a_specialist_the_runner_starts_under_bubblewrap_is_recorded_so_and_not_as_unconfined(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _runner_gives(monkeypatch, BwrapIsolation(ON_PATH_PROBE, ("running them as an account: not set",)))
    _choosers_give(monkeypatch, confined=True)

    isolation = launch_isolation()

    assert isolation.specialists == BWRAP
    assert "specialists" not in isolation.problems()
    assert isolation.reasons == (), "the runner's notes are no reason a launch is not isolated"


def _choosers_give(monkeypatch: pytest.MonkeyPatch, *, confined: bool) -> None:
    """The sandbox and test choosers give bubblewrap with their notes (``confined``), else unconfined with their
    reasons."""

    def sandbox() -> BwrapIsolation | NoIsolation:
        return BwrapIsolation(ON_PATH_PROBE, SANDBOX_WHY[:1]) if confined else NoIsolation(SANDBOX_WHY)

    monkeypatch.setattr(launch_isolation_module, "choose_sandbox_isolation", sandbox)

    def test() -> BwrapIsolation | NoIsolation:
        return BwrapIsolation(ON_PATH_PROBE, TEST_WHY[:1]) if confined else NoIsolation(TEST_WHY)

    monkeypatch.setattr(launch_isolation_module, "choose_test_isolation", test)


def test_a_specialist_the_runner_starts_with_no_tier_is_recorded_unconfined_naming_why(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _runner_gives(monkeypatch, NoIsolation(SPECIALIST_WHY))
    _choosers_give(monkeypatch, confined=True)

    isolation = launch_isolation()

    assert (isolation.specialists, isolation.reasons, isolation.required) == (NONE, SPECIALIST_WHY, False)
    assert isolation.problems() == f"specialists run unconfined on this host ({'; '.join(SPECIALIST_WHY)})"


@pytest.mark.parametrize("refusal", [IsolationRefused, lambda why: RunAsError(why[0])], ids=["no-tier", "run-as"])
def test_a_specialist_the_runner_would_refuse_is_recorded_refused_with_the_runners_reason(
    refusal: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(SPECIALIST_USER_ENV, "hl-specialist")
    _runner_gives(monkeypatch, refusal(("running a specialist as another user needs root or CAP_SETUID",)))
    _choosers_give(monkeypatch, confined=True)

    isolation = launch_isolation()

    assert (isolation.specialists, isolation.required) == (REFUSED, True)
    assert isolation.reasons == ("running a specialist as another user needs root or CAP_SETUID",)
    assert isolation.problems() == (
        "specialists will be refused (running a specialist as another user needs root or CAP_SETUID)"
    )


def test_sandboxes_and_tests_on_this_hosts_cards_are_recorded_under_bubblewrap_where_their_choosers_give_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _runner_gives(monkeypatch, AccountIsolation(ACCOUNT_RUN_AS))
    _choosers_give(monkeypatch, confined=True)

    isolation = launch_isolation()

    assert isolation == LaunchIsolation(ACCOUNT, BWRAP, BWRAP, False, ())
    assert isolation.problems() == ""


def test_sandboxes_and_tests_on_this_hosts_cards_are_recorded_unconfined_naming_why_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _runner_gives(monkeypatch, AccountIsolation(ACCOUNT_RUN_AS))
    _choosers_give(monkeypatch, confined=False)

    isolation = launch_isolation()

    assert isolation == LaunchIsolation(ACCOUNT, NONE, NONE, False, (*SANDBOX_WHY, *TEST_WHY[:1]))
    assert isolation.problems() == (
        f"agent and dev sandboxes and tests run unconfined on this host ({'; '.join((*SANDBOX_WHY, TEST_WHY[0]))})"
    )


def test_the_record_reads_back_as_the_report_writes_it() -> None:
    isolation = LaunchIsolation(ACCOUNT, NONE, BWRAP, True, ("no bwrap",))

    assert isolation.to_document() == {
        "specialists": ACCOUNT,
        "sandboxes": NONE,
        "tests": BWRAP,
        "required": True,
        "reasons": ["no bwrap"],
    }
    assert isolation.line() == "agent isolation: specialists account, sandboxes none, tests bwrap: no bwrap"


def test_agents_on_another_node_are_recorded_and_said_to_run_unconfined_whatever_isolates_them_here(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _runner_gives(monkeypatch, AccountIsolation(ACCOUNT_RUN_AS))
    _choosers_give(monkeypatch, confined=True)

    isolation = launch_isolation(("node-b", "node-c"))
    with caplog.at_level(logging.INFO, logger=launch_isolation_module.__name__):
        announce_launch_isolation(isolation)

    assert isolation.sandboxes == BWRAP and encode(isolation)["nodes"] == ["node-b", "node-c"]
    assert decode(LaunchIsolation, encode(isolation)) == isolation, "the manifest's record reads back"
    assert isolation.line().endswith("tests bwrap, agents on node-b, node-c none")
    [said] = _said(caplog)
    assert said.levelno == logging.WARNING
    assert said.getMessage().startswith(
        "agents on node-b, node-c run unconfined in the node's container: they can read"
    )
    assert "nodes" not in encode(launch_isolation()), "a session on one node records no node"


def _said(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [record for record in caplog.records if record.name == launch_isolation_module.__name__]


def test_a_session_that_launches_some_unconfined_says_so_once_at_warning(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger=launch_isolation_module.__name__):
        announce_launch_isolation(LaunchIsolation(NONE, NONE, NONE, False, SPECIALIST_WHY))

    [said] = _said(caplog)
    assert said.levelno == logging.WARNING
    assert said.getMessage() == (
        f"specialists and agent and dev sandboxes and tests run unconfined on this host ({'; '.join(SPECIALIST_WHY)}):"
        " they can read this account's files and credentials, as before"
    )


def test_a_session_whose_specialists_would_be_refused_says_so_and_not_that_they_run(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO, logger=launch_isolation_module.__name__):
        announce_launch_isolation(LaunchIsolation(REFUSED, BWRAP, BWRAP, True, ("needs root",)))

    [said] = _said(caplog)
    assert (said.levelno, said.getMessage()) == (logging.WARNING, "specialists will be refused (needs root)")


def test_a_session_that_launches_nothing_unconfined_says_how_at_info(caplog: pytest.LogCaptureFixture) -> None:
    isolation = LaunchIsolation(ACCOUNT, BWRAP, BWRAP, True, ())

    with caplog.at_level(logging.INFO, logger=launch_isolation_module.__name__):
        announce_launch_isolation(isolation)

    [said] = _said(caplog)
    assert (said.levelno, said.getMessage()) == (logging.INFO, isolation.line())


# -- what a command really launched on this host reaches --------------------------------------------------------------


async def test_the_record_of_the_sandboxes_is_what_a_dev_command_on_this_host_reaches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The dev sandbox the local backend builds runs one command: unconfined, it reads this process's environment,
    and the record must say so; confined, it cannot, and the record must not, unless that one sandbox's own paths
    could not be bound (on bubblewrap before 0.12.0 a path below the agent-writable /tmp, as ``tmp_path`` is), which it
    says itself. The watch the sandbox starts for this process is ended with the test: left running, it is a child
    every later test of this process counts."""

    watches: dict[int, tuple[subprocess.Popen[bytes], Path]] = {}
    monkeypatch.setattr(agent_watch, "_watches", watches)
    monkeypatch.setattr(agent_watch, "_sandboxes", {})
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "local-tmp"))
    (tmp_path / "local-tmp").mkdir()
    monkeypatch.setattr(dev_sandbox, "framework_protection", FrameworkProtection)
    worktree = SimpleNamespace(path=tmp_path / "worktree", linked=(), admin=None, holds=lambda component: False)
    worktree.path.mkdir()
    setup: Any = SimpleNamespace(processes=None, agents=())
    sandboxes = branch_sandboxes(setup, lambda branch: worktree)  # type: ignore[arg-type,return-value]
    sandbox = sandboxes.dev("b1", BranchLease("lease-1", "b1", (0,), tmp_path / "lease", {}, 0))
    try:
        ran = await sandbox.run(REACHES.format(pid=os.getpid()), tmp_path, {}, 60)
    finally:
        await sandbox.stop()
        for process, _registry in watches.values():
            process.terminate()
            process.wait(timeout=30)

    assert ran.returncode == 0, ran.output
    reached = ran.output.split()[-1] == "reached"
    recorded, own = launch_isolation().sandboxes, getattr(sandbox, "isolation", None)
    own_paths_refused = recorded == BWRAP and isinstance(own, NoIsolation)
    assert reached == (recorded == NONE or own_paths_refused), ran.output
    assert not own_paths_refused or "below the agent-writable /tmp" in own.why, own


def test_the_record_of_the_tests_is_what_a_test_sandbox_on_this_host_reaches(tmp_path: Path) -> None:
    """A measurement sandbox made by the provider the local toolbox makes starts its command: unconfined, it reads
    this process's environment, and the record must say so; confined, it cannot, and the record must not."""

    line = REACHES.format(pid=os.getpid())
    probe = ("/bin/sh", "-c", f'({line}) > "$HYPERLOOM_SANDBOX_ROOT/out/reached"')
    template = replace(local_runner_template("runner-1", gpus=0, envs=launch_env()), command=probe)
    session: Any = SimpleNamespace(session_dir=str(tmp_path / "session"), hostname="node-1")
    options = LocalOptions(framework_configs="", card_guard=CardGuard.OBSERVE)
    provider = local_hosted._provider(session, (0,), template, options, None)
    sandbox = provider.create(template.name, role="measurement", timeout_sec=60, metadata={})
    try:
        process, status = sandbox._startup  # type: ignore[attr-defined]
        assert status.wait_exit(process, None) == 0
        seen = sandbox.read_file("/out/reached").decode().strip()
    finally:
        sandbox.kill()

    assert seen in ("reached", "fenced")
    assert (seen == "reached") == (launch_isolation().tests == NONE)


# -- the cases, through the real choosers and real bubblewrap --------------------------------------------------------

#: The cases a run's launches are in: the real bubblewrap on ``PATH``, or none there.
CASES = ("local-bwrap", "local-no-bwrap")


def _enter_case(case: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make this process ``case`` with no specialist account: the real bubblewrap on ``PATH``, or none there."""

    if case == "local-bwrap":
        usable_bwrap()
        return
    no_bwrap = tmp_path / "no-bwrap-bin"
    no_bwrap.mkdir()
    monkeypatch.setenv("PATH", str(no_bwrap))


@pytest.mark.agent_isolation
@pytest.mark.parametrize("case", CASES)
def test_the_record_of_the_specialists_is_what_a_specialist_the_runner_launches_reaches(
    case: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A specialist launched as the agent runner launches one, through the tier its chooser gives now: unconfined, it
    reads this process's environment, and the record must say so; under bubblewrap it cannot, and the record must
    not; where it must be isolated and cannot be, it is not launched at all, and the record says refused."""

    _enter_case(case, tmp_path, monkeypatch)
    recorded = launch_isolation().specialists
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    cmd = ["/bin/sh", "-c", REACHES.format(pid=os.getpid())]
    env = {"PATH": "/usr/bin:/bin"}
    try:
        tier = resolve_launch_isolation()
    except IsolationRefused:
        assert recorded == REFUSED
        return
    prepared = prepare_launch(tier, LaunchPlace(workspace), cmd, env)
    try:
        spawn = prepared.local(cmd, env)
        ran = subprocess.run(
            spawn.argv, env=spawn.env, capture_output=True, text=True, timeout=60, check=False, **spawn.kwargs
        )
    finally:
        prepared.release()

    assert ran.returncode == 0, ran.stderr
    assert (ran.stdout.split()[-1] == "reached") == (recorded == NONE), (recorded, ran.stdout, ran.stderr)
    assert recorded in (BWRAP, NONE)
