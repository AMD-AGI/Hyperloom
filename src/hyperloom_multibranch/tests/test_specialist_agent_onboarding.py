# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import asyncio
import json
import os
import stat
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from hyperloom_multibranch.specialist import agent_onboarding
from hyperloom_multibranch.specialist.agent_onboard import cli_onboard
from hyperloom_multibranch.specialist.agent_onboarding import (
    ATTEMPTS,
    GATEWAY_PAUSE_SECONDS,
    RETRY_SECONDS,
    AgentSpec,
    AttemptFailed,
    OnboardingSetup,
    fetch_source,
    gateway_wait,
    make_ready,
    split_source,
)
from hyperloom_multibranch.specialist.agent_session import AgentCommand
from hyperloom_multibranch.specialist.runtime import PreflightFailed
from hyperloom_multibranch.tests.agent_rig import Onboarder, Process, Sandbox, _setup

SPEC = AgentSpec(
    model="/models/Qwen3-14B-FP8",
    framework="sglang",
    tp=1,
    precision="fp8",
    gpu_type="mi355x",
    workload={"kind": "inferencex", "isl": 1024, "osl": 1024, "conc": 64},
    metric="output_throughput",
    server_args="--tp 1",
    envs={},
    workspace="/ws/sglang",
    cards=(7,),
    seconds=3600.0,
    port=31100,
)


def _agent_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "agent-repo"
    repo.mkdir()
    (repo / "README.md").write_text("run: python3 -m agent\n", encoding="utf-8")
    for argv in (
        ["git", "init", "-q"],
        ["git", "add", "."],
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "init"],
    ):
        subprocess.run(argv, cwd=repo, check=True)
    return repo


def _manifest(**overrides: Any) -> str:
    document: dict[str, Any] = {
        "source": "agent",
        "commit": "c",
        "install": ["pip install -e ."],
        "config_file": "campaign.json",
        "config": {"model": SPEC.model, "workspace_root": SPEC.workspace},
        "launch": "python3 -m agent run",
        "keep": {"path": "run/session.json", "field": "keeps"},
        "config_source": None,
        "summary_field": "",
        "needs": [],
    }
    document.update(overrides)
    return "Here it is:\n```json\n" + json.dumps(document) + "\n```"


async def test_an_agent_is_fetched_onboarded_configured_installed_and_started(tmp_path: Path) -> None:
    repo, process = _agent_repo(tmp_path), Process(None)
    sandbox, onboard = Sandbox([process], keep="run/session.json"), Onboarder([_manifest()])

    ready = await make_ready(str(repo), SPEC, tmp_path / "agent", _setup(sandbox, onboard))

    assert ready.process is process and ready.manifest.launch == "python3 -m agent run"
    assert json.loads((ready.source_dir / "campaign.json").read_text())["workspace_root"] == SPEC.workspace
    assert [command for command, _cwd, _env in sandbox.ran] == ["pip install -e .", "python3 -m agent run"]
    shim = Path(sandbox.ran[-1][2]["PATH"].split(os.pathsep)[0]) / "docker"
    assert os.access(shim, os.X_OK)
    assert '"workspace": "/ws/sglang"' in onboard.prompts[0] and str(repo) in onboard.prompts[0]
    assert f"checkout, {ready.source_dir}, fetched from {repo}" in onboard.prompts[0]


async def test_an_onboarded_agent_is_never_told_why_no_source_change_can_be_kept(tmp_path: Path) -> None:
    spec = replace(SPEC, source_unkept="the image's sglang names no upstream commit")
    sandbox, onboard = Sandbox([Process(None)], keep="run/session.json"), Onboarder([_manifest()])

    ready = await make_ready(str(_agent_repo(tmp_path)), spec, tmp_path / "agent", _setup(sandbox, onboard))

    assert spec.source_unkept not in onboard.prompts[0]
    assert ready.source_unkept == ""


async def test_each_failed_attempt_reaches_the_next_prompt_and_three_give_up(tmp_path: Path) -> None:
    repo = _agent_repo(tmp_path)
    sandbox = Sandbox([Process(127, "agent: command not found\n")], installs=(1,))
    onboard = Onboarder(["no json here", _manifest(install=["pip install agent"]), _manifest(install=[])])

    with pytest.raises(PreflightFailed) as failed:
        await make_ready(str(repo), SPEC, tmp_path / "agent", _setup(sandbox, onboard))

    reasons = failed.value.reasons
    assert len(reasons) == 3
    assert reasons[0].startswith("attempt 1: the manifest")
    assert reasons[1].startswith("attempt 2: install `pip install agent` exited 1") and "no matching" in reasons[1]
    assert reasons[2].startswith("attempt 3: `python3 -m agent run` exited 127") and "not found" in reasons[2]
    assert reasons[0] in onboard.prompts[1] and reasons[1] in onboard.prompts[2]


class _Usage:
    def __init__(self) -> None:
        self.recorded: list = []

    async def record_llm_usage(self, usage) -> None:
        self.recorded.append(usage)


# Stands in for the onboarding Claude CLI behind a gateway that cannot be reached: its first FAKE_DOWN runs retry their
# model call ten times and give up on the proxy tunnel, as the CLI does, every later one answers the manifest.
OUTAGE_CLI = """#!{python}
import json, os, sys
sys.stdin.read()
runs = os.environ["FAKE_RUNS"]
count = int(open(runs).read()) if os.path.exists(runs) else 0
open(runs, "w").write(str(count + 1))
print(json.dumps({{"type": "system", "subtype": "init", "session_id": f"s-{{count}}"}}))
if count < int(os.environ["FAKE_DOWN"]):
    for attempt in range(1, 11):
        retry = {{"type": "system", "subtype": "api_retry", "attempt": attempt, "max_retries": 10, "error_status": None}}
        print(json.dumps(retry))
    text = "API Error: Unable to connect to API (ERR_PROXY_TUNNEL)"
    message = {{"id": "m0", "model": "<synthetic>", "content": [{{"type": "text", "text": text}}]}}
    print(json.dumps({{"type": "assistant", "message": message, "is_api_error_message": True}}))
    print(json.dumps({{"type": "result", "is_error": True, "result": text, "session_id": f"s-{{count}}"}}))
    sys.exit(1)
message = {{"id": "m1", "model": "claude-sonnet-5-5", "content": []}}
print(json.dumps({{"type": "assistant", "message": message, "session_id": f"s-{{count}}"}}))
print(json.dumps({{"type": "result", "is_error": False, "result": {answer!r}, "session_id": f"s-{{count}}"}}))
"""


class _Clock:
    """A clock that moves only when the preflight sleeps."""

    def __init__(self) -> None:
        self.now, self.waits = 0.0, []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.waits.append(seconds)
        self.now += seconds


def _outage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, down: int
) -> tuple[OnboardingSetup, _Clock, Path, Process]:
    cli = tmp_path / "claude"
    cli.write_text(OUTAGE_CLI.format(python=sys.executable, answer=_manifest()), encoding="utf-8")
    cli.chmod(0o755)
    runs = tmp_path / "runs"
    env = {"PATH": os.environ.get("PATH", ""), "FAKE_RUNS": str(runs), "FAKE_DOWN": str(down)}
    onboard = cli_onboard(AgentCommand("claude", str(cli), "claude-sonnet-5-5"), env, "b01", _Usage())
    clock, process = _Clock(), Process(None)
    sandbox = Sandbox([process], keep="run/session.json")
    monkeypatch.setattr(agent_onboarding, "monotonic", clock)
    return OnboardingSetup(sandbox, onboard, sleep=clock.sleep), clock, runs, process


async def test_a_gateway_outage_longer_than_every_attempt_is_waited_out_and_the_agent_onboards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup, clock, runs, process = _outage(tmp_path, monkeypatch, down=ATTEMPTS + 2)

    ready = await make_ready(str(_agent_repo(tmp_path)), SPEC, tmp_path / "agent", setup)

    assert ready.process is process
    assert runs.read_text() == str(ATTEMPTS + 3)
    assert clock.waits == sorted(clock.waits) and clock.waits[0] == RETRY_SECONDS


async def test_a_gateway_outage_is_waited_out_for_half_the_branch_s_time_then_spends_the_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup, clock, _runs, _process = _outage(tmp_path, monkeypatch, down=1000)

    with pytest.raises(PreflightFailed) as failed:
        await make_ready(str(_agent_repo(tmp_path)), SPEC, tmp_path / "agent", setup)

    assert len(failed.value.reasons) == ATTEMPTS
    assert all("ERR_PROXY_TUNNEL" in reason for reason in failed.value.reasons)
    wait = gateway_wait(SPEC)
    assert wait == SPEC.seconds / 2
    assert wait - GATEWAY_PAUSE_SECONDS < clock.now <= wait + RETRY_SECONDS * (ATTEMPTS - 1)


async def test_an_agent_started_by_a_preflight_that_is_cancelled_is_killed(tmp_path: Path) -> None:
    repo, process = _agent_repo(tmp_path), Process(None)
    sandbox, onboard = Sandbox([process]), Onboarder([_manifest()])
    setup = OnboardingSetup(sandbox, onboard, start_seconds=30.0, poll_seconds=0.05)

    preflight = asyncio.create_task(make_ready(str(repo), SPEC, tmp_path / "agent", setup))
    await asyncio.sleep(0.5)
    preflight.cancel()

    with pytest.raises(asyncio.CancelledError):
        await preflight
    assert process.killed


def _git_out(cwd: Path, *argv: str) -> str:
    return subprocess.run(["git", *argv], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


async def test_a_source_tree_outside_git_is_copied_and_committed_once(tmp_path: Path) -> None:
    host = _agent_repo(tmp_path)
    tree = host / "src" / "vendored"
    files = ("agent/__init__.py", "docs/guide.md")
    for name in (*files, "__pycache__/component.pyc"):
        (tree / name).parent.mkdir(parents=True, exist_ok=True)
        (tree / name).write_text("x", encoding="utf-8")
    checkout = tmp_path / "checkout"

    commit = await fetch_source(str(tree), checkout)

    assert all((checkout / name).is_file() for name in files) and not (checkout / "__pycache__").exists()
    assert commit == _git_out(checkout, "rev-parse", "HEAD")
    assert _git_out(host, "rev-parse", "HEAD") in _git_out(checkout, "log", "-1", "--format=%B")
    (tree / files[0]).write_text("changed", encoding="utf-8")
    assert await fetch_source(str(tree), checkout) == commit
    assert (checkout / files[0]).read_text(encoding="utf-8") == "x"


async def test_a_bare_repository_source_is_cloned_not_copied(tmp_path: Path) -> None:
    repo = _agent_repo(tmp_path)
    bare = tmp_path / "agent.git"
    subprocess.run(["git", "clone", "-q", "--bare", str(repo), str(bare)], check=True)

    commit = await fetch_source(str(bare), tmp_path / "checkout")

    assert commit == _git_out(repo, "rev-parse", "HEAD")
    assert sorted(path.name for path in (tmp_path / "checkout").iterdir()) == [".git", "README.md"]


def test_a_source_ref_follows_its_last_at_unless_that_names_a_host() -> None:
    assert split_source("https://github.com/acme/agent@v1.2") == ("https://github.com/acme/agent", "v1.2")
    assert split_source("git@github.com:acme/agent.git") == ("git@github.com:acme/agent.git", "")
    assert split_source("/shared/agent") == ("/shared/agent", "")
    assert split_source("https://github.com/acme/agent.git@feature/x") == (
        "https://github.com/acme/agent.git",
        "feature/x",
    )
    assert split_source("ssh://git@github.com/acme/agent.git") == ("ssh://git@github.com/acme/agent.git", "")
    assert split_source("ssh://git@github.com/acme/agent@v1") == ("ssh://git@github.com/acme/agent", "v1")
    assert split_source("git@github.com:acme/agent.git@v1") == ("git@github.com:acme/agent.git", "v1")
    assert split_source("/shared/agent@feature/x") == ("/shared/agent", "feature/x")


async def test_a_ref_that_cannot_be_checked_out_fails_every_attempt(tmp_path: Path) -> None:
    repo = _agent_repo(tmp_path)
    sandbox, onboard = Sandbox([Process(None)] * 3, keep="run/session.json"), Onboarder([_manifest()] * 3)

    with pytest.raises(PreflightFailed) as failed:
        await make_ready(f"{repo}@no-such-ref", SPEC, tmp_path / "agent", _setup(sandbox, onboard))

    assert all("checking out no-such-ref" in reason for reason in failed.value.reasons)
    assert not sandbox.ran


# -- the agent's directory is the group's, and its checkout's config is not this host's ------------------------------
def _mode(path: Path) -> int:
    return stat.S_IMODE(os.lstat(path).st_mode)


def _vendored(tmp_path: Path) -> Path:
    """A source tree outside git: a ``0755`` package with a ``0644`` module and a ``0755`` script."""
    tree = tmp_path / "vendored"
    (tree / "pkg").mkdir(parents=True)
    for name, mode in (("run.py", 0o644), ("run.sh", 0o755)):
        (tree / "pkg" / name).write_text("x", encoding="utf-8")
        (tree / "pkg" / name).chmod(mode)
    for directory in (tree / "pkg", tree):
        directory.chmod(0o755)
    return tree


async def _copy_under_umask_022(tree: Path, checkout: Path) -> None:
    previous = os.umask(0o022)
    try:
        await fetch_source(str(tree), checkout)
    finally:
        os.umask(previous)


def _private(tmp_path: Path) -> tuple[Path, Path]:
    """A ``0700`` directory and a ``0600`` file outside the agent's directory, the account's own."""
    secret = tmp_path / "private"
    secret.mkdir(mode=0o700)
    (secret / "key").write_text("k", encoding="utf-8")
    (secret / "key").chmod(0o600)
    secret.chmod(0o700)
    return secret, secret / "key"


@pytest.mark.parametrize("shared", [True, False], ids=["shared", "private"])
async def test_a_copy_follows_no_link_at_the_checkout_s_name(tmp_path: Path, shared: bool) -> None:
    tmp_path.chmod(0o2775 if shared else 0o755)
    secret, key = _private(tmp_path)
    agent = tmp_path / "agent"
    agent.mkdir()
    agent.chmod(0o2775 if shared else 0o755)
    (agent / "copied").symlink_to(secret)
    tree = _vendored(tmp_path)

    with pytest.raises(OSError):
        await _copy_under_umask_022(tree, agent / "copied")

    assert (_mode(secret), _mode(key)) == (0o700, 0o600)
    assert sorted(path.name for path in secret.iterdir()) == ["key"]


async def test_a_link_in_the_source_tree_is_copied_as_the_link(tmp_path: Path) -> None:
    tmp_path.chmod(0o2775)
    secret, key = _private(tmp_path)
    tree = _vendored(tmp_path)
    (tree / "pkg" / "to-dir").symlink_to(secret)
    (tree / "pkg" / "to-file").symlink_to(key)
    checkout = tmp_path / "agent" / "copied"

    await _copy_under_umask_022(tree, checkout)

    for name, target in (("to-dir", secret), ("to-file", key)):
        assert (checkout / "pkg" / name).is_symlink() and (checkout / "pkg" / name).readlink() == target
    assert (_mode(secret), _mode(key)) == (0o700, 0o600)
    assert (_mode(checkout), _mode(checkout / "pkg"), _mode(checkout / "pkg" / "run.py")) == (0o2775, 0o2775, 0o664)


@pytest.mark.skipif(os.geteuid() != 0, reason="a checkout of another owner needs root to chown")
async def test_a_checkout_another_account_of_the_group_made_is_read_with_no_program_of_its_config_run(
    tmp_path: Path,
) -> None:
    checkout, source = tmp_path / "agent" / "src", str(_agent_repo(tmp_path))
    commit = await fetch_source(source, checkout)
    ran = tmp_path / "ran"
    program = tmp_path / "recording-filter"
    program.write_text(f"#!/bin/sh\necho ran >> {ran}\ncat\n")
    program.chmod(0o755)
    with (checkout / ".git" / "config").open("a") as config:
        config.write(f'[filter "own"]\n\tclean = {program}\n\tsmudge = {program}\n')
    (checkout / ".gitattributes").write_text("* filter=own\n")
    (checkout / "README.md").unlink()
    # An earlier attempt, or the run's earlier leg, was another account of the group.
    for path in (checkout, *checkout.rglob("*")):
        os.lchown(path, 65534, 65534)

    again = await fetch_source(source, checkout)
    checked = await agent_onboarding._checkout_git(["git", "checkout", "--", "README.md"], checkout)

    assert again == commit
    assert checked.returncode == 0, checked.output
    assert not ran.exists(), ran.read_text()


async def test_a_checkout_whose_commit_cannot_be_read_fails_the_attempt_naming_it(tmp_path: Path) -> None:
    checkout = tmp_path / "agent" / "src"
    subprocess.run(["git", "init", "-q", str(checkout)], check=True)  # an attempt cut short before its clone fetched

    with pytest.raises(AttemptFailed, match=f"reading the commit of {checkout}"):
        await fetch_source(str(_agent_repo(tmp_path)), checkout)
