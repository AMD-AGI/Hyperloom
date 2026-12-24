# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The remote agent sandbox against a sandbox whose commands run on this host, so its launcher and kill scripts run."""

import asyncio
import os
import shutil
import signal
import stat
import sys
import time
from dataclasses import replace
from pathlib import Path

import pytest

from hyperloom.sandbox.socket import SandboxGone, SandboxUnavailable
from hyperloom.sandbox.launch_line import LaunchLineSandbox, NodeUnreached, held_on_node
from hyperloom.common.outside_facts import SGLANG_JIT_CACHE_ENV
from hyperloom.specialist.agent_sandbox import TIMED_OUT
from hyperloom.specialist.agent_watch import MARKER, marked_pids, sandbox_pids
from hyperloom.specialist.remote_sandbox import (
    CLI_PROCESS_DIR,
    LOST,
    PROCESS_MARKER,
    SANDBOX_TMP,
    RemoteAgentSandbox,
    claude_config_dir,
    end_marked,
    end_under,
    forget_cli_processes,
    forwarded_env,
)
from hyperloom.specialist.tests.test_specialist_agent_sandbox import _end, _escape, _until
from hyperloom.tests.subprocess_sandbox import SubprocessSandbox


def _remote(tmp_path: Path, sandbox: SubprocessSandbox | None = None, **forwarded: str) -> RemoteAgentSandbox:
    return RemoteAgentSandbox(
        sandbox or SubprocessSandbox(),
        tmp_path / "sandbox",
        (tmp_path / "worktree" / "python",),
        cards=2,
        forwarded=forwarded,
        grace_seconds=1.0,
        poll_seconds=0.05,
        probe_seconds=0.0,
    )


async def _ended(process, seconds: float = 10.0) -> None:
    until = time.monotonic() + seconds
    while process.returncode is None and time.monotonic() < until:
        await process.output()
        time.sleep(0.05)
    assert process.returncode is not None


async def test_a_command_runs_on_the_sandboxs_environment_with_only_what_is_forwarded(tmp_path):
    remote = _remote(tmp_path, ANTHROPIC_API_KEY="forwarded")
    cwd = tmp_path / "work"
    cwd.mkdir()
    shim = tmp_path / "agent" / "bin"
    shown = "pwd; echo PATH=$PATH; env | sort"
    env = {"PATH": f"{shim}{os.pathsep}{os.environ['PATH']}", "OWN": "1", "HIP_VISIBLE_DEVICES": "5"}

    done = await remote.run(shown, cwd, env, timeout=10)

    lines = done.output.splitlines()
    assert done.returncode == 0 and lines[0] == str(cwd)
    assert lines[1] == f"PATH={shim}{os.pathsep}{os.environ['PATH']}"
    assert {"OWN=1", "IMAGE_ONLY=yes", "ANTHROPIC_API_KEY=forwarded", "TMPDIR=/tmp/hl", "IS_SANDBOX=1"} <= set(lines)
    assert f"PYTHONPATH={tmp_path / 'worktree' / 'python'}" in lines
    assert f"CLAUDE_CONFIG_DIR={claude_config_dir(remote.root)}" in lines and f"HOME={remote.root / 'home'}" in lines
    assert "HIP_VISIBLE_DEVICES=0,1" in lines and "ROCR_VISIBLE_DEVICES=6,7" in lines
    assert f"{MARKER}={remote.root}" in lines and f"{PROCESS_MARKER}={remote.root}/1" in lines
    assert not any(line.startswith("HL_") for line in lines)


async def test_a_branch_in_a_nodes_container_is_pinned_to_the_cards_it_was_given_there(tmp_path):
    """A node's container shows every card of the node, and may hold another branch on the cards this one has not."""
    remote = RemoteAgentSandbox(
        SubprocessSandbox(),
        tmp_path / "sandbox",
        (),
        cards=2,
        node_cards=(4, 6),
        grace_seconds=1.0,
        poll_seconds=0.05,
        probe_seconds=0.0,
    )
    cwd = tmp_path / "work"
    cwd.mkdir()

    done = await remote.run("env | sort", cwd, {"ROCR_VISIBLE_DEVICES": "0", "HIP_VISIBLE_DEVICES": "5"}, timeout=10)

    lines = done.output.splitlines()
    assert done.returncode == 0
    assert "ROCR_VISIBLE_DEVICES=4,6" in lines and "HIP_VISIBLE_DEVICES=0,1" in lines
    assert f"TMPDIR={remote.tmp}" in lines


async def test_a_nodes_container_entered_by_its_launch_line_runs_and_ends_a_branchs_commands(tmp_path):
    """The sandbox of a branch placed on another node: the same launcher and kill scripts, started by the node's launch
    line, which carries nothing of this host's environment across. The node holds its credentials itself: a
    forwarded one, and one a caller put in a command's environment, are named to it and their values stay here."""
    crossed = tmp_path / "crossed"
    held = ("ANTHROPIC_API_KEY=node-key", "HF_TOKEN=node-token")
    line = ("env", "-i", f"PATH={os.environ['PATH']}", *held, "bash", "-c", 'tee -a "$0" | "$@"', str(crossed))
    remote = RemoteAgentSandbox(
        LaunchLineSandbox("node-b", line),
        tmp_path / "sandbox",
        (),
        cards=1,
        node_cards=(3,),
        forwarded={"ANTHROPIC_API_KEY": "forwarded", "ANTHROPIC_BASE_URL": "https://gateway"},
        grace_seconds=1.0,
        poll_seconds=0.05,
        probe_seconds=0.0,
    )
    said = "echo $ROCR_VISIBLE_DEVICES $ANTHROPIC_API_KEY $HF_TOKEN $ANTHROPIC_BASE_URL; exit 3"

    done = await remote.run(said, tmp_path, {"HF_TOKEN": "a-caller's"}, timeout=20)
    first = await remote.start("sleep 300", tmp_path, {})
    second = await remote.start("setsid sleep 300 & wait", tmp_path, {})
    await first.kill()

    assert (done.returncode, done.output.strip()) == (3, "3 node-key node-token https://gateway")
    assert first.returncode == 128 + signal.SIGTERM and second.returncode is None
    await remote.stop()
    await _ended(second)
    assert marked_pids(str(remote.root)) == []
    carried = crossed.read_text()
    assert "forwarded" not in carried and "a-caller's" not in carried and "https://gateway" in carried


async def test_a_branch_s_command_does_not_start_on_a_node_that_lacks_its_credential(tmp_path):
    """The refusal names the credential the node lacks, and no value; nothing of the sandbox's own is taken for one."""
    node = LaunchLineSandbox("node-b", ("env", "-i", f"PATH={os.environ['PATH']}", "HF_TOKEN=node-token"))
    forwarded = {"ANTHROPIC_API_KEY": "forwarded", "HF_TOKEN": "home-token"}
    remote = RemoteAgentSandbox(node, tmp_path / "sandbox", (), cards=1, node_cards=(3,), forwarded=forwarded)

    with pytest.raises(OSError, match="does not hold: ANTHROPIC_API_KEY \\(") as refused:
        await remote.start("sleep 300", tmp_path, {})

    assert not any(value in str(refused.value) for value in ("forwarded", "home-token", "node-token", "HF_TOKEN"))
    assert marked_pids(str(remote.root)) == []
    own = replace(remote, forwarded={}).env({"PATH": "/opt/tool/bin"})
    assert [name for name in own if held_on_node(name)] == []


def test_two_branches_in_one_nodes_container_have_a_temporary_directory_each(tmp_path):
    one, other = (
        RemoteAgentSandbox(SubprocessSandbox(), tmp_path / name, (), cards=1, node_cards=(card,))
        for name, card in (("b01", 0), ("b02", 1))
    )

    assert one.tmp != other.tmp and one.tmp.startswith(f"{SANDBOX_TMP}-")
    assert one.env({})["TMPDIR"] == one.tmp and one.env({})[SGLANG_JIT_CACHE_ENV] == f"{one.tmp}/sglang-jit"
    assert _remote(tmp_path).tmp == SANDBOX_TMP


async def test_a_branch_in_a_nodes_container_keeps_its_home_and_its_caches_on_the_nodes_own_disk(tmp_path):
    """What a command keeps under its home and its cache directory is no part of a session's record, and thousands of
    files: in a node's container neither is below the root, which is in the session directory. The agent CLI's
    directory is, as this host reads its transcripts there."""
    remote = RemoteAgentSandbox(
        SubprocessSandbox(),
        tmp_path / "sandbox",
        (),
        cards=1,
        node_cards=(3,),
        grace_seconds=1.0,
        poll_seconds=0.05,
        probe_seconds=0.0,
    )
    own = Path(remote.tmp)
    kept = 'touch "$HOME/built" "$XDG_CACHE_HOME/compiled" "$CLAUDE_CONFIG_DIR/said" && env | sort'

    try:
        done = await remote.run(kept, tmp_path, {}, timeout=10)
        made = sorted(entry.name for entry in own.iterdir())
        held = (own / "home" / "built").is_file() and (own / "cache" / "compiled").is_file()
    finally:
        shutil.rmtree(own, ignore_errors=True)

    lines = done.output.splitlines()
    assert done.returncode == 0 and held and made == ["cache", "home"]
    assert f"HOME={own / 'home'}" in lines and f"XDG_CACHE_HOME={own / 'cache'}" in lines
    assert f"CLAUDE_CONFIG_DIR={claude_config_dir(remote.root)}" in lines
    assert sorted(entry.name for entry in remote.root.iterdir()) == ["bin", "home", "logs", "run"]
    assert [entry.name for entry in (remote.root / "home").iterdir()] == [".claude"]
    assert (remote.home, remote.cache_root) == (own / "home", own / "cache")
    platform = _remote(tmp_path / "platform")
    assert (platform.home, platform.cache_root) == (platform.root / "home", platform.root / "cache")


async def test_a_stopped_branch_in_a_nodes_container_leaves_no_file_of_the_agent_clis_processes(tmp_path):
    """The agent CLI keeps a file for each of its processes below its directory, a key of the process among them, and
    that directory is in the session directory. They are removed once the sandbox's processes are known to have
    ended, not before; the transcripts beside them stay."""
    remote = RemoteAgentSandbox(
        SubprocessSandbox(),
        tmp_path / "sandbox",
        (),
        cards=1,
        node_cards=(3,),
        grace_seconds=1.0,
        poll_seconds=0.05,
        probe_seconds=0.0,
    )
    config = claude_config_dir(remote.root)
    kept = (
        'mkdir -p "$CLAUDE_CONFIG_DIR/sessions" "$CLAUDE_CONFIG_DIR/projects/work" && '
        'touch "$CLAUDE_CONFIG_DIR/sessions/7.ab.key" "$CLAUDE_CONFIG_DIR/sessions/7.json" '
        '"$CLAUDE_CONFIG_DIR/projects/work/said.jsonl"'
    )

    try:
        made = await remote.run(kept, tmp_path, {}, timeout=10)
        running = await remote.start("sleep 300", tmp_path, {})
        while_it_runs = sorted(entry.name for entry in (config / CLI_PROCESS_DIR).iterdir())
        await remote.stop()
        await _ended(running)
    finally:
        shutil.rmtree(remote.tmp, ignore_errors=True)

    assert made.returncode == 0 and while_it_runs == ["7.ab.key", "7.json"]
    assert list((config / CLI_PROCESS_DIR).iterdir()) == []
    assert (config / "projects" / "work" / "said.jsonl").is_file()


def test_a_link_in_the_place_of_the_agent_clis_process_directory_is_left_alone(tmp_path):
    """An agent that put a link to its transcripts there loses none of them."""
    config = tmp_path / ".claude"
    (config / "projects").mkdir(parents=True)
    (config / "projects" / "said.jsonl").touch()
    (config / CLI_PROCESS_DIR).symlink_to(config / "projects")

    forget_cli_processes(config)
    forget_cli_processes(tmp_path / "no-such-directory")

    assert (config / "projects" / "said.jsonl").is_file()


def test_sglangs_jit_cache_is_on_the_sandboxs_own_disk_not_the_shared_storage(tmp_path):
    """The shared storage refuses SGLang's rename of a staging directory that holds an open file."""
    remote = _remote(tmp_path)

    assert remote.env({})[SGLANG_JIT_CACHE_ENV] == f"{SANDBOX_TMP}/sglang-jit"
    assert remote.env({SGLANG_JIT_CACHE_ENV: "/own"})[SGLANG_JIT_CACHE_ENV] == "/own"


async def test_a_command_commits_with_the_agent_identity_from_the_sandbox_s_home(tmp_path):
    remote = _remote(tmp_path)
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    commit = "git init -q && git commit -q --allow-empty -m seed && git log -1 --format='%an <%ae>'"

    done = await remote.run(commit, checkout, {"GIT_CONFIG_NOSYSTEM": "1"}, timeout=30)

    assert done.returncode == 0, done.output
    assert done.output.splitlines()[-1] == "hyperloom-agent <agent@hyperloom.invalid>"


async def test_a_command_that_exits_reports_its_code_and_output_through_the_shared_files(tmp_path):
    remote = _remote(tmp_path)

    process = await remote.start("echo started; exit 3", tmp_path, {})
    await _ended(process)

    assert process.returncode == 3 and "started" in await process.output()
    assert process.log.name == "0001-start.log"


async def test_a_run_past_its_timeout_is_killed_with_what_it_started(tmp_path):
    remote = _remote(tmp_path)

    done = await remote.run("setsid sleep 300 & sleep 300", tmp_path, {}, timeout=0.5)

    assert done.returncode == TIMED_OUT and "timed out after 0.5 s" in done.output
    assert marked_pids(str(remote.root)) == []


async def test_kill_ends_one_command_and_stop_every_command(tmp_path):
    remote = _remote(tmp_path)
    first = await remote.start("sleep 300", tmp_path, {})
    second = await remote.start("setsid sleep 300 & wait", tmp_path, {})

    await first.kill()

    assert first.returncode == 128 + signal.SIGTERM and second.returncode is None
    await remote.stop()
    await _ended(second)
    assert marked_pids(str(remote.root)) == []


async def test_a_launcher_and_command_left_as_zombies_end_lost(tmp_path):
    # A sandbox whose PID 1 reaps nothing keeps a killed launcher as a zombie, which `kill -0` still finds.
    remote = _remote(tmp_path)
    process = await remote.start("sleep 300", tmp_path, {})
    pid_file = remote.root / "run" / "1.pid"
    launcher, command = map(int, pid_file.read_text().split())
    holder = await asyncio.create_subprocess_exec(
        "sh", "-c", "sleep 0 & echo $!; exec sleep 30", stdout=asyncio.subprocess.PIPE
    )
    zombie = int(await holder.stdout.readline())
    pid_file.write_text(f"{zombie} {zombie}")
    os.kill(launcher, signal.SIGKILL)
    os.kill(command, signal.SIGKILL)
    try:
        await _ended(process)
    finally:
        holder.kill()
        await holder.wait()

    assert process.returncode == LOST


async def test_a_command_whose_launcher_is_gone_without_an_exit_code_ends_lost(tmp_path):
    remote = _remote(tmp_path)
    process = await remote.start("sleep 300", tmp_path, {})
    launcher, command = map(int, (remote.root / "run" / "1.pid").read_text().split())

    os.kill(launcher, signal.SIGKILL)
    os.kill(command, signal.SIGKILL)
    await _ended(process)

    assert process.returncode == LOST and "left no exit code; exit 137" in await process.output()


async def test_a_command_of_a_sandbox_that_ended_ends_lost_and_stops_quietly(tmp_path):
    sandbox = SubprocessSandbox()
    remote = _remote(tmp_path, sandbox)
    process = await remote.start("sleep 300", tmp_path, {})
    sandbox.gone = True

    output = await process.output()
    await process.kill()
    await remote.stop()

    assert process.returncode == LOST and "the sandbox ended: sandbox sbx-1 ended; exit 137" in output
    with pytest.raises(SandboxGone):
        await remote.start("true", tmp_path, {})
    sandbox.gone = False
    await remote.stop()


async def test_alive_follows_the_sandboxs_processes(tmp_path):
    remote = _remote(tmp_path)
    assert remote.alive() is False

    process = await remote.start("sleep 300", tmp_path, {})
    assert remote.alive() is True
    await process.kill()
    until = time.monotonic() + 10
    while remote.alive() and time.monotonic() < until:
        await asyncio.sleep(0.05)

    assert remote.alive() is False


async def test_a_sandbox_at_the_same_root_numbers_its_commands_after_the_last(tmp_path):
    await _remote(tmp_path).run("true", tmp_path, {}, timeout=10)

    process = await _remote(tmp_path).start("true", tmp_path, {})

    assert process.log.name == "0002-start.log"


async def test_a_command_in_a_directory_the_sandbox_lacks_fails(tmp_path):
    done = await _remote(tmp_path).run("true", tmp_path / "missing", {}, timeout=10)

    assert done.returncode == 1 and "missing" in done.output


_AGENT_CREDENTIALS = {
    "ANTHROPIC_API_KEY": "k",
    "ANTHROPIC_CUSTOM_HEADERS": "h",
    "OPENAI_API_KEY": "o",
    "CLAUDE_CODE_OAUTH_TOKEN": "t",
    "AWS_SECRET_ACCESS_KEY": "s",
}
_AGENT_SETTINGS = {
    "ANTHROPIC_BASE_URL": "u",
    "ANTHROPIC_MODEL": "a",
    "CLAUDE_MODEL": "m",
    "GEAK_CLAUDE_MODEL": "g",
    "CLAUDE_CODE_USE_BEDROCK": "1",
    "CLAW_SESSION_ID": "session",
    "CLAUDE_CODE_PROMPT_CACHE_TTL": "1h",
    "SSL_CERT_FILE": "/tmp/hyperloom-host/ca-bundle.pem",
}
_HOST_ONLY = {"HOME": "/root", "PATH": "/usr/bin", "USER_DATA_PATH": "/data", "KB_STORE_TOKEN": "kb"}


def test_only_the_gateway_its_credentials_and_the_ca_bundle_are_forwarded(monkeypatch):
    monkeypatch.delenv("HYPERLOOM_SPECIALIST_INHERIT_SECRET_ENV", raising=False)

    assert forwarded_env({**_AGENT_CREDENTIALS, **_AGENT_SETTINGS, **_HOST_ONLY}) == {
        **_AGENT_CREDENTIALS,
        **_AGENT_SETTINGS,
    }


def test_no_credential_is_forwarded_when_the_operator_withholds_them(monkeypatch):
    monkeypatch.setenv("HYPERLOOM_SPECIALIST_INHERIT_SECRET_ENV", "0")

    assert forwarded_env({**_AGENT_CREDENTIALS, **_AGENT_SETTINGS, **_HOST_ONLY}) == _AGENT_SETTINGS


def test_a_proxy_is_forwarded_in_whichever_case_the_host_spells_it():
    environ = {"https_proxy": "http://proxy.example:3128", "no_proxy": "localhost", "HTTP_PROXY": "http://p:8080"}

    assert forwarded_env(environ) == environ


# -- the root is the group's: the sandbox's account, this host's and the next leg's may differ ---------------------
def _mode(path: Path) -> int:
    return stat.S_IMODE(os.lstat(path).st_mode)


def _umask() -> int:
    with open("/proc/self/status", encoding="ascii") as status:
        return next(int(line.split()[1], 8) for line in status if line.startswith("Umask:"))


async def test_the_root_its_directories_and_the_files_made_for_the_launcher_are_the_groups_whatever_the_umask(tmp_path):
    assert _umask() & 0o020, "the test needs a umask that keeps group write off what a plain create makes"
    tmp_path.chmod(0o2775)  # storage set up to be shared: setgid, group-writable, closed to others
    remote = _remote(tmp_path)

    process = await remote.start("true", tmp_path, {})
    await _ended(process)

    made = [remote.root, *(remote.root / name for name in ("bin", "logs", "run", "home", "cache"))]
    for directory in (*made, claude_config_dir(remote.root)):
        assert _mode(directory) == 0o2775, directory
    for file in (process.log, process.pid_file, process.exit_file):
        assert _mode(file) == 0o664, file
    for script in ("hl-launch.sh", "hl-procs.sh"):
        assert _mode(remote.root / "bin" / script) == 0o755, script


async def test_a_new_leg_replaces_the_scripts_by_rename_never_rewriting_the_file_an_earlier_leg_left(tmp_path):
    _remote(tmp_path)
    launcher = tmp_path / "sandbox" / "bin" / "hl-launch.sh"
    launcher.write_text("#!/bin/bash\nexit 99\n")
    (tmp_path / "earlier-leg-inode").hardlink_to(launcher)

    done = await _remote(tmp_path).run("echo ran", tmp_path, {}, timeout=10)

    assert done.returncode == 0 and "ran" in done.output
    assert (tmp_path / "earlier-leg-inode").read_text() == "#!/bin/bash\nexit 99\n", "replaced, never written in place"


async def test_what_a_command_makes_below_the_root_is_the_groups_to_write(tmp_path):
    assert _umask() & 0o020, "the test needs a umask that keeps group write off what a plain create makes"
    tmp_path.chmod(0o2775)  # storage set up to be shared: setgid, group-writable, closed to others
    remote = _remote(tmp_path)

    done = await remote.run("mkdir made && echo x > made/file", remote.root / "home", {}, timeout=10)

    assert done.returncode == 0, done.output
    assert _mode(remote.root / "home" / "made") & 0o070 == 0o070
    assert _mode(remote.root / "home" / "made" / "file") & 0o060 == 0o060


async def test_what_a_command_makes_outside_shared_storage_follows_the_umask(tmp_path):
    assert _umask() & 0o020, "the test needs a umask that keeps group write off what a plain create makes"
    tmp_path.chmod(0o755)
    remote = _remote(tmp_path)

    done = await remote.run("mkdir made && echo x > made/file", remote.root / "home", {}, timeout=10)

    assert done.returncode == 0, done.output
    assert _mode(remote.root / "home" / "made") & 0o020 == 0
    assert _mode(remote.root / "home" / "made" / "file") & 0o020 == 0


#: A node's launch line on this host, and one that reaches no node.
NODE_LINE = ("env", "-i", f"PATH={os.environ['PATH']}")
NO_NODE = ("bash", "-c", "echo 'no route to host' >&2; exit 255", "line")


def _on_node(tmp_path: Path, name: str = "sandbox") -> tuple[LaunchLineSandbox, RemoteAgentSandbox]:
    node = LaunchLineSandbox("node-b", NODE_LINE)
    remote = RemoteAgentSandbox(
        node, tmp_path / name, (), cards=1, node_cards=(3,), grace_seconds=1.0, poll_seconds=0.05, probe_seconds=0.0
    )
    return node, remote


async def test_a_stop_that_does_not_reach_the_node_is_no_stop_and_the_same_stop_asked_again_ends_it(tmp_path):
    """A node's container ends nothing by itself: a session that took such a stop for done would give the branch's
    cards to the next branch while its agent still serves on them."""
    node, remote = _on_node(tmp_path)
    await remote.start("setsid sleep 300 & wait", tmp_path, {})
    node.launch = NO_NODE

    with pytest.raises(NodeUnreached, match="not known to have ended on node:node-b"):
        await remote.stop()

    assert marked_pids(str(remote.root)) != [] and remote.alive()
    node.launch = NODE_LINE
    await remote.stop()
    assert marked_pids(str(remote.root)) == [] and not remote.alive()


async def test_an_answer_of_a_node_that_cannot_be_read_confirms_no_stop(tmp_path):
    """A line that writes a greeting of its own before what the command says."""
    node, remote = _on_node(tmp_path)
    node.launch = ("bash", "-c", 'echo welcome; exec "$@"', "line", *NODE_LINE)

    with pytest.raises(NodeUnreached, match="the answer of node:node-b cannot be read"):
        await remote.stop()


async def test_ending_what_a_sandbox_ran_is_safe_to_ask_twice_and_of_a_root_no_sandbox_started_in(tmp_path):
    node, remote = _on_node(tmp_path)
    await remote.start("sleep 300", tmp_path, {})

    await end_marked(node, remote.root, grace=1.0)
    await end_marked(node, remote.root, grace=1.0)
    await end_marked(LaunchLineSandbox("node-b", NO_NODE), tmp_path / "never-started", grace=1.0)

    assert marked_pids(str(remote.root)) == []


async def test_what_an_earlier_leg_left_below_the_session_s_directory_is_ended_and_nothing_else(tmp_path):
    session = tmp_path / "session"
    node, one = _on_node(session / "b01")
    _, other = _on_node(session / "b02")
    _, elsewhere = _on_node(tmp_path / "another-session")
    for remote in (one, other, elsewhere):
        await remote.start("sleep 300", tmp_path, {})

    ended = end_under(node, session, grace=1.0)

    assert ended == 2 and end_under(node, session, grace=1.0) == 0
    assert marked_pids(str(one.root)) == [] and marked_pids(str(other.root)) == []
    assert marked_pids(str(elsewhere.root)) != []
    await elsewhere.stop()


def test_a_node_that_could_not_look_for_what_an_earlier_leg_left_is_not_one_that_has_nothing_left(
    tmp_path, monkeypatch
):
    """Its cards would be given to a branch while an earlier leg's agent may still serve on them."""
    monkeypatch.setattr(sys, "executable", str(tmp_path / "no-such-python"))

    with pytest.raises(SandboxUnavailable, match="on node:node-b could not be ended: .*No such file"):
        end_under(LaunchLineSandbox("node-b", NODE_LINE), tmp_path, grace=1.0)


async def _escaped(pids: Path) -> int:
    """The pid of what :data:`ESCAPE` left: a process with no mark, in a session of its own, whose parent ended."""
    await _until(lambda: pids.exists() and pids.read_text().strip())
    pid = int(pids.read_text())
    await _until(lambda: _environ(pid) == b"")
    return pid


def _environ(pid: int) -> bytes:
    return Path(f"/proc/{pid}/environ").read_bytes()


def _runs(pid: int) -> bool:
    try:
        return _environ(pid) is not None and Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


@pytest.mark.parametrize("end", ["stop", "kill", "timeout", "a-later-leg"])
async def test_a_process_on_a_node_that_dropped_its_mark_ends_with_what_started_it(tmp_path, end):
    """A server started with an emptied environment, or one that renames itself over it, carries no mark. Left running
    by a stop that reported itself done, it would hold the card the next branch is given."""
    node, remote = _on_node(tmp_path / "session" / "b01")
    escape, pids = _escape(tmp_path)

    try:
        if end == "timeout":
            running = asyncio.create_task(remote.run(f"{escape}; sleep 60", tmp_path, {}, timeout=3.0))
            escaped = await _escaped(pids)
            assert _runs(escaped) and (await running).returncode == TIMED_OUT
        else:
            process = await remote.start(f"{escape}; sleep 60", tmp_path, {})
            escaped = await _escaped(pids)
            assert _runs(escaped) and escaped not in marked_pids(str(remote.root))
            if end == "stop":
                await remote.stop()
            elif end == "kill":
                await process.kill()
            else:
                assert end_under(node, tmp_path / "session", grace=1.0) == 2, "the command and what it left"

        assert not _runs(escaped)
        assert sandbox_pids(str(remote.root)) == (set(), set()), "nor is a launcher left"
    finally:
        _end(pids)


async def test_what_a_command_that_ended_on_a_node_left_running_is_ended_by_the_stop(tmp_path):
    """Its launcher stays for as long as anything it started runs, and goes with the last of it."""
    _, remote = _on_node(tmp_path)
    escape, pids = _escape(tmp_path)

    try:
        done = await remote.run(escape, tmp_path, {}, timeout=20)
        escaped = await _escaped(pids)
        assert done.returncode == 0 and _runs(escaped) and remote.alive()
        await remote.stop()
        assert not _runs(escaped)
    finally:
        _end(pids)
    ended = await remote.run("exit 3", tmp_path, {}, timeout=20)
    await _until(lambda: sandbox_pids(str(remote.root)) == (set(), set()))
    assert ended.returncode == 3


async def test_a_branch_s_stop_on_a_node_spares_the_unmarked_processes_of_another_branch(tmp_path):
    _, one = _on_node(tmp_path / "b01")
    _, other = _on_node(tmp_path / "b02")
    escape, pids = _escape(tmp_path)

    try:
        await other.start(f"{escape}; sleep 60", tmp_path, {})
        escaped = await _escaped(pids)
        await one.start("sleep 60", tmp_path, {})
        await one.stop()

        assert _runs(escaped) and marked_pids(str(other.root)) != []
        await other.stop()
    finally:
        _end(pids)


async def test_a_launcher_on_a_node_shows_no_word_of_the_command_it_holds(tmp_path):
    """An agent's ``pkill -f`` of what it runs would match it, and leave what dropped its mark to the container's init,
    where no kill finds it."""
    _, remote = _on_node(tmp_path)

    process = await remote.start("sleep 300 & wait # the-server", tmp_path, {})
    await _until(lambda: len(sandbox_pids(str(remote.root))[0]) == 2)
    launchers = sandbox_pids(str(remote.root))[1]
    shown = [Path(f"/proc/{pid}/cmdline").read_bytes() for pid in launchers]
    await process.kill()

    assert len(shown) == 1 and b"the-server" not in shown[0]


async def test_on_a_node_python3_in_a_branch_s_command_is_the_session_s_interpreter_before_the_container_s_own(
    tmp_path, monkeypatch
):
    """A node's container is what this host's is, so a command there is given this host's PATH before the
    container's own: ``python3`` in an agent's command, as in its ``python3 -m pip``, is the session's interpreter
    there as it is here, also where the container's own PATH has another first."""
    session, own = tmp_path / "venv" / "bin", tmp_path / "container" / "bin"
    for where, whose in ((session, "session"), (own, "container")):
        where.mkdir(parents=True)
        (where / "python3").write_text(f"#!/bin/sh\necho the {whose}\n")
        (where / "python3").chmod(0o755)
    monkeypatch.setenv("PATH", f"{session}{os.pathsep}{os.environ['PATH']}")
    node = LaunchLineSandbox("node-b", ("env", "-i", f"PATH={own}{os.pathsep}/usr/bin{os.pathsep}/bin"))
    remote = RemoteAgentSandbox(node, tmp_path / "sandbox", (), cards=1, node_cards=(3,))
    shimmed = {"PATH": f"{tmp_path / 'shim'}{os.pathsep}{os.environ['PATH']}"}

    plain = await remote.run("python3", tmp_path, {}, timeout=20)
    given = await remote.run('python3; echo "${PATH%%:*}"', tmp_path, shimmed, timeout=20)

    assert plain.output.strip() == "the session"
    assert given.output.split("\n")[:2] == ["the session", str(tmp_path / "shim")], "a caller's own come first"
    platform = RemoteAgentSandbox(SubprocessSandbox(), tmp_path / "platform", (), cards=1)
    assert platform.env({"PATH": os.environ["PATH"]})["HL_PATH_PREFIX"] == "", "a platform's sandbox keeps its own"
