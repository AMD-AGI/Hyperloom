# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The hyperloom-run skill names only options the multi-branch commands it runs accept, and its health check finds a
session before it has a session directory; each demo's preset is options ``hyperloom run`` takes.

Most options appear in its table and prose, not on a command line, so an option is checked against all the commands the
skill runs rather than against the one it is given to.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from hyperloom.cli.options import build_parser

REPO_ROOT = Path(__file__).resolve().parents[2]
SKILL = REPO_ROOT / "hyperloom" / "skills" / "hyperloom-run" / "SKILL.md"
DEMOS = ("hyperloom-qwen3-8b-3h", "hyperloom-qwen3-14b-fp8-12h", "hyperloom-custom-advanced")
#: Where a checkout keeps the demo skills the package installs.
DEMO_SKILLS = REPO_ROOT / "examples" / "program"
#: The multi-branch commands the skill runs: ``hyperloom run``, ``final-only`` and ``review`` hand over to the first three.
COMMANDS = ("run", "final-only", "review", "conc-sweep")
#: Options of the other programs the skill runs: ``docker run`` for the container, ``docker ps`` in the GPU probe, and
#: the installer.
OTHER_PROGRAMS_OPTIONS = frozenset(
    {
        *("--name", "--shm-size", "--entrypoint", "--device", "--group-add"),
        *("--filter", "--format", "--check-only"),
    }
)
#: The system CA bundles the docker container block falls back to, in its order (``hosted/start.sh`` uses the same).
SYSTEM_CA_BUNDLES = (
    *("/etc/ssl/certs/ca-certificates.crt", "/etc/pki/tls/certs/ca-bundle.crt"),
    *("/etc/ssl/ca-bundle.pem", "/etc/ssl/cert.pem"),
)
_OPTION = re.compile(r"(?<![\w-])--[a-z][a-z0-9-]*")
_BASH_BLOCK = re.compile(r"^```bash\n(.*?)^```", re.MULTILINE | re.DOTALL)
_RUN_FLAGS_BLOCK = re.compile(r"^```bash\n(RUN_FLAGS=\(.*?)^```", re.MULTILINE | re.DOTALL)


def _accepted() -> set[str]:
    commands = next(action for action in build_parser()._actions if isinstance(action, argparse._SubParsersAction))
    return {
        option for name in COMMANDS for action in commands.choices[name]._actions for option in action.option_strings
    }


def test_every_option_in_the_skill_is_accepted() -> None:
    named = set(_OPTION.findall(SKILL.read_text(encoding="utf-8")))

    assert "--model" in named
    assert sorted(named - _accepted() - OTHER_PROGRAMS_OPTIONS) == []


@pytest.mark.parametrize("demo", DEMOS)
def test_each_demo_preset_parses_as_run_options(demo: str) -> None:
    (block,) = _RUN_FLAGS_BLOCK.findall((DEMO_SKILLS / demo / "SKILL.md").read_text(encoding="utf-8"))
    printed = subprocess.run(
        ["bash", "-c", block + '\nprintf "%s\\0" "${RUN_FLAGS[@]}"'],
        env={"PATH": "/usr/bin:/bin", "FRAMEWORK": "vllm"},
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    flags = printed.split("\0")[:-1]

    args = build_parser().parse_args(["run", "--model", "m", *flags])

    assert args.framework == "vllm"


def _section_blocks(heading: str) -> list[str]:
    section = re.search(rf"^## {heading}\n(.*?)(?=^## )", SKILL.read_text(encoding="utf-8"), re.MULTILINE | re.DOTALL)
    assert section is not None, heading
    return _BASH_BLOCK.findall(section.group(1))


def _first_block(heading: str) -> str:
    return _section_blocks(heading)[0]


def _health_check(workspace: Path, run_env: Path) -> str:
    """The execution shell, then the health check without its wait, as an agent runs them in one shell."""
    assets = workspace / "hyperloom" / "program" / "hyperloom" / "host_setup" / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    (assets / "install.sh").touch()
    (assets / "runtime_env.sh").write_bytes((REPO_ROOT / assets.relative_to(workspace) / "runtime_env.sh").read_bytes())
    script = _first_block("Execution shell") + _first_block("Health check").replace("sleep 30\n", "")
    env = {"PATH": "/usr/bin:/bin", "HOME": str(workspace), "REPO_ROOT": str(workspace), "RUN_ENV": str(run_env)}
    return subprocess.run(
        ["bash", "-c", script], cwd=workspace, env=env, check=True, capture_output=True, text=True
    ).stdout


#: The session's command line: ``hyperloom run`` runs the session in its own process.
SESSION_ARGV = ["hyperloom", "run", "--model", "m", "--launch-info-file", "{info}"]


def test_health_check_tells_a_starting_session_from_one_that_exited(tmp_path: Path) -> None:
    """Before the launch-info file exists, the session is found by the file its command line names."""
    runs = tmp_path / "run launches (1) c++ a[b |x"
    runs.mkdir()
    launch_info, run_log = runs / "launch_t.json", runs / "run_t.log"
    run_log.write_text("loading\n", encoding="utf-8")
    run_env = tmp_path / "run_env.sh"
    run_env.write_text(
        f"export RUN_LOG={shlex.quote(str(run_log))} PID_FILE={shlex.quote(str(runs / 'run_t.pid'))}"
        f" LAUNCH_INFO_FILE={shlex.quote(str(launch_info))}\n",
        encoding="utf-8",
    )
    fake = tmp_path / "fake"
    (fake / "hyperloom").mkdir(parents=True)
    (fake / "hyperloom" / "__init__.py").touch()
    (fake / "hyperloom" / "__main__.py").write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
    argv = [arg.format(info=launch_info) for arg in SESSION_ARGV]
    session = subprocess.Popen(
        [sys.executable, "-m", *argv],
        cwd=fake,
        env={**os.environ, "PYTHONPATH": ""},
    )
    try:
        assert "starting=true" in _health_check(tmp_path, run_env).splitlines()
    finally:
        session.kill()
        session.wait()

    assert "starting=false" in _health_check(tmp_path, run_env).splitlines()


#: Each launch form of a session and its children, by its command line after the interpreter, and whether the
#: probe must find it.  ``{bin}`` is a directory of console scripts.
PROBED_PROCESSES = {
    "run": (["-m", "hyperloom", "run", "--model", "m"], True),
    "console script": (["{bin}/hyperloom", "final-only", "s"], True),
    "conc-sweep": (["-m", "hyperloom", "conc-sweep", "s"], True),
    "multibranch console script": (["{bin}/hyperloom-multibranch", "run"], True),
    "hosted session": (["-m", "hyperloom.cli.session", "hosted", "run"], True),
    "specialist": (["-m", "hyperloom.specialist.backends.codex_cli"], True),
    "host check": (["-m", "hyperloom", "check", "/model"], False),
}


def test_gpu_probe_finds_every_session_the_host_check_finds_and_not_itself(tmp_path: Path) -> None:
    """The probe's session scan matches the command lines the host check's ``STALE_PROCESS_PATTERNS`` match, of a
    session however it was started and of its children, and not ``hyperloom check`` or the probe's own shell; the
    pid file of a session started by the launch block reads as live."""
    from hyperloom.host_setup.check import STALE_PROCESS_PATTERNS

    (probe,) = [block for block in _section_blocks("Before every launch") if "pgrep -af" in block]
    fake, bin_dir, runs = tmp_path / "fake", tmp_path / "bin", tmp_path / "data" / "run-launches"
    for module in ("hyperloom", "hyperloom/cli", "hyperloom/specialist", "hyperloom/specialist/backends"):
        (fake / module).mkdir(parents=True)
        (fake / module / "__init__.py").touch()
    sleep = "import time\ntime.sleep(60)\n"
    for script in ("hyperloom/__main__.py", "hyperloom/cli/session.py", "hyperloom/specialist/backends/codex_cli.py"):
        (fake / script).write_text(sleep, encoding="utf-8")
    bin_dir.mkdir()
    for name in ("hyperloom", "hyperloom-multibranch"):
        (bin_dir / name).write_text(sleep, encoding="utf-8")
    runs.mkdir(parents=True)
    assets = tmp_path / "hyperloom" / "program" / "hyperloom" / "host_setup" / "assets"
    assets.mkdir(parents=True)
    (assets / "install.sh").touch()
    (assets / "runtime_env.sh").write_bytes((REPO_ROOT / assets.relative_to(tmp_path) / "runtime_env.sh").read_bytes())
    (tmp_path / ".env").write_text(f"USER_DATA_PATH={tmp_path / 'data'}\n", encoding="utf-8")
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "REPO_ROOT": str(tmp_path)}
    processes = {
        name: subprocess.Popen(
            [sys.executable, *(arg.format(bin=bin_dir) for arg in argv)], cwd=fake, env={**os.environ, "PYTHONPATH": ""}
        )
        for name, (argv, _) in PROBED_PROCESSES.items()
    }
    try:
        (runs / "run_t.pid").write_text(f"{processes['run'].pid}\n", encoding="utf-8")
        shell = subprocess.Popen(
            ["bash", "-c", probe], cwd=tmp_path, env=env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True
        )
        out, _ = shell.communicate(timeout=60)
    finally:
        for process in processes.values():
            process.kill()
            process.wait()

    found = {int(line.split()[0]) for line in out.splitlines() if line.split()[0].isdigit()}
    assert "prior_pid_live=true" in out.splitlines()
    assert shell.pid not in found
    for name, (argv, expected) in PROBED_PROCESSES.items():
        command_line = " ".join([sys.executable, *(arg.format(bin=bin_dir) for arg in argv)])
        assert any(pattern in command_line for pattern in STALE_PROCESS_PATTERNS) is expected, name
        assert (processes[name].pid in found) is expected, name


#: Each block an agent runs in a later shell of its own, with the command line it must reach there.
LATER_SHELLS = {
    "Agent map review": ["-m", "hyperloom", "review", "show", "--session", "{session}"],
    "Concurrency sweep points left": ["-m", "hyperloom", "conc-sweep", "{session}", "--launch-info-file"],
}
_LAUNCH_COMMAND = re.compile(r'"\$PYTHON" -m hyperloom run .*?--launch-info-file "\$LAUNCH_INFO_FILE"', re.DOTALL)
_FINAL_ONLY_COMMAND = re.compile(r'^\s*("\$PYTHON" -m hyperloom final-only .*)$', re.MULTILINE)


def test_later_shells_take_the_session_and_interpreter_of_the_launch(tmp_path: Path) -> None:
    """The launch, the health check and each later block run in shells of their own, as an agent runs them hours
    apart: the later ones find the session directory and the interpreter the session was launched with through the
    ``RUN_ENV`` the launch named, with nothing carried over, a final-only that was refused once included."""
    workspace, session, calls = tmp_path / "workspace", tmp_path / "data" / "m" / "MB-t", tmp_path / "calls.jsonl"
    assets = workspace / "hyperloom" / "program" / "hyperloom" / "host_setup" / "assets"
    assets.mkdir(parents=True)
    (assets / "install.sh").touch()
    (assets / "runtime_env.sh").write_bytes((REPO_ROOT / assets.relative_to(workspace) / "runtime_env.sh").read_bytes())
    (workspace / ".env").write_text(f"USER_DATA_PATH={tmp_path / 'data'}\n", encoding="utf-8")
    python = tmp_path / "selected" / "python3"
    python.parent.mkdir()
    python.write_text(
        f"#!{sys.executable}\nimport json, os, sys\nargs = sys.argv[1:]\n"
        f"with open({str(calls)!r}, 'a') as f:\n"
        "    f.write(json.dumps([args, os.environ.get('PYTHONPATH', '')]) + '\\n')\n"
        "if os.environ.get('REFUSE'):\n"
        "    sys.exit(3)\n"
        "if '--launch-info-file' in args:\n"
        "    with open(args[args.index('--launch-info-file') + 1], 'w') as f:\n"
        f"        json.dump({{'pid': os.getpid(), 'session_dir': {str(session)!r}}}, f)\n",
        encoding="utf-8",
    )
    python.chmod(0o755)
    shell = _first_block("Execution shell")
    path = f"{Path(sys.executable).parent}{os.pathsep}/usr/bin{os.pathsep}/bin"
    env = {"PATH": path, "HOME": str(tmp_path), "REPO_ROOT": str(workspace)}

    def run(script: str, **extra: str) -> int:
        return subprocess.run(
            ["bash", "-c", script], cwd=workspace, env={**env, **extra}, capture_output=True
        ).returncode

    def reached(expected: list[str]) -> None:
        args, pythonpath = json.loads(calls.read_text(encoding="utf-8").splitlines()[-1])
        assert args[: len(expected)] == [arg.format(session=session) for arg in expected]
        assert pythonpath.split(os.pathsep)[0] == str(workspace)
        build_parser().parse_args(args[2:])

    launch = _first_block("Launch").replace("RUN_FLAGS=()", "RUN_FLAGS=(--tp 1)")
    assert run(launch, PYTHON=str(python), MODEL_PATH=str(tmp_path / "model")) == 0
    assert run(shell + _first_block("Health check").replace("sleep 30\n", "")) == 0
    (restore,) = _section_blocks("Resume or finish a stopped session")
    final_only = _FINAL_ONLY_COMMAND.search(SKILL.read_text(encoding="utf-8")).group(1)
    finish = _LAUNCH_COMMAND.sub(
        lambda _: final_only, launch.replace("export USER_DATA_PATH\n", "export USER_DATA_PATH\n" + restore, 1)
    )
    assert run(finish, REFUSE="1") == 3
    assert run(finish) == 0
    reached(["-m", "hyperloom", "final-only", "{session}", "--launch-info-file"])
    for heading, expected in LATER_SHELLS.items():
        assert run(shell + _first_block(heading)) == 0, heading
        reached(expected)


def test_docker_container_mounts_the_system_ca_bundle_whatever_python3_is_first_on_path(tmp_path: Path) -> None:
    """A python3 whose ssl names no CA file (a uv standalone build on Ubuntu) does not stop the container from
    trusting the CAs the host's system bundle holds."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "python3").write_text("#!/bin/sh\necho\n", encoding="utf-8")
    (bin_dir / "docker").write_text('#!/bin/sh\nprintf "%s\\n" "$@" > docker.args\n', encoding="utf-8")
    for tool in bin_dir.iterdir():
        tool.chmod(0o755)
    system = next(Path(f) for f in SYSTEM_CA_BUNDLES if Path(f).is_file())
    env = {"PATH": f"{bin_dir}:/usr/bin:/bin", "HOME": str(tmp_path), "HYPERLOOM_IMAGE": "image"}

    subprocess.run(["bash", "-c", _first_block("Docker container")], cwd=tmp_path, env=env, check=True)

    creation = (tmp_path / "docker.args").read_text(encoding="utf-8").splitlines()
    assert f"{system.resolve()}:/etc/hyperloom/host-ca.pem:ro" in creation
