# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The hyperloom-run skill names only options the multi-branch commands it runs accept, and its health check finds a
session before it has a session directory; each demo's preset is options ``hyperloom run`` takes.

Most options appear in its table and prose, not on a command line, so an option is checked against all the commands the
skill runs rather than against the one it is given to.
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from hyperloom_multibranch.cli_options import build_parser

REPO_ROOT = Path(__file__).resolve().parents[2]
SKILL = REPO_ROOT / "src" / "hyperloom" / "skills" / "hyperloom-run" / "SKILL.md"
DEMOS = ("hyperloom-qwen3-8b-3h", "hyperloom-qwen3-14b-fp8-12h", "hyperloom-custom-advanced")
#: The multi-branch commands the skill runs: ``hyperloom run`` and ``final-only`` hand over to the first two.
MB_COMMANDS = ("run", "final-only", "review")
#: Options of the other programs the skill runs: ``rocm-smi`` and ``docker ps`` in the GPU probe, and the installer.
OTHER_PROGRAMS_OPTIONS = frozenset({"--showmeminfo", "--json", "--filter", "--format", "--check-only"})
_OPTION = re.compile(r"(?<![\w-])--[a-z][a-z0-9-]*")
_BASH_BLOCK = re.compile(r"^```bash\n(.*?)^```", re.MULTILINE | re.DOTALL)
_RUN_FLAGS_BLOCK = re.compile(r"^```bash\n(RUN_FLAGS=\(.*?)^```", re.MULTILINE | re.DOTALL)


def _accepted() -> set[str]:
    commands = next(action for action in build_parser()._actions if isinstance(action, argparse._SubParsersAction))
    return {
        option for name in MB_COMMANDS for action in commands.choices[name]._actions for option in action.option_strings
    }


def test_every_option_in_the_skill_is_accepted() -> None:
    named = set(_OPTION.findall(SKILL.read_text(encoding="utf-8")))

    assert "--model" in named
    assert sorted(named - _accepted() - OTHER_PROGRAMS_OPTIONS) == []


@pytest.mark.parametrize("demo", DEMOS)
def test_each_demo_preset_parses_as_run_options(demo: str) -> None:
    (block,) = _RUN_FLAGS_BLOCK.findall((REPO_ROOT / "examples" / demo / "SKILL.md").read_text(encoding="utf-8"))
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
    assets = workspace / "src" / "hyperloom" / "inference_optimizer" / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    (assets / "install.sh").touch()
    (assets / "runtime_env.sh").write_bytes((REPO_ROOT / assets.relative_to(workspace) / "runtime_env.sh").read_bytes())
    script = _first_block("Execution shell") + _first_block("Health check").replace("sleep 30\n", "")
    env = {"PATH": "/usr/bin:/bin", "HOME": str(workspace), "REPO_ROOT": str(workspace), "RUN_ENV": str(run_env)}
    return subprocess.run(
        ["bash", "-c", script], cwd=workspace, env=env, check=True, capture_output=True, text=True
    ).stdout


#: The session's command line before ``hyperloom run`` hands over to the multi-branch package, and after.
SESSION_ARGV = {
    "hyperloom": ["hyperloom", "run", "--model", "m", "--launch-info-file", "{info}"],
    "hyperloom_multibranch": [
        "hyperloom_multibranch",
        "run",
        "--model",
        "m",
        "--launch-info-file",
        "{info}",
        "--max-branches",
        "1",
    ],
}


@pytest.mark.parametrize("module", SESSION_ARGV)
def test_health_check_tells_a_starting_session_from_one_that_exited(tmp_path: Path, module: str) -> None:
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
    (fake / module).mkdir(parents=True)
    (fake / module / "__init__.py").touch()
    (fake / module / "__main__.py").write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
    argv = [arg.format(info=launch_info) for arg in SESSION_ARGV[module]]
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


def test_the_review_block_runs_in_a_later_shell_of_its_own(tmp_path: Path) -> None:
    """An agent shows the review hours after the launch, in a new shell: the execution shell and the review block
    alone reach the multi-branch review command, with the session from ``RUN_ENV`` and the workspace's packages."""
    session = tmp_path / "MB-session"
    session.mkdir()
    run_env = tmp_path / "run_env.sh"
    run_env.write_text(f"export SESSION_DIR={shlex.quote(str(session))}\n", encoding="utf-8")
    (block,) = _section_blocks("Agent map review")
    env = {
        "PATH": f"{Path(sys.executable).parent}{os.pathsep}/usr/bin{os.pathsep}/bin",
        "HOME": str(tmp_path),
        "REPO_ROOT": str(REPO_ROOT / "src"),
        "USER_DATA_PATH": str(tmp_path),
        "RUN_ENV": str(run_env),
    }

    done = subprocess.run(
        ["bash", "-c", _first_block("Execution shell") + block], cwd=tmp_path, env=env, capture_output=True, text=True
    )

    assert (done.returncode, f"no review in {session / 'MB-review'}" in done.stderr) == (2, True), done.stderr
