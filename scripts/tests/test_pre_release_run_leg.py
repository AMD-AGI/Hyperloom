# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Contract tests for .github/pre-release/run-leg.sh, the single-leg release runner.

The runner is driven end to end with stub ``claude`` and ``pip`` executables on
PATH, so the setup/demo loop, the .env it hands the agent and the PASS/FAIL it
derives from a multi-branch session's MB-report.json are exercised without a GPU or an
LLM.
"""

from __future__ import annotations

import os
import re
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

from hyperloom.common.preflight.preflight_env import _dotenv_not_private
from hyperloom.scheduling.stops import COMPLETED_REASONS

ROOT = Path(__file__).resolve().parents[2]
PRE_RELEASE = ROOT / ".github/pre-release"
RUN_LEG = PRE_RELEASE / "run-leg.sh"
PROMPTS = PRE_RELEASE / "prompts/pre-release"
FAKE_KEY = "sk-test-not-a-real-key-7f3a"

# The release matrix: leg id -> (setup prompt, demo prompt, model).
LEGS = {
    "baremetal-sglang-12h": ("setup-baremetal-sglang.md", "demo-12h.md", "Qwen3-14B-FP8"),
    "baremetal-vllm-12h": ("setup-baremetal-vllm.md", "demo-12h.md", "Qwen3-14B-FP8"),
    "docker-sglang-12h": ("setup-image-sglang.md", "demo-12h.md", "Qwen3-14B-FP8"),
    "docker-vllm-12h": ("setup-image-vllm.md", "demo-12h.md", "Qwen3-14B-FP8"),
    "baremetal-atom-12h": ("setup-baremetal-atom.md", "demo-12h.md", "Qwen3-14B-FP8"),
    "docker-atom-12h": ("setup-image-atom.md", "demo-12h.md", "Qwen3-14B-FP8"),
}

# Stub claude: turn 1 (--session-id) prints the setup completion line for the
# backend in .env; a resumed turn fed a demo prompt writes a multi-branch session
# (an MB-report.json ending for STUB_STOP_REASON) and the launch-info.json naming it;
# the knobs in session() shape that report. STUB_SETUP=never keeps setup from
# completing, and a completed setup writes the Experience KB token into .env as
# /hyperloom-setup does, and HYPERLOOM_FRAMEWORK_ENV as install_baremetal.sh does.
# STUB_SETUP=no-install reports completion without that installer line;
# STUB_SETUP=quoted only quotes the completion line in a sentence declining to
# report it; STUB_SETUP=backticked prints the line wrapped in backticks. STUB_OWN=none skips this run's session; STUB_FOREIGN=<stop_reason> also
# writes, later and with a future mtime, another run's session under the same root.
# Every turn appends its background-task switch, CLAW_SESSION_ID and Experience KB
# home to turns.log. A --session-id used before is refused, as claude refuses it.
STUB_CLAUDE = r"""#!/usr/bin/env bash
# run-leg.sh probes --version before it enters the workspace, so that call must not write .env into the caller's cwd.
[ "${1:-}" = --version ] && { echo "stub-claude 0.0.0"; exit 0; }
for arg; do [ "${prev:-}" = --session-id ] && id="$arg"; prev="$arg"; done
if [ -n "${id:-}" ]; then
  grep -qx "$id" sessions.log 2>/dev/null && { echo "Error: Session ID $id is already in use." >&2; exit 1; }
  echo "$id" >> sessions.log
fi
prompt="$(cat)"
echo "bg_disabled=${CLAUDE_CODE_DISABLE_BACKGROUND_TASKS:-unset} claw=${CLAW_SESSION_ID:-unset} kb=${HYPERLOOM_KB_HOME:-unset}" >> turns.log
echo "${HYPERLOOM_CODE_REVISION:-unset}" >> revisions.log
echo "$(command -v python3)" >> pythons.log
backend="$(sed -n 's/^FRAMEWORK=//p' .env)"
# session <dir> <stop_reason>. STUB_REPORT=none: no report. STUB_CHOSEN=none,
# STUB_FINAL=none: FINAL chose nothing, did not run. STUB_ERROR, STUB_CLEAN: the
# report's error and stop.clean. The launch-info pid is STUB_PID, else an exited one.
session() {
  mkdir -p "$1/MB-reports"
  [ "${STUB_REPORT:-}" = none ] && return 0
  local final='{"chosen": {"commit": "0123abc"}}'
  [ "${STUB_CHOSEN:-}" = none ] && final='{"chosen": null}'
  [ "${STUB_FINAL:-}" = none ] && final=null
  printf '{"stop_reason": "%s", "error": "%s", "final": %s, "stop": {"clean": %s}}' \
    "$2" "${STUB_ERROR:-}" "$final" "${STUB_CLEAN:-true}" > "$1/MB-reports/MB-report.json"
}
case "$(printf '%s\n' "$prompt" | head -n1)" in
  "# "*demo*|"Your previous turn ended without"*)
    d="$USER_DATA_PATH/qwen/MB-20260101T000000Z-0000000a"
    if [ "${STUB_OWN:-}" != none ]; then
      session "$d" "$STUB_STOP_REASON"
      pid="${STUB_PID:-}"
      [ -n "$pid" ] || { sh -c 'exit 0' & pid=$!; wait "$pid"; }
      printf '{"pid": %s, "session_dir": "%s"}' "$pid" "$d" > "$REPO_ROOT/launch-info.json"
    fi
    if [ -n "${STUB_FOREIGN:-}" ]; then
      f="$USER_DATA_PATH/qwen/MB-20260101T000001Z-0000000b"
      session "$f" "$STUB_FOREIGN"
      find "$f" -exec touch -d '+1 hour' {} +
    fi
    echo "launched; session at $d" ;;
  *)
    [ "${STUB_SETUP:-}" = never ] && { echo "still installing"; exit 0; }
    printf 'HYPERLOOM_KB_URL=http://127.0.0.1:1\nHYPERLOOM_KB_TOKEN=stub-kb-token\n' >> .env
    echo "CLAUDE_CODE_OAUTH_TOKEN=stub-oauth-token" >> .env
    [ "${STUB_SETUP:-}" = no-install ] || echo "HYPERLOOM_FRAMEWORK_ENV=shared" >> .env
    if [ -n "${STUB_VENV:-}" ]; then
      mkdir -p "$STUB_VENV/bin"; printf '#!/bin/sh\n' > "$STUB_VENV/bin/python3"; chmod +x "$STUB_VENV/bin/python3"
      echo "VIRTUAL_ENV=$STUB_VENV" >> .env
    fi
    if [ "${STUB_SETUP:-}" = quoted ]; then
      echo "I'm also not reporting \`setup complete: baremetal/$backend\`, because that would be false."
    elif [ "${STUB_SETUP:-}" = backticked ]; then
      echo "\`setup complete: baremetal/$backend\`"
    else
      echo "setup complete: baremetal/$backend"
    fi ;;
esac
"""

STUB_PIP = r"""#!/usr/bin/env bash
if [ "$1" = wheel ]; then
  while [ "$#" -gt 0 ]; do [ "$1" = --wheel-dir ] && { touch "$2/hyperloom_inference_optimizer-0-py3-none-any.whl"; }; shift; done
fi
exit 0
"""


def _exe(path: Path, body: str) -> None:
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


@pytest.fixture
def leg_env(tmp_path: Path) -> dict[str, str]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _exe(bin_dir / "claude", STUB_CLAUDE)
    _exe(bin_dir / "pip", STUB_PIP)
    models = tmp_path / "models"
    (models / "Qwen3-14B-FP8").mkdir(parents=True)
    (models / "Qwen3-14B-FP8" / "config.json").write_text("{}", encoding="utf-8")
    return {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "CI_VERSION": "attempt-1",
        "LEG_WORK_DIR": str(tmp_path / "work"),
        "USER_DATA_PATH": str(tmp_path / "session"),
        "LEG_MODELS_DIR": str(models),
        "ANTHROPIC_API_KEY": FAKE_KEY,
        "ANTHROPIC_BASE_URL": "https://llm.example.test",
        "CLAUDE_MODEL": "test-model",
        "STUB_STOP_REASON": "time_exhausted",
        "LEG_TURN_GAP_S": "0",
        "LEG_WAIT_INTERVAL_S": "1",
    }


def _run(args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["bash", str(RUN_LEG), *args], env=env, capture_output=True, text=True, timeout=120)


@pytest.mark.parametrize("leg", sorted(LEGS))
def test_every_matrix_leg_resolves_to_shipped_prompts(leg: str) -> None:
    result = _run(["--resolve", leg], {"PATH": os.environ["PATH"]})
    assert result.returncode == 0, result.stderr
    fields = dict(line.split("=", 1) for line in result.stdout.splitlines())
    setup, demo, model = LEGS[leg]
    assert fields["setup_prompt"] == f".github/pre-release/prompts/pre-release/{setup}"
    assert fields["demo_prompt"] == f".github/pre-release/prompts/pre-release/{demo}"
    assert fields["model"] == model
    assert (PROMPTS / setup).is_file() and (PROMPTS / demo).is_file()


@pytest.mark.parametrize(
    "leg",
    [
        "docker-sglang-forge-12h",
        "docker-vllm-3h",
        "docker-sglang-4h",
        "kube-vllm-12h",
        "docker-vllm-12h;id",
    ],
)
def test_legs_outside_the_matrix_are_rejected(leg: str) -> None:
    result = _run(["--resolve", leg], {"PATH": os.environ["PATH"]})
    assert result.returncode == 2
    assert result.stdout == ""


def test_missing_required_env_is_named_and_nothing_runs(leg_env: dict[str, str], tmp_path: Path) -> None:
    env = {k: v for k, v in leg_env.items() if k not in {"ANTHROPIC_BASE_URL", "LEG_MODELS_DIR", "CI_VERSION"}}
    result = _run(["docker-vllm-12h"], env)
    assert result.returncode == 2
    for name in ("ANTHROPIC_BASE_URL", "CI_VERSION", "LEG_MODEL_PATH or LEG_MODELS_DIR"):
        assert name in result.stderr
    assert not (tmp_path / "work").exists()


def test_a_model_dir_without_config_json_is_refused(leg_env: dict[str, str], tmp_path: Path) -> None:
    (tmp_path / "models/Qwen3-14B-FP8/config.json").unlink()
    result = _run(["docker-vllm-12h"], leg_env)
    assert result.returncode == 2
    assert "config.json" in result.stderr


def test_a_completed_session_passes_and_the_key_does_not_outlive_the_leg(leg_env: dict[str, str]) -> None:
    result = _run(["docker-vllm-12h"], leg_env)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "setup reported complete on turn 1" in result.stdout
    assert "PASS: stop_reason=time_exhausted" in result.stdout
    workspace = Path(leg_env["LEG_WORK_DIR"]) / "attempt-1/docker-vllm-12h"
    dotenv = workspace / ".env"
    assert stat.S_IMODE(dotenv.stat().st_mode) == 0o600
    lines = dotenv.read_text(encoding="utf-8").splitlines()
    assert "FRAMEWORK=vllm" in lines
    assert "HYPERLOOM_RUN_MODE=baremetal" in lines
    assert f"MODEL_PATH={leg_env['LEG_MODELS_DIR']}/Qwen3-14B-FP8" in lines
    assert f"USER_DATA_PATH={leg_env['USER_DATA_PATH']}" in lines
    for text in (dotenv.read_text(encoding="utf-8"), result.stdout, result.stderr):
        assert FAKE_KEY not in text
    assert "HYPERLOOM_KB_URL=http://127.0.0.1:1" in lines
    assert "stub-kb-token" not in dotenv.read_text(encoding="utf-8")
    assert "stub-oauth-token" not in dotenv.read_text(encoding="utf-8")


def test_a_group_writable_work_root_still_gives_setup_a_private_dotenv(leg_env: dict[str, str]) -> None:
    # A shared LEG_WORK_DIR: setgid and group-writable, with a group umask, so a plain
    # mkdir makes the leg workspace group-writable and setup would refuse its .env.
    work = Path(leg_env["LEG_WORK_DIR"])
    work.mkdir()
    work.chmod(0o2775)
    result = subprocess.run(
        ["bash", "-c", 'umask 002 && exec bash "$0" "$@"', str(RUN_LEG), "docker-vllm-12h"],
        env=leg_env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    workspace = work / "attempt-1/docker-vllm-12h"
    assert stat.S_IMODE(workspace.stat().st_mode) & 0o022 == 0
    assert stat.S_IMODE(work.stat().st_mode) == 0o2775  # the shared parent is left as the caller made it
    assert _dotenv_not_private(workspace / ".env") is None


def test_a_session_that_did_not_run_its_course_fails_the_leg(leg_env: dict[str, str]) -> None:
    result = _run(["baremetal-atom-12h"], {**leg_env, "STUB_STOP_REASON": "signal"})
    assert result.returncode == 1
    assert "FAIL: stop_reason=signal: the session did not run its course" in result.stdout


@pytest.mark.parametrize(
    ("stub", "why"),
    [
        ({"STUB_CHOSEN": "none"}, "FINAL chose no commit"),
        ({"STUB_FINAL": "none"}, "FINAL did not run"),
        ({"STUB_ERROR": "boom"}, "error=boom"),
        ({"STUB_CLEAN": "false"}, "stop.clean is false"),
    ],
)
def test_a_completed_stop_reason_is_not_enough_to_pass(leg_env: dict[str, str], stub: dict[str, str], why: str) -> None:
    result = _run(["docker-vllm-12h"], {**leg_env, **stub})
    assert result.returncode == 1
    assert f"FAIL: stop_reason=time_exhausted: {why}" in result.stdout


def test_a_session_killed_before_close_fails_without_waiting_out_the_deadline(leg_env: dict[str, str]) -> None:
    result = _run(["docker-vllm-12h"], {**leg_env, "STUB_REPORT": "none", "LEG_DEADLINE_S": "600"})
    assert result.returncode == 1
    assert "left no MB-report.json: killed before CLOSE" in result.stdout, result.stdout


def test_a_zombie_session_process_counts_as_killed(leg_env: dict[str, str]) -> None:
    # A container's PID 1 may never reap the detached session: its exited process keeps
    # a /proc entry, and the leg must not wait out the deadline on it.
    zombie = subprocess.Popen(["true"])
    try:
        stat_file = Path(f"/proc/{zombie.pid}/stat")
        for _ in range(500):
            if stat_file.read_text(encoding="utf-8").rsplit(")", 1)[1].split()[0] == "Z":
                break
            time.sleep(0.01)
        env = {**leg_env, "STUB_REPORT": "none", "STUB_PID": str(zombie.pid), "LEG_DEADLINE_S": "5"}
        result = _run(["docker-vllm-12h"], env)
    finally:
        zombie.wait()
    assert result.returncode == 1
    assert "killed before CLOSE" in result.stdout, result.stdout


def test_a_running_session_without_a_report_is_waited_for(leg_env: dict[str, str]) -> None:
    env = {**leg_env, "STUB_REPORT": "none", "STUB_PID": str(os.getpid()), "LEG_DEADLINE_S": "2"}
    result = _run(["docker-vllm-12h"], env)
    assert result.returncode == 1
    assert "no MB-report.json within 2s" in result.stdout, result.stdout


def test_relative_workspace_is_refused(leg_env: dict[str, str]) -> None:
    result = _run(["docker-vllm-12h"], {**leg_env, "LEG_WORK_DIR": "work"})
    assert result.returncode == 2
    assert "LEG_WORK_DIR must be an absolute path" in result.stderr


def test_setup_that_never_completes_fails_after_its_turn_budget(leg_env: dict[str, str]) -> None:
    env = {**leg_env, "STUB_SETUP": "never", "LEG_SETUP_MAX_TURNS": "3"}
    result = _run(["baremetal-sglang-12h"], env)
    assert result.returncode == 1
    assert "setup incomplete after 3 turns" in result.stdout
    agent_log = Path(leg_env["LEG_WORK_DIR"]) / "attempt-1/baremetal-sglang-12h/agent.log"
    assert agent_log.read_text(encoding="utf-8").count("still installing") == 3


def test_a_sentence_quoting_the_completion_line_is_not_a_report(leg_env: dict[str, str]) -> None:
    # An agent declining to report quotes the line it will not print; with the
    # installer done, only the line rule stands between that sentence and a 12 h demo.
    env = {**leg_env, "STUB_SETUP": "quoted", "LEG_SETUP_MAX_TURNS": "2"}
    result = _run(["baremetal-vllm-12h"], env)
    assert result.returncode == 1
    assert "setup incomplete after 2 turns" in result.stdout, result.stdout
    assert "setup reported complete" not in result.stdout


def test_a_completion_line_wrapped_in_backticks_is_a_report(leg_env: dict[str, str]) -> None:
    # The setup prompts show the line in backticks; a model echoing them still reports.
    result = _run(["docker-vllm-12h"], {**leg_env, "STUB_SETUP": "backticked"})
    assert result.returncode == 0, result.stdout + result.stderr
    assert "setup reported complete on turn 1" in result.stdout


def test_a_completion_report_without_the_installer_finishing_fails_the_leg(leg_env: dict[str, str]) -> None:
    # The report is only the agent's word: an install that died leaves no
    # HYPERLOOM_FRAMEWORK_ENV, and the leg fails at once instead of running the demo.
    result = _run(["baremetal-vllm-12h"], {**leg_env, "STUB_SETUP": "no-install"})
    assert result.returncode == 1
    assert (
        "ERROR: the agent reported setup complete but install_baremetal.sh never finished"
        " (no HYPERLOOM_FRAMEWORK_ENV in .env)" in result.stdout
    ), result.stdout
    turns = Path(leg_env["LEG_WORK_DIR"]) / "attempt-1/baremetal-vllm-12h/turns.log"
    assert len(turns.read_text(encoding="utf-8").splitlines()) == 1


def test_a_restarted_leg_relaunches_the_demo_on_the_setup_it_already_finished(
    leg_env: dict[str, str], tmp_path: Path
) -> None:
    # A rerun of the attempt reuses its workspace and its claude session id, which claude
    # refuses: the first start's completion line and the lines setup wrote to .env are
    # what tell the second start that setup is done.
    venv = tmp_path / "framework-venv"
    env = {**leg_env, "STUB_VENV": str(venv)}
    first = _run(["baremetal-vllm-12h"], env)
    assert first.returncode == 0, first.stdout + first.stderr
    second = _run(["baremetal-vllm-12h"], env)
    assert second.returncode == 0, second.stdout + second.stderr
    assert "setup reported complete on turn 1" in second.stdout
    assert "PASS: stop_reason=time_exhausted" in second.stdout
    workspace = Path(leg_env["LEG_WORK_DIR"]) / "attempt-1/baremetal-vllm-12h"
    assert "is already in use" in (workspace / "agent.log").read_text(encoding="utf-8")
    assert (workspace / "pythons.log").read_text(encoding="utf-8").splitlines()[-1] == f"{venv}/bin/python3"


def test_a_restart_rewrites_the_runners_dotenv_keys_and_keeps_setups_lines(leg_env: dict[str, str]) -> None:
    # The second start's values replace the first's, a passthrough key it no longer
    # sets goes, and the line the installer wrote stays.
    dotenv = Path(leg_env["LEG_WORK_DIR"]) / "attempt-1/docker-vllm-12h/.env"
    first = _run(["docker-vllm-12h"], {**leg_env, "CODEX_MODEL": "codex-1"})
    assert first.returncode == 0, first.stdout + first.stderr
    assert 'CODEX_MODEL="codex-1"' in dotenv.read_text(encoding="utf-8").splitlines()
    second = _run(["docker-vllm-12h"], {**leg_env, "CLAUDE_MODEL": "test-model-2"})
    assert second.returncode == 0, second.stdout + second.stderr
    assert stat.S_IMODE(dotenv.stat().st_mode) == 0o600
    lines = dotenv.read_text(encoding="utf-8").splitlines()
    keys = [line.split("=", 1)[0] for line in lines]
    assert len(keys) == len(set(keys)), lines
    assert "CLAUDE_MODEL=test-model-2" in lines
    assert "CODEX_MODEL" not in keys
    assert "HYPERLOOM_FRAMEWORK_ENV=shared" in lines


def test_every_claude_turn_runs_without_background_tasks(leg_env: dict[str, str]) -> None:
    # A turn's background shell ends with the turn: the session must not be started there.
    env = {**leg_env, "CLAW_SESSION_ID": "claw-own", "STUB_SETUP": "never", "LEG_SETUP_MAX_TURNS": "2"}
    _run(["docker-vllm-12h"], env)
    turns = (Path(leg_env["LEG_WORK_DIR"]) / "attempt-1/docker-vllm-12h/turns.log").read_text(encoding="utf-8")
    assert [line.split(" kb=")[0] for line in turns.splitlines()] == ["bg_disabled=1 claw=claw-own"] * 2
    result = _run(["docker-vllm-12h"], {**leg_env, "CI_VERSION": "attempt-2", "CLAW_SESSION_ID": "claw-own"})
    assert result.returncode == 0, result.stdout + result.stderr
    turns = (Path(leg_env["LEG_WORK_DIR"]) / "attempt-2/docker-vllm-12h/turns.log").read_text(encoding="utf-8")
    assert [line.split(" kb=")[0] for line in turns.splitlines()] == ["bg_disabled=1 claw=claw-own"] * 2


def test_legs_sharing_a_session_root_keep_separate_experience_kb_homes(leg_env: dict[str, str]) -> None:
    # One Experience KB home serves one service: a second leg on the same root must
    # not be pointed at the first leg's home.
    homes = []
    for leg in ("docker-vllm-12h", "baremetal-sglang-12h"):
        result = _run([leg], {**leg_env, "CLAW_SESSION_ID": f"claw-{leg}"})
        assert result.returncode == 0, result.stdout + result.stderr
        workspace = Path(leg_env["LEG_WORK_DIR"]) / "attempt-1" / leg
        home = f"{workspace}/experience-kb"
        assert f"HYPERLOOM_KB_HOME={home}" in (workspace / ".env").read_text(encoding="utf-8").splitlines()
        assert {
            line.split(" kb=")[1] for line in (workspace / "turns.log").read_text(encoding="utf-8").splitlines()
        } == {home}
        homes.append(home)
    assert len(set(homes)) == 2


@pytest.mark.parametrize(
    ("own", "foreign", "verdict"), [("signal", "time_exhausted", 1), ("time_exhausted", "signal", 0)]
)
def test_a_shared_session_root_judges_only_this_runs_session(
    leg_env: dict[str, str], own: str, foreign: str, verdict: int
) -> None:
    # Another run's newer session under the same root must not decide this leg.
    env = {**leg_env, "CLAW_SESSION_ID": "claw-own", "STUB_STOP_REASON": own, "STUB_FOREIGN": foreign}
    result = _run(["docker-vllm-12h"], env)
    assert result.returncode == verdict, result.stdout + result.stderr
    assert f"stop_reason={own}" in result.stdout
    assert "MB-20260101T000000Z-0000000a" in result.stdout
    run_log = Path(leg_env["LEG_WORK_DIR"]) / "attempt-1/docker-vllm-12h/run-leg.log"
    assert f"stop_reason={own}" in run_log.read_text(encoding="utf-8")


def test_another_runs_progress_does_not_hold_off_the_relaunch(leg_env: dict[str, str]) -> None:
    # Only a foreign session is being written: this leg has no session, so it is
    # re-driven and then failed, instead of waiting out the whole deadline.
    env = {
        **leg_env,
        "CLAW_SESSION_ID": "claw-own",
        "STUB_OWN": "none",
        "STUB_FOREIGN": "time_exhausted",
        "LEG_STALL_GRACE_S": "1",
        "LEG_DEMO_REDRIVES": "1",
        "LEG_DEADLINE_S": "20",
    }
    result = _run(["docker-vllm-12h"], env)
    assert result.returncode == 1
    assert "no launch-info.json after 1 demo re-drive(s)" in result.stdout, result.stdout


def test_the_session_is_told_the_checkouts_revision(leg_env: dict[str, str]) -> None:
    # The wheel installed into the workspace is not a checkout, so without this the
    # session's manifest carries no code revision.
    head = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False
    )
    if head.returncode != 0:
        pytest.skip("not a git checkout")
    result = _run(["docker-vllm-12h"], leg_env)
    assert result.returncode == 0, result.stdout + result.stderr
    revisions = (Path(leg_env["LEG_WORK_DIR"]) / "attempt-1/docker-vllm-12h/revisions.log").read_text(encoding="utf-8")
    assert set(revisions.split()) == {head.stdout.strip()}
    pinned = _run(["docker-vllm-12h"], {**leg_env, "CI_VERSION": "attempt-2", "HYPERLOOM_CODE_REVISION": "abc1234"})
    assert pinned.returncode == 0, pinned.stdout + pinned.stderr
    revisions = (Path(leg_env["LEG_WORK_DIR"]) / "attempt-2/docker-vllm-12h/revisions.log").read_text(encoding="utf-8")
    assert set(revisions.split()) == {"abc1234"}


def test_the_demo_launches_with_the_interpreter_setup_installed_into(leg_env: dict[str, str], tmp_path: Path) -> None:
    # Setup records its interpreter as VIRTUAL_ENV in .env; a PATH that dropped the
    # image's venv must not hand the demo a python3 without the framework.
    venv = tmp_path / "framework-venv"
    result = _run(["baremetal-sglang-12h"], {**leg_env, "STUB_VENV": str(venv)})
    assert result.returncode == 0, result.stdout + result.stderr
    pythons = (Path(leg_env["LEG_WORK_DIR"]) / "attempt-1/baremetal-sglang-12h/pythons.log").read_text(encoding="utf-8")
    setup_turn, demo_turn = pythons.splitlines()
    assert setup_turn != f"{venv}/bin/python3"
    assert demo_turn == f"{venv}/bin/python3"


def test_path_prefix_puts_the_images_interpreter_first_for_every_turn(leg_env: dict[str, str], tmp_path: Path) -> None:
    # A scheduler that replaces the image's PATH leaves `python3` resolving to a system
    # interpreter; the caller hands back the image's leading PATH entries.
    image_bin = tmp_path / "image-venv/bin"
    image_bin.mkdir(parents=True)
    # The runner reads JSON with python3 itself, so the image's interpreter must work.
    _exe(image_bin / "python3", f'#!/bin/sh\nexec {sys.executable} "$@"\n')
    result = _run(["docker-atom-12h"], {**leg_env, "LEG_PATH_PREFIX": str(image_bin)})
    assert result.returncode == 0, result.stdout + result.stderr
    pythons = (Path(leg_env["LEG_WORK_DIR"]) / "attempt-1/docker-atom-12h/pythons.log").read_text(encoding="utf-8")
    assert pythons.splitlines() == [f"{image_bin}/python3", f"{image_bin}/python3"]
    assert f"python3={image_bin}/python3 path_prefix={image_bin}" in result.stdout
    unset = _run(["docker-atom-12h"], {**leg_env, "CI_VERSION": "attempt-2"})
    assert unset.returncode == 0, unset.stdout + unset.stderr
    pythons = (Path(leg_env["LEG_WORK_DIR"]) / "attempt-2/docker-atom-12h/pythons.log").read_text(encoding="utf-8")
    assert f"{image_bin}/python3" not in pythons


def test_runner_completed_set_matches_the_session() -> None:
    line = next(x for x in RUN_LEG.read_text(encoding="utf-8").splitlines() if x.startswith("COMPLETED_REASONS="))
    assert set(line.split("=", 1)[1].strip('"').split()) == {reason.value for reason in COMPLETED_REASONS}


# The leg definition is public and site-neutral: every host, address and path
# comes from the caller's env. nodejs.org is the one public download it names, and
# /proc the one system path it reads.
_HOSTNAME = re.compile(r"\b(?:[a-z0-9-]+\.)+(?:com|net|org|io|ai|dev|cloud|internal|local)\b", re.IGNORECASE)
_IPV4 = re.compile(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b")
_ABSOLUTE_PATH = re.compile(r"(?:^|[\s\"'=(`:-])(/[A-Za-z_][\w.-]*/)", re.MULTILINE)
_LEG_DEFINITION = [
    RUN_LEG,
    *sorted(PROMPTS.glob("setup-image-*.md")),
    PROMPTS / "setup-baremetal-atom.md",
    *sorted(PROMPTS.glob("demo-*.md")),
]


@pytest.mark.parametrize("path", _LEG_DEFINITION, ids=lambda p: p.name)
def test_leg_definition_names_no_site_host_address_or_path(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    assert set(_HOSTNAME.findall(text)) <= {"nodejs.org"}
    assert _IPV4.findall(text) == []
    assert set(_ABSOLUTE_PATH.findall(text)) <= {"/proc/"}
