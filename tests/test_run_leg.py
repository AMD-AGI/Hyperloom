# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The release's leg runner, .github/pre-release/run-leg.sh, held to its contract.

The runner is driven end to end with a stand-in ``claude`` on PATH and a stand-in pip, so the setup and demo loop,
what the agent's turns are given, and the pass or fail read from the session's reports run with no GPU and no LLM.
It is Hyperloom 1.x's test of its runner, for what 2.0's runner keeps and for what 2.0 changed: no ``.env``, and a
campaign's end read from its reports.
"""

from __future__ import annotations

import os
import re
import stat
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PRE_RELEASE = ROOT / ".github" / "pre-release"
RUN_LEG = PRE_RELEASE / "run-leg.sh"
PROMPTS = PRE_RELEASE / "prompts" / "pre-release"
CREDENTIAL = "stand-in-credential-7f3a-not-a-real-one"

#: The legs 2.0 runs: leg id -> (setup prompt, demo prompt, model).
LEGS = {
    "docker-sglang-3h": ("setup-image-sglang.md", "demo-3h.md", "Qwen3-8B"),
    "docker-vllm-3h": ("setup-image-vllm.md", "demo-3h.md", "Qwen3-8B"),
    "docker-sglang-12h": ("setup-image-sglang.md", "demo-12h.md", "Qwen3-14B-FP8"),
    "docker-vllm-12h": ("setup-image-vllm.md", "demo-12h.md", "Qwen3-14B-FP8"),
    "baremetal-sglang-3h": ("setup-baremetal-sglang.md", "demo-3h.md", "Qwen3-8B"),
    "baremetal-vllm-3h": ("setup-baremetal-vllm.md", "demo-3h.md", "Qwen3-8B"),
    "baremetal-sglang-12h": ("setup-baremetal-sglang.md", "demo-12h.md", "Qwen3-14B-FP8"),
    "baremetal-vllm-12h": ("setup-baremetal-vllm.md", "demo-12h.md", "Qwen3-14B-FP8"),
}
#: Legs of 1.x's matrix that 2.0 does not run yet, each with words of the one line that refuses it.
NOT_YET = {
    "docker-atom-3h": "sglang and vllm only",
    "baremetal-atom-forge-12h": "sglang and vllm only",
    "docker-vllm-forge-12h": "no demo skill runs KernelForge",
    "docker-sglang-forge-12h": "no demo skill runs KernelForge",
    "baremetal-vllm-forge-12h": "no demo skill runs KernelForge",
    "baremetal-atom-3h": "sglang and vllm only",
}

# The stand-in agent. A setup prompt gets the completion line for its scenario and the framework in the
# environment. The demo
# prompt, or the runner's nudge after a launch that left nothing, makes the session a campaign would leave:
# manifest.json, the engine's end (engine/exit.json) and the reports, with the status STUB_STATUS names.
#   STUB_SETUP=never    setup never completes
#   STUB_SESSION=none   the demo turn leaves no session
#   STUB_END=none       the reports are there and the engine's end is not: the campaign still runs
#   STUB_END=later      the reports are older than the engine's end: somebody wrote them while it ran
#   STUB_STAGED=1       the session root also holds a newer manifest.json that is no session's, as staged tools do
# Every turn appends what it was given to turns.log, and its prompt to prompts.log.
STUB_CLAUDE = r"""#!/usr/bin/env bash
[ "${1:-}" = --version ] && { echo "stand-in claude 0.0.0"; exit 0; }
prompt="$(cat)"
echo "bg=${CLAUDE_CODE_DISABLE_BACKGROUND_TASKS:-unset} framework=${FRAMEWORK:-unset} model=${MODEL_PATH:-unset} user_data=${USER_DATA_PATH:-unset} agent_model=${ANTHROPIC_MODEL:-unset} engine=${HYPERLOOM_ENGINE_ROOT:-unset} python=$(command -v python3) framework_dir=${LEG_FRAMEWORK_DIR:-unset} vllm_root=${VLLM_ROOT:-unset} args=$*" >> turns.log
printf '%s\n-----\n' "$prompt" >> prompts.log
case "$(printf '%s\n' "$prompt" | head -n1)" in
  "# Pre-release leg: the "*"-hour demo"|"Your previous turn ended without"*)
    [ "${STUB_SESSION:-}" = none ] && { echo "nothing launched"; exit 0; }
    d="$USER_DATA_PATH/Qwen3-8B/20260101T000000Z-abcdefgh"
    mkdir -p "$d/engine" "$d/reports" "$d/optimizer_runs"
    echo '{"session_id": "abcdefgh"}' > "$d/manifest.json"
    if [ -n "${STUB_STAGED:-}" ]; then
      staged="$USER_DATA_PATH/runtime/tool-cache/tools/datasets/one"
      mkdir -p "$staged"
      echo '{}' > "$staged/manifest.json"
      touch -d '+1 minute' "$staged/manifest.json"
    fi
    printf '{"status": "%s", "stop_reason": "deadline"}' "$STUB_STATUS" > "$d/reports/final.json"
    case "${STUB_END:-}" in
      none) ;;
      later) touch -d '-1 hour' "$d/reports/final.json"; echo '{"outcome": "finished"}' > "$d/engine/exit.json" ;;
      *) echo '{"outcome": "finished"}' > "$d/engine/exit.json"; touch "$d/reports/final.json" ;;
    esac
    echo "launched; the session is $d" ;;
  *)
    [ "${STUB_SETUP:-}" = never ] && { echo "still setting up"; exit 0; }
    case "$prompt" in
      *"a host with no framework"*) echo "setup complete: baremetal/${FRAMEWORK}" ;;
      *) echo "setup complete: docker/${FRAMEWORK}" ;;
    esac ;;
esac
"""

# The stand-in pip: it writes down what it was asked and with which build settings, and installs nothing.
STUB_PIP = r"""#!/usr/bin/env bash
echo "engine=${HYPERLOOM_WHEEL_ENGINE:-unset} engine_root=${HYPERLOOM_WHEEL_ENGINE_ROOT:-unset} args=$*" >> "$STUB_PIP_LOG"
"""


def _exe(path: Path, body: str) -> None:
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


@pytest.fixture
def leg_env(tmp_path: Path) -> dict[str, str]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _exe(bin_dir / "claude", STUB_CLAUDE)
    _exe(bin_dir / "stand-in-pip", STUB_PIP)
    for model in ("Qwen3-8B", "Qwen3-14B-FP8"):
        (tmp_path / "models" / model).mkdir(parents=True)
        (tmp_path / "models" / model / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "engine" / "arbor").mkdir(parents=True)
    (tmp_path / "engine" / "arbor" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "a.whl").write_text("", encoding="utf-8")
    return {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "CI_VERSION": "attempt-1",
        "LEG_WORK_DIR": str(tmp_path / "work"),
        "USER_DATA_PATH": str(tmp_path / "sessions"),
        "LEG_MODELS_DIR": str(tmp_path / "models"),
        "ANTHROPIC_API_KEY": CREDENTIAL,
        "CLAUDE_MODEL": "test-model",
        "HYPERLOOM_ENGINE_ROOT": str(tmp_path / "engine"),
        "LEG_WHEEL": str(tmp_path / "a.whl"),
        "LEG_PIP": str(bin_dir / "stand-in-pip"),
        "STUB_PIP_LOG": str(tmp_path / "pip.log"),
        "STUB_STATUS": "completed",
        "LEG_TURN_GAP_S": "0",
        "LEG_WAIT_INTERVAL_S": "1",
    }


def _run(args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["bash", str(RUN_LEG), *args], env=env, capture_output=True, text=True, timeout=120)


def _workspace(env: dict[str, str], leg: str) -> Path:
    return Path(env["LEG_WORK_DIR"]) / env["CI_VERSION"] / leg


# -- what a leg is ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("leg", LEGS)
def test_every_leg_2_0_runs_resolves_to_prompts_that_are_shipped(leg):
    setup, demo, model = LEGS[leg]
    done = _run(["--resolve", leg], {"PATH": os.environ["PATH"]})
    assert done.returncode == 0, done.stderr
    said = dict(line.split("=", 1) for line in done.stdout.splitlines())
    scenario, backend, hours = leg.split("-")
    assert setup == f"setup-{'baremetal' if scenario == 'baremetal' else 'image'}-{backend}.md"
    assert said == {
        "leg": leg, "scenario": scenario, "backend": backend, "forge": "0", "hours": hours.rstrip("h"), "model": model,
        "setup_prompt": f".github/pre-release/prompts/pre-release/{setup}",
        "demo_prompt": f".github/pre-release/prompts/pre-release/{demo}",
    }  # fmt: skip
    assert (PROMPTS / setup).is_file() and (PROMPTS / demo).is_file()


@pytest.mark.parametrize("leg", NOT_YET)
def test_a_leg_of_1_x_s_matrix_that_2_0_does_not_run_is_refused_by_name(leg):
    done = _run(["--resolve", leg], {"PATH": os.environ["PATH"]})
    assert done.returncode == 2 and done.stdout == ""
    assert f"leg '{leg}'" in done.stderr and NOT_YET[leg] in done.stderr


@pytest.mark.parametrize("leg", ["docker-vllm-6h", "k8s-vllm-3h", "docker-vllm", "docker-llamacpp-3h", ""])
def test_an_id_outside_the_grammar_is_refused(leg):
    done = _run(["--resolve", leg], {"PATH": os.environ["PATH"]})
    assert done.returncode == 2 and "invalid leg id" in done.stderr


# -- what a leg needs ------------------------------------------------------------------------------------------------


def test_what_is_missing_is_named_and_nothing_runs(leg_env):
    env = {k: v for k, v in leg_env.items() if k not in ("CLAUDE_MODEL", "ANTHROPIC_API_KEY", "LEG_MODELS_DIR")}
    done = _run(["docker-vllm-3h"], env)
    assert done.returncode == 2
    for name in ("CLAUDE_MODEL", "a credential", "ANTHROPIC_AUTH_TOKEN", "LEG_MODEL_PATH or LEG_MODELS_DIR"):
        assert name in done.stderr
    assert not Path(leg_env["LEG_WORK_DIR"]).exists() and not Path(leg_env["STUB_PIP_LOG"]).exists()


def test_a_model_directory_without_config_json_is_refused(leg_env, tmp_path):
    (tmp_path / "empty-model").mkdir()
    done = _run(["docker-vllm-3h"], {**leg_env, "LEG_MODEL_PATH": str(tmp_path / "empty-model")})
    assert done.returncode == 2 and "no config.json under the model path" in done.stderr


def test_a_relative_work_root_is_refused(leg_env):
    done = _run(["docker-vllm-3h"], {**leg_env, "LEG_WORK_DIR": "work"})
    assert done.returncode == 2 and "LEG_WORK_DIR must be an absolute path" in done.stderr


def test_a_leg_with_no_engine_is_refused_before_anything_is_installed(leg_env, tmp_path):
    (tmp_path / "no-engine").mkdir()
    done = _run(["docker-vllm-3h"], {**leg_env, "HYPERLOOM_ENGINE_ROOT": str(tmp_path / "no-engine")})
    assert done.returncode == 2 and "no engine at" in done.stderr
    assert not Path(leg_env["STUB_PIP_LOG"]).exists()


# -- a leg's run -----------------------------------------------------------------------------------------------------


def test_a_campaign_that_completed_passes_and_no_file_holds_the_credential(leg_env):
    done = _run(["docker-vllm-3h"], leg_env)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "setup reported complete on turn 1" in done.stdout
    assert "PASS: the campaign completed (deadline)" in done.stdout and "REHEARSAL" not in done.stdout
    workspace = _workspace(leg_env, "docker-vllm-3h")
    assert (workspace / "run-leg.log").read_text().count("PASS:") == 1
    # 2.0 reads no .env, so the runner writes none, and the credential is in no file the leg left.
    assert not (workspace / ".env").exists()
    for root in (Path(leg_env["LEG_WORK_DIR"]), Path(leg_env["USER_DATA_PATH"])):
        holders = [path for path in root.rglob("*") if path.is_file() and CREDENTIAL in path.read_text(errors="ignore")]
        assert holders == []
    assert CREDENTIAL not in done.stdout + done.stderr


@pytest.mark.parametrize("status", ["failed", "aborted"])
def test_a_campaign_that_did_not_complete_fails_the_leg(leg_env, status):
    done = _run(["docker-sglang-3h"], {**leg_env, "STUB_STATUS": status})
    assert done.returncode == 1
    assert f"FAIL: the campaign's status is {status} (deadline)" in done.stdout and "PASS" not in done.stdout


@pytest.mark.parametrize("end", ["none", "later"])
def test_reports_written_while_the_campaign_runs_are_no_verdict(leg_env, end):
    """A report is the campaign's end only when the engine has written its own end before it."""
    done = _run(["docker-vllm-3h"], {**leg_env, "STUB_END": end, "LEG_DEADLINE_S": "3"})
    assert done.returncode == 1
    assert "the campaign had not ended within 3s" in done.stdout and "PASS" not in done.stdout


@pytest.mark.parametrize("leg", ["docker-vllm-12h", "docker-sglang-12h"])
def test_a_12_hour_leg_gives_the_agent_its_own_demo_and_model(leg_env, leg):
    done = _run([leg], leg_env)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "demo 12h turn" in done.stdout and "PASS: the campaign completed (deadline)" in done.stdout
    workspace = _workspace(leg_env, leg)
    turns = (workspace / "turns.log").read_text().splitlines()
    assert all(f"model={leg_env['LEG_MODELS_DIR']}/Qwen3-14B-FP8 " in turn for turn in turns)
    prompts = (workspace / "prompts.log").read_text()
    assert "`hyperloom-qwen3-14b-fp8-12h`" in prompts and "`hyperloom-qwen3-8b-3h`" not in prompts


def test_a_manifest_that_is_no_session_s_is_not_taken_for_the_campaign(leg_env):
    """Setup stages the benchmark tools under the same root, and they hold files named manifest.json."""
    done = _run(["docker-vllm-3h"], {**leg_env, "STUB_STAGED": "1", "LEG_DEADLINE_S": "5"})
    assert done.returncode == 0, done.stdout + done.stderr
    assert f"session dir: {leg_env['USER_DATA_PATH']}/Qwen3-8B/20260101T000000Z-abcdefgh" in done.stdout
    assert "runtime/tool-cache" not in done.stdout


def test_a_demo_turn_that_launched_nothing_is_driven_again_then_fails(leg_env):
    env = {**leg_env, "STUB_SESSION": "none", "LEG_STALL_GRACE_S": "0", "LEG_DEMO_REDRIVES": "2"}
    done = _run(["docker-vllm-3h"], env)
    assert done.returncode == 1 and "no session after 2 demo re-drive(s)" in done.stdout
    turns = (_workspace(leg_env, "docker-vllm-3h") / "turns.log").read_text().splitlines()
    assert len(turns) == 4  # setup, the demo, and two nudges


def test_setup_that_never_completes_fails_after_its_turns(leg_env):
    done = _run(["docker-vllm-3h"], {**leg_env, "STUB_SETUP": "never", "LEG_SETUP_MAX_TURNS": "3"})
    assert done.returncode == 1 and "setup incomplete after 3 turns" in done.stdout
    assert len((_workspace(leg_env, "docker-vllm-3h") / "turns.log").read_text().splitlines()) == 3


def test_every_turn_runs_without_background_tasks_and_is_given_the_leg_s_settings(leg_env):
    assert _run(["docker-sglang-3h"], leg_env).returncode == 0
    turns = (_workspace(leg_env, "docker-sglang-3h") / "turns.log").read_text().splitlines()
    assert len(turns) == 2
    for turn in turns:
        assert "bg=1 framework=sglang " in turn and "agent_model=test-model" in turn
        assert (
            f"model={leg_env['LEG_MODELS_DIR']}/Qwen3-8B " in turn and f"user_data={leg_env['USER_DATA_PATH']} " in turn
        )
        assert f"engine={leg_env['HYPERLOOM_ENGINE_ROOT']} " in turn and "--dangerously-skip-permissions" in turn
    assert "--session-id" in turns[0] and "--resume" in turns[1]


def test_a_rehearsal_gives_the_demo_its_hours_and_is_never_the_leg_s_pass(leg_env):
    done = _run(["docker-vllm-3h"], {**leg_env, "LEG_REHEARSAL_HOURS": "0.5"})
    assert done.returncode == 0, done.stdout + done.stderr
    assert "REHEARSAL PASS" in done.stdout and "This is not the leg's pass" in done.stdout
    assert not [line for line in done.stdout.splitlines() if "] PASS:" in line]
    workspace = _workspace(leg_env, "docker-vllm-3h")
    assert "Use `--max-hours 0.5` in place of the hours the demo skill gives" in (workspace / "prompts.log").read_text()
    # The leg itself gives the demo no other hours than the skill's.
    plain = {**leg_env, "CI_VERSION": "attempt-2"}
    assert _run(["docker-vllm-3h"], plain).returncode == 0
    assert "Rehearsal" not in (_workspace(plain, "docker-vllm-3h") / "prompts.log").read_text()


def test_a_rehearsal_s_hours_must_be_a_number(leg_env):
    done = _run(["docker-vllm-3h"], {**leg_env, "LEG_REHEARSAL_HOURS": "half"})
    assert done.returncode == 2 and "LEG_REHEARSAL_HOURS must be a number of hours" in done.stderr


def test_a_build_of_the_checkout_is_asked_to_carry_the_engine(leg_env, tmp_path):
    """With no wheel given the runner builds this checkout, from a copy of it, and the build is told the engine."""
    source = tmp_path / "source"
    (source / "hyperloom").mkdir(parents=True)
    (source / "hyperloom" / "marker.py").write_text("x = 1\n", encoding="utf-8")
    env = {k: v for k, v in leg_env.items() if k != "LEG_WHEEL"} | {"LEG_SRC_DIR": str(source)}
    done = _run(["docker-vllm-3h"], env)
    assert done.returncode == 0, done.stdout + done.stderr
    workspace = _workspace(leg_env, "docker-vllm-3h")
    assert (workspace / "src" / "hyperloom" / "marker.py").is_file()
    (asked,) = Path(leg_env["STUB_PIP_LOG"]).read_text().splitlines()
    assert f"engine=1 engine_root={leg_env['HYPERLOOM_ENGINE_ROOT']} " in asked
    assert f"--no-deps --target {workspace} {workspace}/src" in asked


def test_a_wheel_built_before_is_installed_as_it_is(leg_env):
    assert _run(["docker-vllm-3h"], leg_env).returncode == 0
    (asked,) = Path(leg_env["STUB_PIP_LOG"]).read_text().splitlines()
    assert asked.startswith("engine=unset engine_root=unset ") and asked.endswith(leg_env["LEG_WHEEL"])


# -- a leg on a host with no framework ---------------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["sglang", "vllm"])
def test_a_bare_metal_leg_installs_the_framework_into_a_place_of_the_leg_s_own(leg_env, backend):
    leg = f"baremetal-{backend}-3h"
    done = _run([leg], leg_env)
    assert done.returncode == 0, done.stdout + done.stderr
    assert f"setup_prompt=.github/pre-release/prompts/pre-release/setup-baremetal-{backend}.md" in done.stdout
    assert "setup reported complete on turn 1" in done.stdout and "PASS: the campaign completed" in done.stdout
    workspace = _workspace(leg_env, leg)
    assert (workspace / "framework").is_dir() and f"framework_dir={workspace}/framework" in done.stdout
    turns = (workspace / "turns.log").read_text().splitlines()
    assert len(turns) == 2
    built_in = f"{workspace}/framework/vllm" if backend == "vllm" else "unset"
    for turn in turns:
        assert f"framework_dir={workspace}/framework vllm_root={built_in} " in turn
    prompts = (workspace / "prompts.log").read_text()
    assert "a host with no framework" in prompts and f"--install-framework {backend}" in prompts
    # A leg on an image is given no place for an install: it installs none.
    image = {**leg_env, "CI_VERSION": "attempt-2"}
    assert _run([f"docker-{backend}-3h"], image).returncode == 0
    for turn in (_workspace(image, f"docker-{backend}-3h") / "turns.log").read_text().splitlines():
        assert "framework_dir=unset vllm_root=unset " in turn


def test_the_caller_s_place_for_the_install_is_kept_and_must_be_absolute(leg_env, tmp_path):
    place = tmp_path / "own disk" / "framework"
    done = _run(["baremetal-vllm-3h"], {**leg_env, "LEG_FRAMEWORK_DIR": str(place), "VLLM_ROOT": str(tmp_path / "src")})
    assert done.returncode == 0, done.stdout + done.stderr
    assert place.is_dir()
    for turn in (_workspace(leg_env, "baremetal-vllm-3h") / "turns.log").read_text().splitlines():
        assert f"framework_dir={place} vllm_root={tmp_path}/src " in turn
    done = _run(["baremetal-vllm-3h"], {**leg_env, "CI_VERSION": "attempt-2", "LEG_FRAMEWORK_DIR": "framework"})
    assert done.returncode == 2 and "LEG_FRAMEWORK_DIR must be an absolute path" in done.stderr


#: The comment `hyperloom setup --print-env` names the serving Python in, up to the Python itself.
SERVING_PYTHON = "# the framework is in an environment of its own: run Hyperloom with "
# A stand-in for the installed package: its `setup --print-env` says what a real one says after a vLLM install.
STUB_HYPERLOOM = f"""import os, sys
if sys.argv[1:] == ["setup", "--print-env"]:
    print("# from the host file: what setup found on this host")
    print("export FRAMEWORK=vllm")
    print({SERVING_PYTHON!r} + os.environ["STUB_SERVING"])
"""


def _serving(tmp_path: Path, name: str = "python3") -> Path:
    """An environment's bin directory with a Python in it, as an install of vLLM leaves one."""
    bin_dir = tmp_path / "vllm-venv" / "bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / name).symlink_to(sys.executable)
    return bin_dir


def _installed(env: dict[str, str], leg: str) -> None:
    package = _workspace(env, leg) / "hyperloom"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "__main__.py").write_text(STUB_HYPERLOOM, encoding="utf-8")


def test_the_demo_runs_with_the_python_setup_installed_the_framework_for(leg_env, tmp_path):
    """A vLLM install goes into an environment of its own, and the skills take python3 from PATH."""
    bin_dir = _serving(tmp_path)
    env = {**leg_env, "STUB_SERVING": str(bin_dir / "python")}
    _installed(env, "baremetal-vllm-3h")
    done = _run(["baremetal-vllm-3h"], env)
    assert done.returncode == 0, done.stdout + done.stderr
    assert f"the demo uses the Python setup installed the framework for: {bin_dir}/python3" in done.stdout
    setup, demo = (_workspace(env, "baremetal-vllm-3h") / "turns.log").read_text().splitlines()
    assert f"python={bin_dir}/python3 " in demo and f"python={bin_dir}/python3 " not in setup
    assert "PASS: the campaign completed" in done.stdout  # the runner's own reads still work under that Python


def test_a_setup_that_names_no_python_of_its_own_leaves_the_demo_the_leg_s(leg_env, tmp_path):
    """An image's framework, and SGLang on a bare host, are in the Python setup ran with: nothing is named."""
    assert _run(["docker-vllm-3h"], leg_env).returncode == 0
    setup, demo = (_workspace(leg_env, "docker-vllm-3h") / "turns.log").read_text().splitlines()
    python = re.search(r" python=(\S+) ", setup).group(1)
    assert python and f" python={python} " in demo
    # A Python setup names that is not there is said, and the demo keeps the leg's own.
    env = {**leg_env, "CI_VERSION": "attempt-2", "STUB_SERVING": str(tmp_path / "gone" / "bin" / "python")}
    _installed(env, "baremetal-vllm-3h")
    done = _run(["baremetal-vllm-3h"], env)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "holds no python3: the demo keeps the leg's own" in done.stdout
    assert f" python={python} " in (_workspace(env, "baremetal-vllm-3h") / "turns.log").read_text().splitlines()[1]


def test_the_comment_the_runner_reads_the_serving_python_from_is_setup_s_own():
    """The runner cuts the Python out of a comment of `hyperloom setup --print-env`. Reworded there and not here,
    a vLLM leg on a bare host would run its demo with a Python that has no framework."""
    assert SERVING_PYTHON in RUN_LEG.read_text(encoding="utf-8")
    assert SERVING_PYTHON in (ROOT / "hyperloom" / "frontdoor" / "setup.py").read_text(encoding="utf-8")


def test_a_bare_metal_leg_s_setup_is_given_the_time_an_install_takes():
    """An install may be a build from source: two hours, and half an hour with nothing written where the runner
    looks. A leg on an image keeps the shorter windows."""
    script = RUN_LEG.read_text(encoding="utf-8")
    bare = script.split('if [ "$SCENARIO" = baremetal ]; then', 1)[1].split("fi", 1)[0]
    assert "${LEG_SETUP_DEADLINE_S:-7200}" in bare and "${LEG_SETUP_STALL_S:-1800}" in bare
    assert "${LEG_SETUP_DEADLINE_S:-2700}" in script and "${LEG_SETUP_STALL_S:-600}" in script


# -- the leg's own files ---------------------------------------------------------------------------------------------

# The leg's definition is public and names no site: every host, address and path comes from the caller's
# environment. nodejs.org is the one public download it names.
_HOSTNAME = re.compile(r"\b(?:[a-z0-9-]+\.)+(?:com|net|org|io|ai|dev|cloud|internal|local)\b", re.IGNORECASE)
_IPV4 = re.compile(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b")
_ABSOLUTE_PATH = re.compile(r"(?:^|[\s\"'=(`:-])(/[A-Za-z_][\w.-]*/)", re.MULTILINE)
_LEG_DEFINITION = [RUN_LEG, *sorted(PROMPTS.glob("*.md"))]


@pytest.mark.parametrize("path", _LEG_DEFINITION, ids=lambda p: p.name)
def test_the_leg_s_definition_names_no_site_host_address_or_path(path):
    text = path.read_text(encoding="utf-8")
    assert set(_HOSTNAME.findall(text)) <= {"nodejs.org"}
    assert _IPV4.findall(text) == []
    assert _ABSOLUTE_PATH.findall(text) == []


def test_every_prompt_belongs_to_a_leg_and_says_how_its_turn_ends():
    used = {name for setup, demo, _ in LEGS.values() for name in (setup, demo)}
    assert {path.name for path in PROMPTS.glob("*.md")} == used
    for name in used:
        text = (PROMPTS / name).read_text(encoding="utf-8")
        assert "## How this turn ends" in text and "credential" in text
        # The one thing a prompt says of a .env is that 2.0 reads none.
        assert not re.search(r"(?<!\w)\.env\b(?!`? file, and none is written)", text), (
            f"{name} sends its reader to a .env"
        )
    for backend in ("sglang", "vllm"):
        assert f"`setup complete: docker/{backend}`" in (PROMPTS / f"setup-image-{backend}.md").read_text(
            encoding="utf-8"
        )
        bare = (PROMPTS / f"setup-baremetal-{backend}.md").read_text(encoding="utf-8")
        assert f"`setup complete: baremetal/{backend}`" in bare
        # The install is a command setup takes, started so that it outlives a command and never asked about.
        assert f"setup --install-framework {backend}" in bare and "--dry-run" in bare
        assert "`setsid nohup`" in bare and "Do not ask before the install" in bare and "`sudo`" in bare
        # Everything the install writes outside the workspace goes under the one place the runner gives it.
        assert '--deps-root "$LEG_FRAMEWORK_DIR/deps"' in bare
        assert ('--vllm-venv-root "$LEG_FRAMEWORK_DIR/vllm-venv"' in bare) == (backend == "vllm")
    assert "`hyperloom-qwen3-8b-3h`" in (PROMPTS / "demo-3h.md").read_text(encoding="utf-8")
    twelve = (PROMPTS / "demo-12h.md").read_text(encoding="utf-8")
    # The runner carries no campaign over a scheduler's jobs: the prompt keeps the agent off the skill's step for it.
    assert "`hyperloom-qwen3-14b-fp8-12h`" in twelve and "Do not set a hand-off time" in twelve


def test_the_runner_is_a_script_a_host_can_run():
    assert os.access(RUN_LEG, os.X_OK) or os.name == "nt"
    assert subprocess.run(["bash", "-n", str(RUN_LEG)], capture_output=True, text=True).returncode == 0
