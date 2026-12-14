# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What setup found on the host reaches a run: the host file's settings are defaults of the run's environment."""

from __future__ import annotations

import json

import pytest

from hyperloom.frontdoor import hostenv, optimize
from hyperloom.host_setup import hostfile

from frontdoor_run import argv as _argv
from frontdoor_run import session_of


@pytest.fixture
def host(tmp_path, environ, monkeypatch):
    """A workspace whose host file says what a setup found, and an environment that sets none of it."""
    # Every name the host file may hold, so that a shell that exports one (PYTHON, say) does not change a test.
    for name in (*hostfile.SETTINGS, *hostenv.RUN_SETTINGS, hostenv.ENV_FRAMEWORK_PATH):
        monkeypatch.delenv(name, raising=False)
    file = hostfile.path(tmp_path / "workspace")
    hostfile.write(
        file,
        {"FRAMEWORK": "vllm", "ROCM_PATH": "/opt/rocm-x", "VLLM_ROCM_USE_AITER": "1", "PYTHON": "/venv/bin/python"},
    )
    return file


def test_a_run_takes_what_its_environment_does_not_set_and_never_a_python_or_a_credential(tmp_path, host):
    with host.open("a") as out:
        out.write("ANTHROPIC_API_KEY=not-a-real-key\nHIP_PATH=\n")
    environ = {"USER_DATA_PATH": str(tmp_path / "workspace"), "ROCM_PATH": "/mine", "SGLANG_USE_AITER": ""}
    merged, taken = hostenv.under(environ)
    assert taken == {"FRAMEWORK": "vllm", "VLLM_ROCM_USE_AITER": "1"}
    assert merged["ROCM_PATH"] == "/mine" and merged["SGLANG_USE_AITER"] == "" and merged["FRAMEWORK"] == "vllm"
    assert "PYTHON" not in merged and "ANTHROPIC_API_KEY" not in merged and "HIP_PATH" not in merged
    assert hostenv.under({"USER_DATA_PATH": str(tmp_path / "elsewhere")}) == (
        {"USER_DATA_PATH": str(tmp_path / "elsewhere")},
        {},
    )


def test_a_campaign_runs_with_what_setup_found_and_its_session_says_so(tmp_path, served, host, capfd):
    argv = [word for word in _argv(served) if word not in ("--framework", "vllm")]  # the framework is setup's word
    assert optimize.main(argv) == 0
    session_dir = session_of(tmp_path)
    manifest = json.loads((session_dir / "manifest.json").read_text())
    assert manifest["framework"] == "vllm"
    assert manifest["host_settings"] == {"FRAMEWORK": "vllm", "ROCM_PATH": "/opt/rocm-x", "VLLM_ROCM_USE_AITER": "1"}
    seen = json.loads((session_dir / "engine" / "seen-1.json").read_text())
    assert seen["host"] == {"ROCM_PATH": "/opt/rocm-x", "VLLM_ROCM_USE_AITER": "1", "PYTHON": None}
    out = capfd.readouterr().out
    assert (
        f"from what setup found on this host ({host}): FRAMEWORK=vllm, ROCM_PATH=/opt/rocm-x, VLLM_ROCM_USE_AITER=1"
        in out
    )

    assert optimize.main(["--resume-from", str(session_dir)]) == 0  # a resume runs with it too, and says so
    assert json.loads((session_dir / "engine" / "seen-2.json").read_text())["host"]["ROCM_PATH"] == "/opt/rocm-x"
    assert "from what setup found on this host" in capfd.readouterr().out


def test_the_environment_wins_over_the_host_file(tmp_path, served, host, monkeypatch):
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "0")
    monkeypatch.setenv("ROCM_PATH", "/mine")
    assert optimize.main(_argv(served)) == 0
    session_dir = session_of(tmp_path)
    assert json.loads((session_dir / "manifest.json").read_text())["host_settings"] == {"FRAMEWORK": "vllm"}
    seen = json.loads((session_dir / "engine" / "seen-1.json").read_text())
    assert seen["host"] == {"ROCM_PATH": "/mine", "VLLM_ROCM_USE_AITER": "0", "PYTHON": None}


def test_a_kernel_agent_setup_made_ready_is_asked_of_the_campaign(tmp_path, served, host, capfd):
    hostfile.write(host, {"KERNEL_OPT_BACKEND_ORDER": "forge"})
    assert optimize.main(_argv(served)) == 0
    config = json.loads((session_of(tmp_path) / "engine_config.json").read_text())
    assert config["policy"] == {"kernel_lane": "turns", "kernel_forge": "auto", "map_max_rounds": 1}
    assert "asks for KernelForge" in capfd.readouterr().out


def test_a_workspace_with_no_host_file_changes_nothing(tmp_path, served, environ, capfd):
    assert optimize.main(_argv(served)) == 0
    assert "host_settings" not in json.loads((session_of(tmp_path) / "manifest.json").read_text())
    assert "from what setup found" not in capfd.readouterr().out


def test_the_framework_s_source_tree_defaults_to_the_variable_then_to_what_setup_built(
    tmp_path, served, host, monkeypatch
):
    monkeypatch.delenv(hostenv.ENV_FRAMEWORK_PATH, raising=False)
    checkout = tmp_path / "checkouts" / "vllm"
    checkout.mkdir(parents=True)
    (checkout / "setup.py").write_text("# a source build\n")
    hostfile.write(host, {"FRAMEWORK_REPO_PATH": str(checkout)})
    environ = {"USER_DATA_PATH": str(tmp_path / "workspace")}
    assert hostenv.framework_path(environ, "vllm") == str(checkout)
    assert hostenv.framework_path(environ, "sglang") is None  # setup built another framework
    assert hostenv.framework_path({**environ, hostenv.ENV_FRAMEWORK_PATH: "/mine"}, "sglang") == "/mine"

    argv = ["--model", "/models/my-model", "--framework", "vllm", "--server-args", "--max-num-seqs 256"]
    assert optimize.main(argv) == 0
    manifest = json.loads((session_of(tmp_path) / "manifest.json").read_text())
    assert manifest["workspace_root"] == str(checkout) and (checkout / ".git").is_dir()
    assert not (served / ".git").exists()


def test_a_run_under_another_python_than_setup_s_is_refused_with_the_one_to_use(tmp_path, served, host, capfd):
    python = tmp_path / "isolated" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("#!/bin/sh\n")
    python.chmod(0o755)
    hostfile.write(host, {"HYPERLOOM_FRAMEWORK_ENV": "isolated", "VLLM_PYTHON": str(python)})
    environ = {"USER_DATA_PATH": str(tmp_path / "workspace")}
    assert hostenv.other_python(environ, "vllm") == str(python)
    assert hostenv.other_python(environ, "vllm", running=str(python)) == ""
    assert hostenv.other_python(environ, "sglang") == ""  # setup's environment is another framework's

    assert optimize.main(_argv(served)) == 2
    err = capfd.readouterr().err
    assert "setup installed vllm into an environment of its own" in err
    assert f"run the campaign with that one: {python} -m hyperloom optimize" in err
    assert not (tmp_path / "workspace" / "my-model").exists() and not (served / ".git").exists()


def test_a_host_file_that_others_can_write_lends_nothing_and_the_run_says_why(tmp_path, served, host, capfd):
    host.chmod(0o666)
    assert optimize.main(_argv(served)) == 0
    out = capfd.readouterr().out
    assert "what setup found on this host is not used: " in out and "from what setup found" not in out
    assert "host_settings" not in json.loads((session_of(tmp_path) / "manifest.json").read_text())
