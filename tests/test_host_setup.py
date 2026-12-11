# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The host file and what ``hyperloom setup`` does with Hyperloom 1.x's installer: the flags that run it, what it is
given, and the migration of a 1.x ``.env``. The installer itself is not run here (its own tests are beside it, in
``hyperloom/host_setup/tests``): every command is recorded."""

from __future__ import annotations

import stat
import subprocess
import sys
from pathlib import Path

import pytest

from hyperloom import host_setup
from hyperloom.frontdoor import bench, check, engine, setup
from hyperloom.host_setup import hostfile

ROOT = Path(__file__).resolve().parents[1]
ONE_X_ENV = """\
# written by Hyperloom 1.x's setup
HYPERLOOM_RUN_MODE=baremetal
ANTHROPIC_API_KEY=sk-ant-the-secret
ANTHROPIC_BASE_URL=https://gateway.example/v1
export CLAUDE_CODE_OAUTH_TOKEN="another-secret"
USER_DATA_PATH={workspace}
FRAMEWORK=vllm
HYPERLOOM_FRAMEWORK_ENV=isolated
VLLM_VENV_ROOT='/opt/hyperloom/vllm-venv'
VLLM_PYTHON=/opt/hyperloom/vllm-venv/bin/python
ROCM_PATH=/opt/rocm
CLAUDE_MODEL=some-model
HYPERLOOM_SKILL_PATH=/w/hyperloom/inference_optimizer/SKILL.md
FRAMEWORK=sglang
"""


# -- the host file -----------------------------------------------------------------------------------------------------


def test_the_host_file_is_under_the_workspace_and_is_the_installer_s_own(tmp_path):
    assert hostfile.place(tmp_path) == tmp_path / "runtime" / "host-setup"
    assert hostfile.path(tmp_path) == tmp_path / "runtime" / "host-setup" / ".env"
    assert host_setup.INSTALLER.is_file() and (host_setup.ASSETS_DIR / "runtime_env.sh").is_file()


def test_a_file_s_settings_are_read_without_its_credentials(tmp_path):
    file = tmp_path / ".env"
    file.write_text(ONE_X_ENV.format(workspace="/w/data"))
    found = hostfile.read(file)
    assert found["FRAMEWORK"] == "sglang"  # the last assignment, as the installer reads it
    assert found["VLLM_VENV_ROOT"] == "/opt/hyperloom/vllm-venv" and found["USER_DATA_PATH"] == "/w/data"
    assert not any("secret" in value for value in found.values())
    assert set(found) & {"ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "CLAUDE_CODE_OAUTH_TOKEN"} == set()
    assert hostfile.credentials_in(file) == ["ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "CLAUDE_CODE_OAUTH_TOKEN"]
    assert hostfile.read(file, only=("ROCM_PATH",)) == {"ROCM_PATH": "/opt/rocm"}
    assert hostfile.read(tmp_path / "none") == {} and hostfile.names(tmp_path / "none") == []


def test_the_host_file_is_written_private_keeps_what_it_held_and_refuses_a_credential(tmp_path):
    file = hostfile.path(tmp_path)
    hostfile.write(file, {"FRAMEWORK": "vllm", "ROCM_PATH": "/opt/rocm"})
    hostfile.write(file, {"FRAMEWORK": "sglang"})
    assert file.read_text() == "FRAMEWORK=sglang\nROCM_PATH=/opt/rocm\n"
    assert stat.S_IMODE(file.stat().st_mode) == 0o600
    assert not list(file.parent.glob(".host-*"))
    for name in ("ANTHROPIC_API_KEY", "HF_TOKEN", "ANTHROPIC_BASE_URL"):
        with pytest.raises(ValueError, match="names a credential"):
            hostfile.write(file, {name: "x"})
    with pytest.raises(ValueError, match="spans lines"):
        hostfile.write(file, {"FRAMEWORK": "a\nb"})
    assert file.read_text() == "FRAMEWORK=sglang\nROCM_PATH=/opt/rocm\n"


def test_the_installer_reads_a_file_this_module_wrote(tmp_path):
    """The format is the carried script's own: its reader returns what was written."""
    file = tmp_path / ".env"
    hostfile.write(file, {"VLLM_VENV_ROOT": "/opt/a venv", "HYPERLOOM_FRAMEWORK_ENV": "isolated"})
    script = (
        f'DOTENV={file}\n'
        "eval \"$(sed -n '/^read_dotenv_var() {/,/^}/p' \"$1\")\"\n"
        "read_dotenv_var VLLM_VENV_ROOT; read_dotenv_var HYPERLOOM_FRAMEWORK_ENV\n"
    )
    done = subprocess.run(["bash", "-c", script, "bash", str(host_setup.INSTALLER)], capture_output=True, text=True, check=False)
    assert done.stdout.splitlines() == ["/opt/a venv", "isolated"], done.stderr


# -- the migration -----------------------------------------------------------------------------------------------------


def test_a_survey_sorts_a_1x_env_by_name(tmp_path):
    file = tmp_path / ".env"
    file.write_text(ONE_X_ENV.format(workspace="/w/data"))
    found = hostfile.survey(file)
    assert found.moved == {
        "FRAMEWORK": "sglang", "HYPERLOOM_FRAMEWORK_ENV": "isolated", "VLLM_VENV_ROOT": "/opt/hyperloom/vllm-venv",
        "VLLM_PYTHON": "/opt/hyperloom/vllm-venv/bin/python", "ROCM_PATH": "/opt/rocm",
    }  # fmt: skip
    assert found.workspace == "/w/data"
    assert found.credentials == ("ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "CLAUDE_CODE_OAUTH_TOKEN")
    assert found.left == ("HYPERLOOM_RUN_MODE", "CLAUDE_MODEL", "HYPERLOOM_SKILL_PATH")
    assert "secret" not in repr(found)


def test_migrate_env_moves_the_settings_and_leaves_the_credentials_where_they_are(tmp_path, capsys):
    workspace = tmp_path / "data"
    file = tmp_path / "old" / ".env"
    file.parent.mkdir()
    text = ONE_X_ENV.format(workspace=workspace)
    file.write_text(text)
    assert setup.run(["--migrate-env", str(file)], {}) == 0
    assert hostfile.read(hostfile.path(workspace)) == hostfile.survey(file).moved
    assert hostfile.credentials_in(hostfile.path(workspace)) == []
    assert file.read_text() == text  # the old file is not changed
    out = capsys.readouterr().out
    assert "secret" not in out and "gateway.example" not in out  # no credential's value, nor where one is sent
    assert f"export USER_DATA_PATH={workspace}" in out
    assert "credentials stay in" in out and "ANTHROPIC_API_KEY, ANTHROPIC_BASE_URL, CLAUDE_CODE_OAUTH_TOKEN" in out
    assert "Hyperloom 2.0 reads none of them: HYPERLOOM_RUN_MODE, CLAUDE_MODEL, HYPERLOOM_SKILL_PATH" in out
    (line,) = [line.strip() for line in out.splitlines() if line.strip().startswith("set -a;")]
    # The line it prints loads the credentials from the old file, and nothing else.
    loaded = subprocess.run(
        ["bash", "-c", f"{line}; echo \"$ANTHROPIC_API_KEY|$CLAUDE_CODE_OAUTH_TOKEN|${{FRAMEWORK:-none}}\""],
        capture_output=True, text=True, check=False, env={"PATH": "/usr/bin:/bin"},
    )  # fmt: skip
    assert loaded.stdout.strip() == "sk-ant-the-secret|another-secret|none", loaded.stderr


def test_migrate_env_takes_the_workspace_by_flag_and_refuses_a_file_that_is_not_there(tmp_path, capsys):
    file = tmp_path / ".env"
    file.write_text("FRAMEWORK=vllm\nKEEP_ME=1\n")
    other = tmp_path / "other"
    assert setup.run(["--migrate-env", str(file), "--user-data-path", str(other)], {}) == 0
    assert hostfile.read(hostfile.path(other)) == {"FRAMEWORK": "vllm"}
    assert "credentials stay" not in capsys.readouterr().out
    assert setup.run(["--migrate-env", str(tmp_path / "none")], {}) == 2
    assert "is not a file" in capsys.readouterr().err
    empty = tmp_path / "empty.env"
    empty.write_text("ANTHROPIC_API_KEY=k\n")
    assert setup.run(["--migrate-env", str(empty), "--user-data-path", str(other)], {}) == 0
    assert "nothing is moved" in capsys.readouterr().out


# -- the flags that run the installer ----------------------------------------------------------------------------------


@pytest.fixture
def host(tmp_path, stand_in, monkeypatch):
    held = type("Host", (), {})()
    held.commands, held.codes = [], {}
    held.workspace = tmp_path / "workspace"
    held.environ = {
        engine.ENV_ROOT: str(stand_in), "USER_DATA_PATH": str(held.workspace), "ANTHROPIC_API_KEY": "the-secret",
        "ANTHROPIC_BASE_URL": "https://gateway.example", "HF_TOKEN": "another", bench.ENV_BENCH: "engine", "PATH": "/usr/bin",
    }  # fmt: skip

    def run_command(argv, env):
        held.commands.append((list(argv), dict(env)))
        return next((code for word, code in held.codes.items() if word in argv), 0)

    monkeypatch.setattr(setup, "run_command", run_command)
    # The check that KernelForge starts is a command of its own, with its output kept: its exit code is `probe`.
    held.probes = []
    monkeypatch.setattr(setup, "run_quiet", lambda argv, env: held.probes.append((list(argv), dict(env))) or held.codes.get("probe", 0))
    monkeypatch.setattr(check, "_has", lambda module: True)
    monkeypatch.setattr(setup.shutil, "which", lambda name: f"/usr/bin/{name}")
    return held


def test_apply_hotfix_runs_the_installer_for_the_host_with_no_credential_in_its_environment(host, capsys):
    assert setup.run(["--apply-hotfix"], host.environ) == 0
    ((argv, env),) = host.commands
    assert argv == ["bash", str(host_setup.INSTALLER), "--install-framework", "none", "--yes"]
    assert env["REPO_ROOT"] == str(hostfile.place(host.workspace)) and env[host_setup.ENV_HOST_ONLY] == "1"
    assert env["PYTHON"] == sys.executable and env["USER_DATA_PATH"] == str(host.workspace)
    assert not {"ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "HF_TOKEN"} & set(env) and env["PATH"] == "/usr/bin"
    assert hostfile.place(host.workspace).is_dir()
    assert "this host is ready" in capsys.readouterr().out


def test_without_the_flag_the_installer_is_not_run(host):
    assert setup.run([], host.environ) == 0
    assert host.commands == []


def test_the_installer_is_run_in_the_mode_setup_is_in(host, capsys):
    assert setup.run(["--apply-hotfix", "--check-only"], host.environ) == 0
    assert setup.run(["--apply-hotfix", "--dry-run"], host.environ) == 0
    assert [argv[2] for argv, _ in host.commands] == ["--check-only", "--dry-run"]
    assert not host.workspace.exists()  # nothing is made in either mode
    assert "running: bash" in capsys.readouterr().out


def test_an_installer_that_fails_or_a_host_file_with_a_credential_is_not_ready(host, capsys):
    host.codes = {"--yes": 1}
    assert setup.run(["--apply-hotfix"], host.environ) == 1
    assert "the installer's host phases did not pass" in capsys.readouterr().out
    host.codes = {}
    file = hostfile.path(host.workspace)
    file.write_text("FRAMEWORK=vllm\nANTHROPIC_API_KEY=planted\n")
    assert setup.run(["--apply-hotfix"], host.environ) == 1
    out = capsys.readouterr().out
    assert "names a credential (ANTHROPIC_API_KEY)" in out and "planted" not in out
    file.write_text("FRAMEWORK=vllm\nROCM_PATH=/opt/rocm\n")
    assert setup.run(["--apply-hotfix"], host.environ) == 0
    assert f"the host file: {file} (FRAMEWORK, ROCM_PATH)" in capsys.readouterr().out


def test_verify_hotfix_is_only_that_and_its_answer_is_the_command_s(host):
    assert setup.run(["--verify-hotfix"], host.environ) == 0
    ((argv, env),) = host.commands
    assert argv == ["bash", str(host_setup.INSTALLER), "--verify-hotfix"] and "ANTHROPIC_API_KEY" not in env
    host.codes = {"--verify-hotfix": 1}
    assert setup.run(["--verify-hotfix"], host.environ) == 1
    assert not host.workspace.exists()
