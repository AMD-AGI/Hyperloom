# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The host file and what ``hyperloom setup`` does with Hyperloom 1.x's installer: the flags that run it, what it is
given, and the migration of a 1.x ``.env``. The installer itself is not run here (its own tests are beside it, in
``hyperloom/host_setup/tests``): every command is recorded."""

from __future__ import annotations

import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from hyperloom import host_setup
from hyperloom.frontdoor import bench, check, engine, hostenv, setup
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
        f"DOTENV={file}\n"
        'eval "$(sed -n \'/^read_dotenv_var() {/,/^}/p\' "$1")"\n'
        "read_dotenv_var VLLM_VENV_ROOT; read_dotenv_var HYPERLOOM_FRAMEWORK_ENV\n"
    )
    done = subprocess.run(
        ["bash", "-c", script, "bash", str(host_setup.INSTALLER)], capture_output=True, text=True, check=False
    )
    assert done.stdout.splitlines() == ["/opt/a venv", "isolated"], done.stderr


# -- a host file another account can write -----------------------------------------------------------------------------


@pytest.fixture
def lending(tmp_path):
    """A workspace whose host file names an environment's Python and a checkout, as an install leaves it."""
    workspace = tmp_path / "workspace"
    python = tmp_path / "venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("")
    python.chmod(0o755)
    hostfile.write(hostfile.path(workspace), {
        "FRAMEWORK": "vllm", "HYPERLOOM_FRAMEWORK_ENV": "isolated", "VLLM_PYTHON": str(python),
        "FRAMEWORK_REPO_PATH": "/a/checkout", "ROCM_PATH": "/opt/rocm",
    })  # fmt: skip
    return workspace, python


def test_the_host_file_and_its_directory_are_made_this_account_s_alone_and_then_lend(lending, tmp_path):
    workspace, python = lending
    directory, file = hostfile.place(workspace), hostfile.path(workspace)
    assert stat.S_IMODE(directory.stat().st_mode) == 0o700 and stat.S_IMODE(file.stat().st_mode) == 0o600
    assert hostfile.not_private(workspace) == "" and hostfile.not_private(tmp_path / "no workspace") == ""
    environ = {"USER_DATA_PATH": str(workspace)}
    assert hostfile.serving_python(workspace) == str(python) and hostenv.unused(environ) == ""
    assert hostenv.under(environ)[1] == {"FRAMEWORK": "vllm", "ROCM_PATH": "/opt/rocm"}
    assert hostenv.framework_path(environ, "vllm") == "/a/checkout"
    assert hostenv.other_python(environ, "vllm") == str(python)
    # The workspace above them may be anyone's to write: a container often needs that.
    workspace.chmod(0o777)
    (workspace / "runtime").chmod(0o777)
    assert hostfile.not_private(workspace) == ""


def test_a_host_file_another_account_can_write_lends_nothing_and_the_reason_is_said(lending, monkeypatch, capsys):
    workspace, _ = lending
    directory, file = hostfile.place(workspace), hostfile.path(workspace)
    environ = {"USER_DATA_PATH": str(workspace)}

    def lends_nothing(why: str) -> None:
        assert hostfile.not_private(workspace) == why
        assert hostfile.lent(workspace, only=("FRAMEWORK",)) == {} and hostfile.serving_python(workspace) == ""
        assert hostenv.under(environ) == (environ, {}) and hostenv.framework_path(environ, "vllm") is None
        assert hostenv.other_python(environ, "vllm") == ""  # no refusal on the word of a file that is not trusted
        assert hostenv.unused(environ) == f"what setup found on this host is not used: {why}"

    file.chmod(0o664)
    lends_nothing(f"{file} can be written by its group or others (mode 664)")
    assert setup.run(["--print-env", "--user-data-path", str(workspace)], {}) == 0
    assert capsys.readouterr().out.splitlines() == [
        f"# a run takes nothing from the host file: {file} can be written by its group or others (mode 664)"
    ]
    file.chmod(0o600)
    directory.chmod(0o777)
    lends_nothing(f"{directory} can be written by its group or others (mode 777)")
    directory.chmod(0o700)
    # Another account's: this account is stood in for by one with another number.
    owner = file.stat().st_uid
    monkeypatch.setattr(os, "getuid", lambda: owner + 1)
    lends_nothing(f"{directory} belongs to uid {owner}, not to this account (uid {owner + 1})")
    # Root takes the account that owns the directory as its own: a container's root on a user's workspace.
    monkeypatch.setattr(os, "getuid", lambda: 0)
    assert hostfile.not_private(workspace) == "" and hostfile.lent(workspace, only=("FRAMEWORK",)) == {
        "FRAMEWORK": "vllm"
    }
    monkeypatch.undo()
    # A link is not followed, whatever it points at.
    real = file.with_name("real")
    file.rename(real)
    file.symlink_to(real)
    lends_nothing(f"{file} is a symbolic link")


def test_setup_makes_a_host_file_the_script_wrote_this_account_s_alone(host):
    """The carried script writes the file with the account's mask, which on many hosts lets its group write."""
    directory, file = hostfile.place(host.workspace), hostfile.path(host.workspace)
    directory.mkdir(parents=True)
    directory.chmod(0o777)
    file.write_text("FRAMEWORK=vllm\n")
    file.chmod(0o666)
    assert setup.run(["--apply-hotfix"], host.environ) == 0
    assert stat.S_IMODE(directory.stat().st_mode) == 0o700 and stat.S_IMODE(file.stat().st_mode) == 0o600
    assert hostfile.not_private(host.workspace) == ""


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


# -- what a run takes, printed -----------------------------------------------------------------------------------------


def test_print_env_prints_export_lines_a_shell_can_eval_and_nothing_else_but_comments(tmp_path, capsys):
    python = tmp_path / "python"
    python.write_text("")
    python.chmod(0o755)
    hostfile.write(hostfile.path(tmp_path), {
        "FRAMEWORK": "vllm", "ROCM_PATH": "/opt/rocm 7", "VLLM_ROCM_USE_AITER": "1", "HYPERLOOM_FRAMEWORK_ENV": "isolated",
        "VLLM_PYTHON": str(python), "VLLM_VENV_ROOT": "/v", "PYTHON": "/usr/bin/python3",
    })  # fmt: skip
    assert setup.run(["--print-env", "--user-data-path", str(tmp_path)], {}) == 0
    out = capsys.readouterr().out
    lines = out.splitlines()
    # Only what a run takes, each quoted for a shell; the names that choose a Python are not among them.
    assert [line for line in lines if not line.startswith("#")] == [
        "export FRAMEWORK=vllm", "export ROCM_PATH='/opt/rocm 7'", "export VLLM_ROCM_USE_AITER=1",
    ]  # fmt: skip
    assert f"# the framework is in an environment of its own: run Hyperloom with {python}" in lines
    shell = subprocess.run(
        ["bash", "-c", 'eval "$1"; echo "$FRAMEWORK|$ROCM_PATH|${VLLM_PYTHON:-unset}"', "bash", out],
        capture_output=True, text=True, check=False, env={"PATH": "/usr/bin:/bin"},
    )  # fmt: skip
    assert shell.stdout.strip() == "vllm|/opt/rocm 7|unset", shell.stderr
    # A workspace setup has kept nothing for prints a comment alone; and the flag is a command of its own.
    assert setup.run(["--print-env", "--user-data-path", str(tmp_path / "none")], {}) == 0
    assert [line[0] for line in capsys.readouterr().out.splitlines()] == ["#"]
    assert setup.run(["--print-env", "--apply-hotfix"], {}) == 2
    assert "--print-env is refused with another of setup's actions" in capsys.readouterr().err


# -- the flags that run the installer ----------------------------------------------------------------------------------


@pytest.fixture
def host(tmp_path, stand_in, monkeypatch):
    held = type("Host", (), {})()
    held.commands, held.codes = [], {}
    # What the installer leaves in the host file when it installs: written by the stand-in for a run that acts.
    held.left = {}
    held.workspace = tmp_path / "workspace"
    held.environ = {
        engine.ENV_ROOT: str(stand_in), "USER_DATA_PATH": str(held.workspace), "ANTHROPIC_API_KEY": "the-secret",
        "ANTHROPIC_BASE_URL": "https://gateway.example", "HF_TOKEN": "another", bench.ENV_BENCH: "engine", "PATH": "/usr/bin",
    }  # fmt: skip

    def run_command(argv, env):
        held.commands.append((list(argv), dict(env)))
        code = next((code for word, code in held.codes.items() if word in argv), 0)
        installs = str(host_setup.INSTALLER) in argv and not {"--check-only", "--dry-run"} & set(argv)
        if code == 0 and installs and held.left:
            hostfile.write(hostfile.path(held.workspace), held.left)
        return code

    monkeypatch.setattr(setup, "run_command", run_command)
    # Where the serving Python imports the installed framework from, as a new process would say.
    held.origin = ""
    monkeypatch.setattr(setup, "imported_from", lambda python, module, env: held.origin)
    # The check that KernelForge starts is a command of its own, with its output kept: its exit code is `probe`.
    held.probes = []
    monkeypatch.setattr(
        setup, "run_quiet", lambda argv, env: held.probes.append((list(argv), dict(env))) or held.codes.get("probe", 0)
    )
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


def test_the_host_phases_are_given_1x_s_flags_the_command_line_gave(host):
    assert (
        setup.run(
            ["--apply-hotfix", "--frameworks", "sglang", "--require-frameworks", "--skip-base-check"], host.environ
        )
        == 0
    )
    ((argv, _),) = host.commands
    assert argv[2:] == [
        "--install-framework",
        "none",
        "--frameworks",
        "sglang",
        "--require-frameworks",
        "--skip-base-check",
        "--yes",
    ]


# -- a framework install -----------------------------------------------------------------------------------------------


def test_an_install_runs_the_installer_first_then_setup_s_own_steps_in_a_new_process(host, capsys):
    host.left = {"FRAMEWORK": "sglang", "HYPERLOOM_FRAMEWORK_ENV": "shared", "SGLANG_USE_AITER": "1"}
    assert setup.run(["--", "--install-framework", "sglang", "--deps-root", "/d", "--yes"], host.environ) == 0
    (installer, env), (again, again_env) = host.commands
    assert installer == [
        "bash",
        str(host_setup.INSTALLER),
        "--install-framework",
        "sglang",
        "--deps-root",
        "/d",
        "--yes",
    ]
    assert env["REPO_ROOT"] == str(hostfile.place(host.workspace)) and env[host_setup.ENV_HOST_ONLY] == "1"
    assert env["PYTHON"] == sys.executable and env["INFERENCE_OPTIMIZER_FORCE_PYTHON"] == "1"
    assert not {"ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "HF_TOKEN"} & set(env)
    # Setup's own steps are a new process of this Python, which finds this tree and still has the credential to verify.
    assert again == [sys.executable, "-m", "hyperloom", "setup"]
    assert again_env["PYTHONPATH"].split(os.pathsep)[0] == str(ROOT) and again_env["ANTHROPIC_API_KEY"] == "the-secret"
    assert host.probes == []  # none of them ran in this process
    out = capsys.readouterr().out
    assert "the framework: sglang, with Hyperloom 1.x's installer" in out
    assert "setup carries on in a new process, which sees what was installed" in out
    assert (
        "(FRAMEWORK, HYPERLOOM_FRAMEWORK_ENV, SGLANG_USE_AITER)" in out and "run Hyperloom with its Python" not in out
    )


def test_after_an_install_into_an_environment_of_its_own_setup_carries_on_under_that_python(host, tmp_path, capsys):
    venv = tmp_path / "vllm venv"
    python = venv / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("")
    python.chmod(0o755)
    host.left = {
        "FRAMEWORK": "vllm", "HYPERLOOM_FRAMEWORK_ENV": "isolated", "VLLM_VENV_ROOT": str(venv), "VLLM_PYTHON": str(python),
    }  # fmt: skip
    words = ["--install-framework", "vllm", "--vllm-venv-root", str(venv), "--framework-env", "isolated",
             "--user-data-path", str(host.workspace), "--frameworks", "vllm", "--require-frameworks"]  # fmt: skip
    assert setup.run(words, host.environ) == 0
    installer, again = (argv for argv, _ in host.commands)
    assert installer[2:] == ["--install-framework", "vllm", "--framework-env", "isolated", "--vllm-venv-root", str(venv),
                             "--frameworks", "vllm", "--require-frameworks", "--yes"]  # fmt: skip
    assert again == [str(python), "-m", "hyperloom", "setup", "--user-data-path", str(host.workspace),
                     "--frameworks", "vllm", "--require-frameworks"]  # fmt: skip
    assert hostfile.serving_python(host.workspace) == str(python)
    out = capsys.readouterr().out
    assert f"the serving Python is {python}: setup carries on under it" in out
    assert "run Hyperloom with its Python" in out and f"'{python}' -m hyperloom" in out


def test_after_an_install_the_host_file_names_the_checkout_the_framework_is_served_from_or_none(host, capsys):
    file = hostfile.path(host.workspace)
    checkout = hostfile.place(host.workspace) / ".cache" / "sglang"
    (checkout / ".git").mkdir(parents=True)
    # A build from source is served from its checkout: it is recorded, in place of one an earlier install left.
    host.left = {"FRAMEWORK": "sglang", "FRAMEWORK_REPO_PATH": "/an/earlier/vllm"}
    host.origin = str(checkout / "python" / "sglang" / "__init__.py")
    assert setup.run(["--install-framework", "sglang"], host.environ) == 0
    assert hostfile.read(file)["FRAMEWORK_REPO_PATH"] == str(checkout.resolve())
    assert "sglang is served from a checkout, which a campaign takes as its source tree" in capsys.readouterr().out
    # The checkout may be elsewhere: where --deps-root or $SGLANG_ROOT put it.
    for words, environ, place in (
        (["--deps-root", str(host.workspace / "deps")], {}, host.workspace / "deps" / "sglang"),
        ([], {"SGLANG_ROOT": str(host.workspace / "my sglang")}, host.workspace / "my sglang"),
    ):
        (place / ".git").mkdir(parents=True)
        host.origin = str(place / "python" / "sglang" / "__init__.py")
        assert setup.run(["--install-framework", "sglang", *words], {**host.environ, **environ}) == 0
        assert hostfile.read(file)["FRAMEWORK_REPO_PATH"] == str(place.resolve())
    # A wheel is served from the Python's own packages: the checkout that is still on disk is no longer named.
    host.left, host.origin = {"FRAMEWORK": "sglang"}, "/usr/lib/python3/site-packages/sglang/__init__.py"
    capsys.readouterr()
    assert setup.run(["--install-framework", "sglang"], host.environ) == 0
    assert "FRAMEWORK_REPO_PATH" not in hostfile.read(file) and hostfile.read(file)["FRAMEWORK"] == "sglang"
    assert "the host file no longer names it as the source tree" in capsys.readouterr().out
    # What the installer itself recorded for a vLLM build stays, when vLLM is served from it.
    vllm = host.workspace / "vllm"
    (vllm / ".git").mkdir(parents=True)
    host.left, host.origin = {"FRAMEWORK": "vllm", "FRAMEWORK_REPO_PATH": str(vllm)}, str(vllm / "vllm" / "__init__.py")
    assert setup.run(["--install-framework", "vllm"], host.environ) == 0
    assert hostfile.read(file)["FRAMEWORK_REPO_PATH"] == str(vllm)
    # A check or a dry run asks nothing and changes nothing.
    host.origin, before = "", file.read_text()
    assert setup.run(["--install-framework", "sglang", "--dry-run"], host.environ) == 0
    assert file.read_text() == before


def test_the_host_file_names_another_serving_python_only_for_an_isolated_vllm_that_can_be_run(tmp_path):
    python = tmp_path / "python"
    file = hostfile.path(tmp_path)
    isolated = {"FRAMEWORK": "vllm", "HYPERLOOM_FRAMEWORK_ENV": "isolated", "VLLM_PYTHON": str(python)}
    assert hostfile.serving_python(tmp_path) == ""  # no file
    hostfile.write(file, isolated)
    assert hostfile.serving_python(tmp_path) == ""  # the Python it names is not there
    python.write_text("")
    assert hostfile.serving_python(tmp_path) == ""  # nor can it be run
    python.chmod(0o755)
    assert hostfile.serving_python(tmp_path) == str(python)
    for change in ({"FRAMEWORK": "sglang"}, {"HYPERLOOM_FRAMEWORK_ENV": "shared"}):
        hostfile.write(file, {**isolated, **change})
        assert hostfile.serving_python(tmp_path) == ""  # a name an earlier install left is not followed


def test_setup_under_a_python_without_the_framework_names_the_one_an_install_put_it_under(
    host, tmp_path, monkeypatch, capsys
):
    python = tmp_path / "venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("")
    python.chmod(0o755)
    hostfile.write(
        hostfile.path(host.workspace),
        {"FRAMEWORK": "vllm", "HYPERLOOM_FRAMEWORK_ENV": "isolated", "VLLM_PYTHON": str(python)},
    )
    monkeypatch.setattr(check, "_has", lambda module: module not in {"vllm", "sglang"})
    assert setup.run(["--check-only"], host.environ) == 1
    out = capsys.readouterr().out
    assert f"NOT READY: {sys.executable} imports none of vllm, sglang; setup installed the framework" in out
    assert f"run setup with {python}" in out


def test_an_install_that_fails_ends_not_ready_and_the_new_process_s_answer_is_the_command_s(host, capsys):
    host.codes = {"--install-framework": 1}
    assert setup.run(["--install-framework", "vllm"], host.environ) == 1
    assert len(host.commands) == 1  # setup's own steps did not run
    out = capsys.readouterr().out
    assert "NOT READY: the installer did not finish for vllm" in out
    assert "--vllm-venv-root PATH" in out and "VLLM_ROOT=PATH" in out
    host.codes, host.commands = {"hyperloom": 1}, []
    assert setup.run(["--install-framework", "sglang"], host.environ) == 1
    assert [argv[1] for argv, _ in host.commands] == [str(host_setup.INSTALLER), "-m"]
    host.codes, host.commands = {}, []
    hostfile.write(hostfile.path(host.workspace), {"FRAMEWORK": "sglang"})
    with hostfile.path(host.workspace).open("a") as file:
        file.write("ANTHROPIC_API_KEY=planted\n")
    assert setup.run(["--install-framework", "sglang"], host.environ) == 1
    assert len(host.commands) == 1 and "names a credential (ANTHROPIC_API_KEY)" in capsys.readouterr().out


def test_an_install_in_check_only_and_dry_run_changes_nothing_and_needs_no_new_process(host, monkeypatch, capsys):
    host.left = {"FRAMEWORK": "sglang"}
    monkeypatch.setattr(check, "_has", lambda module: module not in {"vllm", "sglang"})
    assert setup.run(["--install-framework", "sglang", "--check-only"], host.environ) == 1
    assert f"NOT READY: {sys.executable} imports none of vllm, sglang" in capsys.readouterr().out
    assert setup.run(["--install-framework", "sglang", "--dry-run", "--apply-hotfix"], host.environ) == 0
    out = capsys.readouterr().out
    assert "would verify the serving framework once it is installed" in out
    assert "--apply-hotfix: an install runs the installer's hotfix phase itself" in out
    assert [argv[1:5] for argv, _ in host.commands] == [
        [str(host_setup.INSTALLER), "--check-only", "--install-framework", "sglang"],
        [str(host_setup.INSTALLER), "--dry-run", "--install-framework", "sglang"],
    ]
    assert not host.workspace.exists()


def test_what_an_install_cannot_be_given_is_refused_before_anything_is_run(host, capsys):
    cases = (
        (["--install-framework", "atom"], "--install-framework atom is refused: 2.0 serves vllm and sglang"),
        (["--install-framework", "tgi"], "--install-framework tgi is refused: it is one of none, vllm, sglang"),
        (["--vllm-venv-root", "/v"], "--vllm-venv-root is refused: it places a framework install, and none is asked"),
        (
            ["--install-framework", "vllm", "--framework-env", "venv"],
            "--framework-env venv is refused: it is one of shared, isolated",
        ),
        (
            ["--install-framework", "sglang", "--framework-env", "isolated"],
            "--framework-env isolated is refused with sglang",
        ),
        (["--install-framework", "sglang", "--vllm-venv-root", "/v"], "--vllm-venv-root is refused with sglang"),
        (
            ["--install-framework", "vllm", "--verify-hotfix"],
            "--verify-hotfix is refused with another of setup's actions",
        ),
        (["--apply-hotfix", "--migrate-env", "/f"], "--migrate-env is refused with another of setup's actions"),
        (["--verify-hotfix", "--migrate-env", "/f"], "--migrate-env is refused with another of setup's actions"),
    )
    for words, said in cases:
        assert setup.run(words, host.environ) == 2, words
        assert said in capsys.readouterr().err, words
    assert host.commands == [] and not host.workspace.exists()
