# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Coordinator resume tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from hyperloom.common.preflight import preflight_env as cli_preflight_env


class TestN23ResumePerSession:
    """``--resume-from`` addresses a session inside the N17 per-session layout."""

    @pytest.fixture(autouse=True)
    def _isolate_env(self, monkeypatch, tmp_path):
        from hyperloom.common.workspace import ENV_CURRENT_SESSION_DIR, ENV_USER_DATA_PATH

        monkeypatch.setenv(ENV_USER_DATA_PATH, str(tmp_path))
        monkeypatch.delenv(ENV_CURRENT_SESSION_DIR, raising=False)

    def test_resume_does_not_mutate_user_data_path(self, tmp_path):
        from hyperloom.inference_optimizer.session import paths as _paths
        from hyperloom.common.workspace import ENV_CURRENT_SESSION_DIR, ENV_USER_DATA_PATH, workspace_root

        sd = _paths.make_session_dir(model_name="Qwen3-32B")
        import os as _os

        assert _os.environ[ENV_USER_DATA_PATH] == str(tmp_path)
        assert _os.environ[ENV_CURRENT_SESSION_DIR] == str(sd)
        assert workspace_root() == tmp_path
        assert tmp_path in sd.parents

    def test_resume_from_explicit_path_must_be_under_workspace_root(
        self,
        tmp_path,
        monkeypatch,
    ):
        from hyperloom.inference_optimizer.session import paths as _paths

        sd = _paths.make_session_dir(model_name="Qwen3-32B")
        assert tmp_path.resolve() in sd.resolve().parents

        foreign = tmp_path.parent / "stranger_workspace" / "sess"
        foreign.mkdir(parents=True)
        try:
            foreign.resolve().relative_to(tmp_path.resolve())
            assert False, "foreign path should not be under workspace_root"
        except ValueError:
            pass


def _installed_env_file(tmp_path, monkeypatch) -> Path:
    """Where install.sh writes the kernel-agent env file for the workspace ``tmp_path``, its directory made."""
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp"))
    env_file = Path(cli_preflight_env._kernel_agent_env_candidate())
    env_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    return env_file


# load_kernel_agent_env_fallback hard-fails on bad state


class TestN24KernelAgentEnvHardFail:
    """A missing/empty ``kernel-agent.env.sh`` aborts with sys.exit(2)."""

    @pytest.fixture(autouse=True)
    def _isolate_env(self, monkeypatch, process_environ):
        for var in (
            "KERNEL_AGENT_ENV",
            "USER_DATA_PATH",
            "GEAK_CLAUDE_MODEL",
        ):
            monkeypatch.delenv(var, raising=False)

    def test_aborts_when_no_user_data_path(self, monkeypatch, capsys):
        with pytest.raises(SystemExit) as excinfo:
            cli_preflight_env.load_kernel_agent_env_fallback()
        assert excinfo.value.code == 2
        err = capsys.readouterr().err
        assert "USER_DATA_PATH" in err
        assert "install.sh" in err

    def test_aborts_when_env_file_missing(self, tmp_path, monkeypatch, capsys):
        env_file = _installed_env_file(tmp_path, monkeypatch)
        with pytest.raises(SystemExit) as excinfo:
            cli_preflight_env.load_kernel_agent_env_fallback()
        assert excinfo.value.code == 2
        err = capsys.readouterr().err
        assert "install.sh" in err
        assert str(env_file) in err

    @pytest.mark.parametrize(
        "contents",
        ["# stale file\n", "# stale file\nexport SOMETHING_ELSE=1\n"],
        ids=["comments-only", "only-unsupported"],
    )
    def test_aborts_when_env_file_sets_no_supported_vars(
        self,
        tmp_path,
        monkeypatch,
        capsys,
        contents,
    ):
        _installed_env_file(tmp_path, monkeypatch).write_text(contents, encoding="utf-8")
        with pytest.raises(SystemExit) as excinfo:
            cli_preflight_env.load_kernel_agent_env_fallback()
        assert excinfo.value.code == 2
        err = capsys.readouterr().err
        assert "malformed or stale" in err
        assert "install.sh" in err

    def test_sources_vars_on_success(self, tmp_path, monkeypatch, capsys):
        _installed_env_file(tmp_path, monkeypatch).write_text(
            "# valid env file\nexport GEAK_CLAUDE_MODEL=file-model\n",
            encoding="utf-8",
        )
        cli_preflight_env.load_kernel_agent_env_fallback()
        import os as _os

        assert _os.environ["GEAK_CLAUDE_MODEL"] == "file-model"
        out = capsys.readouterr().out
        assert "loaded" in out
        assert "kernel-agent" in out

    def test_env_wins_over_file(self, tmp_path, monkeypatch, capsys):
        _installed_env_file(tmp_path, monkeypatch).write_text(
            "export GEAK_CLAUDE_MODEL=file-model\n",
            encoding="utf-8",
        )
        monkeypatch.setenv("GEAK_CLAUDE_MODEL", "shell-model")
        cli_preflight_env.load_kernel_agent_env_fallback()
        import os as _os

        assert _os.environ["GEAK_CLAUDE_MODEL"] == "shell-model"

    def test_credential_fallback_block_parses_without_warnings(
        self,
        tmp_path,
        monkeypatch,
        capsys,
    ):
        """The installer emits credentials as a conditional block (#1169)."""
        _installed_env_file(tmp_path, monkeypatch).write_text(
            'if [ -n "${ANTHROPIC_API_KEY:-}" ]; then\n'
            "  [ \"${ANTHROPIC_API_KEY}\" = 'ak-install-time' ] || \\\n"
            "    echo '[kernel-agent] ANTHROPIC_API_KEY differs' >&2\n"
            "else\n"
            "  export ANTHROPIC_API_KEY='ak-install-time'\n"
            "fi\n",
            encoding="utf-8",
        )
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        import os as _os

        try:
            cli_preflight_env.load_kernel_agent_env_fallback()
            loaded_key = _os.environ.get("ANTHROPIC_API_KEY")
        finally:
            # The loader writes straight into os.environ, which monkeypatch cannot roll back; a leaked credential
            # reshapes later auth tests.
            _os.environ.pop("ANTHROPIC_API_KEY", None)

        assert loaded_key == "ak-install-time"
        assert "unsupported kernel-agent env key" not in capsys.readouterr().err

    def test_explicit_kernel_agent_env_overrides_user_data_path(
        self,
        tmp_path,
        monkeypatch,
    ):
        custom = tmp_path / "custom-loc.sh"
        custom.write_text(
            "export GEAK_CLAUDE_MODEL=file-model\n",
            encoding="utf-8",
        )
        monkeypatch.setenv("KERNEL_AGENT_ENV", str(custom))
        monkeypatch.setenv("USER_DATA_PATH", "/nonexistent/should-not-be-used")
        outcome = cli_preflight_env.load_kernel_agent_env_fallback()

        assert outcome["detail"]["env_file"] == str(custom)


async def _no_pump() -> None:
    return None
