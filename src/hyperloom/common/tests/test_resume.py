# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``preflight_env`` loads the kernel-agent env file, or stops the run when it cannot."""

from __future__ import annotations

import os
from pathlib import Path
from unittest import mock

import pytest

from hyperloom.common.preflight import preflight_env as cli_preflight_env


@pytest.fixture
def process_environ():
    """Restore ``os.environ`` after a test whose subject exports into it: loading the env file writes what it read
    there, which would otherwise reach every later test on the worker."""
    with mock.patch.dict(os.environ):
        yield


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
            "INFERENCEX_PATH",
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
            "# valid env file\nexport INFERENCEX_PATH=/file/InferenceX\n",
            encoding="utf-8",
        )
        cli_preflight_env.load_kernel_agent_env_fallback()
        import os as _os

        assert _os.environ["INFERENCEX_PATH"] == "/file/InferenceX"
        out = capsys.readouterr().out
        assert "loaded" in out
        assert "kernel-agent" in out

    def test_env_wins_over_file(self, tmp_path, monkeypatch, capsys):
        _installed_env_file(tmp_path, monkeypatch).write_text(
            "export INFERENCEX_PATH=/file/InferenceX\n",
            encoding="utf-8",
        )
        monkeypatch.setenv("INFERENCEX_PATH", "/shell/InferenceX")
        cli_preflight_env.load_kernel_agent_env_fallback()
        import os as _os

        assert _os.environ["INFERENCEX_PATH"] == "/shell/InferenceX"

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
            "export INFERENCEX_PATH=/file/InferenceX\n",
            encoding="utf-8",
        )
        monkeypatch.setenv("KERNEL_AGENT_ENV", str(custom))
        monkeypatch.setenv("USER_DATA_PATH", "/nonexistent/should-not-be-used")
        outcome = cli_preflight_env.load_kernel_agent_env_fallback()

        assert outcome["detail"]["env_file"] == str(custom)
