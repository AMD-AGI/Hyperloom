# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Coordinator resume tests."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from hyperloom.orchestrator.tests.mock_backend import MockBackend, ScriptedPlan
from hyperloom.orchestrator.loop.coordinator import Coordinator
from hyperloom.inference_optimizer.cli import preflight as cli_preflight
from hyperloom.inference_optimizer.cli import preflight_env as cli_preflight_env
from hyperloom.inference_optimizer.protocol.intent import Intent, IntentType
from hyperloom.orchestrator.state.shared_state import SharedState


def _heartbeat() -> Intent:
    return Intent(type=IntentType.SEND_MESSAGE, payload={"topic": "heartbeat", "body_md": "ok"})


def _backends_full() -> dict[str, object]:
    silent = ScriptedPlan(turns=[], default_intent=_heartbeat())
    return {
        "orchestration": MockBackend(silent, name="orch"),
    }


class TestAClosedSessionIsReopenedOnResume:
    """CLOSE has no way out, so a leg that loads it would tick in it to the end."""

    @pytest.mark.asyncio
    async def test_the_reopened_pass_is_a_new_macro_cycle_whose_kernel_round_is_still_to_run(self, session_dir):
        """The rewrite controller runs once per macro-cycle, so the closed cycle's verdict must not stand for this one."""
        from hyperloom.orchestrator.phases.controller_settlement import kernel_controller_settled

        SharedState(
            session_id="closed",
            phase="CLOSE",
            macro_cycle=1,
            kernel_optimizer="forge",
            kernel_rewrite_controller_result={"macro_cycle": 1, "status": "failed"},
        ).save(session_dir)

        coordinator = Coordinator(session_dir, backends=_backends_full())
        try:
            state = coordinator.shared_state
            assert state.macro_cycle == 2
            assert state.phase_history[-1]["cycle"] == 2
            assert not kernel_controller_settled(state)
        finally:
            await coordinator.stop()


@pytest.mark.asyncio
async def test_tick_lazily_runs_replay_on_resume(session_dir):
    """The first tick() triggers replay so resume callers needn't call it manually."""
    c1 = Coordinator(session_dir, backends=_backends_full())
    await c1.stop()

    c2 = Coordinator(session_dir, backends=_backends_full())
    c2.orch_prompt.set("orchestration", "SYSTEM PROMPT")
    try:
        assert c2.writeback.resumed_from["rebuilt"] is False
        await c2.tick(1)
        assert c2.writeback.resumed_from["rebuilt"] is True
    finally:
        await c2.stop()


def _installed_env_file(tmp_path, monkeypatch) -> Path:
    """Where install.sh writes the kernel-agent env file for the workspace ``tmp_path``, its directory made."""
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp"))
    env_file = Path(cli_preflight_env._kernel_agent_env_candidate())
    env_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    return env_file


# _load_kernel_agent_env_fallback hard-fails on bad state


class TestN24KernelAgentEnvHardFail:
    """A missing/empty ``kernel-agent.env.sh`` aborts with sys.exit(2)."""

    @pytest.fixture(autouse=True)
    def _isolate_env(self, monkeypatch):
        for var in (
            "KERNEL_AGENT_ENV",
            "USER_DATA_PATH",
        ):
            monkeypatch.delenv(var, raising=False)

    def test_aborts_when_no_user_data_path(self, monkeypatch, capsys):
        with pytest.raises(SystemExit) as excinfo:
            cli_preflight_env._load_kernel_agent_env_fallback()
        assert excinfo.value.code == 2
        err = capsys.readouterr().err
        assert "USER_DATA_PATH" in err
        assert "install.sh" in err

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
            cli_preflight_env._load_kernel_agent_env_fallback()
        assert excinfo.value.code == 2
        err = capsys.readouterr().err
        assert "malformed or stale" in err
        assert "install.sh" in err


# A stale/placeholder TRACELENS_ROOT is corrected from the installer-written env file; template placeholders are
# treated as unset.
class TestTracelensRootEnvCorrection:
    @pytest.fixture(autouse=True)
    def _isolate_env(self, monkeypatch):
        import os

        snapshot = dict(os.environ)
        for var in (
            "KERNEL_AGENT_ENV",
            "USER_DATA_PATH",
            "TRACELENS_ROOT",
            "INFERENCEX_PATH",
        ):
            monkeypatch.delenv(var, raising=False)
        try:
            yield
        finally:
            os.environ.clear()
            os.environ.update(snapshot)

    def _write_env_file(self, tmp_path, monkeypatch, tracelens_dir):
        _installed_env_file(tmp_path, monkeypatch).write_text(
            f"export TRACELENS_ROOT='{tracelens_dir}'\n",
            encoding="utf-8",
        )

    def test_corrects_invalid_inherited_root_from_env_file(self, tmp_path, monkeypatch, capsys):
        """An inherited TRACELENS_ROOT that points nowhere is corrected from the file."""
        good = tmp_path / "deps" / "TraceLens"
        good.mkdir(parents=True)
        self._write_env_file(tmp_path, monkeypatch, good)
        monkeypatch.setenv("TRACELENS_ROOT", str(tmp_path / "ghost" / "TraceLens"))

        outcome = cli_preflight_env._load_kernel_agent_env_fallback()

        import os as _os

        assert _os.environ["TRACELENS_ROOT"] == str(good)
        assert outcome["detail"]["corrected_keys"] == ["TRACELENS_ROOT"]
        assert "TRACELENS_ROOT" in capsys.readouterr().err

    def test_placeholder_path_to_your_is_unset(self):
        assert cli_preflight_env._is_placeholder_tracelens_path("/path/to/your/TraceLens") is True
        assert cli_preflight_env._is_placeholder_tracelens_path("<your-tracelens>") is True
        assert cli_preflight_env._is_placeholder_tracelens_path("/tmp/hyperloom/TraceLens") is False

    def test_check_root_exits_when_an_installer_checkout_is_behind_the_pin(self, tmp_path, monkeypatch):
        script = (cli_preflight._ASSETS / "install_kernel_tools.sh").read_text(encoding="utf-8")
        pin = re.search(r'^TRACELENS_REF="([0-9a-f]{40})"$', script, re.M).group(1)
        pinned = tmp_path / f"TraceLens@{pin}"
        stale = tmp_path / "TraceLens@0000000"
        pinned.mkdir()
        stale.mkdir()
        monkeypatch.setenv("TRACELENS_ROOT", str(pinned))
        cli_preflight._check_tracelens_root_exists()
        monkeypatch.setenv("TRACELENS_ROOT", str(stale))
        with pytest.raises(SystemExit) as excinfo:
            cli_preflight._check_tracelens_root_exists()
        assert excinfo.value.code == 2


class TestAnUnsettledCycleEndIsReenteredOnResume:
    """A leg that stopped inside CYCLE_END's entry work never settled the cycle, and a resume never re-enters the
    current phase, so without a re-fire the resumed leg waits in CYCLE_END until its budget runs out.
    """

    @staticmethod
    def _count_entries(coordinator) -> list[str]:
        entries: list[str] = []
        real = coordinator.phase_cycle_end.on_enter_cycle_end

        async def _counted(tr):
            entries.append(tr.from_phase)
            await real(tr)

        coordinator.phase_cycle_end.on_enter_cycle_end = _counted  # type: ignore[method-assign]
        coordinator.phase_cycle_end.pump = _no_pump  # type: ignore[method-assign]
        return entries

    @staticmethod
    async def _resume(coordinator) -> None:
        """What a resumed leg does before its first tick admits anything: replay, then the first phase decision."""
        await coordinator.writeback.replay_resume_if_needed()
        await coordinator.phase_machine.advance_phase_if_needed()

    @pytest.mark.asyncio
    async def test_a_resume_inside_unsettled_entry_work_re_enters_cycle_end_once(self, session_dir):
        SharedState(session_id="mid", phase="CYCLE_END", baseline_tput=800.0, macro_cycle=1).save(session_dir)

        resumed = Coordinator(session_dir, backends=_backends_full())
        try:
            entries = self._count_entries(resumed)
            await self._resume(resumed)
            await resumed.phase_cycle_end.resume_unsettled_cycle_end()
            assert entries == ["resume"]
            assert resumed.shared_state.cycle_end_settled_cycle == 1
            assert resumed.shared_state.phase != "CYCLE_END"
        finally:
            await resumed.stop()

    @pytest.mark.asyncio
    async def test_a_resumed_leg_that_reaches_cycle_end_later_enters_it_only_through_the_transition(self, session_dir):
        """The resume check belongs to the process's first decision; a later CYCLE_END has its own entry hook."""
        SharedState(session_id="mid", phase="KERNEL_AGENT").save(session_dir)

        resumed = Coordinator(session_dir, backends=_backends_full())
        try:
            entries = self._count_entries(resumed)
            await resumed.writeback.replay_resume_if_needed()
            await resumed.phase_cycle_end.resume_unsettled_cycle_end()
            resumed.shared_state.phase = "CYCLE_END"
            await resumed.phase_cycle_end.resume_unsettled_cycle_end()
            assert entries == []
        finally:
            await resumed.stop()


async def _no_pump() -> None:
    return None
