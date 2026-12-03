# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Focused coverage for CLI bootstrap helpers."""

from __future__ import annotations

import argparse
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path


from hyperloom.inference_optimizer.cli import bootstrap as cb
from hyperloom.orchestrator.state.shared_state import SharedState


def _args(**overrides):
    base = dict(
        model="/models/moonshotai-Kimi-K2.6",
        model_class="KimiK2ForCausalLM",
        gpu_type="mi300x",
        precision="int4",
        framework="vllm",
        framework_version="",
        tp="8",
        ep="0",
        conc=64,
        isl=8192,
        osl=1024,
        max_model_len=13312,
        no_kernel=False,
        auto_kernel_opt=True,
        target_gain=60.0,
        target_tput=None,
        max_hours=30,
        research_lane_capacity=999,
        gpu_specialist_capacity=8,
        plateau_explore_keep_gain=1.5,
        plateau_explore_empty_streak=2,
        plateau_explore_lookback=4,
        enable_roofline=False,
        no_framework_agent=True,
        research_scout=False,
        research_scout_interval=0,
        target_advisory=False,
        recipe_sediment=False,
        enable_conc_sweep=True,
        conc_sweep_concs=(1, 4, 8),
        reference_script="",
    )
    base.update(overrides)
    return argparse.Namespace(**base)


def _spent_state(*, elapsed_h: float, remaining_h: float) -> SharedState:
    """A session that has charged ``elapsed_h`` and has ``remaining_h`` left."""
    now = time.time()
    start = datetime.fromtimestamp(now - elapsed_h * 3600.0, tz=timezone.utc).isoformat()
    state = SharedState(session_id="s", start_ts=start, max_minutes=int((elapsed_h + remaining_h) * 60))
    state.elapsed_charged_sec = elapsed_h * 3600.0
    return state


def test_seed_shared_state_populates_geak_and_cli_overrides(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("KERNEL_OPT_BACKEND_ORDER", "forge, geak")
    monkeypatch.setenv("CLAW_SESSION_ID", "claw-1")
    monkeypatch.setenv("SANDBOX_USER_ID", "user-1")
    monkeypatch.setenv("FRAMEWORK", "vllm")
    monkeypatch.setenv("FRAMEWORK_VERSION", "0.21.0")
    monkeypatch.setenv("GPU_TYPE", "mi300x")
    monkeypatch.setattr(
        cb,
        "_load_model_config_tags",
        lambda _p: {
            "architectures": ["KimiK2ForCausalLM"],
            "model_type": "kimi_k25",
        },
    )
    monkeypatch.setattr(cb, "_load_model_arch", lambda *_a, **_k: {"layers": 61})
    resolved: dict[str, object] = {}
    base = object()

    def _resolve(args, session_dir, **kwargs):
        resolved.update(kwargs, session_dir=session_dir)
        return base

    monkeypatch.setattr(cb, "resolve_base_launch", _resolve)
    monkeypatch.setattr(
        cb,
        "shared_state_fields",
        lambda frozen: {"base_launch_digest": "d" * 64} if frozen is base else {},
    )

    from hyperloom.common import visible_devices
    from hyperloom.orchestrator.policy import gate as policy

    monkeypatch.setattr(visible_devices, "detect_gpu_count", lambda: 8)
    monkeypatch.setattr(policy, "research_lane_ceiling", lambda: 16)

    args = _args()
    state = cb._seed_shared_state(
        tmp_path,
        args,
        session_id="session-1",
        framework="vllm",
        settled=cb.SettledLaunch(
            compute_partition={}, gpu_power_settings={}, base=cb.resolve_session_base(tmp_path, args, framework="vllm")
        ),
    )

    assert state.session_id == "session-1"
    assert state.claw_session_id == "claw-1"
    assert state.sandbox_user_id == "user-1"
    assert state.model_name == "moonshotai-Kimi-K2.6"
    assert state.model_arch == {"layers": 61}
    assert state.model_architectures == ["KimiK2ForCausalLM"]
    assert state.model_type == "kimi_k25"
    assert state.framework == "vllm"
    assert state.framework_version == "0.21.0"
    assert state.tp == 8
    assert state.conc == 64
    assert state.isl == 8192
    assert state.osl == 1024
    assert state.max_model_len == 13312
    assert state.kernel_optimizer == "geak"
    assert state.research_lane_capacity == 16
    assert state.gpu_specialist_capacity == 8
    assert state.plateau_overrides["explore_keep_gain_pct"] == 1.5
    # One switch for the one phase.
    assert state.framework_agent_phase_enabled is False
    assert state.conc_sweep_concs == [1, 4, 8]
    assert state.base_launch_digest == "d" * 64
    # The base is resolved for the graded concurrency alone: the sweep's points never pick the recipe.
    assert resolved == {
        "session_dir": tmp_path,
        "framework": "vllm",
        "benchmark_mode": "synthetic",
        "concurrencies": (64,),
    }
    assert json.loads((tmp_path / "state.json").read_text())["session_id"] == "session-1"


def _neutralize_seed_io(monkeypatch, *, gpu_count: int = 1, lane_ceiling: int = 1):
    """Stub the model/recipe reads so a seed can be asserted on one field."""
    monkeypatch.setattr(cb, "_load_model_config_tags", lambda _p: {})
    monkeypatch.setattr(cb, "_load_model_arch", lambda *_a, **_k: {})
    from hyperloom.common import visible_devices
    from hyperloom.orchestrator.policy import gate as policy

    monkeypatch.setattr(visible_devices, "detect_gpu_count", lambda: gpu_count)
    monkeypatch.setattr(policy, "research_lane_ceiling", lambda: lane_ceiling)


def test_read_failure_summary_and_final_summary_output(tmp_path: Path, capsys) -> None:
    assert cb._read_failure_summary(tmp_path) is None
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "final.json").write_text(
        json.dumps(
            {
                "failure_summary": {
                    "root_cause_type": "config",
                    "root_cause": "bad flag",
                    "server_log": "/tmp/server.log",
                },
            }
        ),
        encoding="utf-8",
    )
    assert cb._read_failure_summary(tmp_path)["root_cause"] == "bad flag"

    state = SharedState(
        session_id="s",
        model_name="m",
        baseline_tput=10.0,
        cumulative_gain_validated=1.0,
        cumulative_gain_validated_ts="2026-01-01T00:00:00Z",
        cumulative_gain_validated_stack_len=0,
        current_best={"action": "x"},
        pruned_families=["a"],
        crash_count=2,
    )
    state.optimization_stack = [{"action": "geak_e2e"}]

    cb._print_final_summary(state, "baseline_failed", tmp_path)

    out = capsys.readouterr().out
    assert "root_cause" in out
    assert "bad flag" in out
    assert "stack changed since validation" in out

    cb._print_final_summary(
        SharedState(session_id="s2", model_name="m2", baseline_tput=0.0),
        "done",
        tmp_path,
    )
    assert "never validated" in capsys.readouterr().out


def test_snapshot_skeleton_and_session_dir_helpers(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    cb._snapshot_system_prompts(tmp_path, prompts={"orch": "hello", "kernel_agent": ""}, macro_cycle=0)
    assert (tmp_path / "agents" / "orch" / "system_prompt.snapshot.md").read_text(
        encoding="utf-8",
    ) == "hello"
    assert (tmp_path / "agents" / "kernel_agent" / "system_prompt.snapshot.md").read_text(
        encoding="utf-8",
    ) == "(empty)"

    for sub in cb._SESSION_SKELETON[:2]:
        (tmp_path / sub).mkdir(parents=True, exist_ok=True)
    cb._print_session_skeleton(tmp_path)
    out = capsys.readouterr().out
    assert "Session layout under" in out
    assert "manifest.json" in out


def test_resume_notes_report_the_budget_the_leg_actually_has() -> None:
    state = _spent_state(elapsed_h=2.0, remaining_h=1.0)
    text = "\n".join(cb._resume_budget_lines(state, extend_hours=0.0))
    assert "2.00h charged to this session across every leg so far" in text
    assert re.search(r"budget: 3\.00h total, 1\.0\dh left", text)
    assert "WARNING" not in text


def test_resume_notes_on_a_spent_budget_point_at_the_operator_extend() -> None:
    state = _spent_state(elapsed_h=3.5, remaining_h=-0.5)
    text = "\n".join(cb._resume_budget_lines(state, extend_hours=0.0))
    assert "WARNING: the budget is spent" in text
    assert "--extend-hours" in text


def test_resume_notes_record_an_extension_that_was_granted() -> None:
    state = _spent_state(elapsed_h=3.0, remaining_h=0.0)
    state.extend_budget_minutes(60.0)
    text = "\n".join(cb._resume_budget_lines(state, extend_hours=1.0))
    assert "--extend-hours added 1.00h to the session budget" in text
    assert "WARNING" not in text


def test_resume_notes_on_an_unbounded_session_report_no_budget() -> None:
    state = SharedState(session_id="s", start_ts="2026-08-01T00:00:00+00:00")
    text = "\n".join(cb._resume_budget_lines(state, extend_hours=0.0))
    assert "budget: unbounded" in text


def test_a_resume_banks_a_resumable_legs_own_boundary() -> None:
    state = SharedState(session_id="s", start_ts="2026-08-01T00:00:00+00:00")
    state.phase = "PRELUDE"
    state.phase_started_unix = 1785_542_400.0
    state.leg_ended_ts = "2026-08-01T00:30:00+00:00"

    cb._begin_resume_leg(state)

    assert state.phase_elapsed_totals == {"PRELUDE": 1800.0}
    assert state.leg_ended_ts == ""
    assert state.stop_ts == ""


def test_reconcile_crash_count_updates_state_and_final_json(tmp_path: Path) -> None:
    state = SharedState(session_id="s", crash_count=5)
    SharedState(session_id="s", crash_count=1).save(tmp_path)
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "final.json").write_text(
        json.dumps({"crash_count": 2, "other": True}),
        encoding="utf-8",
    )

    cb._reconcile_crash_count(state, tmp_path)

    assert SharedState.load_or_init(tmp_path).crash_count == 5
    patched = json.loads((reports / "final.json").read_text(encoding="utf-8"))
    assert patched["crash_count"] == 5
    assert patched["other"] is True
