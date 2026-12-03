# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for ``SharedState`` helpers / audit trails."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from hyperloom.orchestrator.state.shared_state import (
    BaselineAttempt,
    SharedState,
)
from hyperloom.orchestrator.state._shared_state.action_records import _DEFAULT_LAST_FAILURES


def _at(unix: float) -> datetime:
    """Return ``unix`` as an aware UTC datetime for elapsed/remaining math."""
    return datetime.fromtimestamp(unix, tz=timezone.utc)


class TestSessionBudget:
    """Elapsed is summed forward over legs; the budget only ever tightens."""

    def test_an_extension_lengthens_the_budget_without_refunding_elapsed(self):
        state = SharedState(session_id="s", max_minutes=60)
        state.begin_leg(now_unix=1_000.0)
        state.charge_elapsed(now_unix=4_600.0)  # whole budget spent
        assert state.remaining_minutes(now=_at(4_600.0)) == 0.0
        assert state.extend_budget_minutes(30.0) == 90.0
        assert state.elapsed_minutes(now=_at(4_600.0)) == pytest.approx(60.0)
        assert state.remaining_minutes(now=_at(4_600.0)) == pytest.approx(30.0)

    def test_an_unbounded_session_is_not_bounded_by_an_extension(self):
        state = SharedState(session_id="s")
        assert state.extend_budget_minutes(30.0) == 0.0
        assert state.remaining_minutes() is None


class TestProfileWorkloadContext:
    @pytest.mark.parametrize(
        "args,rendered",
        [
            (
                '--speculative-config {"method":"mtp","num_speculative_tokens":3} --max-num-seqs 64',
                '--speculative-config {"method":"mtp","num_speculative_tokens":3} --max-num-seqs 64',
            ),
            (
                "  --foo   bar --tool-call-parser 'kimi_k3' --quantization=\"fp8\" ",
                "--foo bar --tool-call-parser kimi_k3 --quantization=fp8",
            ),
            ('--chat-template "unterminated', '--chat-template "unterminated'),
            ('--speculative-config {"method":"mtp"', '--speculative-config {"method":"mtp"'),
        ],
        ids=["json", "plain", "unbalanced-quote", "unbalanced-json"],
    )
    def test_server_args_render_without_losing_json_quotes(self, args, rendered):
        state = SharedState()
        assert state.profile_workload_context({"extra_server_args": args})["server_args"] == rendered
        assert state.profile_workload_context({"extra_server_args": rendered})["server_args"] == rendered


class TestKernelPatchIdentity:
    def test_resolves_explicit_payload(self):
        from hyperloom.orchestrator.kernel.kernel_decisions import _resolve_kernel_patch_identity

        kid, patch, target, args = _resolve_kernel_patch_identity(
            {
                "kernel_id": "k1",
                "patch_path": "/tmp/k1.py",
                "target_file": "/srv/k1.py",
                "extra_server_args": " --foo 1 ",
            }
        )
        assert (kid, patch, target, args) == (
            "k1",
            "/tmp/k1.py",
            "/srv/k1.py",
            "--foo 1",
        )

    def test_a_payload_without_a_patch_path_has_no_patch_identity(self):
        from hyperloom.orchestrator.kernel.kernel_decisions import kernel_patch_key

        assert kernel_patch_key({"kernel_id": "k1"}) == ""


def _baseline_attempt(task_id: str, status: str, decision: str, result: dict, extras: dict | None = None):
    return BaselineAttempt(task_id=task_id, status=status, decision=decision, result=result, extras=extras or {})


def test_record_baseline_attempt_failed_truncates_error_excerpt():
    s = SharedState()
    long_err = "boom! " * 400
    s.record_baseline_attempt(
        _baseline_attempt(
            "t-2",
            "failed",
            "no_promote",
            {
                "error_class": "no_report",
                "error": long_err,
                "workspace": "/ws/baseline-2",
                "reported_success": False,
            },
        )
    )
    last = s.last_baseline
    assert last["status"] == "failed"
    assert last["decision"] == "no_promote"
    assert last["error_class"] == "no_report"
    assert last["error_excerpt"] is not None
    assert len(last["error_excerpt"]) == 1200
    assert last["error_excerpt"].startswith("boom!")
    assert last["reported_success"] is False
    assert last["key_metric"] is None
    # stderr_tail is now captured for EVERY failure carrying an error blob (no error_class whitelist), so
    # orchestration/RCA see the actionable tail.
    assert last["stderr_tail"] is not None
    assert len(last["stderr_tail"]) == 1000
    assert "boom!" in last["stderr_tail"]


def test_record_baseline_attempt_subprocess_failure_captures_stderr_tail():
    """A subprocess_nonzero baseline attempt records stderr_tail so the breakdown exporter can surface the raw crash."""
    s = SharedState()
    big_err = "x" * 2000 + "torch.OutOfMemoryError: HIP out of memory"
    s.record_baseline_attempt(
        _baseline_attempt(
            "t-oom",
            "failed",
            "no_promote",
            {
                "error_class": "subprocess_nonzero",
                "error": big_err,
                "reported_success": False,
                "stderr_log_path": "/runs/baseline/t-oom/baseline_stderr.log",
            },
        )
    )
    attempt = s.last_baseline
    assert attempt["error_class"] == "subprocess_nonzero"
    assert attempt["stderr_tail"] is not None
    assert len(attempt["stderr_tail"]) == 1000
    assert attempt["stderr_tail"].endswith("HIP out of memory")
    assert attempt["stderr_log_path"] == "/runs/baseline/t-oom/baseline_stderr.log"


def test_baseline_current_best_reuses_recorded_profile_runtime():
    """A bare baseline current_best inherits the runtime its profile measured."""
    state = SharedState(
        framework="vllm",
        precision="fp8",
        model_path="/models/qwen",
        current_best={"action": "baseline", "tput": 100.0},
    )
    state.record_profile_workload(
        {
            "base_extra_args": "--attention-backend AITER",
            "base_extra_envs": {"VLLM_ROCM_USE_AITER_LINEAR": "1"},
        }
    )

    assert state.last_profile_workload_action == "baseline"
    assert state.current_profile_workload_context() == state.last_profile_workload


def test_record_action_failure_caps_at_default():
    s = SharedState()
    for i in range(_DEFAULT_LAST_FAILURES + 3):
        s.record_action_failure(
            action="baseline",
            task_id=f"t-{i}",
            result={"error_class": "no_report", "error": f"err{i}"},
        )
    assert len(s.last_action_failures) == _DEFAULT_LAST_FAILURES
    assert s.last_action_failures[-1]["task_id"] == (f"t-{_DEFAULT_LAST_FAILURES + 2}")
    assert s.last_action_failures[0]["task_id"] == "t-3"


def test_record_action_failure_stores_variant_name():
    s = SharedState()
    entry = s.record_action_failure(
        action="explore",
        task_id="t-v",
        result={
            "error_class": "server_init_dead",
            "error": "mla_gluon requires batch_size=1",
            "variant_name": "fp8_kv",
        },
    )
    assert entry["variant_name"] == "fp8_kv"
