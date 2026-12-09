# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The accuracy gate must not spend a KEEP attempt on an eval that cannot run."""

import pytest

from hyperloom.orchestrator.actions.executors import _accuracy_gate as ag
from hyperloom.orchestrator.state.shared_state import SharedState
from hyperloom.orchestrator.kernel import integrate_accuracy as integrate_accuracy
from hyperloom.orchestrator.kernel import _integrate_outcomes as integrate_outcomes

# The generation budget the harness requests for gsm8k.
GSM8K_GEN_TOKENS = 2048


class TestServedContextHostsEval:
    """Can the serving configuration physically answer an eval request?"""

    def test_context_equal_to_the_generation_budget_cannot_host_a_prompt(self):
        """2048 of context and 2048 requested output leaves nothing for the prompt."""
        fits, reason = ag.served_context_hosts_eval(
            served_max_model_len=2048,
            eval_max_tokens=GSM8K_GEN_TOKENS,
        )
        assert fits is False
        assert "2048" in reason

    def test_the_real_session_configuration_is_rejected(self):
        """The exact shape seen in session e268b0be: env asks 6144, the server args override it to 2048, and the override is what the server honours."""
        served = ag.resolve_served_context(
            server_args=("--kv-cache-dtype fp8 --max-num-batched-tokens 32768 --max-model-len 2048 --async-scheduling"),
            env_max_model_len=6144,
        )
        assert served == 2048
        fits, _ = ag.served_context_hosts_eval(
            served_max_model_len=served,
            eval_max_tokens=GSM8K_GEN_TOKENS,
        )
        assert fits is False

    def test_the_context_the_env_asked_for_does_host_the_eval(self):
        fits, reason = ag.served_context_hosts_eval(
            served_max_model_len=6144,
            eval_max_tokens=GSM8K_GEN_TOKENS,
        )
        assert fits is True
        assert reason == ""

    def test_equals_form_of_the_flag_is_understood(self):
        assert (
            ag.resolve_served_context(
                server_args="--max-model-len=2048",
                env_max_model_len=6144,
            )
            == 2048
        )

    def test_env_is_used_when_the_server_args_are_silent(self):
        assert (
            ag.resolve_served_context(
                server_args="--kv-cache-dtype fp8",
                env_max_model_len=6144,
            )
            == 6144
        )

    def test_an_unknown_context_is_not_treated_as_infeasible(self):
        """Nothing is known, so nothing is claimed: never block on a guess."""
        fits, _ = ag.served_context_hosts_eval(
            served_max_model_len=0,
            eval_max_tokens=GSM8K_GEN_TOKENS,
        )
        assert fits is True

    @pytest.mark.parametrize("budget", [0, -1])
    def test_an_unbounded_generation_budget_is_not_treated_as_infeasible(self, budget):
        fits, _ = ag.served_context_hosts_eval(
            served_max_model_len=2048,
            eval_max_tokens=budget,
        )
        assert fits is True


class TestInfeasibleEvalIsAFault:
    """An eval that could not run is an environment fault, not a gate verdict."""

    def test_the_error_class_routes_to_the_fault_budget(self):
        """Faults get their own retry budget and never burn the REVERT quota."""
        assert SharedState._is_integrate_fault({"status": "ok", "error_class": ag.EVAL_KIND_CONTEXT_TOO_SMALL}) is True

    def test_a_genuine_regression_is_still_a_verdict_not_a_fault(self):
        assert SharedState._is_integrate_fault({"status": "ok", "error_class": "accuracy_regression"}) is False


class TestGradeMarksTheRoundInfeasible:
    """``grade_integrate_accuracy`` must separate "eval broke" from "eval cannot run here"."""

    @staticmethod
    def _grade(monkeypatch, tmp_path, server_args, point_envs=""):
        """Grade a round whose launched point serves ``MAX_MODEL_LEN`` 6144, plus ``point_envs`` (YAML lines)."""
        # No score anywhere: the state this bug is about.
        monkeypatch.setattr(integrate_outcomes, "_maybe_revert_kernel_patch", lambda *_a, **_k: {})
        config = tmp_path / "point.yaml"
        config.write_text(
            f"benchmark:\n  framework: vllm\n  envs:\n    MAX_MODEL_LEN: '6144'\n{point_envs}", encoding="utf-8"
        )
        return integrate_accuracy.grade_integrate_accuracy(
            {"accuracy": None, "materialized_config": str(config)},
            reference=ag.AccuracyReference(0.0, ""),
            workspace=tmp_path,
            server_args=server_args,
        )

    def test_a_context_that_cannot_host_the_eval_is_flagged(self, monkeypatch, tmp_path):
        out = self._grade(monkeypatch, tmp_path, "--max-model-len 2048")
        assert out["infeasible"] is True
        assert out["accuracy_pass"] is None
        assert "2048" in out["reason"]

    def test_a_sufficient_context_is_not_flagged(self, monkeypatch, tmp_path):
        out = self._grade(monkeypatch, tmp_path, "--max-model-len 16384")
        assert out["infeasible"] is False

    def test_the_launched_points_context_is_used_when_no_flag_is_present(self, monkeypatch, tmp_path):
        """The point's MAX_MODEL_LEN 6144 against a 4096 budget leaves 2048 for the prompt; the environment's is not
        the launch's."""
        monkeypatch.setenv("MAX_MODEL_LEN", "1024")
        out = self._grade(monkeypatch, tmp_path, "--kv-cache-dtype fp8")
        assert out["infeasible"] is False

    def test_the_budget_is_the_launched_points_eval_max_tokens(self, monkeypatch, tmp_path):
        """The eval reads ``HYPERLOOM_EVAL_MAX_TOKENS`` from the point, so the feasibility check reads it there too."""
        out = self._grade(monkeypatch, tmp_path, "--kv-cache-dtype fp8", "    HYPERLOOM_EVAL_MAX_TOKENS: '8192'\n")
        assert out["infeasible"] is True
        assert "8192" in out["reason"]
