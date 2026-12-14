# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The accuracy gate must not spend a KEEP attempt on an eval that cannot run."""

import pytest

from hyperloom.rounds import accuracy_gate as ag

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
