# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``--max-power-w`` (total) and ``--max-per-gpu-power-w`` ride the latency budget's veto on every KEEP point."""

from __future__ import annotations

import pytest

from hyperloom.common.perf_metric import (
    VERDICT_KEEP,
    VERDICT_REVERT,
    GradedComparison,
    constraint_veto_reason,
    power_veto_reason,
)
from hyperloom.rounds.grid.grid_base import VariantResult
from hyperloom.orchestrator.state.shared_state import SharedState, resolve_graded_comparison


class TestPredicate:
    def test_a_total_over_the_budget_is_vetoed(self):
        assert power_veto_reason({"4": 700.0, "5": 712.0}, total_budget_w=1400.0) == "power_budget_exceeded"

    def test_the_budget_itself_passes(self):
        assert power_veto_reason({"4": 700.0, "5": 700.0}, total_budget_w=1400.0) == ""

    def test_a_card_over_its_own_limit_is_vetoed_inside_the_total(self):
        reason = power_veto_reason({"4": 760.0, "5": 500.0}, total_budget_w=1400.0, per_gpu_budget_w={"4": 700.0})
        assert reason == "gpu_power_budget_exceeded"

    def test_an_unlisted_card_is_bound_only_by_the_total(self):
        assert power_veto_reason({"4": 600.0, "5": 790.0}, total_budget_w=1400.0, per_gpu_budget_w={"4": 700.0}) == ""

    def test_a_listed_card_that_did_not_serve_is_not_judged(self):
        assert power_veto_reason({"5": 650.0}, total_budget_w=1400.0, per_gpu_budget_w={"4": 300.0}) == ""

    def test_per_gpu_limits_alone_are_a_budget(self):
        assert power_veto_reason({"4": 760.0}, per_gpu_budget_w={"4": 700.0}) == "gpu_power_budget_exceeded"
        assert power_veto_reason({"4": 650.0}, per_gpu_budget_w={"4": 700.0}) == ""

    @pytest.mark.parametrize(
        "missing",
        [
            None,
            {},
            700.0,
            {"4": "700"},
            {"4": float("nan")},
            {"4": float("inf")},
            {"4": True},
            {"4": 0.0},
            {"4": 900.0, "5": -600.0},
        ],
    )
    def test_an_unmeasured_round_is_refused_not_admitted(self, missing):
        assert power_veto_reason(missing, total_budget_w=1400.0) == "power_unmeasured"

    def test_a_zero_watt_card_does_not_escape_its_own_limit(self):
        assert power_veto_reason({"4": 0.0}, per_gpu_budget_w={"4": 300.0}) == "power_unmeasured"

    @pytest.mark.parametrize("off", [0.0, None])
    def test_no_budget_vetoes_nothing(self, off):
        assert power_veto_reason(None, total_budget_w=off) == ""
        assert power_veto_reason(None, total_budget_w=off, per_gpu_budget_w={}) == ""

    def test_latency_and_power_share_one_channel(self):
        state = SharedState(latency_budget_ms=250.0, power_budget_w=700.0)
        over = {"4": 400.0, "5": 400.0}
        assert constraint_veto_reason({"e2el_mean_ms": 900.0, "gpu_power_by_gpu_w": over}, state) == (
            "latency_budget_exceeded"
        )
        assert constraint_veto_reason({"e2el_mean_ms": 100.0, "gpu_power_by_gpu_w": over}, state) == (
            "power_budget_exceeded"
        )

    def test_the_veto_reads_the_per_gpu_limits_from_state(self):
        state = SharedState(power_budget_w=1400.0, power_budget_per_gpu_w={"4": 600.0})
        assert constraint_veto_reason({"gpu_power_by_gpu_w": {"4": 650.0, "5": 650.0}}, state) == (
            "gpu_power_budget_exceeded"
        )

    def test_a_round_with_only_the_mean_counts_as_unmeasured(self):
        state = SharedState(power_budget_w=700.0)
        assert constraint_veto_reason({"gpu_power_avg_w": 300.0}, state) == "power_unmeasured"


class TestVerdict:
    def _state(self) -> SharedState:
        return SharedState(baseline_tput=1000.0, power_budget_w=1400.0)

    @pytest.mark.parametrize(
        ("veto_reason", "constraint"),
        [
            ("power_budget_exceeded", "power_budget"),
            ("gpu_power_budget_exceeded", "power_budget"),
            ("power_unmeasured", "power_budget"),
            ("latency_budget_exceeded", "latency_budget"),
            ("latency_unmeasured", "latency_budget"),
            ("", ""),
        ],
    )
    def test_a_veto_names_the_constraint_that_fired(self, veto_reason, constraint):
        graded = GradedComparison(
            objective="output", candidate=2.0, reference=1.0, verdict=VERDICT_REVERT, veto_reason=veto_reason
        )
        assert graded.vetoed_by == constraint

    def test_a_throughput_win_over_the_power_budget_reverts(self):
        graded = resolve_graded_comparison(
            self._state(),
            {"output_throughput": 1200.0, "gpu_power_by_gpu_w": {"4": 712.0, "5": 712.0}},
            keep_threshold_pct=1.0,
        )
        assert graded.verdict == VERDICT_REVERT
        assert graded.veto_reason == "power_budget_exceeded"

    def test_the_same_win_inside_the_budget_keeps(self):
        graded = resolve_graded_comparison(
            self._state(),
            {"output_throughput": 1200.0, "gpu_power_by_gpu_w": {"4": 650.0, "5": 650.0}},
            keep_threshold_pct=1.0,
        )
        assert graded.verdict == VERDICT_KEEP

    def test_a_loss_carries_no_power_veto(self):
        graded = resolve_graded_comparison(
            self._state(),
            {"output_throughput": 800.0, "gpu_power_by_gpu_w": {"4": 812.0, "5": 812.0}},
            keep_threshold_pct=1.0,
        )
        assert graded.verdict == VERDICT_REVERT
        assert graded.veto_reason == ""


class TestMeasurementCarriesPower:
    def test_variant_result_carries_it(self):
        v = VariantResult(
            name="v", extra_server_args="", extra_envs={}, status="succeeded", gpu_power_by_gpu_w={"4": 650.0}
        )
        assert v.to_dict()["gpu_power_by_gpu_w"] == {"4": 650.0}

    def test_the_integrate_lift_carries_it(self):
        from hyperloom.orchestrator.measurement.integrate_performance import integrate_measurement_fields

        v = VariantResult(
            name="v", extra_server_args="", extra_envs={}, status="succeeded", gpu_power_by_gpu_w={"4": 650.0}
        )
        assert integrate_measurement_fields(v.to_dict())["gpu_power_by_gpu_w"] == {"4": 650.0}


class TestIntegrateDecision:
    def test_the_shared_integrate_decision_reverts_an_over_budget_gain(self):
        from hyperloom.orchestrator.measurement.integrate_performance import assess_integrate_performance

        performance = assess_integrate_performance(
            SharedState(baseline_tput=1000.0, power_budget_w=700.0),
            {"output_throughput": 1200.0, "gpu_power_by_gpu_w": {"4": 812.0}},
            base_tput=1000.0,
            keep_threshold_pct=1.0,
            stack_incremental_keep_threshold_pct=0.5,
        )
        assert performance.decision == "REVERT"
        assert performance.graded.veto_reason == "power_budget_exceeded"

    @pytest.mark.parametrize(("power_w", "decision"), [(812.0, "REVERT"), (None, "REVERT"), (650.0, "KEEP")])
    def test_a_stacked_layer_below_the_graded_bar_still_honours_the_power_budget(self, power_w, decision):
        """+0.7% on a stacked integrate KEEPs on the 0.5% stack bar while the 1.0% graded verdict carries no veto."""
        from hyperloom.orchestrator.measurement.integrate_performance import assess_integrate_performance

        state = SharedState(baseline_tput=1000.0, power_budget_w=700.0)
        state.current_best = {"action": "integrate", "tput": 1000.0}
        state.optimization_stack = [{"action": "integrate"}]
        measurement = {"output_throughput": 1007.0}
        if power_w is not None:
            measurement["gpu_power_by_gpu_w"] = {"4": power_w}

        performance = assess_integrate_performance(
            state,
            measurement,
            base_tput=1000.0,
            keep_threshold_pct=1.0,
            stack_incremental_keep_threshold_pct=0.5,
        )
        assert performance.stack_positive_keep is True
        assert performance.graded.veto_reason == ""
        assert performance.decision == decision


def test_the_prompt_states_the_budget_and_the_cap():
    state = SharedState(
        power_budget_w=700.0,
        gpu_power_settings={"observed": {"0": {"power_cap_w": 1000.0}, "1": {"power_cap_w": 1000.0}}},
    )
    line = state.to_power_budget_summary()
    assert "\n" not in line
    assert "700 W total across the serving GPUs, cards capped at 1000 W" in line
    assert SharedState().to_power_budget_summary() == ""


def test_the_prompt_states_the_per_gpu_limits():
    line = SharedState(
        power_budget_w=2800.0, power_budget_per_gpu_w={"10": 650.0, "4": 700.0}
    ).to_power_budget_summary()
    assert line.startswith("2800 W total across the serving GPUs; per-GPU GPU 4 700 W, GPU 10 650 W:")
    assert "gpu_power_budget_exceeded" in line
    assert SharedState(power_budget_per_gpu_w={"4": 700.0}).to_power_budget_summary().startswith("per-GPU GPU 4 700 W:")


def test_the_stop_reason_is_in_the_closed_vocabulary():
    from hyperloom.inference_optimizer.breakdown.stop_reasons import is_valid_stop_reason

    assert is_valid_stop_reason("baseline_over_power_budget")
