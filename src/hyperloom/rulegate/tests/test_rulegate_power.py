# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import pytest

from hyperloom.common.perf_metric import power_veto_reason
from hyperloom.rulegate.power import (
    GPU_POWER_BUDGET_EXCEEDED,
    GPU_POWER_MAX_W,
    GPU_POWER_TOTAL_W,
    POWER_BUDGET_EXCEEDED,
    POWER_UNMEASURED,
    PowerBudget,
    PowerReading,
    round_power_metrics,
)

BY_GPU_FIELD = "gpu_power_by_gpu_w"
#: The mean power of a test's four serving cards over one measured window.
BY_GPU = {"0": 821.0, "1": 850.0, "2": 836.5, "3": 842.5}
READING = PowerReading(3350.0, 850.0)
NAN, INF = float("nan"), float("inf")


def test_a_round_reports_the_sum_of_its_serving_cards_mean_power_and_the_highest_card():
    measurement = {"output_throughput": 1000.0, "gpu_power_avg_w": 837.5, BY_GPU_FIELD: BY_GPU, "power_valid": 1}
    assert round_power_metrics(measurement) == {"gpu_power_total_w": 3350.0, "gpu_power_max_w": 850.0}
    assert PowerReading.of(round_power_metrics(measurement)) == READING


@pytest.mark.parametrize(
    "by_gpu",
    [
        None,
        {},
        [821.0, 850.0],
        {"0": 821.0, "1": None},
        {"0": 821.0, "1": 0.0},
        {"0": 821.0, "1": -5.0},
        {"0": 821.0, "1": NAN},
        {"0": 821.0, "1": INF},
        {"0": 821.0, "1": True},
        {"0": 821.0, "1": "850"},
    ],
    ids=["none", "no-card", "no-mapping", "unread-card", "zero", "negative", "nan", "infinite", "flag", "text"],
)
def test_a_round_without_the_mean_power_of_every_serving_card_reports_neither_figure(by_gpu):
    assert round_power_metrics({"gpu_power_avg_w": 837.5, BY_GPU_FIELD: by_gpu}) == {}


def test_a_round_whose_measurement_holds_no_power_reports_neither_figure():
    assert round_power_metrics({"output_throughput": 1000.0}) == {}


def test_a_reading_is_read_from_both_figures_and_there_is_none_without_them():
    metrics = {GPU_POWER_TOTAL_W: 3350.0, GPU_POWER_MAX_W: 850.0, "output_throughput": 1000.0}
    assert PowerReading.of(metrics) == READING
    for missing in (GPU_POWER_TOTAL_W, GPU_POWER_MAX_W):
        assert PowerReading.of({key: value for key, value in metrics.items() if key != missing}) is None
    assert PowerReading.of({**metrics, GPU_POWER_TOTAL_W: 0.0}) is None
    assert PowerReading.of({**metrics, GPU_POWER_MAX_W: NAN}) is None


@pytest.mark.parametrize(
    ("total", "highest"),
    [(0.0, 850.0), (3350.0, -1.0), (NAN, 850.0), (3350.0, INF), (True, 850.0), (3350.0, None)],
)
def test_a_reading_no_card_can_draw_is_refused(total, highest):
    with pytest.raises(ValueError, match="two positive numbers of watts"):
        PowerReading(total, highest)


def test_a_budget_that_sets_no_ceiling_refuses_no_test_measured_or_not():
    assert not PowerBudget()
    assert PowerBudget().defect(READING) == ""
    assert PowerBudget().defect(None) == ""


@pytest.mark.parametrize(
    "budget",
    [PowerBudget(total_w=4000.0), PowerBudget(per_gpu_w=900.0), PowerBudget(4000.0, 900.0)],
    ids=["total", "per-gpu", "both"],
)
def test_a_test_with_no_reading_is_unmeasured_under_any_ceiling(budget):
    assert budget
    assert budget.defect(None) == POWER_UNMEASURED


@pytest.mark.parametrize(
    ("budget", "defect"),
    [
        (PowerBudget(total_w=3350.0), ""),
        (PowerBudget(total_w=3349.9), POWER_BUDGET_EXCEEDED),
        (PowerBudget(per_gpu_w=850.0), ""),
        (PowerBudget(per_gpu_w=849.9), GPU_POWER_BUDGET_EXCEEDED),
        (PowerBudget(3349.9, 900.0), POWER_BUDGET_EXCEEDED),
        (PowerBudget(4000.0, 849.9), GPU_POWER_BUDGET_EXCEEDED),
        (PowerBudget(3349.9, 849.9), GPU_POWER_BUDGET_EXCEEDED),
        (PowerBudget(4000.0, 900.0), ""),
    ],
    ids=[
        "sum-at-the-ceiling",
        "sum-over",
        "card-at-the-ceiling",
        "card-over",
        "sum-over-cards-under",
        "card-over-sum-under",
        "both-over",
        "both-under",
    ],
)
def test_a_reading_over_a_ceiling_is_refused_a_card_before_the_sum_and_one_at_a_ceiling_is_not(budget, defect):
    assert budget.defect(READING) == defect


@pytest.mark.parametrize(
    ("total", "per_gpu"),
    [(4000.0, None), (3000.0, None), (None, 900.0), (None, 800.0), (3000.0, 900.0), (4000.0, 800.0), (3000.0, 800.0)],
)
def test_a_budget_refuses_what_the_power_veto_refuses_for_the_same_ceilings_with_the_same_reason(total, per_gpu):
    """The budget refuses what :func:`power_veto_reason` vetoes for the same ceilings, one ceiling here holding for
    every serving card."""
    budget = PowerBudget(total, per_gpu)
    ceilings = {"total_budget_w": total or 0.0, "per_gpu_budget_w": dict.fromkeys(BY_GPU, per_gpu) if per_gpu else None}
    assert budget.defect(PowerReading.of(round_power_metrics({BY_GPU_FIELD: BY_GPU}))) == power_veto_reason(
        BY_GPU, **ceilings
    )
    assert budget.defect(PowerReading.of(round_power_metrics({BY_GPU_FIELD: None}))) == power_veto_reason(
        None, **ceilings
    )


@pytest.mark.parametrize("watts", [0.0, -1.0, NAN, INF, True, "900"], ids=str)
def test_a_ceiling_no_card_can_be_held_to_is_refused(watts):
    with pytest.raises(ValueError, match="a total power budget is a positive number of watts"):
        PowerBudget(total_w=watts)
    with pytest.raises(ValueError, match="a per-GPU power budget is a positive number of watts"):
        PowerBudget(per_gpu_w=watts)
