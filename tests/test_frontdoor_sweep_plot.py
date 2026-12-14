# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The sweep's curve: the axes a metric is read on, the order of an arm's points, and what is drawn."""

from __future__ import annotations

import builtins
import sys

import pytest

from hyperloom.frontdoor import sweep_plot
from hyperloom.frontdoor.sweep_plot import Options, render
from sweep_chart import fake_matplotlib


# -- the axes a metric is read on ------------------------------------------------------------------------------------

POINT = {"conc": 8, "output_throughput": 183.44, "total_token_throughput": 25984.8,
         "e2e_norm_intvty_p50": 610.5, "e2e_norm_intvty_p90": 447.2}  # fmt: skip


def test_the_output_throughput_is_read_for_each_user_against_each_gpu():
    axes = sweep_plot.axes_for("output_throughput", 4.0)
    assert sweep_plot.arm_series([POINT], 4.0, axes) == (
        [pytest.approx(183.44 / 8)],
        [pytest.approx(183.44 / 4)],
        [8.0],
    )
    assert "output_throughput / concurrency" in axes.x_label and "tok/s/GPU" in axes.y_label


@pytest.mark.parametrize("metric,x,name", [
    ("e2e_norm_intvty_p50", 610.5, "P50 Interactivity"),
    ("e2e_norm_intvty_p90", 447.2, "P90 Interactivity"),
    ("total_token_throughput", 447.2, "P90 Interactivity"),  # any other metric is read against the p90
])  # fmt: skip
def test_an_interactivity_is_read_against_each_chip_s_total_token_throughput(metric, x, name):
    axes = sweep_plot.axes_for(metric, 8.0)
    assert sweep_plot.arm_series([POINT], 8.0, axes) == ([pytest.approx(x)], [pytest.approx(25984.8 / 8)], [8.0])
    assert name in axes.x_label and "per Chip" in axes.y_label and "tp=8" in axes.y_label


def test_a_summary_that_names_no_metric_is_read_on_the_output_throughput():
    assert sweep_plot.metric_of({}) == "output_throughput"
    assert sweep_plot.metric_of({"summary": {"metric": ""}}) == "output_throughput"
    assert sweep_plot.metric_of({"summary": {"metric": "e2e_norm_intvty_p50"}}) == "e2e_norm_intvty_p50"


def test_a_point_that_lacks_one_of_its_axes_is_left_out_and_not_drawn_at_zero():
    axes = sweep_plot.axes_for("e2e_norm_intvty_p50", 1.0)
    points = [
        {"conc": 8, "total_token_throughput": 25984.8},
        {"conc": 4, "total_token_throughput": 20000.0, "e2e_norm_intvty_p50": 500.0},
    ]
    assert sweep_plot.arm_series(points, 1.0, axes) == ([pytest.approx(500.0)], [pytest.approx(20000.0)], [4.0])
    axes = sweep_plot.axes_for("output_throughput", 2.0)
    points = [
        {"conc": 4, "output_throughput": 800.0}, {"conc": 2, "output_throughput": 300.0},
        {"conc": 0, "output_throughput": 1000.0}, {"conc": 1, "output_throughput": None},
        {"conc": 8, "output_throughput": -1},
    ]  # fmt: skip
    assert sweep_plot.arm_series(points, 2.0, axes) == ([150.0, 200.0], [150.0, 400.0], [2.0, 4.0])
    assert sweep_plot.arm_series([{"conc": 0, "output_throughput": 0}], 1.0, axes) == ([], [], [])


# -- an arm's points follow the ladder -------------------------------------------------------------------------------

# A sweep whose baseline has no point at 4, and whose optimized arm reads a lower interactivity at 4 than at 8.
BASELINE = {8: (72.87, 47001.8), 14: (59.93, 72138.7), 28: (39.36, 153283.4)}
OPTIMIZED = {4: (75.09, 25519.5), 8: (76.30, 47001.8), 14: (61.68, 71828.6), 28: (42.28, 157345.0)}


def _arm(rows):
    return {
        "points": [{"conc": c, "e2e_norm_intvty_p50": x, "total_token_throughput": y} for c, (x, y) in rows.items()]
    }


def _summary(baseline=BASELINE, optimized=OPTIMIZED):
    return {"benchmark_mode": "agentx", "summary": {"metric": "e2e_norm_intvty_p50"},
            "baseline": _arm(baseline), "optimized": _arm(optimized)}  # fmt: skip


def test_an_arm_s_points_are_in_the_order_of_their_concurrencies_even_where_interactivity_is_not():
    axes = sweep_plot.axes_for("e2e_norm_intvty_p50", 8.0)
    xs, _, concs = sweep_plot.arm_series(_summary()["optimized"]["points"], 8.0, axes)
    assert concs == [4.0, 8.0, 14.0, 28.0]
    # 4 reads a lower interactivity than 8: sorted by x it would have come second
    assert xs == [pytest.approx(x) for x in (75.09, 76.30, 61.68, 42.28)]


def test_the_drawn_line_joins_the_points_in_the_order_of_their_concurrencies(tmp_path, monkeypatch):
    calls = fake_matplotlib(monkeypatch)
    out = tmp_path / "reports" / "curve.png"
    assert (
        render(_summary(), out, Options(model_label="org/my-model", gpu_label="testcard", tp=8, isl=1024, osl=1024))
        == out
    )
    assert out.read_bytes() == b"fake-png" and calls["backend"] == "Agg" and calls["closed"]
    lines = {
        kwargs["label"]: args[0] for args, kwargs in calls["plots"] if kwargs.get("label") in ("baseline", "optimized")
    }
    assert lines["optimized"] == [pytest.approx(OPTIMIZED[c][0]) for c in (4, 8, 14, 28)]
    assert lines["baseline"] == [pytest.approx(BASELINE[c][0]) for c in (8, 14, 28)]
    assert sorted(text for (text, *_), _ in calls["annotations"]) == sorted(
        [f"c={c} {y / 8:.0f}" for c, (_, y) in BASELINE.items()]
        + [f"c={c} {y / 8:.0f}" for c, (_, y) in OPTIMIZED.items()]
    )
    assert ("x", "P50 Interactivity  (tok/s/user)") in calls["labels"]
    # a replay names no sequence lengths
    assert calls["titles"] == ["Concurrency Sweep — Throughput vs Interactivity\norg/my-model | testcard | Agentic"]


def test_a_concurrency_only_one_arm_measured_is_drawn_hollow_and_the_legend_says_so(tmp_path, monkeypatch):
    calls = fake_matplotlib(monkeypatch)
    render(_summary(), tmp_path / "curve.png", Options(tp=8))
    hollow = [(args, kwargs) for args, kwargs in calls["plots"] if "markerfacecolor" in kwargs and args[0]]
    assert [args[0] for args, _ in hollow] == [[pytest.approx(75.09)]]
    assert [args[1] for args, _ in hollow] == [[pytest.approx(25519.5 / 8)]]
    assert any("one arm only" in str(kwargs.get("label", "")) for _, kwargs in calls["plots"])

    calls = fake_matplotlib(monkeypatch)
    render(_summary(optimized={c: OPTIMIZED[c] for c in BASELINE}), tmp_path / "curve.png", Options(tp=8))
    assert not any("markerfacecolor" in kwargs for _, kwargs in calls["plots"])
    assert sweep_plot.unpaired([4.0, 8.0], []) == [False, False]
    assert sweep_plot.unpaired([4.0, 8.0], [8.0]) == [True, False]


def test_the_title_names_the_model_the_card_and_a_fixed_workload_s_lengths():
    assert sweep_plot.title(Options("m", "card", 1, 1024, 512), agentic=False).endswith("m | card | ISL=1024 OSL=512")
    assert sweep_plot.title(Options(), agentic=False).endswith("\nModel")


# -- what is drawn, and what is not ----------------------------------------------------------------------------------


def test_nothing_is_drawn_of_a_sweep_with_no_point(tmp_path, monkeypatch):
    fake_matplotlib(monkeypatch)
    out = tmp_path / "curve.png"
    assert render({"baseline": {"points": []}, "optimized": {"points": []}}, out, Options(tp=1)) is None
    assert not out.exists()


def test_nothing_is_drawn_without_matplotlib(tmp_path, monkeypatch):
    real = builtins.__import__

    def no_matplotlib(name, *args, **kwargs):
        if name == "matplotlib":
            raise ImportError("no module named matplotlib")
        return real(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "matplotlib", raising=False)
    monkeypatch.setattr(builtins, "__import__", no_matplotlib)
    summary = {"baseline": {"points": [{"conc": 4, "output_throughput": 400.0}]}, "optimized": {"points": []}}
    assert render(summary, tmp_path / "curve.png", Options(tp=1)) is None


def test_with_matplotlib_the_curve_is_a_png(tmp_path):
    pytest.importorskip("matplotlib")
    summary = {
        "baseline": {"points": [{"conc": 16, "output_throughput": 1600.0}, {"conc": 4, "output_throughput": 600.0}]},
        "optimized": {"points": [{"conc": 16, "output_throughput": 2000.0}, {"conc": 4, "output_throughput": 750.0}]},
    }
    out = tmp_path / "plots" / "curve.png"
    assert render(summary, out, Options(model_label="org/my-model", gpu_label="testcard", tp=8)) == out
    assert out.read_bytes()[:4] == b"\x89PNG"
