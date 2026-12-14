# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The watts of a measured round: the recorder's switch, and what ``bench.json`` and a report carry of its summary.

No GPU is here: every figure is a stand-in for what a round's report would hold.
"""

from __future__ import annotations

import json

import pytest

from hyperloom.frontdoor import agentx, bench, deliver
from hyperloom.power import gpu_power_settings, watts


def summary(**changes) -> dict:
    """A round's power summary as the suite's report holds one: two cards at 400 W and 380 W over a window."""
    held = {
        "serving_gpus": [0, 1], "energy_gpus": [0, 1], "unread_gpus": [],
        "total_gpu_energy_j": 39000.0, "avg_power_w": 390.0, "p75_power_w": 400.0, "p90_power_w": 410.0,
        "avg_total_gpu_power_w": 780.0, "p75_total_gpu_power_w": 800.0, "p90_total_gpu_power_w": 820.0,
        "joules_per_input_token": 0.01, "joules_per_output_token": 0.39, "joules_per_total_token": 0.0098,
        "joules_per_successful_query": 975.0, "node_energy_j": None, "cpu_energy_j": None,
        "per_gpu_avg_power_w": {"0": 400.0, "1": 380.0}, "accumulator_relative_error": 0.002,
        "power_throttle_fraction_max": 0.05, "power_valid": 1, "reasons": [], "warnings": [],
    }  # fmt: skip
    held.update(changes)
    return held


def fixed_report(power: dict | None = None) -> dict:
    figures = {
        "output_throughput": 2000.0, "total_token_throughput": 4000.0, "request_throughput": 2.0, "ttft_mean_ms": 400.0,
        "ttft_p50_ms": 380.0, "ttft_p90_ms": 600.0, "tpot_mean_ms": 9.0, "tpot_p50_ms": 8.0, "tpot_p90_ms": 10.0,
        "e2el_mean_ms": 9000.0, "completed_requests": 40, "requested_requests": 40, "failed_requests": 0,
        "duration_seconds": 50.0,
    }  # fmt: skip
    return {"schema": "inference-suite-report/4", "run_status": "completed", "failed_step": None, "fixed": figures,
            "power": power}  # fmt: skip


# -- the recorder's switch -----------------------------------------------------------------------------------------------


def test_the_sampler_is_off_by_1x_s_rule_when_the_variable_says_so_or_there_is_no_amd_smi(monkeypatch):
    monkeypatch.setattr(gpu_power_settings.shutil, "which", lambda name: "/usr/bin/amd-smi")
    monkeypatch.delenv(gpu_power_settings.GPU_POWER_SAMPLING_ENV, raising=False)
    assert watts.unavailable() == ""
    monkeypatch.setenv(gpu_power_settings.GPU_POWER_SAMPLING_ENV, "0")
    assert "turns the GPU power sampler off" in watts.unavailable()
    monkeypatch.delenv(gpu_power_settings.GPU_POWER_SAMPLING_ENV)
    monkeypatch.setattr(gpu_power_settings.shutil, "which", lambda name: None)
    assert "amd-smi is not on PATH" in watts.unavailable()


def test_a_round_s_telemetry_is_on_unless_the_host_cannot_be_sampled():
    written = {"gpu": {"enabled": False, "interval_sec": 2.0}, "kv": {"enabled": True}}
    assert watts.telemetry(written, "") == {"gpu": {"enabled": True, "interval_sec": 2.0}, "kv": {"enabled": True}}
    assert watts.telemetry(written, "no amd-smi")["gpu"] == {"enabled": False, "interval_sec": 2.0}
    assert written["gpu"]["enabled"] is False, "the section given is not changed"
    assert watts.telemetry(None, "") == {"gpu": {"enabled": True, "interval_sec": 1.0}, "kv": {"enabled": False}}


# -- what bench.json carries ---------------------------------------------------------------------------------------------


def test_a_valid_summary_gives_the_watts_under_their_names():
    got = watts.figures(fixed_report(summary()))
    assert got["power_valid"] == 1 and "power_unmeasured" not in got
    # The server's cards together, one card on average, and each card by its own index.
    assert (got["gpu_power_total_w"], got["gpu_power_avg_w"]) == (780.0, 390.0)
    assert got["gpu_power_by_gpu_w"] == {"0": 400.0, "1": 380.0}
    assert (got["gpu_power_gpu0_w"], got["gpu_power_gpu1_w"]) == (400.0, 380.0)
    assert (got["gpu_energy_j"], got["joules_per_output_token"]) == (39000.0, 0.39)
    assert got["output_tokens_per_joule"] == pytest.approx(1 / 0.39)
    assert got["power_throttle_fraction_max"] == 0.05
    for name, value in got.items():
        if name != "gpu_power_by_gpu_w":
            assert isinstance(value, (int, float)), name  # numbers a reader can take by name


@pytest.mark.parametrize(
    "report,off,said",
    [
        (fixed_report(summary()), "amd-smi is not on PATH", "amd-smi is not on PATH"),
        (fixed_report(None), "", "holds no power summary"),
        ({}, "", "holds no power summary"),
        (None, "", "holds no power summary"),
        (fixed_report(summary(power_valid=0, avg_total_gpu_power_w=None, reasons=["aborted", "count_mismatch"])), "",
         "not valid: aborted, count_mismatch"),
        (fixed_report(summary(power_valid=0, reasons=[])), "", "the recorder's energy is not valid"),
        (fixed_report(summary(avg_total_gpu_power_w=None)), "", "holds no total"),
    ],
)  # fmt: skip
def test_a_round_whose_power_was_not_measured_gives_no_watts_and_says_why(report, off, said):
    got = watts.figures(report, off)
    assert got["power_valid"] == 0 and said in got["power_unmeasured"]
    assert set(got) == {"power_valid", "power_unmeasured"}, "nothing stands in for a figure that was not measured"


def test_a_summary_with_a_card_unread_gives_the_total_and_no_card_of_its_own():
    got = watts.figures(fixed_report(summary(per_gpu_avg_power_w=None, joules_per_output_token=None)))
    assert got["power_valid"] == 1 and got["gpu_power_total_w"] == 780.0
    assert "gpu_power_by_gpu_w" not in got and "gpu_power_gpu0_w" not in got
    assert "joules_per_output_token" not in got and "output_tokens_per_joule" not in got


# -- one measurement, through the bench's command ------------------------------------------------------------------------


@pytest.fixture
def round_config(tmp_path):
    config = {
        "schema": "inference-suite-config/1", "server": {"port": 8888, "gpus": [0, 1], "env": {"inherit": []}},
        "telemetry": {"gpu": {"enabled": True, "interval_sec": 1.0}, "kv": {"enabled": False}},
    }  # fmt: skip
    path = tmp_path / "suite_round.yaml"
    path.write_text(json.dumps(config))
    return path


def _round(monkeypatch, report, seen):
    def run_round(config, run_dir, log, environ):
        seen["config"] = json.loads(config.read_text())
        run_dir.mkdir()
        if report is not None:
            (run_dir / "report.json").write_text(json.dumps(report))
        return 0 if report is not None else 1

    monkeypatch.setattr(bench, "run_round", run_round)


def test_a_measured_round_records_its_cards_power_and_bench_json_holds_the_watts(tmp_path, round_config, monkeypatch):
    seen: dict = {}
    _round(monkeypatch, fixed_report(summary()), seen)
    monkeypatch.setattr(watts, "unavailable", lambda: "")
    measured = bench.measure(round_config, 9001, tmp_path / "out", {})
    assert seen["config"]["telemetry"]["gpu"] == {"enabled": True, "interval_sec": 1.0}
    assert measured["status"] == "ok" and measured["output_throughput_total"] == 2000.0
    assert (measured["power_valid"], measured["gpu_power_total_w"], measured["gpu_power_gpu1_w"]) == (1, 780.0, 380.0)
    assert json.loads((tmp_path / "out" / "bench.json").read_text()) == measured
    # The engine is given the same keys to read as before: a round with no watts is still a measurement.
    assert set(bench.component(round_config)["bench_read"]["keys"]) == set(bench.READ_KEYS)


def test_on_a_host_that_cannot_be_sampled_the_recorder_is_off_and_the_round_still_measures(
    tmp_path, round_config, monkeypatch
):
    seen: dict = {}
    _round(monkeypatch, fixed_report(None), seen)
    monkeypatch.setattr(
        watts, "unavailable", lambda: "amd-smi is not on PATH, so the GPU power sampler has nothing to read"
    )
    measured = bench.measure(round_config, 9001, tmp_path / "out", {})
    assert seen["config"]["telemetry"]["gpu"]["enabled"] is False
    assert json.loads(round_config.read_text())["telemetry"]["gpu"]["enabled"] is True, (
        "the session's own stays as written"
    )
    assert measured["status"] == "ok" and measured["output_throughput"] == 1000.0
    assert measured["power_valid"] == 0 and "amd-smi is not on PATH" in measured["power_unmeasured"]
    assert "gpu_power_total_w" not in measured


def test_a_round_that_failed_says_nothing_of_power(tmp_path, round_config, monkeypatch):
    _round(monkeypatch, None, {})
    monkeypatch.setattr(watts, "unavailable", lambda: "")
    measured = bench.measure(round_config, 9001, tmp_path / "out", {})
    assert measured["status"].startswith("failed: ") and "power_valid" not in measured


def test_an_agentx_round_carries_the_watts_the_same_way(tmp_path, round_config, monkeypatch):
    held = {
        "counts": {"records_total": 110, "successful": 100, "error_dropped": 2, "warmup_dropped": 8, "dropped_total": 10,
                   "error_osl_exported": 0, "context_overflow": 0, "input_tokens": 9000000, "output_tokens": 400000},
        "stopped_by_threshold": False, "fast_mode": False,
        "throughput": {"request_throughput": 0.5, "output_tokens_per_second": 400.0, "input_tokens_per_second": 9000.0,
                       "total_tokens_per_second": 9400.0, "duration_seconds": 3600.0},
        "latency_seconds": {"ttft_mean": 2.0, "ttft_p50": 1.5, "ttft_p90": 4.0, "ttft_p99": 9.0, "tpot_mean": 0.025,
                            "tpot_p50": 0.02, "tpot_p90": 0.04, "tpot_p99": 0.08, "e2el_mean": 30.0, "e2el_p50": 20.0,
                            "e2el_p90": 70.0, "e2el_p99": 150.0},
        "e2e_norm_intvty": {"p50": 30.0, "p90": 12.0}, "dataset_cache_hit": True,
    }  # fmt: skip
    report = {"schema": "inference-suite-report/4", "run_status": "completed", "failed_step": None, "agentx": held,
              "power": summary()}  # fmt: skip
    config = json.loads(round_config.read_text())
    config["workload"] = {"kind": agentx.AGENTX}
    round_config.write_text(json.dumps(config))
    _round(monkeypatch, report, {})
    monkeypatch.setattr(watts, "unavailable", lambda: "")
    measured = bench.measure(round_config, 9001, tmp_path / "out", {})
    assert measured["status"] == "ok" and measured["workload"] == agentx.AGENTX
    assert (measured["power_valid"], measured["gpu_power_total_w"]) == (1, 780.0)


# -- the reports ---------------------------------------------------------------------------------------------------------


def _rounds(folder, *documents):
    """A measurement's rounds as the front door leaves them in one of the engine session's folders."""
    for number, document in enumerate(documents, 1):
        out = folder / "host_bench" / f"round_{number}"
        out.mkdir(parents=True)
        (out / "bench.json").write_text(json.dumps(document))


def _measured(total: float, power: dict | None, cards: int = 2) -> dict:
    document = bench.result(fixed_report(), 0, cards)
    document.update(output_throughput=total / cards, output_throughput_total=total)
    document.update(watts.figures(fixed_report(power)))
    return document


def test_a_reading_s_power_is_the_mean_of_its_rounds_and_none_without_watts():
    bench_ = {"gpu_power_total_w": 760.0, "gpu_power_avg_w": 380.0, "gpu_power_by_gpu_w": {"0": 390.0, "1": 370.0},
              "gpu_energy_j": 38000.0, "output_tokens_per_joule": 2.6, "power_throttle_fraction_max": 0.0,
              "power_valid": 1.0}  # fmt: skip
    got = watts.of_reading(bench_)
    assert (got["gpu_power_total_w"], got["gpu_power_avg_w"], got["power_valid"]) == (760.0, 380.0, 1)
    assert got["gpu_power_by_gpu_w"] == {"0": 390.0, "1": 370.0}
    # One of two rounds had no valid power: the watts are the other's, and the reading says not every round was.
    assert watts.of_reading({**bench_, "power_valid": 0.5})["power_valid"] == 0
    assert watts.of_reading({"power_valid": 0, "power_unmeasured": "no amd-smi"}) is None
    assert watts.of_reading({}) is None


def test_the_reports_show_the_watts_beside_the_throughput_at_both_ends(tmp_path):
    from test_frontdoor_deliver import finished_session

    session_dir = finished_session(tmp_path)
    engine = session_dir / "engine"
    _rounds(engine / "root_baseline", _measured(2000.0, summary()))
    _rounds(engine / "iter_5", _measured(2400.0, summary(avg_total_gpu_power_w=800.0, avg_power_w=400.0,
                                                         per_gpu_avg_power_w={"0": 410.0, "1": 390.0})))  # fmt: skip
    deliver.write(session_dir)
    final = json.loads((session_dir / "reports" / "final.json").read_text())
    power = final["power"]
    assert power["baseline"]["gpu_power_total_w"] == 780.0 and power["final"]["gpu_power_total_w"] == 800.0
    assert power["final"]["gpu_power_by_gpu_w"] == {"0": 410.0, "1": 390.0}
    assert power["baseline"]["output_throughput_per_watt"] == pytest.approx(2000.0 / 780.0, abs=1e-4)
    assert power["final"]["output_throughput_per_watt"] == pytest.approx(3.0)
    assert power["output_throughput_per_watt_gain_pct"] == pytest.approx((3.0 / (2000.0 / 780.0) - 1) * 100, abs=0.01)
    outcome = json.loads((session_dir / "session_breakdown.json").read_text())["outcome"]
    assert outcome["baseline"]["power"]["gpu_power_total_w"] == 780.0 and outcome["final"]["power"]["power_valid"] == 1
    page = (session_dir / "reports" / "final.md").read_text()
    assert (
        "## Power" in page and "| Baseline | 780.0 | 2.564 |" in page and "| The kept launch | 800.0 | 3.000 |" in page
    )
    assert "tokens for each joule" in page


def test_a_session_whose_rounds_recorded_no_power_says_nothing_of_it(tmp_path):
    from test_frontdoor_deliver import finished_session

    session_dir = finished_session(tmp_path)
    _rounds(session_dir / "engine" / "root_baseline", _measured(2000.0, None))
    deliver.write(session_dir)
    final = json.loads((session_dir / "reports" / "final.json").read_text())
    assert "power" not in final and "## Power" not in (session_dir / "reports" / "final.md").read_text()
    outcome = json.loads((session_dir / "session_breakdown.json").read_text())["outcome"]
    assert outcome["baseline"]["power"] is None and outcome["final"]["power"] is None


# -- a session's start ---------------------------------------------------------------------------------------------------


def test_a_session_s_rounds_are_set_to_record_power_and_its_start_says_once_when_none_can(
    tmp_path, served, environ, monkeypatch, capfd
):
    from frontdoor_run import argv
    from hyperloom.frontdoor import optimize

    cache = tmp_path / "workspace" / "runtime" / "tool-cache"
    cache.mkdir(parents=True)
    (cache / "staging_manifest.json").write_text("{}")
    monkeypatch.delenv(bench.ENV_BENCH)
    monkeypatch.setattr(
        watts, "unavailable", lambda: "amd-smi is not on PATH, so the GPU power sampler has nothing to read"
    )
    session_dir = tmp_path / "workspace" / "one"
    assert optimize.main(argv(served, "--session-dir", str(session_dir))) == 0
    said = capfd.readouterr().out
    assert said.count("the rounds' GPU power is not measured: amd-smi is not on PATH") == 1
    # The session's round config asks for the recorder; each measurement turns it off where it cannot run.
    assert json.loads((session_dir / "suite_round.yaml").read_text())["telemetry"]["gpu"]["enabled"] is True

    monkeypatch.setattr(watts, "unavailable", lambda: "")
    other = tmp_path / "workspace" / "two"
    assert optimize.main(argv(served, "--session-dir", str(other))) == 0
    assert "GPU power is not measured" not in capfd.readouterr().out
