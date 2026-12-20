# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""--opt-objective: another metric in place of the pack's, named the way a person names it (arbor/objective.py)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from arbor import objective
from arbor.pack import load_campaign

ROOT = Path(__file__).resolve().parents[2]


def test_a_name_or_a_key_with_its_direction_resolves():
    # A name is the host's end-to-end axis; the decode-only one is its key as written, or its own name.
    assert objective.resolve("P50 interactivity") == ("e2e_norm_intvty_p50", "max", "tok/s/user")
    assert objective.resolve("p90-interactivity") == ("e2e_norm_intvty_p90", "max", "tok/s/user")
    e2e = ("e2e_norm_intvty_p50", "max", "tok/s/user")
    assert objective.resolve("e2e_norm_intvty_p50:max") == objective.resolve("e2e_norm_intvty_p50") == e2e
    tpot = ("p50_interactivity", "max", "tok/s/user")
    assert objective.resolve("p50_interactivity") == objective.resolve("P50 TPOT interactivity") == tpot
    assert objective.resolve("total throughput") == ("total_throughput", "max", "tok/s/GPU")
    assert objective.resolve("tput") == objective.resolve("Total_Throughput_Per_GPU") == \
        ("total_throughput", "max", "tok/s/GPU")
    assert objective.resolve("tpot_p50:min") == ("tpot_p50", "min", "")
    assert objective.resolve("total_token_throughput") == ("total_token_throughput", "max", "tok/s/GPU")
    assert objective.resolve("ttft p90 (min)") == ("ttft_p90", "min", "")
    for bad in ("interactivity", "fastest", "tpot_p50"):
        with pytest.raises(ValueError, match="not a metric Arbor knows"):
            objective.resolve(bad)


def test_the_pack_metric_is_replaced_and_its_second_metric_changes_places():
    pack = {"kind": "maximize_perf", "metric": "total_throughput", "direction": "max", "unit": "tok/s/GPU",
            "measurement": {"threshold_rel": 1.01, "secondary_metric": "e2e_norm_intvty_p50",
                            "secondary_direction": "max"}}
    out = objective.apply(pack, "P50 interactivity")
    assert (out["metric"], out["direction"], out["unit"]) == ("e2e_norm_intvty_p50", "max", "tok/s/user")
    assert out["measurement"]["secondary_metric"] == "total_throughput"
    assert out["opt_objective"] == {"asked": "P50 interactivity", "pack_metric": "total_throughput",
                                    "pack_direction": "max"}
    assert pack["metric"] == "total_throughput"                          # the pack's own is untouched
    assert objective.apply(pack, "p90 interactivity")["measurement"]["secondary_metric"] == "e2e_norm_intvty_p50"


def _config(tmp_path, **extra):
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps({"pack": "agentx", "session_root": str(tmp_path / "s"), **extra}))
    return path


def test_every_load_takes_the_flag_or_the_config(tmp_path, monkeypatch):
    monkeypatch.delenv(objective.ENV, raising=False)
    assert load_campaign(_config(tmp_path), ROOT).pack.objective["metric"] == "total_throughput"
    c = load_campaign(_config(tmp_path, opt_objective="P50 interactivity"), ROOT)
    assert c.pack.objective["metric"] == "e2e_norm_intvty_p50" and c.objective_error == ""
    monkeypatch.setenv(objective.ENV, "output throughput")                 # the flag wins over the config
    assert load_campaign(_config(tmp_path, opt_objective="P50 interactivity"), ROOT).pack.objective["metric"] == \
        "output_throughput"
    monkeypatch.setenv(objective.ENV, "fastest")
    assert "not a metric Arbor knows" in load_campaign(_config(tmp_path), ROOT).objective_error


def test_the_parser_hands_the_flag_to_every_load(monkeypatch):
    from arbor import driver
    monkeypatch.setenv(objective.ENV, "")              # registered, so the value the parser sets goes at teardown
    args = driver._parse(["--config", "c.json", "--opt-objective", "P50 interactivity"])
    assert args.opt_objective == "P50 interactivity"
    import os
    assert os.environ[objective.ENV] == "P50 interactivity"


def test_the_session_records_its_objective_and_refuses_another(tmp_path, monkeypatch):
    monkeypatch.delenv(objective.ENV, raising=False)
    session = tmp_path / "s"
    asked = load_campaign(_config(tmp_path, opt_objective="P50 interactivity"), ROOT)
    assert objective.problem(asked, session) is None
    doc = objective.record(asked, session)
    assert doc == {"metric": "e2e_norm_intvty_p50", "direction": "max", "unit": "tok/s/user", "secondary_metric": None,
                   "threshold_rel": 1.01, "guards": [], "source": "opt_objective", "asked": "P50 interactivity",
                   "pack_metric": "total_throughput"}
    assert objective.problem(asked, session) is None                        # a resume with the same
    plain = load_campaign(_config(tmp_path), ROOT)
    why = objective.problem(plain, session)
    assert "optimizes e2e_norm_intvty_p50 (max), not total_throughput" in why
    assert '--opt-objective "P50 interactivity"' in why
    broken = SimpleNamespace(objective_error="opt_objective 'x' is not a metric Arbor knows")
    assert objective.problem(broken, None) == broken.objective_error


def test_a_host_bench_reads_an_interactivity_from_the_clients_latency(tmp_path):
    from arbor.policy import claude_loop
    place = claude_loop._BenchPlace(8000, tmp_path, "/x/bench.json")
    text = claude_loop._host_bench_steps("client --port {port} --out {out}", place,
                                         claude_loop._BenchMetric("p50_interactivity", 1))
    assert "Read `p50_interactivity`" in text and "1000 / the median TPOT in ms" in text
    plain = claude_loop._host_bench_steps("client --port {port} --out {out}", place,
                                          claude_loop._BenchMetric("total_throughput", 1))
    assert "TPOT" not in plain
    host = claude_loop._host_bench_steps("client --port {port} --out {out}", place,
                                         claude_loop._BenchMetric("e2e_norm_intvty_p50", 1))
    assert "end-to-end latency in s / output tokens" in host and "`e2e_norm_intvty` p50" in host


def test_the_agentx_bench_writes_the_hosts_axis_when_the_aggregate_has_it(tmp_path):
    """MB reads request_metrics.latency.e2e_norm_intvty.{p50,p90} from the harness's aggregate as is; so does the
    bench. The ITL-based intvty block beside it is another metric and is not taken."""
    import subprocess
    import sys
    script = (ROOT / "packs" / "agentx" / "validator" / "bench_agentx.sh").read_text()
    block = script.split("<<'PYEOF'\n", 1)[1].split("\nPYEOF", 1)[0]
    agg = {"request_metrics": {"throughput": {"per_gpu": {"total_tput_tps": 13000.0, "output_tput_tps": 90.0}},
                               "latency": {"intvty": {"p50": 99.0, "p90": 98.0},
                                           "e2e_norm_intvty": {"p50": 31.2, "p90": 24.5, "mean": 30.0}}},
           "num_requests_successful": 10, "num_requests_total": 10}
    for name, doc in (("new", agg), ("old", {**agg, "request_metrics": {"throughput": agg["request_metrics"]["throughput"]}})):
        (tmp_path / f"{name}.json").write_text(json.dumps(doc))
        subprocess.run([sys.executable, "-c", block, str(tmp_path / f"{name}.json"), str(tmp_path / f"{name}.out")],
                       check=True, capture_output=True)
    new = json.loads((tmp_path / "new.out").read_text())
    assert (new["e2e_norm_intvty_p50"], new["e2e_norm_intvty_p90"], new["total_throughput"]) == (31.2, 24.5, 13000.0)
    assert "p50_interactivity" not in new
    assert "e2e_norm_intvty_p50" not in json.loads((tmp_path / "old.out").read_text())


HOST_RULE = {"metric": "P50 interactivity", "bar_pct": 3.0,
             "guards": [{"metric": "e2e_norm_intvty_p90", "band_pct": 5.0},
                        {"metric": "output_throughput", "band_pct": 5.0},
                        {"metric": "request_error_rate", "max_pct": 10.0}]}


def test_the_structured_form_carries_the_hosts_bar_and_guards():
    pack = {"kind": "maximize_perf", "metric": "total_throughput", "direction": "max",
            "measurement": {"threshold_rel": 1.01, "secondary_metric": "p90_interactivity",
                            "secondary_noise_band_pct": 2.0}}
    out = objective.apply(pack, HOST_RULE)
    meas = out["measurement"]
    assert (out["metric"], out["direction"], meas["threshold_rel"]) == ("e2e_norm_intvty_p50", "max", 1.03)
    assert meas["guards"] == [{"metric": "e2e_norm_intvty_p90", "direction": "max", "band_pct": 5.0},
                              {"metric": "output_throughput", "direction": "max", "band_pct": 5.0},
                              {"metric": "request_error_rate", "max_pct": 10.0}]
    assert "secondary_metric" not in meas and "secondary_noise_band_pct" not in meas    # the guards replace it
    assert objective.apply(pack, {"metric": "total_token_throughput"})["measurement"]["threshold_rel"] == 1.01


def test_a_structured_form_arbor_cannot_read_is_refused_saying_why(tmp_path, monkeypatch):
    for bad, why in (({"bar_pct": 3}, "metric is missing"),
                     ({"metric": "P50 interactivity", "bar": 3}, "unknown key"),
                     ({"metric": "P50 interactivity", "bar_pct": -1}, "0 or more"),
                     ({"metric": "P50 interactivity", "guards": {"metric": "x"}}, "not a list"),
                     ({"metric": "P50 interactivity", "guards": [{"metric": "output_throughput"}]}, "one of them"),
                     ({"metric": "P50 interactivity", "guards": [{"metric": "fastest", "band_pct": 1}]},
                      "not a metric Arbor knows")):
        with pytest.raises(ValueError, match=why):
            objective.structured(bad)
    monkeypatch.delenv(objective.ENV, raising=False)
    c = load_campaign(_config(tmp_path, opt_objective={"metric": "fastest"}), ROOT)
    assert "not a metric Arbor knows" in c.objective_error


def test_the_session_records_the_structured_form_and_the_program_names_the_guards(tmp_path, monkeypatch):
    from arbor.pack import render_program
    from arbor.state import CampaignState
    monkeypatch.delenv(objective.ENV, raising=False)
    c = load_campaign(_config(tmp_path, opt_objective=HOST_RULE), ROOT)
    doc = objective.record(c, tmp_path / "s")
    assert (doc["metric"], doc["threshold_rel"], len(doc["guards"]), doc["asked"]) == \
        ("e2e_norm_intvty_p50", 1.03, 3, HOST_RULE)
    text = render_program(c, CampaignState.from_campaign(c), ROOT)
    assert "Guards: e2e_norm_intvty_p90 within 5 % of the kept tree" in text and "at most 10 %" in text
    plain = load_campaign(_config(tmp_path), ROOT)
    assert "the config's opt_objective" in objective.problem(plain, tmp_path / "s")
