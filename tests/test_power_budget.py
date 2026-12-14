# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A campaign's power budgets, ``--max-power-w`` and ``--max-per-gpu-power-w``: the flags, what refuses a start,
what the engine is told, what a resume does, and a baseline that does not hold the budget.

No GPU is here: every card, every watt and the engine are stand-ins.
"""

from __future__ import annotations

import json
import os
import subprocess

import pytest

from frontdoor_run import argv as _argv
from frontdoor_run import the_engine
from hyperloom.frontdoor import Refused, agentx, bench, config, deliver, engine, flags, launch, optimize, session, tree
from hyperloom.frontdoor.card import Card
from hyperloom.power import budget, watts
from test_power_watts import _measured, _rounds, summary

CARD = Card(label="testcard", gfx="gfx950", memory_mib=1000, count=8)
PACK = """
name: serving
objective:
  kind: maximize_perf
  metric: output_throughput
  direction: max
  measurement:
    threshold_rel: 1.005
    secondary_metric: p90_interactivity
    secondary_direction: max
    secondary_noise_band_pct: 1.5
"""
SECOND = {"metric": "p90_interactivity", "direction": "max", "band_pct": 1.5}


def cap(metric: str, limit: float) -> dict:
    return {"metric": metric, "direction": "min", "max_pct": limit, "unit": "W"}


# -- the budgets themselves ----------------------------------------------------------------------------------------------


def test_a_campaign_s_record_gives_its_budgets_and_none_is_no_budget():
    assert not budget.of({}) and not budget.of(None) and not budget.of({"max_power_w": None})
    held = budget.of({"max_power_w": 2800, "max_per_gpu_power_w": {"4": 700, "5": 650.0, "6": "many"}})
    assert held and held.total_w == 2800.0 and held.per_gpu_w == {"4": 700.0, "5": 650.0}
    assert held.document() == {"max_power_w": 2800.0, "max_per_gpu_power_w": {"4": 700.0, "5": 650.0}}
    assert bool(budget.of({"max_per_gpu_power_w": {"0": 700}})), "the cards' limits alone are a budget"


def test_the_cards_limits_may_not_add_up_to_more_than_the_total():
    assert budget.over_the_total(budget.Budget(2800.0, {"4": 700.0, "5": 650.0})) == ""
    assert budget.over_the_total(budget.Budget(None, {"4": 700.0})) == "" == budget.over_the_total(budget.Budget(900.0))
    said = budget.over_the_total(budget.Budget(1300.0, {"4": 700.0, "5": 650.0}))
    assert said == "the --max-per-gpu-power-w limits add up to 1350 W, more than --max-power-w 1300 W"


@pytest.mark.parametrize(
    ("by_gpu", "held", "why"),
    [
        ({"0": 400.0, "1": 380.0}, budget.Budget(800.0), ""),
        ({"0": 400.0, "1": 380.0}, budget.Budget(700.0), budget.TOTAL_OVER),
        ({"0": 400.0, "1": 380.0}, budget.Budget(900.0, {"1": 350.0}), budget.CARD_OVER),
        ({"0": 400.0, "1": 380.0}, budget.Budget(None, {"0": 450.0}), ""),
        # A card with a limit that did not serve this round is not judged on it.
        ({"0": 400.0}, budget.Budget(None, {"7": 100.0}), ""),
        (None, budget.Budget(800.0), budget.UNMEASURED),
        ({}, budget.Budget(800.0), budget.UNMEASURED),
        ({"0": 400.0, "1": None}, budget.Budget(2000.0), budget.UNMEASURED),
        ({"0": 400.0, "1": 0.0}, budget.Budget(2000.0), budget.UNMEASURED),
        ({"0": 4000.0}, budget.Budget(), ""),
    ],
)
def test_a_measurement_is_held_to_the_budgets_as_1x_holds_it(by_gpu, held, why):
    assert budget.veto(by_gpu, held) == why
    assert bool(budget.said(by_gpu, held)) == bool(why)


def test_what_a_measurement_over_a_budget_drew_is_said_against_what():
    assert budget.said({"0": 400.0, "1": 380.0}, budget.Budget(700.0)) == "780 W against 700 W"
    assert (
        budget.said({"0": 400.0, "1": 380.0}, budget.Budget(900.0, {"1": 350.0}))
        == "GPU 1 drew 380 W against its 350 W"
    )
    assert "was not measured" in budget.said(None, budget.Budget(700.0))


def test_the_budgets_are_caps_of_the_engine_s_objective_on_the_serving_cards_figures():
    held = budget.Budget(2800.0, {"4": 700.0, "9": 650.0})
    assert budget.guards(held, (4, 5)) == [cap("gpu_power_total_w", 2800.0), cap("gpu_power_gpu4_w", 700.0)]
    assert budget.guards(budget.Budget(None, {"5": 650.0}), (4, 5)) == [cap("gpu_power_gpu5_w", 650.0)]
    assert budget.read_keys((4, 5)) == ["gpu_power_total_w", "gpu_power_gpu4_w", "gpu_power_gpu5_w"]


def test_a_budget_is_refused_where_no_round_s_power_can_be_measured(monkeypatch):
    monkeypatch.setattr(watts, "unavailable", lambda: "amd-smi is not on PATH")
    assert budget.unmeasurable(budget.Budget()) == ""
    assert budget.unmeasurable(budget.Budget(700.0)) == (
        "--max-power-w / --max-per-gpu-power-w cannot be measured: amd-smi is not on PATH"
    )
    monkeypatch.setattr(watts, "unavailable", lambda: "")
    assert budget.unmeasurable(budget.Budget(700.0)) == ""
    assert "the engine's own bench reports no power" in budget.unmeasurable(budget.Budget(700.0), by_suite=False)


def test_the_cards_a_budget_is_held_to_are_the_ones_the_server_runs_on(machine_settings):
    machine_settings.order = [3, 2, 1, 0]  # the runtime's order is not amd-smi's
    assert budget.serving(2, {}) == ((3, 2), {0, 1, 2, 3}, "")
    assert budget.serving(2, {"ROCR_VISIBLE_DEVICES": "0,1,2"}) == ((3, 2), {3, 2, 1}, "")
    cards, usable, why = budget.serving(2, {"ROCR_VISIBLE_DEVICES": "2,3"})
    assert (cards, usable) == ((3, 2), {1, 0})
    assert "the server runs on GPU(s) 1, 0, and a round's recorder reads GPU(s) 3, 2" in why
    assert "cannot be checked" in budget.serving(8, {})[2]
    assert "does not name 2 card(s) by their numbers" in budget.serving(2, {"ROCR_VISIBLE_DEVICES": "GPU-abc"})[2]


def test_cards_that_cannot_be_read_hold_no_budget(suite):
    cards, usable, why = budget.serving(1, {})
    assert (cards, usable) == ((), None) and "the cards cannot be read" in why


def test_a_listed_card_must_be_one_the_session_can_use():
    held = budget.Budget(None, {"4": 700.0, "5": 650.0})
    assert budget.not_usable(held, {4, 5, 6}) == "" == budget.not_usable(budget.Budget(700.0), None)
    assert budget.not_usable(held, {5, 6}) == (
        "--max-per-gpu-power-w names GPU(s) 4, which this session cannot use (available: 5, 6)"
    )
    assert "cannot be told" in budget.not_usable(held, None)


# -- the flags -----------------------------------------------------------------------------------------------------------


def test_the_two_flags_are_taken_as_1x_takes_them(served):
    given = flags.parse(
        _argv(served, "--max-power-w", "2800", "--max-per-gpu-power-w", "4", "700", "--max-per-gpu-power-w", "5", "650")
    )
    assert given.max_power_w == 2800.0 and given.max_per_gpu_power_w == {"4": 700.0, "5": 650.0}
    plain = flags.parse(_argv(served))
    assert plain.max_power_w is None and plain.max_per_gpu_power_w is None
    assert "max_power_w" in flags.CAMPAIGN_FIELDS and "max_per_gpu_power_w" in flags.CAMPAIGN_FIELDS
    made = flags.campaign(given, {})
    assert (made.max_power_w, made.max_per_gpu_power_w) == (2800.0, {"4": 700.0, "5": 650.0})
    assert made.document(1)["max_per_gpu_power_w"] == {"4": 700.0, "5": 650.0}
    assert flags.campaign(plain, {}).max_power_w is None and flags.campaign(plain, {}).max_per_gpu_power_w is None


@pytest.mark.parametrize(
    "words",
    [
        ("--max-power-w", "0"),
        ("--max-power-w", "-5"),
        ("--max-power-w", "many"),
        ("--max-power-w", "inf"),
        ("--max-per-gpu-power-w", "-1", "700"),
        ("--max-per-gpu-power-w", "one", "700"),
        ("--max-per-gpu-power-w", "0", "0"),
        ("--max-per-gpu-power-w", "0"),
        ("--max-per-gpu-power-w", "4", "700", "--max-per-gpu-power-w", "4", "650"),
    ],
)
def test_a_budget_that_is_no_budget_is_the_parser_s_error(served, words):
    with pytest.raises(SystemExit) as stopped:
        flags.parse(_argv(served, *words))
    assert stopped.value.code == 2


def test_limits_that_add_up_to_more_than_the_total_are_refused_with_the_other_refusals(served):
    with pytest.raises(Refused) as refused:
        flags.parse(
            _argv(served, "--max-power-w", "1300", "--max-per-gpu-power-w", "4", "700", "--max-per-gpu-power-w", "5",
                  "650", "--max-latency-ms", "9")
        )  # fmt: skip
    assert len(refused.value.lines) == 2
    assert "the --max-per-gpu-power-w limits add up to 1350 W, more than --max-power-w 1300 W" in refused.value.lines


# -- what the engine is told ---------------------------------------------------------------------------------------------


@pytest.fixture
def pack(stand_in):
    """The stand-in engine with a pack that states an objective and a second axis, as the real one does."""
    pytest.importorskip("yaml", reason="the engine's pack is YAML")
    (stand_in / "packs" / "serving").mkdir(parents=True)
    path = stand_in / "packs" / "serving" / "pack.yaml"
    path.write_text(PACK)
    return path


def _built(suite, tmp_path, engine_root, *words, power_cards=(), environ=None):
    campaign = flags.campaign(
        flags.parse(["-m", "/models/my-model", "--gpu-type", "testcard", "--framework", "vllm", *words], {}),
        environ or {},
    )
    base = launch.resolve(campaign, {}, card=CARD)
    return config.build(
        campaign, base, session_dir=tmp_path / "s", engine_root=engine_root, workspace=tmp_path / "w", environ={},
        bench=bench.component(tmp_path / "s" / "suite_round.yaml", campaign, power_keys=budget.read_keys(power_cards)
                              if power_cards else ()),
        power_cards=power_cards,
    )  # fmt: skip


def test_the_pack_s_own_objective_is_read_with_its_second_axis_as_a_guard(pack, stand_in):
    assert config.pack_objective(stand_in) == {"metric": "output_throughput", "guards": [SECOND]}
    pack.write_text("objective:\n  metric: output_throughput\n")
    assert config.pack_objective(stand_in) == {"metric": "output_throughput", "guards": []}
    pack.write_text("objective:\n  metric: a\n  measurement:\n    secondary_metric: b\n")
    with pytest.raises(Refused, match="states no band for its second metric, b"):
        config.pack_objective(stand_in)
    pack.write_text("name: serving\n")
    with pytest.raises(Refused, match="states no objective of its own"):
        config.pack_objective(stand_in)
    pack.unlink()
    with pytest.raises(Refused, match="the engine's pack cannot be read"):
        config.pack_objective(stand_in)


def test_a_campaign_with_no_budget_gets_the_config_it_always_got(suite, tmp_path, stand_in):
    """No pack file is read, no objective is given for a fixed load, and the engine reads the keys it read."""
    made = _built(suite, tmp_path, stand_in)
    assert "opt_objective" not in made
    assert set(made["component"]["bench_read"]["keys"]) == set(bench.READ_KEYS)


def test_a_budget_goes_into_the_engine_s_objective_as_caps_beside_the_pack_s_second_axis(
    suite, tmp_path, pack, stand_in
):
    words = ("--max-power-w", "700", "--max-per-gpu-power-w", "0", "400")
    made = _built(suite, tmp_path, stand_in, *words, power_cards=(0, 1))
    assert made["opt_objective"] == {
        "metric": "output_throughput",
        "guards": [SECOND, cap("gpu_power_total_w", 700.0), cap("gpu_power_gpu0_w", 400.0)],
    }
    read = made["component"]["bench_read"]["keys"]
    assert set(read) == {*bench.READ_KEYS, "gpu_power_total_w", "gpu_power_gpu0_w", "gpu_power_gpu1_w"}
    assert read["gpu_power_gpu1_w"] == "gpu_power_gpu1_w"
    plain = _built(suite, tmp_path, stand_in)
    for key in set(made) | set(plain):
        if key not in ("opt_objective", "component"):
            assert made.get(key) == plain.get(key), key


def test_an_agentx_campaign_s_objective_keeps_its_guards_and_gains_the_caps(suite, tmp_path, stand_in):
    made = _built(suite, tmp_path, stand_in, "--max-power-w", "700", power_cards=(0,), environ={agentx.ENV_SWITCH: "1"})
    assert made["opt_objective"] == {
        **agentx.OBJECTIVE,
        "guards": [*agentx.OBJECTIVE["guards"], cap("gpu_power_total_w", 700.0)],
    }
    assert {"gpu_power_total_w", "gpu_power_gpu0_w"} <= set(made["component"]["bench_read"]["keys"])
    assert agentx.OBJECTIVE["guards"][-1] == {"metric": "request_error_rate", "max_pct": 10}, "its own is not changed"


@pytest.mark.skipif(
    the_engine() is None, reason="no engine checkout here (HYPERLOOM_TEST_ENGINE_ROOT, or the submodule)"
)
@pytest.mark.parametrize("of_agentx", [False, True])
def test_the_engine_s_own_check_accepts_a_config_with_a_budget(
    tmp_path, served, environ, suite, monkeypatch, of_agentx
):
    """The engine reads the objective, its guards and the keys of the bench's file at a start: its own
    ``launch --check`` takes this config, with the real pack's objective and second axis."""
    pytest.importorskip("yaml", reason="the engine needs pyyaml")
    real = the_engine()
    assert real is not None
    monkeypatch.setenv(engine.ENV_ROOT, str(real))
    model = tmp_path / "models" / "my-model"
    model.mkdir(parents=True)
    words = ["-m", str(model), "--gpu-type", "testcard", "--framework", "vllm", "--framework-path", str(served),
             "--max-power-w", "700", "--max-per-gpu-power-w", "0", "400"]  # fmt: skip
    campaign = flags.campaign(flags.parse(words, {}), {agentx.ENV_SWITCH: "1"} if of_agentx else {})
    base = launch.resolve(campaign, {}, card=CARD)
    tree.make_repository(served, dict(os.environ))
    session_dir = tmp_path / "workspace" / "s"
    session.create(session_dir, base)
    made = config.build(
        campaign, base, session_dir=session_dir, engine_root=real, workspace=served, environ={},
        bench=bench.component(session_dir / "suite_round.yaml", campaign, power_keys=budget.read_keys((0,))),
        power_cards=(0,),
    )  # fmt: skip
    if not of_agentx:
        own = config.pack_objective(real)
        assert (
            made["opt_objective"]["metric"] == own["metric"] and made["opt_objective"]["guards"][:-2] == own["guards"]
        )
    path = config.write(made, session_dir)
    done = subprocess.run(
        engine.command(path, check=True), env=engine.environment(real, dict(os.environ)),
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]


# -- a run ---------------------------------------------------------------------------------------------------------------


@pytest.fixture
def measurable(tmp_path, monkeypatch, pack, machine_settings):
    """A host whose rounds can be sampled, with the bench's tools staged: what a campaign with a budget needs."""
    cache = tmp_path / "workspace" / "runtime" / "tool-cache"
    cache.mkdir(parents=True)
    (cache / "staging_manifest.json").write_text("{}")
    monkeypatch.delenv(bench.ENV_BENCH)
    monkeypatch.setattr(watts, "unavailable", lambda: "")
    return machine_settings


def _session(tmp_path):
    return tmp_path / "workspace" / "one"


def _run(tmp_path, served, *words):
    return optimize.main(_argv(served, "--session-dir", str(_session(tmp_path)), *words))


def test_a_campaign_with_a_budget_tells_the_engine_and_the_session_keeps_it(
    tmp_path, served, environ, measurable, capfd
):
    assert _run(tmp_path, served, "--max-power-w", "700", "--max-per-gpu-power-w", "0", "400") == 0
    session_dir = _session(tmp_path)
    made = json.loads((session_dir / "engine_config.json").read_text())
    assert made["opt_objective"] == {
        "metric": "output_throughput",
        "guards": [SECOND, cap("gpu_power_total_w", 700.0), cap("gpu_power_gpu0_w", 400.0)],
    }
    assert {"gpu_power_total_w", "gpu_power_gpu0_w"} <= set(made["component"]["bench_read"]["keys"])
    manifest = json.loads((session_dir / "manifest.json").read_text())
    assert manifest["campaign"]["max_power_w"] == 700.0 and manifest["campaign"]["max_per_gpu_power_w"] == {"0": 400.0}
    assert manifest["power_budget"] == {"max_power_w": 700.0, "max_per_gpu_power_w": {"0": 400.0}, "cards": [0]}
    said = capfd.readouterr().out
    assert "a power budget: the server's cards together at most 700 W; GPU 0 at most 400 W" in said


def test_a_campaign_with_no_budget_names_none(tmp_path, served, environ, measurable):
    assert _run(tmp_path, served) == 0
    session_dir = _session(tmp_path)
    assert "opt_objective" not in json.loads((session_dir / "engine_config.json").read_text())
    manifest = json.loads((session_dir / "manifest.json").read_text())
    assert "power_budget" not in manifest and manifest["campaign"]["max_power_w"] is None


@pytest.mark.parametrize(
    ("change", "words", "why"),
    [
        ("unsampled", ("--max-power-w", "700"), "cannot be measured: amd-smi is not on PATH"),
        ("engine", ("--max-power-w", "700"), "cannot be measured: the engine's own bench reports no power"),
        (
            "none",
            ("--max-per-gpu-power-w", "5", "400"),
            "names GPU(s) 5, which this session cannot use (available: 0, 1)",
        ),
        ("mask", ("--max-power-w", "700"), "cannot be held under this visible-device mask"),
    ],
)
def test_a_budget_that_cannot_be_held_is_refused_before_anything_is_made(
    tmp_path, served, environ, measurable, monkeypatch, capfd, change, words, why
):
    if change == "unsampled":
        monkeypatch.setattr(watts, "unavailable", lambda: "amd-smi is not on PATH")
    if change == "engine":
        monkeypatch.setenv(bench.ENV_BENCH, bench.ENGINE)
    if change == "mask":
        monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "1")
        measurable.node = {"npm": "disabled", "node_power_limit_w": 0.0}
    assert _run(tmp_path, served, *words) == 2
    assert why in capfd.readouterr().err
    assert not _session(tmp_path).exists() and not (served / ".git").exists()


def test_a_resume_keeps_the_budget_and_refuses_another(tmp_path, served, environ, measurable, monkeypatch, capfd):
    assert _run(tmp_path, served, "--max-power-w", "700") == 0
    session_dir = _session(tmp_path)
    before = (session_dir / "engine_config.json").read_text()
    assert optimize.main(["--resume-from", str(session_dir)]) == 0
    assert optimize.main(["--resume-from", str(session_dir), "--max-power-w", "700"]) == 0
    assert (session_dir / "engine_config.json").read_text() == before
    capfd.readouterr()
    assert optimize.main(["--resume-from", str(session_dir), "--max-power-w", "900"]) == 2
    assert "--max-power-w differs from the session's (700.0)" in capfd.readouterr().err
    assert optimize.main(["--resume-from", str(session_dir), "--max-per-gpu-power-w", "0", "300"]) == 2
    assert "--max-per-gpu-power-w differs from the session's (None)" in capfd.readouterr().err
    # Carried to a host whose rounds cannot be sampled, the session is not carried on.
    monkeypatch.setattr(watts, "unavailable", lambda: "amd-smi is not on PATH")
    assert optimize.main(["--resume-from", str(session_dir)]) == 2
    assert "--max-power-w / --max-per-gpu-power-w cannot be measured: amd-smi is not on PATH" in capfd.readouterr().err


# -- the baseline, and the reports ---------------------------------------------------------------------------------------


def _finished(tmp_path, held: dict, baseline: dict | None, kept: dict | None = None):
    from test_frontdoor_deliver import finished_session

    session_dir = finished_session(tmp_path)
    manifest = json.loads((session_dir / "manifest.json").read_text())
    manifest["campaign"].update(held)
    (session_dir / "manifest.json").write_text(json.dumps(manifest))
    _rounds(session_dir / "engine" / "root_baseline", _measured(2000.0, baseline))
    if kept is not None:
        _rounds(session_dir / "engine" / "iter_5", _measured(2400.0, kept))
    return session_dir


def test_a_baseline_within_the_budget_is_a_result_and_the_reports_hold_the_budget(tmp_path):
    session_dir = _finished(
        tmp_path, {"max_power_w": 800.0, "max_per_gpu_power_w": {"0": 420.0}}, summary(),
        summary(avg_total_gpu_power_w=790.0, per_gpu_avg_power_w={"0": 410.0, "1": 380.0}),
    )  # fmt: skip
    records = deliver.Records(session_dir)
    assert deliver.baseline_over_budget(records) == "" == deliver.no_result(records)
    deliver.write(session_dir)
    final = json.loads((session_dir / "reports" / "final.json").read_text())
    assert final["status"] == "completed"
    assert final["power"]["budget"] == {
        "max_power_w": 800.0, "max_per_gpu_power_w": {"0": 420.0}, "baseline": "", "final": "",
    }  # fmt: skip
    page = (session_dir / "reports" / "final.md").read_text()
    assert "The campaign's power budget: the server's cards together at most 800 W; GPU 0 at most 420 W." in page


@pytest.mark.parametrize(
    ("held", "baseline", "said"),
    [
        ({"max_power_w": 700.0}, summary(), "the baseline is over the power budget: 780 W against 700 W"),
        ({"max_per_gpu_power_w": {"1": 350.0}}, summary(),
         "the baseline is over the power budget: GPU 1 drew 380 W against its 350 W"),
        ({"max_power_w": 900.0}, summary(per_gpu_avg_power_w={"0": 400.0, "1": None}),
         "the baseline does not hold the power budget: its power was not measured"),
        ({"max_power_w": 900.0}, None, "the baseline does not hold the power budget: its power was not measured"),
    ],
)  # fmt: skip
def test_a_baseline_that_does_not_hold_the_budget_leaves_no_result_under_1x_s_stop_reason(
    tmp_path, held, baseline, said
):
    session_dir = _finished(tmp_path, held, baseline)
    records = deliver.Records(session_dir)
    assert deliver.baseline_over_budget(records).startswith(said) and deliver.no_result(records).startswith(said)
    deliver.write(session_dir)
    final = json.loads((session_dir / "reports" / "final.json").read_text())
    assert final["status"] == "failed" and final["stop_reason"] == "baseline_over_power_budget"
    assert final["power"]["budget"]["baseline"] in (budget.TOTAL_OVER, budget.CARD_OVER, budget.UNMEASURED)
    breakdown = json.loads((session_dir / "session_breakdown.json").read_text())
    assert breakdown["outcome"]["stop_reason"] == "baseline_over_power_budget"
    assert breakdown["close"]["status"] == "failed"
    assert f"**It has no result to deliver: {said}" in (session_dir / "reports" / "final.md").read_text()


def test_a_session_with_no_budget_is_never_judged_on_its_watts(tmp_path):
    session_dir = _finished(tmp_path, {}, summary(avg_total_gpu_power_w=99000.0))
    records = deliver.Records(session_dir)
    assert deliver.baseline_over_budget(records) == "" == deliver.no_result(records)
    deliver.write(session_dir)
    final = json.loads((session_dir / "reports" / "final.json").read_text())
    assert "budget" not in final["power"] and final["stop_reason"] != "baseline_over_power_budget"


def test_optimize_exits_1_for_a_campaign_whose_baseline_is_over_its_budget(
    tmp_path, served, environ, measurable, monkeypatch, capfd
):
    """The engine holds only a kept change to the budget, so the baseline is judged when the campaign has ended."""
    monkeypatch.setenv("STAND_IN_KEPT", "--kept-flag 1")
    real = deliver.Records.baseline

    def over(self):
        out = real(self)
        out["power"] = watts.of_reading(_measured(2000.0, summary()))
        return out

    monkeypatch.setattr(deliver.Records, "baseline", over)
    assert _run(tmp_path, served, "--max-power-w", "700") == 1
    out = capfd.readouterr().out
    assert "the baseline is over the power budget: 780 W against 700 W: the campaign has no result to deliver" in out
    final = json.loads((_session(tmp_path) / "reports" / "final.json").read_text())
    assert final["status"] == "failed" and final["stop_reason"] == "baseline_over_power_budget"
