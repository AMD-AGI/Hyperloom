# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The accuracy gate: what triggers it, the golden score, the eval, and the gate's verdicts."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from arbor.execute.bench import run_correctness
from arbor.execute.workspace import HOST
from arbor.measure import accuracy as acc
from arbor.measure.gate import Evidence, Kept, Reading, run_gate
from arbor.state import Policy

OBJ = {
    "kind": "maximize_perf",
    "metric": "tput",
    "direction": "max",
    "measurement": {"threshold_rel": 1.01, "noise_band_pct": 1.0},
}
BENCH = {"status": "ok", "tput": 110.0}
GOLDEN = "the baseline's full GSM8K (baseline_record)"
PACKS = Path(__file__).resolve().parents[2] / "packs"


def gate(accuracy, correctness=None):
    return run_gate(
        OBJ, Reading(BENCH, correctness or {"passed": True}, True), Kept(100.0), evidence=Evidence(accuracy=accuracy)
    )


def measured(score, golden=0.9532, tolerance=0.015, source=GOLDEN, **kw):
    return {
        "triggered": True,
        "by": ["VLLM_ROCM_QUICK_REDUCE_QUANTIZATION"],
        "score": score,
        "measurable": True,
        "golden": golden,
        "tolerance": tolerance,
        "source": source,
        **kw,
    }


# ── the gate ────────────────────────────────────────────────────────────────


def test_below_the_bar_is_a_revert_about_accuracy():
    g = gate(measured(0.9))
    assert g.decision == "REVERT" and g.revert_tree
    assert g.reason.startswith("accuracy: 0.9 < 0.9532 − 0.015")
    assert "VLLM_ROCM_QUICK_REDUCE_QUANTIZATION" in g.reason


def test_within_the_tolerance_the_metric_decides():
    assert gate(measured(0.94)).decision == "KEEP"
    assert gate({"triggered": False}).decision == "KEEP"
    assert gate(None).decision == "KEEP"


def test_no_golden_score_compares_with_the_pack_floor_and_says_so():
    g = gate(measured(0.91, golden=0.92, tolerance=0.0, source="GSM8K_MIN: no golden score on record"))
    assert g.decision == "REVERT" and "GSM8K_MIN: no golden score on record" in g.reason
    g = gate(measured(0.91, golden=None, source="no golden score and no GSM8K_MIN"))
    assert g.decision == "INVALID" and "no golden score and no GSM8K_MIN" in g.reason


def test_an_eval_that_produced_no_score_is_not_measured():
    g = gate(measured(0.0, error="lm_eval produced no GSM8K score (exit 1)"))
    assert g.decision == "INVALID" and "accuracy eval did not run" in g.reason and not g.revert_tree
    g = gate(measured(None, measurable=False))
    assert g.decision == "INVALID" and "this pack cannot measure accuracy" in g.reason


def test_a_real_low_score_with_the_scripts_error_text_is_still_a_result():
    g = gate(measured(0.9, error="GSM8K 0.9 below 0.92 on 1319 questions"))
    assert g.decision == "REVERT" and g.reason.startswith("accuracy:")


def test_correctness_is_judged_first():
    g = gate(measured(0.9), correctness={"passed": False, "error": "empty reply"})
    assert g.reason == "correctness failed: empty reply"


# ── the trigger ─────────────────────────────────────────────────────────────


def test_a_numerics_knob_in_the_change_triggers_it():
    changes = {"VLLM_ROCM_QUICK_REDUCE_QUANTIZATION": ("INT6", "INT4"), "--max-num-seqs": ("128", "64")}
    assert acc.trigger(changes, "DONE: x") == ["VLLM_ROCM_QUICK_REDUCE_QUANTIZATION"]
    assert acc.trigger({"--max-num-seqs": ("128", "64")}, "DONE: x") == []


@pytest.mark.parametrize(
    "out,expect",
    [
        ("DONE: fused kernel\nNUMERICS: yes", ["NUMERICS"]),
        ("**NUMERICS:** yes\nDONE: x", ["NUMERICS"]),
        ("NUMERICS: no\nDONE: x", []),
        ("the numerics are unchanged", []),
    ],
)
def test_the_agent_can_declare_a_numerics_change(out, expect):
    assert acc.trigger({}, out) == expect


def test_turning_on_a_switch_a_keep_landed_triggers_it():
    assert acc.trigger({}, "DONE: on", ["HL_OSK_DECODE"]) == ["switch HL_OSK_DECODE on"]


# ── which workloads GSM8K judges ────────────────────────────────────────────

GATED = Policy(accuracy_gate=True)
COMPONENT = {"mode": "component", "component": {"host": "mb", "deadline": 1, "root": "r"}}


def test_a_pack_without_the_gate_is_not_a_gsm8k_workload():
    """The AgentX packs: their correctness script checks acceptance, not GSM8K."""
    assert acc.gsm8k_workload({}, Policy()) == (
        False,
        "the accuracy gate is off: the pack's correctness check is not GSM8K",
    )
    assert acc.gsm8k_workload({}, GATED) == (True, "")


@pytest.mark.parametrize(
    "env, flags, named",
    [
        (
            {"SGLANG_SIMULATE_ACC_LEN": "3.61", "SGLANG_SIMULATE_ACC_METHOD": "match-expected"},
            "",
            "SGLANG_SIMULATE_ACC_LEN",
        ),
        (
            {},
            '--speculative-config \'{"method": "mtp", "rejection_sample_method": "synthetic"}\'',
            "rejection_sample_method: synthetic",
        ),
        ({}, "--speculative-config.rejection_sample_method=synthetic", "rejection_sample_method: synthetic"),
    ],
)
def test_a_launch_that_simulates_acceptance_is_not_one(env, flags, named):
    """An AgentX recipe under a host that names the serving pack: GSM8K would score the simulation."""
    ok, why = acc.gsm8k_workload({"server_env": env, "server_flags": flags}, GATED)
    assert not ok and named in why and "AgentX" in why
    assert acc.root_skip({"server_env": env, "server_flags": flags}, GATED, 0, None) == why


def test_real_acceptance_and_an_empty_variable_are_one():
    assert acc.gsm8k_workload(
        {"server_env": {"SGLANG_SIMULATE_ACC_LEN": ""}, "server_flags": '{"rejection_sample_method": "block"}'}, GATED
    )[0]


def test_component_mode_holds_every_keep_on_a_gsm8k_workload():
    assert acc.every_keep(COMPONENT, GATED)
    assert not acc.every_keep({}, GATED)
    assert not acc.every_keep(COMPONENT, Policy())
    assert not acc.every_keep({**COMPONENT, "server_env": {"SGLANG_SIMULATE_ACC_LEN": "3"}}, GATED)


def test_the_reading_is_the_gates():
    assert acc.reading(measured(0.0, golden=0.945)) == ("fail", f"0.0 < 0.945 − 0.015 ({GOLDEN})")
    assert acc.reading(measured(0.94, golden=0.945))[0] == "pass"
    assert acc.reading(measured(None, error="lm_eval crashed")) == ("not_run", "the eval did not run (lm_eval crashed)")
    assert acc.reading(measured(0.9, golden=None, source="no golden score and no GSM8K_MIN"))[0] == "not_run"


# ── the golden score ────────────────────────────────────────────────────────


def test_the_golden_score_is_the_baselines_full_set(tmp_path):
    rec = {"mean": 160.0, "correctness_full": {"passed": True, "score": 0.9532, "gsm8k_limit": 1319}}
    assert acc.golden({"baseline_record": rec}) == (0.9532, GOLDEN)
    # As some configs carry it: a path to the record a baseline script wrote.
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps(rec))
    assert acc.golden({"baseline_record": str(path)})[0] == 0.9532


def test_without_one_the_pack_floor_then_nothing(tmp_path):
    cfg = {"baseline_record": str(tmp_path / "absent.json"), "server_env": {"GSM8K_MIN": "0.92"}}
    assert acc.golden(cfg) == (0.92, "GSM8K_MIN: no golden score on record")
    assert acc.golden({"baseline_record": {"correctness_full": None}})[0] is None


# ── the eval ────────────────────────────────────────────────────────────────

ECHO = (
    'echo "{\\"passed\\": true, \\"score\\": ${SCORE:-1.0}, \\"limit\\": \\"${GSM8K_LIMIT:-unset}\\", '
    '\\"min\\": \\"${GSM8K_MIN:-unset}\\"}" > "$CORRECTNESS_OUTPUT"\n'
)


@pytest.fixture
def host_config(tmp_path):
    script = tmp_path / "correctness.sh"
    script.write_text(ECHO)
    return {
        "docker_container": HOST,
        "correctness_script": str(script),
        "server_env": {"GSM8K_LIMIT": "400", "GSM8K_MIN": "0.92", "VLLM_X": "1"},
        "baseline_record": {"correctness_full": {"score": 0.9532}},
    }


def test_every_correctness_run_gets_the_packs_eval_size_and_floor(tmp_path, host_config):
    """They were dropped, so the script ran its own defaults whatever the config said."""
    got = run_correctness(host_config, tmp_path / "iter_1")
    assert (got["limit"], got["min"]) == ("400", "0.92")
    got = run_correctness(host_config, tmp_path / "iter_2", extra_env={"GSM8K_LIMIT": "1319"})
    assert (got["limit"], got["min"]) == ("1319", "0.92")


def test_the_packs_batch_size_reaches_the_correctness_run_and_is_no_part_of_the_launch(tmp_path, host_config):
    """A server that refuses a list of prompts needs one prompt a request: the pack says so in server_env."""
    script = tmp_path / "correctness.sh"
    script.write_text(
        'echo "{\\"passed\\": true, \\"score\\": 1.0, \\"batch\\": \\"${GSM8K_BATCH:-unset}\\", '
        '\\"x\\": \\"${VLLM_X:-unset}\\"}" > "$CORRECTNESS_OUTPUT"\n'
    )
    assert run_correctness(host_config, tmp_path / "iter_1")["batch"] == "unset"
    host_config["server_env"]["GSM8K_BATCH"] = "1"
    got = run_correctness(host_config, tmp_path / "iter_2")
    assert got["batch"] == "1" and got["x"] == "unset", "the eval's settings reach the check; the launch's do not"
    assert "GSM8K_BATCH" in acc.EVAL_KEYS


def test_the_serving_packs_scripts_say_what_they_divided_by_and_take_the_batch_size(tmp_path):
    import subprocess
    import sys

    validator = PACKS / "serving" / "validator"
    bench = (validator / "bench.sh").read_text()
    body = bench.split("<<'PYEOF'\n", 1)[1].split("\nPYEOF", 1)[0]  # the script's own report, as it runs it
    raw, out = tmp_path / "bench_raw.json", tmp_path / "bench_output.json"
    raw.write_text(
        json.dumps(
            {
                "completed": 96,
                "output_throughput": 1200.0,
                "total_token_throughput": 2400.0,
                "median_tpot_ms": 20.0,
                "p90_tpot_ms": 25.0,
                "median_ttft_ms": 300.0,
                "p90_ttft_ms": 400.0,
                "duration": 60.0,
            }
        )
    )
    # The arguments are read off the script's own call, by name: an argument the script gains (the power file was
    # one) is given here or the test says which it does not know, and never runs the report with one too few.
    import re

    call = next(line for line in bench.splitlines() if line.startswith("python3 - ") and line.endswith("<<'PYEOF'"))
    given = {
        "$OUT_DIR/bench_raw.json": str(raw),
        "$BENCH_OUTPUT": str(out),
        "$NUM_GPUS": "4",
        "$NUM_PROMPTS": "96",
        "$CONCURRENCY": "32",
        "$SEED": "1",
        "$ISL": "1024",
        "$OSL": "1024",
        "$POWER_JSON": str(tmp_path / "power.json"),
    }  # no sampler ran: the file is not there
    names = re.findall(r'"([^"]+)"', call)
    assert names and set(names) <= set(given), f"bench.sh gives its report an argument this test does not give: {names}"
    done = subprocess.run(
        [sys.executable, "-", *(given[name] for name in names)], input=body, text=True, capture_output=True
    )
    assert done.returncode == 0, done.stderr
    report = json.loads(out.read_text())
    assert report["tp"] == report["num_gpus"] == 4 and report["output_throughput"] == 300.0
    from arbor.measure import scope

    assert "tp" in scope._BENCH_KEYS["tp"], "the key the harness holds to the served tensor-parallel size"

    check = (validator / "correctness.sh").read_text()
    assert "BATCH=${GSM8K_BATCH:-32}" in check and '--batch_size "$BATCH"' in check and "--batch_size 32" not in check


CURL = """#!/bin/bash
out=
while [ $# -gt 0 ]; do case "$1" in -o) out=$2; shift ;; esac; shift; done
if [ -n "$out" ]; then
    echo '{"choices": [{"text": "4", "message": {"content": "4"}}]}' > "$out"; printf 200
else
    echo '{"data": [{"id": "served"}]}'
fi
"""
LM_EVAL = """#!/bin/bash
[ "$1 $2 $3" = "-I -m lm_eval" ] || exit 1
echo "$*" > "$(dirname "$0")/argv"
while [ $# -gt 0 ]; do case "$1" in --output_path) out=$2; shift ;; esac; shift; done
echo '{"results": {"gsm8k": {"exact_match,flexible-extract": 0.95}}}' > "$out/results_1.json"
"""


@pytest.mark.parametrize("pack", ["serving", "serving-qwen"])
def test_the_packs_gsm8k_runs_under_the_interpreter_the_host_names(tmp_path, host_config, monkeypatch, pack):
    """The Python that serves need not have lm_eval: the host names one that has it, and nothing falls back to another."""
    tools = tmp_path / "tools"
    tools.mkdir()
    for name, text in {"curl": CURL, "lm-eval-python": LM_EVAL}.items():
        (tools / name).write_text(text)
        (tools / name).chmod(0o755)
    monkeypatch.setenv("PATH", str(tools), prepend=os.pathsep)
    host_config["correctness_script"] = str(PACKS / pack / "validator" / "correctness.sh")
    host_config["model_path"] = "/models/m"
    host_config["server_env"]["LM_EVAL_PYTHON"] = str(tools / "lm-eval-python")

    got = run_correctness(host_config, tmp_path / "iter_1")

    assert (got["passed"], got["score"], got["error"]) == (True, 0.95, None)
    assert ",tokenizer=" not in (tools / "argv").read_text(), "lm_eval alone has no transformers to load one with"


def test_the_full_set_runs_beside_the_iterations_own_check(tmp_path, host_config, monkeypatch):
    iter_dir = tmp_path / "iter_3"
    run_correctness(host_config, iter_dir)
    monkeypatch.setenv("SCORE", "0.93")
    got = acc.measure(host_config, iter_dir, ["NUMERICS"], 0.015)
    assert got == {
        "triggered": True,
        "by": ["NUMERICS"],
        "score": 0.93,
        "measurable": True,
        "error": None,
        "golden": 0.9532,
        "source": GOLDEN,
        "tolerance": 0.015,
    }
    assert json.loads((iter_dir / "accuracy" / "correctness_output.json").read_text())["limit"] == "1319"
    assert json.loads((iter_dir / "correctness_output.json").read_text())["limit"] == "400"
    # Beside it, the result, which the KEEP's snapshot carries (arbor/component.py).
    assert json.loads((iter_dir / "accuracy" / acc.ACCURACY_FILE).read_text()) == got


def test_a_pack_whose_check_writes_no_score_cannot_measure_accuracy(tmp_path, host_config):
    (tmp_path / "correctness.sh").write_text('echo "{\\"passed\\": true}" > "$CORRECTNESS_OUTPUT"\n')
    got = acc.measure(host_config, tmp_path / "iter_4", ["NUMERICS"], 0.015)
    assert got["measurable"] is False
    assert gate(got).decision == "INVALID"


def test_policy_fields():
    p = Policy()
    assert (p.accuracy_gate, p.accuracy_tolerance) == (False, 0.015)
    p = Policy.from_raw({"accuracy_gate": "true", "accuracy_tolerance": "0.02"})
    assert (p.accuracy_gate, p.accuracy_tolerance) == (True, 0.02)
