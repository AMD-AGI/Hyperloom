# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A session's roofline ceiling (``hyperloom.roofline.ceiling``), and the record a new session keeps of it."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from frontdoor_run import argv as _argv
from frontdoor_run import session_of as _session
from hyperloom.frontdoor import card, optimize
from hyperloom.roofline import ceiling
from hyperloom.roofline import roofline_ceiling as rc
from hyperloom.roofline import roofline_model_meta as rmm
from hyperloom_common.gpu_card import GpuCard

MI355X = GpuCard("AMD Instinct MI355X", "75a3", "gfx950", 256, 294912, 8000.0, 2400)
DENSE = {
    "num_hidden_layers": 4, "hidden_size": 512, "num_attention_heads": 8, "num_key_value_heads": 2,
    "intermediate_size": 1024, "vocab_size": 32000, "torch_dtype": "bfloat16",
}  # fmt: skip


def _model(root: Path, cfg: dict = DENSE, weight_bytes: int = 64 * 1024 * 1024) -> Path:
    """A local model directory: a config and one weight shard of the size the reader stats."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(cfg))
    with (root / "model.safetensors").open("wb") as shard:
        shard.truncate(weight_bytes)
    return root


def _ceiling(model: Path, **over):
    asked = {"card": MI355X, "framework": "vllm", "tp": 2, "concurrency": 64, "isl": 1024, "osl": 512, **over}
    return ceiling.session_ceiling(model, **asked)


def test_a_session_s_ceiling_is_the_per_operator_model_s_with_what_it_was_computed_from(tmp_path):
    got = _ceiling(_model(tmp_path / "m"), server_args="--max-num-seqs 256", precision="bf16")
    assert (
        got["available"] and got["throughput_unit"] == "tok/s" and got["roofline_bound_kind"] in ("memory", "compute")
    )
    # The same figure as the carried model gives for the same model, card and shape.
    meta = rmm.load_model_meta(tmp_path / "m")
    meta = rc.apply_runtime_dtype(meta, rc.resolve_runtime_dtype("--max-num-seqs 256", meta))
    made = rc.compute_roofline_from_perfmodel(
        meta=meta, target=rc.ComputeTarget(card=MI355X, num_gpus=2, precision_tag="bf16"),
        shape=rc.DecodeShape(isl=1024, osl=512, concurrency=64),
    )  # fmt: skip
    assert got["theoretical_peak_tok_per_sec"] == made.decode_tok_per_s > 0
    assert got["roofline_mem_ceiling_tok_per_sec"] == made.decode_mem_tok_per_s
    assert got["roofline_cmp_ceiling_tok_per_sec"] == made.decode_cmp_tok_per_s
    # A decode step takes at least each side's time, so the ceiling is under both sides.
    assert got["theoretical_peak_tok_per_sec"] <= min(
        got["roofline_mem_ceiling_tok_per_sec"], got["roofline_cmp_ceiling_tok_per_sec"]
    )
    held = got["roofline_provenance"]
    assert held["formula"] == "perfmodel" and held["compute_peak_convention"] == "vendor"
    assert (held["runtime_tp"], held["effective_concurrency"], held["runtime_isl"], held["runtime_osl"]) == (
        2,
        64,
        1024,
        512,
    )
    assert held["memory_bandwidth_gbps"] == 8000.0 and held["card"] == dataclasses.asdict(MI355X)
    assert held["dtype_source"] == "config_torch_dtype" and held["runtime_framework"] == "vllm"
    ops = got["perfmodel_breakdown"]["ops"]
    assert {"q_proj", "sdpa", "lm_head"} <= {op["name"] for op in ops} and abs(
        sum(op["pct_time"] for op in ops) - 1.0
    ) < 1e-9
    assert json.loads(json.dumps(got)) == got  # a record a manifest can hold


def test_the_launch_s_precision_changes_the_ceiling_and_is_recorded(tmp_path):
    model = _model(tmp_path / "m")
    plain, quantized = _ceiling(model), _ceiling(model, server_args="--quantization fp8")
    assert quantized["roofline_provenance"]["dtype_source"] == "server_args_quantization"
    assert quantized["roofline_provenance"]["runtime_weight_dtype_bytes"] == 1.0
    assert quantized["theoretical_peak_tok_per_sec"] > plain["theoretical_peak_tok_per_sec"]


def test_more_cards_raise_the_ceiling(tmp_path):
    model = _model(tmp_path / "m")
    assert _ceiling(model, tp=4)["theoretical_peak_tok_per_sec"] > _ceiling(model, tp=1)["theoretical_peak_tok_per_sec"]


@pytest.mark.parametrize(
    ("over", "why"),
    [
        ({"card": None}, "memory bandwidth could not be read"),
        ({"card": dataclasses.replace(MI355X, memory_bandwidth_gbps=None)}, "memory bandwidth could not be read"),
        ({"isl": 0, "osl": 0}, "names no sequence lengths"),
    ],
)
def test_no_ceiling_is_a_record_with_its_reason_and_never_a_failure(tmp_path, over, why):
    got = _ceiling(_model(tmp_path / "m"), **over)
    assert got["available"] is False and why in got["why"] and set(got) == {"available", "why"}


def test_a_model_that_cannot_be_read_has_no_ceiling(tmp_path):
    assert "could not be read from its directory" in _ceiling(tmp_path / "absent")["why"]
    (tmp_path / "empty").mkdir()
    assert _ceiling(tmp_path / "empty")["available"] is False
    # A card with no peak rate for its kind and a model the per-operator model can make: the memory bound alone.
    unknown = dataclasses.replace(MI355X, gfx="gfx9999")
    got = _ceiling(_model(tmp_path / "m"), card=unknown)
    assert (
        got["available"]
        and got["roofline_provenance"]["formula"] == "legacy"
        and got["roofline_bound_kind"] == "memory"
    )
    assert "perfmodel_breakdown" not in got


def test_a_figure_as_a_share_of_the_ceiling_is_capped_as_reported_and_kept_as_it_is():
    record = {"theoretical_peak_tok_per_sec": 2000.0}
    assert ceiling.within_pct(record, 500.0) == (25.0, 25.0)
    assert ceiling.within_pct(record, 2500.0) == (100.0, 125.0)
    assert (
        ceiling.within_pct(record, None)
        == ceiling.within_pct(None, 500.0)
        == ceiling.within_pct({}, 500.0)
        == (None, None)
    )


# -- the record a new session keeps -----------------------------------------------------------------------------------


def test_a_new_session_keeps_its_ceiling_in_the_manifest_and_says_it(tmp_path, served, environ, monkeypatch, capfd):
    model = _model(tmp_path / "models" / "my-model")
    monkeypatch.setattr(
        card, "read", lambda: card.Card(label="mi355x", gfx="gfx950", memory_mib=294912, count=8, facts=MI355X)
    )
    assert optimize.main(["--model", str(model), *_argv(served)[2:]]) == 0
    held = json.loads((_session(tmp_path) / "manifest.json").read_text())["roofline"]
    assert held["available"] and held["theoretical_peak_tok_per_sec"] > 0
    # The session's own point: the launch's tensor-parallel size, the campaign's concurrency and lengths.
    seen = json.loads((_session(tmp_path) / "engine_config.json").read_text())
    assert (
        held["roofline_provenance"]["runtime_isl"] == 1024
        and held["roofline_provenance"]["effective_concurrency"] == 64
    )
    assert held["roofline_provenance"]["runtime_tp"] >= 1 and seen["server_flags"]
    out = capfd.readouterr().out
    assert "the roofline's ceiling for this model, launch and card:" in out and "not a measurement" in out


def test_a_machine_whose_card_cannot_be_read_gets_a_session_with_no_ceiling(tmp_path, served, environ, capfd):
    assert optimize.main(_argv(served, "-v")) == 0
    held = json.loads((_session(tmp_path) / "manifest.json").read_text())["roofline"]
    assert held == {"available": False, "why": "the card's memory bandwidth could not be read on this machine"}
    assert "no roofline ceiling: the card's memory bandwidth" in capfd.readouterr().out


def test_no_enable_roofline_leaves_the_ceiling_out(tmp_path, served, environ, monkeypatch):
    model = _model(tmp_path / "models" / "my-model")
    monkeypatch.setattr(
        card, "read", lambda: card.Card(label="mi355x", gfx="gfx950", memory_mib=294912, count=8, facts=MI355X)
    )
    assert optimize.main(["--model", str(model), *_argv(served)[2:], "--no-enable-roofline"]) == 0
    assert json.loads((_session(tmp_path) / "manifest.json").read_text())["roofline"] == {
        "available": False, "why": "--no-enable-roofline",
    }  # fmt: skip


# -- the record as 1.x's reports show it -------------------------------------------------------------------------------


def test_a_snapshot_has_1x_s_keys_and_no_figure_for_what_a_trace_gives(tmp_path):
    record = _ceiling(_model(tmp_path / "m"))
    peak = record["theoretical_peak_tok_per_sec"]
    side = ceiling.snapshot(record, snapshot_id=1, ts="2027-01-15T00:10:00Z", achieved=peak / 4, framework="vllm")
    assert (side["within_roofline_pct"], side["gap_to_roofline_pct"], side["roofline_ceiling_exceeded"]) == (
        25.0,
        75.0,
        False,
    )
    assert side["theoretical_peak_tok_per_sec"] == peak and side["achieved_tok_per_sec"] == peak / 4
    assert [
        side[key] for key in ("compute_pct", "idle_pct", "comm_pct", "memcpy_pct", "top_bottleneck", "top_kernel")
    ] == [None] * 6
    assert side["roofline_provenance"] == record["roofline_provenance"] and "perfmodel_breakdown" in side
    over = ceiling.snapshot(record, snapshot_id=2, ts="", achieved=peak * 1.5, framework="vllm")
    assert (over["within_roofline_pct"], over["within_roofline_pct_uncapped"], over["roofline_ceiling_exceeded"]) == (
        100.0,
        150.0,
        True,
    )
    none = ceiling.snapshot({"available": False, "why": "x"}, snapshot_id=1, ts="", achieved=100.0, framework="vllm")
    assert (
        none["theoretical_peak_tok_per_sec"] is None
        and none["within_roofline_pct"] is None
        and none["achieved_tok_per_sec"] == 100.0
    )


def test_a_comparison_gives_the_shares_differences_only_against_one_ceiling(tmp_path):
    record = _ceiling(_model(tmp_path / "m"))
    peak = record["theoretical_peak_tok_per_sec"]
    base = ceiling.snapshot(record, snapshot_id=1, ts="", achieved=peak * 0.2, framework="vllm")
    assert ceiling.comparison(base)["mode"] == "single_snapshot"
    last = ceiling.snapshot(record, snapshot_id=2, ts="", achieved=peak * 0.3, framework="vllm")
    both = ceiling.comparison(base, last)
    assert both["mode"] == "before_after" and both["ceilings_comparable"] is True
    assert both["delta"]["within_roofline_pct"] == 10.0 and both["delta"]["gap_to_roofline_pct"] == -10.0
    # A kept launch at another precision has a ceiling of its own.
    other = ceiling.kept_ceiling(record, "--quantization fp8")
    assert other["theoretical_peak_tok_per_sec"] > peak and other["roofline_provenance"]["launch_quantization"] == "fp8"
    moved = ceiling.comparison(
        base, ceiling.snapshot(other, snapshot_id=2, ts="", achieved=peak * 0.3, framework="vllm")
    )
    assert moved["ceilings_comparable"] is False and moved["delta"]["within_roofline_pct"] is None
    text = "\n".join(ceiling.comparison_lines(moved))
    assert (
        "**Roofline ceiling (Base):**" in text
        and "**Roofline ceiling (Opt):**" in text
        and "a ceiling of its own" in text
    )
    text = "\n".join(ceiling.comparison_lines(both))
    assert "## Roofline Comparison" in text and "| Metric | Base | Opt | Δ |" in text
    assert "| Within roofline % | 20.0% | 30.0% | +10.0 |" in text and "| Compute % | — | — | — |" in text
    assert "not a measurement" in text and "Ceiling model exceeded" not in text


def test_the_kept_launch_s_ceiling_is_the_session_s_unless_it_names_another_precision(tmp_path):
    record = _ceiling(_model(tmp_path / "m"), server_args="--max-num-seqs 256")
    assert ceiling.kept_ceiling(record, "--max-num-seqs 512 --block-size 32") is not record  # a copy of it
    assert ceiling.kept_ceiling(record, "--max-num-seqs 512 --block-size 32") == record
    assert ceiling.kept_ceiling({"available": False, "why": "x"}, "--quantization fp8") == {
        "available": False,
        "why": "x",
    }
    # The model's files are gone where the report is written: the kept launch has no ceiling, and it is said.
    gone = json.loads(json.dumps(record))
    gone["roofline_provenance"]["model_path"] = str(tmp_path / "absent")
    assert ceiling.kept_ceiling(gone, "--quantization fp8")["available"] is False


def test_the_progress_is_1x_s_close_block(tmp_path):
    record = _ceiling(_model(tmp_path / "m"))
    peak = record["theoretical_peak_tok_per_sec"]
    curve = [{"ts": "a", "tput": peak * 0.2, "label": "baseline"}, {"ts": "b", "tput": peak * 0.35, "label": "m-kv"}]
    got = ceiling.progress(record, curve, 75.0)
    assert got["ceiling_available"] and got["ceiling_tok_per_sec"] == peak and got["ceiling_ratio_target"] == 0.70
    assert got["target_tok_per_sec"] == round(peak * 0.70, 4)
    assert (
        got["baseline_tput"] == peak * 0.2
        and got["current_best_tput"] == peak * 0.35
        and got["cumulative_gain_pct"] == 75.0
    )
    assert got["current_best_pct_of_ceiling"] == 35.0 and got["current_best_pct_of_target"] == 50.0
    none = ceiling.progress({"available": False}, curve, 75.0)
    assert (
        not none["ceiling_available"]
        and none["ceiling_tok_per_sec"] is None
        and none["current_best_pct_of_ceiling"] is None
    )
    assert ceiling.progress(None, [], None)["current_best_tput"] == 0.0


# -- a target as a share of the ceiling --------------------------------------------------------------------------------


def test_a_target_as_a_share_of_the_ceiling_becomes_the_engine_s_throughput_target(
    tmp_path, served, environ, monkeypatch, capfd
):
    model = _model(tmp_path / "models" / "my-model")
    monkeypatch.setattr(
        card, "read", lambda: card.Card(label="mi355x", gfx="gfx950", memory_mib=294912, count=8, facts=MI355X)
    )
    assert optimize.main(["--model", str(model), *_argv(served)[2:], "--target-roofline", "60"]) == 0
    session_dir = _session(tmp_path)
    manifest = json.loads((session_dir / "manifest.json").read_text())
    held = manifest["roofline"]
    assert held["target_pct"] == 60.0 and held["target_tok_per_sec"] == round(
        held["theoretical_peak_tok_per_sec"] * 0.6, 4
    )
    assert manifest["campaign"]["target_roofline"] == 60.0 and manifest["campaign"]["target_tput"] is None
    # The engine's metric is for each GPU; the launch here serves on one.
    seen = json.loads((session_dir / "engine_config.json").read_text())
    assert seen["target"] == pytest.approx(held["target_tok_per_sec"] / held["roofline_provenance"]["runtime_tp"])
    assert "--target-roofline 60: the campaign's target is" in capfd.readouterr().out
    # A resume keeps the campaign's target: another share is another campaign.
    assert optimize.main(["--resume-from", str(session_dir), "--target-roofline", "70"]) == 2
    assert "--target-roofline differs from the session's (60.0)" in capfd.readouterr().err
    assert optimize.main(["--resume-from", str(session_dir), "--target-roofline", "60"]) == 0


def test_a_share_of_a_ceiling_that_is_not_there_is_refused_before_anything_is_made(tmp_path, served, environ, capfd):
    assert optimize.main(_argv(served, "--target-roofline", "60")) == 2
    said = capfd.readouterr().err
    assert "--target-roofline is a share of the session's roofline ceiling, and there is none" in said
    assert "give the throughput itself with --target-tput" in said
    assert not (tmp_path / "workspace").exists() and not (served / ".git").exists()


@pytest.mark.parametrize(
    ("more", "why"),
    [
        (("--target-roofline", "60", "--target-tput", "5000"), "are two targets: give one"),
        (("--target-roofline", "60", "--no-enable-roofline"), "the one leaves the ceiling out"),
    ],
)
def test_what_goes_against_a_share_of_the_ceiling_is_refused(tmp_path, served, environ, capfd, more, why):
    assert optimize.main(_argv(served, *more)) == 2
    assert why in capfd.readouterr().err


def test_a_share_is_above_0_and_at_most_100_and_enable_roofline_says_what_is_so(served):
    from hyperloom.frontdoor import flags

    for bad in ("0", "101", "many"):
        with pytest.raises(SystemExit):
            flags.parse(["-m", "/m", "--target-roofline", bad], {})
    assert flags.parse(["-m", "/m", "--target-roofline", "100"], {}).target_roofline == 100.0
    assert flags.campaign(flags.parse(["-m", "/m", "--enable-roofline"], {}), {}).roofline is True
    assert flags.campaign(flags.parse(["-m", "/m"], {}), {}).roofline is True
    assert flags.campaign(flags.parse(["-m", "/m", "--no-enable-roofline"], {}), {}).roofline is False
