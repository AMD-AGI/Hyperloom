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
    assert got["available"] and got["throughput_unit"] == "tok/s" and got["roofline_bound_kind"] in ("memory", "compute")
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
    assert got["theoretical_peak_tok_per_sec"] <= min(got["roofline_mem_ceiling_tok_per_sec"], got["roofline_cmp_ceiling_tok_per_sec"])
    held = got["roofline_provenance"]
    assert held["formula"] == "perfmodel" and held["compute_peak_convention"] == "vendor"
    assert (held["runtime_tp"], held["effective_concurrency"], held["runtime_isl"], held["runtime_osl"]) == (2, 64, 1024, 512)
    assert held["memory_bandwidth_gbps"] == 8000.0 and held["card"] == {"name": "AMD Instinct MI355X", "gfx": "gfx950"}
    assert held["dtype_source"] == "config_torch_dtype" and held["runtime_framework"] == "vllm"
    ops = got["perfmodel_breakdown"]["ops"]
    assert {"q_proj", "sdpa", "lm_head"} <= {op["name"] for op in ops} and abs(sum(op["pct_time"] for op in ops) - 1.0) < 1e-9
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
    assert got["available"] and got["roofline_provenance"]["formula"] == "legacy" and got["roofline_bound_kind"] == "memory"
    assert "perfmodel_breakdown" not in got


def test_a_figure_as_a_share_of_the_ceiling_is_capped_as_reported_and_kept_as_it_is():
    record = {"theoretical_peak_tok_per_sec": 2000.0}
    assert ceiling.within_pct(record, 500.0) == (25.0, 25.0)
    assert ceiling.within_pct(record, 2500.0) == (100.0, 125.0)
    assert ceiling.within_pct(record, None) == ceiling.within_pct(None, 500.0) == ceiling.within_pct({}, 500.0) == (None, None)


# -- the record a new session keeps -----------------------------------------------------------------------------------


def test_a_new_session_keeps_its_ceiling_in_the_manifest_and_says_it(tmp_path, served, environ, monkeypatch, capfd):
    model = _model(tmp_path / "models" / "my-model")
    monkeypatch.setattr(card, "read", lambda: card.Card(label="mi355x", gfx="gfx950", memory_mib=294912, count=8, facts=MI355X))
    assert optimize.main(["--model", str(model), *_argv(served)[2:]]) == 0
    held = json.loads((_session(tmp_path) / "manifest.json").read_text())["roofline"]
    assert held["available"] and held["theoretical_peak_tok_per_sec"] > 0
    # The session's own point: the launch's tensor-parallel size, the campaign's concurrency and lengths.
    seen = json.loads((_session(tmp_path) / "engine_config.json").read_text())
    assert held["roofline_provenance"]["runtime_isl"] == 1024 and held["roofline_provenance"]["effective_concurrency"] == 64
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
    monkeypatch.setattr(card, "read", lambda: card.Card(label="mi355x", gfx="gfx950", memory_mib=294912, count=8, facts=MI355X))
    assert optimize.main(["--model", str(model), *_argv(served)[2:], "--no-enable-roofline"]) == 0
    assert json.loads((_session(tmp_path) / "manifest.json").read_text())["roofline"] == {
        "available": False, "why": "--no-enable-roofline",
    }  # fmt: skip
