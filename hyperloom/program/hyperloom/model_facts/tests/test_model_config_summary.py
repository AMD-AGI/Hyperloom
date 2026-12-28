# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for ``summarize_model_config`` (config.json -> structured model info)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hyperloom.model_facts.model_config_utils import (
    sparse_kv_block_size,
    summarize_model_config,
)


def _write_config(model_dir: Path, payload: dict) -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    cfg = model_dir / "config.json"
    cfg.write_text(json.dumps(payload), encoding="utf-8")
    return model_dir


def test_summary_missing_config_returns_empty(tmp_path: Path) -> None:
    assert summarize_model_config(str(tmp_path / "nope")) == {}
    assert summarize_model_config("") == {}


def test_summary_reports_only_the_fields_the_session_reads(tmp_path: Path) -> None:
    m = _write_config(
        tmp_path / "m",
        {
            "model_type": "llama",
            "architectures": ["LlamaForCausalLM"],
            "hidden_size": 4096,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "num_key_value_heads": 32,
            "torch_dtype": "bfloat16",
        },
    )
    assert summarize_model_config(str(m)) == {
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "num_attention_heads": 32,
        "torch_dtype": "bfloat16",
    }


def test_summary_quantization(tmp_path: Path) -> None:
    m = _write_config(
        tmp_path / "m",
        {
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]},
        },
    )
    out = summarize_model_config(str(m))
    assert out["quantization"] == "fp8"


@pytest.mark.parametrize(
    ("quant_cfg", "expected"),
    [
        (
            {
                "quant_method": "quark",
                "global_quant_config": {"weight": {"dtype": "fp4", "group_size": 32}},
                "layer_quant_config": {"*self_attn*": {"weight": {"dtype": "fp8_e4m3"}}},
            },
            "fp4",
        ),
        (
            {
                "quant_method": "compressed-tensors",
                "config_groups": {"group_0": {"targets": ["Linear"], "weights": {"num_bits": 8, "type": "float"}}},
            },
            "fp8",
        ),
    ],
)
def test_summary_quantization_is_the_format_a_toolkit_nests(tmp_path: Path, quant_cfg: dict, expected: str) -> None:
    m = _write_config(
        tmp_path / "m",
        {"num_attention_heads": 32, "num_key_value_heads": 8, "quantization_config": quant_cfg},
    )
    assert summarize_model_config(str(m))["quantization"] == expected


def test_summary_malformed_head_count_is_skipped(tmp_path: Path) -> None:
    m = _write_config(tmp_path / "m", {"model_type": "llama", "num_attention_heads": "thirty-two"})
    assert summarize_model_config(str(m)) == {"model_type": "llama"}


def test_summary_reads_the_nested_text_tower(tmp_path: Path) -> None:
    # A stub text_config wins for model_type; llm_config backfills the head count it omits.
    m = _write_config(
        tmp_path / "m",
        {
            "model_type": "wrapper",
            "architectures": ["WrapperForConditionalGeneration"],
            "text_config": {"model_type": "qwen2"},
            "llm_config": {"num_attention_heads": 64, "num_key_value_heads": 8},
        },
    )
    out = summarize_model_config(str(m))
    assert out["model_type"] == "qwen2"
    assert out["architectures"] == ["WrapperForConditionalGeneration"]
    assert out["num_attention_heads"] == 64


def test_sparse_kv_block_size_top_level(tmp_path: Path) -> None:
    m = _write_config(
        tmp_path / "m",
        {"model_type": "minimax_m3", "sparse_attention_config": {"sparse_block_size": 128}},
    )
    assert sparse_kv_block_size(str(m)) == 128


def test_sparse_kv_block_size_nested_text_config(tmp_path: Path) -> None:
    m = _write_config(
        tmp_path / "m",
        {"text_config": {"sparse_attention_config": {"sparse_block_size": 64}}},
    )
    assert sparse_kv_block_size(str(m)) == 64


def test_sparse_kv_block_size_dense_model_is_none(tmp_path: Path) -> None:
    m = _write_config(tmp_path / "m", {"model_type": "llama"})
    assert sparse_kv_block_size(str(m)) is None


def test_sparse_kv_block_size_unreadable_config_is_none(tmp_path: Path) -> None:
    # No config.json (e.g. an uncached hub-id) -> None, so the caller injects nothing and preserves prior behaviour.
    assert sparse_kv_block_size(str(tmp_path / "nope")) is None
    assert sparse_kv_block_size("") is None
