# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for the context-window preflight."""

from __future__ import annotations

import json
from pathlib import Path

from hyperloom.model_facts import model_config_utils


def _write_config(model_dir: Path, **fields) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(json.dumps(fields), encoding="utf-8")


# max_position_embeddings loader
def test_loads_max_position_embeddings(tmp_path):
    m = tmp_path / "model"
    _write_config(m, model_type="llama", max_position_embeddings=2048)
    assert model_config_utils.load_model_max_position_embeddings(str(m)) == 2048


def test_loads_alias_and_nested_text_config(tmp_path):
    m = tmp_path / "alias"
    _write_config(m, n_positions=4096)
    assert model_config_utils.load_model_max_position_embeddings(str(m)) == 4096
    n = tmp_path / "nested"
    n.mkdir()
    (n / "config.json").write_text(
        json.dumps({"text_config": {"max_position_embeddings": 8192}}),
        encoding="utf-8",
    )
    assert model_config_utils.load_model_max_position_embeddings(str(n)) == 8192


def test_missing_config_returns_none(tmp_path):
    assert model_config_utils.load_model_max_position_embeddings(str(tmp_path / "nope")) is None


# The preflight stop_reason must be a canonical STOP_REASON_VOCAB term.
def test_context_window_stop_reason_is_canonical_vocab():
    from hyperloom.inference_optimizer.breakdown.stop_reasons import (
        STOP_REASON_VOCAB,
        is_valid_stop_reason,
    )

    assert "model_context_window_too_small" in STOP_REASON_VOCAB
    assert is_valid_stop_reason("model_context_window_too_small")
