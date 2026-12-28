# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A run's ``MAX_MODEL_LEN`` is the operator's ``$MAX_MODEL_LEN``, else the model's own context when the requests'
lengths come from data, else ISL+OSL+headroom clamped to that context."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hyperloom.launch import context_length
from hyperloom.launch.context_length import resolve_run_max_model_len


@pytest.fixture(autouse=True)
def _no_pin(monkeypatch) -> None:
    monkeypatch.delenv("MAX_MODEL_LEN", raising=False)


def _model(tmp_path: Path, **config) -> str:
    model = tmp_path / "model"
    model.mkdir()
    if config:
        (model / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return str(model)


def test_max_model_len_clamped_to_native_window(tmp_path):
    # desired = 1024 + 1024 + 4096 = 6144, native window = 4096 -> clamp to 4096.
    assert resolve_run_max_model_len(
        _model(tmp_path, max_position_embeddings=4096), 1024, 1024, lengths_from_data=False
    ) == (4096, "auto")


def test_max_model_len_uses_full_headroom_when_window_large(tmp_path):
    model = _model(tmp_path, max_position_embeddings=32768)

    assert resolve_run_max_model_len(model, 1024, 1024, lengths_from_data=False) == (
        1024 + 1024 + context_length._MAX_MODEL_LEN_HEADROOM,
        "auto",
    )


def test_max_model_len_fallback_when_maxpos_unknown(tmp_path):
    assert resolve_run_max_model_len(_model(tmp_path), 1024, 1024, lengths_from_data=False) == (
        1024 + 1024 + context_length._MAX_MODEL_LEN_HEADROOM,
        "auto",
    )


def test_requests_whose_lengths_come_from_data_run_in_the_models_own_context(tmp_path):
    model = _model(tmp_path, max_position_embeddings=32768)

    assert resolve_run_max_model_len(model, 1024, 1024, lengths_from_data=True) == (32768, "native-context")


def test_the_operators_pin_wins_over_what_the_model_and_the_workload_say(tmp_path, monkeypatch):
    monkeypatch.setenv("MAX_MODEL_LEN", " 10240 ")
    model = _model(tmp_path, max_position_embeddings=4096)

    assert resolve_run_max_model_len(model, 1024, 1024, lengths_from_data=True) == (10240, "$MAX_MODEL_LEN")


@pytest.mark.parametrize("pin", ["ten", "0", "-4096", "8192.0", "true"])
def test_a_pin_that_is_not_a_positive_integer_is_refused_naming_it(tmp_path, monkeypatch, pin):
    monkeypatch.setenv("MAX_MODEL_LEN", pin)

    with pytest.raises(ValueError, match=f"MAX_MODEL_LEN='{pin}' is invalid: expected a positive integer"):
        resolve_run_max_model_len(_model(tmp_path), 1024, 1024, lengths_from_data=False)
