# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""``detect_checkpoint_precision``: the precision a checkpoint's ``config.json`` declares."""

from __future__ import annotations


def test_detect_checkpoint_precision_bf16_from_torch_dtype(tmp_path):
    from hyperloom.model_facts.model_config_utils import detect_checkpoint_precision

    (tmp_path / "config.json").write_text('{"torch_dtype": "bfloat16"}', encoding="utf-8")
    assert detect_checkpoint_precision(str(tmp_path)) == "bf16"


def test_detect_checkpoint_precision_fp8_from_quant_method(tmp_path):
    from hyperloom.model_facts.model_config_utils import detect_checkpoint_precision

    (tmp_path / "config.json").write_text('{"quantization_config": {"quant_method": "fp8"}}', encoding="utf-8")
    assert detect_checkpoint_precision(str(tmp_path)) == "fp8"


def test_detect_checkpoint_precision_fallback_on_missing():
    from hyperloom.model_facts.model_config_utils import detect_checkpoint_precision

    assert detect_checkpoint_precision("/nonexistent/model/path") == ""
    assert detect_checkpoint_precision(None) == ""


def test_detect_checkpoint_precision_propagates_summary_failure(monkeypatch):
    import pytest

    from hyperloom.model_facts import model_config_utils
    from hyperloom.model_facts.model_config_utils import detect_checkpoint_precision

    def summary_fails(_path):
        raise RuntimeError("summary bug")

    monkeypatch.setattr(model_config_utils, "summarize_model_config", summary_fails)

    with pytest.raises(RuntimeError):
        detect_checkpoint_precision("/models/any")


def test_detect_checkpoint_precision_reads_the_dtype_newer_configs_write(tmp_path):
    from hyperloom.model_facts.model_config_utils import detect_checkpoint_precision

    (tmp_path / "config.json").write_text('{"dtype": "bfloat16"}', encoding="utf-8")
    assert detect_checkpoint_precision(str(tmp_path)) == "bf16"


def test_detect_checkpoint_precision_float8_e4m3fn(tmp_path):
    from hyperloom.model_facts.model_config_utils import detect_checkpoint_precision

    (tmp_path / "config.json").write_text('{"torch_dtype": "float8_e4m3fn"}', encoding="utf-8")
    assert detect_checkpoint_precision(str(tmp_path)) == "fp8"
