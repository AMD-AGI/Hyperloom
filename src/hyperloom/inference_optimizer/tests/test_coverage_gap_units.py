# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

from pathlib import Path

import pytest


def test_server_lifecycle_remaining_resolution_branches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import yaml

    from hyperloom.rounds.serving import server_lifecycle as sl

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("benchmark: [", encoding="utf-8")
    info = sl.resolve_lifecycle_params(bad_yaml)
    assert info["eligible"] is False
    assert "could not read" in info["reason"]

    no_block = tmp_path / "no-block.yaml"
    no_block.write_text(yaml.safe_dump({"other": {}}), encoding="utf-8")
    info = sl.resolve_lifecycle_params(no_block)
    assert info["eligible"] is False
    assert "could not read" in info["reason"]

    invalid_port = tmp_path / "invalid-port.yaml"
    invalid_port.write_text(
        yaml.safe_dump({"benchmark": {"framework": "xdit", "envs": {"PORT": "bad"}}}),
        encoding="utf-8",
    )
    info = sl.resolve_lifecycle_params(invalid_port)
    assert info["port"] == sl.REUSE_PORT_DEFAULT
    assert "scriptable framework" in info["reason"]

    profiler = tmp_path / "profiler.yaml"
    profiler.write_text(
        yaml.safe_dump(
            {
                "benchmark": {
                    "framework": "vllm",
                    "benchmark_script": "vllm_mi300x.sh",
                    "envs": {"PORT": 8888},
                    "profiler": {"torch_profiler": {"enabled": True}},
                }
            }
        ),
        encoding="utf-8",
    )
    info = sl.resolve_lifecycle_params(profiler)
    assert info["eligible"] is False
    assert "torch_profiler" in info["reason"]
