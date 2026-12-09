# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The InferaSim calibration's use: only a calibration that passed its check is applied, and its report's hints."""

from __future__ import annotations

import json
from pathlib import Path

from hyperloom.orchestrator.actions.executors.explore_prefilter import inferasim_calibration as cal


def _write(session: Path, *, trusted: bool, with_calibration: bool = True) -> Path:
    d = cal.calibration_dir(session)
    d.mkdir(parents=True)
    (d / "preflight.json").write_text(json.dumps({"trusted": trusted}))
    if with_calibration:
        (d / "calibration.json").write_text("{}")
    return d


def test_only_a_trusted_calibration_is_used(tmp_path: Path) -> None:
    trusted, untrusted, incomplete = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    d = _write(trusted, trusted=True)
    _write(untrusted, trusted=False)
    _write(incomplete, trusted=True, with_calibration=False)
    assert cal.trusted_calibration(trusted) == str(d / "calibration.json")
    assert cal.trusted_calibration(untrusted) is None
    assert cal.trusted_calibration(incomplete) is None
    assert cal.trusted_calibration(tmp_path / "none") is None


def test_off_unless_asked(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv(cal.ENV_CALIBRATE, raising=False)
    assert cal.run_after_roofline(tmp_path, tmp_path, "bf16") is None


def _launch(tmp_path: Path, model: dict, framework: str = "sglang") -> Path:
    path = tmp_path / "launch.json"
    path.write_text(json.dumps({"base": {"model": model, "framework": framework}}))
    return path


def test_the_model_is_named_by_its_preset_and_engine_unless_a_registry_key_is_set(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv(cal.ENV_CALIBRATION_MODEL, raising=False)
    monkeypatch.delenv("HYPERLOOM_INFERASIM_MODEL", raising=False)
    launch = _launch(tmp_path, {"id": "Qwen3-8B", "path": "/data/models/Qwen3-8B"})
    assert cal._model_args(launch) == ["--preset", "qwen3_8B", "--engine", "sglang"]
    monkeypatch.setenv(cal.ENV_CALIBRATION_MODEL, "qwen3_8b")
    assert cal._model_args(launch) == ["--model", "qwen3_8b"]


def test_a_model_inferasim_has_no_preset_for_is_skipped_with_the_reason(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv(cal.ENV_CALIBRATION_MODEL, raising=False)
    monkeypatch.delenv("HYPERLOOM_INFERASIM_MODEL", raising=False)
    why = cal._model_args(_launch(tmp_path, {"id": "Unknown-Model-7B", "path": "/m/Unknown-Model-7B"}))
    assert isinstance(why, str) and "no InferaSim preset" in why and cal.ENV_CALIBRATION_MODEL in why


def test_the_installer_s_packages_are_found_beside_the_checkout(tmp_path: Path) -> None:
    from hyperloom.orchestrator.actions.executors.explore_prefilter import inferasim_bridge as bridge

    assert bridge.inferasim_deps(str(tmp_path)) is None
    (tmp_path / bridge.DEPS_SUBDIR).mkdir(parents=True)
    assert bridge.inferasim_deps(str(tmp_path)) == str(tmp_path / bridge.DEPS_SUBDIR)


def test_hints_carry_the_room_and_the_worthwhile_techniques() -> None:
    report = {
        "room": {
            "areas": [
                {"label": "Dense GEMMs", "measured_ms": 3.4, "floor_ms": 1.9, "room_ms": 1.5},
                {"label": "Norms", "measured_ms": 0.3, "floor_ms": 0.02, "room_ms": 0.28},
            ]
        },
        "ceiling": {"tput_per_gpu": 28690},
        "techniques": [
            {
                "id": "a",
                "title": "Tile attention",
                "check": "grid",
                "area": "attn_full",
                "expected_gain_pct": 9.8,
                "simulated_gain_pct": 15.0,
                "reach": 0.65,
                "ceiling_gain_pct": 15.0,
            },
            {
                "id": "b",
                "title": "Too small",
                "area": "norm",
                "expected_gain_pct": 0.4,
                "simulated_gain_pct": 0.6,
                "reach": 0.66,
            },
        ],
    }
    hints = cal._hints(report)
    assert [h["domain_tags"][0] for h in hints] == ["roofline", "attn_full"]
    assert "Dense GEMMs 3.40 ms (floor 1.90)" in hints[0]["what"]
    assert hints[1]["expected_impact"].startswith("+9.8% expected")
    assert all(h["source"] == cal.HINT_SOURCE for h in hints)
