# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Coverage for the operator-declared write boundary: destination and artifact refusal."""

from __future__ import annotations

from hyperloom.inference_optimizer.write_scope import READABLE_ENV, WRITABLE_ENV, encode_paths
from hyperloom.orchestrator.framework.write_boundary import artifacts_refused_by_boundary, refuse_targets


def test_refuse_targets_names_a_destination_outside_the_boundary(tmp_path, monkeypatch):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    monkeypatch.setenv(WRITABLE_ENV, encode_paths([allowed]))
    monkeypatch.delenv(READABLE_ENV, raising=False)

    refusal = refuse_targets([tmp_path / "outside.py"])

    assert refusal is not None and "outside the declared write boundary" in refusal


def test_refuse_targets_admits_a_destination_inside_the_boundary(tmp_path, monkeypatch):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    monkeypatch.setenv(WRITABLE_ENV, encode_paths([allowed]))
    monkeypatch.delenv(READABLE_ENV, raising=False)

    assert refuse_targets([allowed / "inside.py"]) is None


def test_refuse_targets_names_the_first_excluded_destination_only(tmp_path, monkeypatch):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    monkeypatch.setenv(WRITABLE_ENV, encode_paths([allowed]))
    monkeypatch.delenv(READABLE_ENV, raising=False)

    refusal = refuse_targets([allowed / "inside.py", tmp_path / "first_bad.py", tmp_path / "second_bad.py"])

    assert "first_bad.py" in refusal and "second_bad.py" not in refusal


def test_refuse_targets_permits_everything_when_no_boundary_is_declared(tmp_path, monkeypatch):
    monkeypatch.delenv(WRITABLE_ENV, raising=False)
    monkeypatch.delenv(READABLE_ENV, raising=False)

    assert refuse_targets([tmp_path / "anywhere.py"]) is None


def test_artifacts_refused_by_boundary_refuses_only_the_target_outside(tmp_path, monkeypatch):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    monkeypatch.setenv(WRITABLE_ENV, encode_paths([allowed]))
    monkeypatch.delenv(READABLE_ENV, raising=False)

    inside = allowed / "cfg.json"
    outside = tmp_path / "outside" / "cfg.json"

    assert artifacts_refused_by_boundary([inside, outside]) == [str(outside)]


def test_artifacts_refused_by_boundary_permits_everything_when_no_boundary_is_declared(tmp_path, monkeypatch):
    monkeypatch.delenv(WRITABLE_ENV, raising=False)
    monkeypatch.delenv(READABLE_ENV, raising=False)

    assert artifacts_refused_by_boundary([tmp_path / "anywhere.json"]) == []
