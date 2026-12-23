# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

from pathlib import Path

import yaml

from hyperloom.rounds.workload.launch_evidence import RequestedLaunch, build_launch_evidence

_NO_BLOCK = {"other": {}}


def _point(tmp_path: Path, document: object) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    return path


def test_launch_evidence_of_a_config_that_is_not_a_point_declares_nothing(tmp_path: Path) -> None:
    path = _point(tmp_path, _NO_BLOCK)

    evidence = build_launch_evidence(RequestedLaunch(path, "vllm"), actual_server_log=None, slot=tmp_path)

    assert (evidence["framework"], evidence["model_path"], evidence["requested_server_env"]) == ("vllm", "", {})
    assert evidence["materialized_config_path"] == str(path)
