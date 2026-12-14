# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The cluster's canary on the fake cluster: what it refuses, what it warns of, and what it measures."""

from __future__ import annotations

import dataclasses

from hyperloom_multibranch.training.canary import checks, run_canary
from hyperloom_multibranch.training.runner import Runner, transport_of


def _runner(cluster, tmp_path):
    config = dataclasses.replace(cluster["config"], record=str(tmp_path / "rgpu_session"))
    return Runner(config, transport_of(config, tmp_path), tmp_path)


def test_a_cluster_whose_shared_directory_is_shared_and_whose_recipe_trains_passes(cluster, tmp_path):
    record = run_canary(_runner(cluster, tmp_path), cluster["root"], tmp_path / "out", gpus=8)
    assert record["ok"] and record["problems"] == [] and record["warnings"] == []
    assert record["trained"]["step_ms"] == 18600.0
    assert (tmp_path / "out" / "canary.json").is_file()


def test_a_shared_directory_private_to_each_run_refuses_the_campaign(cluster, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_CANARY_PRIVATE", "1")
    record = run_canary(_runner(cluster, tmp_path), cluster["root"], tmp_path / "out", gpus=8)
    assert not record["ok"] and record["problems"][0].startswith("HL_ROOT is not shared between runs")
    assert record["trained"] == {}


def test_a_fuse_root_and_little_tmp_are_warned_of_and_missing_gpus_refused():
    first = {"marker": "r1", "shared_writable": True, "gpus": 8, "tmp_free_gb": 500, "root_fs": "xfs"}
    second = {**first, "markers_seen": ["r1"], "root_fs": "fuseblk", "tmp_free_gb": 10, "gpus": 4}
    problems, warnings = checks(first, second, gpus=8)
    assert problems == ["a run sees 4 GPUs of the node's 8"]
    assert warnings[0].startswith("the run's root is a FUSE file system")
    assert warnings[1] == "/tmp has 10 GB free, under 50"
