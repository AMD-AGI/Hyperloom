# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Where a session keeps its lock file and its ownership ledger."""

from __future__ import annotations

from hyperloom.inference_optimizer.session import session_paths


def test_lock_path_under_runtime(tmp_path):
    """The lock lives at ``<session_dir>/runtime/optimizer.lock``."""
    assert session_paths.optimizer_lock_path(tmp_path) == tmp_path / "runtime" / "optimizer.lock"


def test_pod_history_path_under_runtime(tmp_path):
    """The ownership ledger lives at ``<session_dir>/runtime/pod_history.jsonl``."""
    assert session_paths.pod_history_path(tmp_path) == tmp_path / "runtime" / "pod_history.jsonl"
