# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The checkpoint fault that belongs to the host."""

from __future__ import annotations

from hyperloom.enablement.bringup import missing_checkpoint


def test_a_checkpoint_path_that_does_not_resolve_is_a_fault(tmp_path):
    """An absolute weights path with nothing behind it stops the round."""
    absent = tmp_path / "absent-checkpoint"
    assert missing_checkpoint(str(absent)) == f"the checkpoint path {absent} does not exist on this host"


def test_a_checkpoint_path_that_resolves_is_no_fault(tmp_path):
    assert missing_checkpoint(str(tmp_path)) == ""


def test_a_repository_id_is_not_judged_as_a_path():
    """A hub id names no local path, so nothing about this host refutes it."""
    assert missing_checkpoint("org/Model-8B") == ""
    assert missing_checkpoint("") == ""
