# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for reading a card's compute-partition shape."""

from __future__ import annotations

import pytest

from hyperloom_common.amd_smi import AmdSmiError

from hyperloom.common import gpu_partition as gp


@pytest.fixture
def smi(monkeypatch):
    """Route every amd-smi read through a scripted payload table."""
    payloads: dict[str, object] = {}

    def fake(*args):
        payload = payloads.get(" ".join(args))
        if payload is None:
            raise AmdSmiError(f"amd-smi {' '.join(args)} could not run: no scripted payload")
        return payload

    monkeypatch.setattr(gp, "read_amd_smi_json", fake)
    return type("Smi", (), {"payloads": payloads})()


class TestReadPartitionModes:
    def test_reads_the_mode_of_every_card(self, smi):
        smi.payloads["partition"] = {
            "current_partition": [
                {"gpu_id": 0, "accelerator_type": "SPX"},
                {"gpu_id": 3, "accelerator_type": "CPX"},
            ]
        }
        assert gp.read_partition_modes() == {0: "SPX", 3: "CPX"}

    def test_an_empty_report_raises_rather_than_returning_nothing(self, smi):
        smi.payloads["partition"] = {"current_partition": []}
        with pytest.raises(gp.PartitionError, match="reported no compute-partition state"):
            gp.read_partition_modes()

    def test_rows_without_a_usable_gpu_id_are_skipped(self, smi):
        smi.payloads["partition"] = {
            "current_partition": [
                {"gpu_id": "n/a", "accelerator_type": "SPX"},
                {"gpu_id": 1, "accelerator_type": "DPX"},
            ]
        }
        assert gp.read_partition_modes() == {1: "DPX"}

    def test_an_amd_smi_failure_is_a_partition_error(self, smi):
        """Callers catch PartitionError alone to report the mode as unread."""
        with pytest.raises(gp.PartitionError, match="amd-smi partition could not run"):
            gp.read_partition_modes()
