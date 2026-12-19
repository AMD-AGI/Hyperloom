# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for reading a card's compute-partition shape."""

from __future__ import annotations

import pytest

from hyperloom.common import gpu_partition as gp


@pytest.fixture
def smi(monkeypatch):
    """Route every amd-smi read through a scripted payload table."""
    payloads: dict[str, object] = {}
    calls: list[list[str]] = []

    def fake(args, timeout_s=gp._READ_TIMEOUT_S):
        argv = list(args)
        calls.append(argv)
        for key, payload in payloads.items():
            if key in " ".join(argv):
                if isinstance(payload, Exception):
                    raise payload
                return payload
        raise gp.PartitionError(f"no scripted payload for {argv}")

    monkeypatch.setattr(gp, "_amd_smi_json", fake)
    return type("Smi", (), {"payloads": payloads, "calls": calls})()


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
