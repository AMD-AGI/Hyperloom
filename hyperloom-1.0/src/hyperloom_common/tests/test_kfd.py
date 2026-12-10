# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import re
from pathlib import Path

from hyperloom_common.kfd import gpu_ids_by_pci_bus

_PCI_ADDRESS = r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]"


def _topology(root: Path, nodes: dict[int, tuple[int, int, int]]) -> Path:
    """A KFD tree whose ``nodes`` map a topology node to its ``(gpu_id, domain, location_id)``; node 0 is the CPU."""
    (root / "proc").mkdir(parents=True)
    for node, (gpu_id, domain, location) in {0: (0, 0, 0), **nodes}.items():
        path = root / "topology" / "nodes" / str(node)
        path.mkdir(parents=True)
        (path / "gpu_id").write_text(f"{gpu_id}\n")
        (path / "properties").write_text(f"cpu_cores_count 0\nlocation_id {location}\ndomain {domain}\n")
    return root


def test_the_address_carries_a_non_zero_pci_domain(tmp_path):
    kfd = _topology(tmp_path, {1: (4660, 0x1, 0x0300)})

    assert gpu_ids_by_pci_bus(kfd) == {"0001:03:00.0": 4660}


def test_device_and_function_bits_of_location_id_are_decoded(tmp_path):
    # bus 0xc1, device 0x1f, function 7: (0xc1 << 8) | (0x1f << 3) | 7
    kfd = _topology(tmp_path, {1: (4660, 0, 0xC1FF), 2: (8800, 0, (0x05 << 8) | (0x02 << 3) | 1)})

    assert gpu_ids_by_pci_bus(kfd) == {"0000:c1:1f.7": 4660, "0000:05:02.1": 8800}


def test_a_partition_location_id_with_high_bits_matches_no_pci_address(tmp_path):
    # A compute partition's node sets bits above the 16-bit bus/device/function, so its key is no PCI address and
    # cannot be mistaken for the card's own.
    kfd = _topology(tmp_path, {1: (4660, 0, 0x0300), 2: (8800, 0, (1 << 28) | 0x0300)})

    by_bus = gpu_ids_by_pci_bus(kfd)

    assert by_bus["0000:03:00.0"] == 4660
    assert [bus for bus, gpu in by_bus.items() if re.fullmatch(_PCI_ADDRESS, bus)] == ["0000:03:00.0"]


def test_an_address_two_nodes_share_is_left_out(tmp_path):
    kfd = _topology(tmp_path, {1: (4660, 0, 0x0300), 2: (8800, 0, 0x0300), 3: (9900, 0, 0x0400)})

    assert gpu_ids_by_pci_bus(kfd) == {"0000:04:00.0": 9900}
