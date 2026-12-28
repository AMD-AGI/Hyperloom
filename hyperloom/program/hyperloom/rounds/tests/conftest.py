# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Fixtures for the round library's tests."""

from __future__ import annotations

from hyperloom.tests.session_fixtures import (  # noqa: F401  (autouse)
    _isolate_session_layout_env,
    _kfd_nodes_in_pci_order,
    _no_node_power_management,
    _no_readable_cards,
)
