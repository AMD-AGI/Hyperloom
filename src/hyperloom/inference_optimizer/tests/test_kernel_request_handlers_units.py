# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The atom layouts among the framework source prefixes cross-task kernel reuse resolves."""

from __future__ import annotations

import sys
import types

import pytest

from hyperloom.frameworks.framework_paths import resolve_known_source_prefixes


def _ensure_torch_module(monkeypatch):
    try:
        import torch
    except ModuleNotFoundError:
        torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(device_count=lambda: 0),
        )
        monkeypatch.setitem(sys.modules, "torch", torch)
    return torch


class TestReusableSourceRootsAtom:
    """atom layout prefixes participate in cross-task kernel reuse alongside aiter/sglang/vllm."""

    @pytest.mark.parametrize(
        "layout",
        ["/opt/venv/lib/python3.10/site-packages/atom/", "/opt/venv/lib/python3.12/site-packages/atom/"],
        ids=["python-3.10", "python-3.12"],
    )
    def test_includes_the_atom_wheel_layouts(self, layout):
        assert any(layout in r for r in resolve_known_source_prefixes())
