# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit coverage for the two units that turn an acceptance into a named kernel."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from hyperloom.common.overlay import overlay_is_loadable


def _spec(name: str, delta: float, **extra: Any) -> dict[str, Any]:
    return {"short_name": name, "e2e_delta_pct": delta, **extra}


# Which acceptances count as a kernel


# Overlay evidence on malformed manifests


def test_manifest_that_is_not_an_object_is_not_loadable(tmp_path: Path) -> None:
    root = tmp_path / "ov"
    root.mkdir()
    (root / "sitecustomize.py").write_text("# loads\n")
    (root / "_overlay_manifest.json").write_text(json.dumps(["rebinds"]))
    assert overlay_is_loadable(str(root)) is False


# The per-kernel ledger row


def _phase() -> SimpleNamespace:
    return SimpleNamespace(shared_state=SimpleNamespace(kernel_integrate_attempts={}, macro_cycle=3))
