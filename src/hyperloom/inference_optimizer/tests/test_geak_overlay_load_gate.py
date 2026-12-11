# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit coverage for the overlay load gate on the GEAK revalidation path."""

from __future__ import annotations

import json
from pathlib import Path

from hyperloom.common.overlay import overlay_is_loadable
from hyperloom.orchestrator.kernel.geak_config import (
    _geak_overlay_digest,
)


def _overlay(root: Path, *, sitecustomize: bool = True, manifest: dict | None = None) -> str:
    root.mkdir(parents=True, exist_ok=True)
    if sitecustomize:
        (root / "sitecustomize.py").write_text("# installs the authored kernel\n")
    if manifest is not None:
        (root / "_overlay_manifest.json").write_text(json.dumps(manifest))
    return str(root)


# The gate


def test_empty_overlay_path_is_not_loadable() -> None:
    assert overlay_is_loadable("") is False


def test_missing_directory_is_not_loadable(tmp_path: Path) -> None:
    # 25 of the 64 declared overlays name a directory that does not exist.
    assert overlay_is_loadable(str(tmp_path / "absent")) is False


def test_directory_without_sitecustomize_is_not_loadable(tmp_path: Path) -> None:
    # 30 of the 64 exist but hold no sitecustomize.py: inert on launch.
    path = _overlay(tmp_path / "ov", sitecustomize=False)
    assert overlay_is_loadable(path) is False


def test_sitecustomize_without_a_manifest_is_loadable(tmp_path: Path) -> None:
    # Absence of evidence is not evidence of an empty overlay.
    path = _overlay(tmp_path / "ov")
    assert overlay_is_loadable(path) is True


def test_manifest_naming_a_module_is_loadable(tmp_path: Path) -> None:
    path = _overlay(
        tmp_path / "ov",
        manifest={"modules": [{"file": "kern.py"}], "rebinds": [], "captures": []},
    )
    assert overlay_is_loadable(path) is True


def test_config_only_manifest_is_not_loadable(tmp_path: Path) -> None:
    # GEAK's config-only overlay imports cleanly and installs nothing.
    path = _overlay(
        tmp_path / "ov",
        manifest={
            "modules": [],
            "rebinds": [],
            "note": "config-only result: no kernel overlay accepted",
        },
    )
    assert overlay_is_loadable(path) is False


def test_unreadable_manifest_is_not_loadable(tmp_path: Path) -> None:
    root = tmp_path / "ov"
    _overlay(root)
    (root / "_overlay_manifest.json").write_text("{not json")
    assert overlay_is_loadable(str(root)) is False


# The digest — the content check the config fingerprint does not do








