# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The point configurations the round library ships: a baseline and a profile per framework."""

from __future__ import annotations

from pathlib import Path

from hyperloom.frameworks.framework_registry import shipped_config_name

SHIPPED_CONFIGS_DIR = Path(__file__).parent / "configs"


def shipped_config(kind: str, framework: str) -> Path:
    """The shipped ``baseline`` or ``profile`` configuration of ``framework``."""
    return SHIPPED_CONFIGS_DIR / shipped_config_name(kind, framework)
