# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Scaffold smoke tests (package import, paths, storage schema + transactions)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

import hyperloom.inference_optimizer
from hyperloom.inference_optimizer.session import paths
from hyperloom.common.workspace import ENV_USER_DATA_PATH
from hyperloom.orchestrator.bus.storage.connection import SqliteConnection, open_connection


def test_package_version_matches_metadata():
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as pkg_version

    try:
        expected = pkg_version("hyperloom-inference_optimizer")
    except PackageNotFoundError:
        expected = "0.0.0.dev0"
    assert hyperloom.inference_optimizer.__version__ == expected


















