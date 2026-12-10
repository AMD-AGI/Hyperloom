# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Every test here may call ``fresh_database()`` for a new, migrated database it does not have to clean up."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from hyperloom_kb.database import SQLITE_FILE, Database

_factories: list[pytest.TempPathFactory] = []


def fresh_database() -> Database:
    """A new database for the running test, in a directory of its own that pytest removes."""

    if not _factories:
        raise RuntimeError("fresh_database() serves only a running test of hyperloom_kb")
    return Database(_factories[-1].mktemp("kb-database") / SQLITE_FILE)


@pytest.fixture(autouse=True)
def _fresh_databases(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    _factories.append(tmp_path_factory)
    try:
        yield
    finally:
        _factories.pop()


__all__ = ["fresh_database"]
