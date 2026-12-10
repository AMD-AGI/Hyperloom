# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for :mod:`hyperloom.orchestrator.bus.storage.schema`."""

from __future__ import annotations

import sqlite3

import pytest

from hyperloom.orchestrator.bus.storage import schema


class _SpyConn(sqlite3.Connection):
    """Connection subclass that records rollbacks and can force commit errors."""

    fail_commit = False
    rolled_back = False

    def commit(self):  # type: ignore[override]
        if self.fail_commit:
            raise sqlite3.OperationalError("boom")
        return super().commit()

    def rollback(self):  # type: ignore[override]
        self.rolled_back = True
        return super().rollback()


def test_ensure_schema_rolls_back_on_error():
    conn = sqlite3.connect(":memory:", factory=_SpyConn)
    conn.fail_commit = True
    conn.rolled_back = False
    with pytest.raises(sqlite3.OperationalError):
        schema.ensure_schema(conn)
    assert conn.rolled_back is True
    conn.close()
