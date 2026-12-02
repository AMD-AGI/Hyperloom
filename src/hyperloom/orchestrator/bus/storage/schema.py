# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""SQLite schema for the unified Coordinator state DB (``$SESSION_DIR/storage/coordinator.db``)."""

from __future__ import annotations

import sqlite3

from hyperloom.inference_optimizer.session.coordinator_db import DDL


def ensure_schema(conn: sqlite3.Connection) -> None:
    """Idempotently create all tables."""
    cur = conn.cursor()
    try:
        cur.execute("BEGIN IMMEDIATE")
        for stmt in DDL:
            cur.execute(stmt)
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        cur.close()
