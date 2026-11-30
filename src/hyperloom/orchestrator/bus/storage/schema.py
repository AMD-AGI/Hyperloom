# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""SQLite schema for the unified Coordinator state DB (``$SESSION_DIR/storage/coordinator.db``)."""

from __future__ import annotations

import sqlite3

from hyperloom.inference_optimizer.session.coordinator_db import DDL


# Default lane capacities; ``--research-lane-capacity`` overrides research_lane at boot.
DEFAULT_LANE_CAPACITIES: dict[str, int] = {
    "server_lifecycle": 1,
    "workspace_mutation": 1,
    "benchmark_lane": 1,
    "profile_lane": 1,
    "research_lane": 1,
    "gpu_research_lane": 1,
    "build_lane": 1,
}


def _seed_default_lane_capacity(cur: sqlite3.Cursor) -> None:
    """Idempotently insert default capacity rows; existing rows are left alone so a resume preserves the operator's choice."""
    for lane, capacity in DEFAULT_LANE_CAPACITIES.items():
        cur.execute(
            "INSERT OR IGNORE INTO lane_capacity(lane, capacity) VALUES (?, ?)",
            (lane, int(capacity)),
        )


def set_lane_capacity(
    conn: sqlite3.Connection,
    lane: str,
    capacity: int,
) -> None:
    """Upsert one ``lane_capacity`` row."""
    cur = conn.cursor()
    try:
        cur.execute("BEGIN IMMEDIATE")
        cur.execute(
            "INSERT INTO lane_capacity(lane, capacity) VALUES (?, ?) "
            "ON CONFLICT(lane) DO UPDATE SET capacity = excluded.capacity",
            (str(lane), int(capacity)),
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        cur.close()


def ensure_schema(conn: sqlite3.Connection) -> None:
    """Idempotently create all tables and seed lane_capacity defaults."""
    cur = conn.cursor()
    try:
        cur.execute("BEGIN IMMEDIATE")
        for stmt in DDL:
            cur.execute(stmt)
        _seed_default_lane_capacity(cur)
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        cur.close()
