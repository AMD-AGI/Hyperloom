# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Canonical UTC ISO-8601 timestamp helpers and the seconds in an hour (``hyperloom_common.timeutil``). Stdlib-only."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

SECONDS_PER_HOUR = 3600.0


def now_iso(timespec: str = "microseconds", *, z_suffix: bool = False) -> str:
    """Current UTC time, ISO-8601. *timespec* → isoformat; *z_suffix* renders ``Z``."""
    ts = datetime.now(timezone.utc).isoformat(timespec=timespec)
    if z_suffix:
        ts = ts.replace("+00:00", "Z")
    return ts


def epoch_iso(epoch_s: float) -> str:
    """Unix seconds as a UTC microsecond ISO-8601 string, the ledger ``ts`` format ``now_iso`` also produces."""
    return datetime.fromtimestamp(epoch_s, timezone.utc).isoformat(timespec="microseconds")


def iso_z(ts: Any) -> str:
    """Normalise any ISO-8601 timestamp to canonical second-precision ``...Z`` UTC."""
    if ts is None:
        return ""
    s = str(ts).strip()
    if not s:
        return ""
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return s
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    dt = dt.astimezone(timezone.utc)
    return dt.isoformat(timespec="seconds").replace("+00:00", "Z")


__all__ = ["SECONDS_PER_HOUR", "now_iso", "epoch_iso", "iso_z"]
