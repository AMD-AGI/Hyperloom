# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The store of measurements the performance gate reverted, shared by every session that names it.

One record per reverted measurement, filed under the key of everything that decided what was measured and how it was
graded (:func:`measurement_key` of the caller's identity document). A session that would measure the same thing again
looks the key up first and does not measure it. A hit only ever removes a measurement: nothing stored is replayed as a
number, so a verdict that keeps a change always rests on a measurement taken now.

Off unless ``HYPERLOOM_MEASUREMENT_STORE`` names a directory. Records older than ``HYPERLOOM_MEASUREMENT_MAX_AGE_DAYS``
(14) are not used. Sessions on other hosts and other accounts of one group may file into one store at once: each
record is written to a temporary file of its own and renamed into place, and below shared storage the directories
are made group-writable.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

from hyperloom_common.io import SHARED, atomic_write_text

log = logging.getLogger(__name__)

ENV_STORE = "HYPERLOOM_MEASUREMENT_STORE"
ENV_MAX_AGE_DAYS = "HYPERLOOM_MEASUREMENT_MAX_AGE_DAYS"
DEFAULT_MAX_AGE_DAYS = 14.0
SCHEMA = 2
OUTCOME_REVERT = "REVERT"


def store_root() -> Path | None:
    raw = str(os.environ.get(ENV_STORE) or "").strip()
    return Path(raw) if raw else None


def store_enabled() -> bool:
    return store_root() is not None


def _max_age_sec() -> float:
    try:
        days = float(os.environ.get(ENV_MAX_AGE_DAYS, DEFAULT_MAX_AGE_DAYS))
    except (TypeError, ValueError):
        days = DEFAULT_MAX_AGE_DAYS
    return max(0.0, days) * 86400.0


def measurement_key(identity: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode()).hexdigest()


def _record_path(root: Path, key: str) -> Path:
    return root / key[:2] / f"{key}.json"


def lookup_revert(key: str, *, now: float | None = None) -> dict[str, Any] | None:
    """The fresh stored REVERT for ``key``, or None."""
    root = store_root()
    if root is None or not key:
        return None
    try:
        record = json.loads(_record_path(root, key).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict) or record.get("schema") != SCHEMA or record.get("outcome") != OUTCOME_REVERT:
        return None
    age = (now if now is not None else time.time()) - float(record.get("ts_epoch") or 0.0)
    if age < 0 or age > _max_age_sec():
        return None
    return record


def record_revert(key: str, identity: dict[str, Any], fields: dict[str, Any]) -> None:
    """Store a reverted measurement under ``key``; a re-measurement replaces it."""
    root = store_root()
    if root is None or not key:
        return
    doc = {
        **fields,
        "schema": SCHEMA,
        "key": key,
        "identity": identity,
        "outcome": OUTCOME_REVERT,
        "ts_epoch": time.time(),
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    path = _record_path(root, key)
    try:
        atomic_write_text(path, json.dumps(doc, indent=1, default=str), options=SHARED)
    except OSError as exc:
        log.warning("measurement store: could not record %s (%s)", path, exc)


__all__ = [
    "DEFAULT_MAX_AGE_DAYS",
    "ENV_MAX_AGE_DAYS",
    "ENV_STORE",
    "OUTCOME_REVERT",
    "SCHEMA",
    "lookup_revert",
    "measurement_key",
    "record_revert",
    "store_enabled",
    "store_root",
]
