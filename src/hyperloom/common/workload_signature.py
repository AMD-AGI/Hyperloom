# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The digest of a session's workload contract that session breakdowns and the explore ledger carry."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping

from hyperloom.common.perf_metric import is_agentx_mode

_FIELDS = ("conc", "isl", "osl", "precision", "tp")


def workload_signature(config: Mapping[str, object], benchmark_mode: str) -> str:
    """A 12-character digest of the workload ``config`` names for a ``benchmark_mode`` session, empty when it names
    none of ``conc``, ``isl``, ``osl``, ``precision`` and ``tp``.

    ``benchmark_mode`` is in the digest so an AgentX and a synthetic session at one shape never share it.
    """
    fields = {name: config.get(name) for name in _FIELDS}
    if not any(str(value or "").strip() for value in fields.values()):
        return ""
    payload = {
        "benchmark_mode": "agentx" if is_agentx_mode(benchmark_mode) else "synthetic",
        **{name: "" if value is None else str(value).strip() for name, value in fields.items()},
    }
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(text.encode("utf-8"), usedforsecurity=False).hexdigest()[:12]


__all__ = ["workload_signature"]
