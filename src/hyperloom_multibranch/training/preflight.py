# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Whether a set of nodes may be measured on: Primus's preflight, read and held to the cluster's own baseline.

Two of Primus's checks run when a window opens (:mod:`.windows`):

- ``primus-cli direct -- node_smoke --tier2-perf`` on every node, with no rendezvous: GPU health, processes holding a
  GPU, XGMI, the NICs and a local RCCL all-reduce. It writes one JSON per host (:func:`read_smoke`).
- ``primus-cli direct -- preflight --tests inter-allreduce,inter-alltoall --quick`` across the nodes: the inter-node
  collectives' bandwidth, in a Markdown report (:func:`read_inter_node`).

A window is measured on only when every node passed its smoke check and no node is quarantined, and every inter-node
bandwidth is at least :data:`BANDWIDTH_FLOOR` of the cluster's baseline for the same collective, size and node count
(:func:`window_verdict`). A window that is not is NOT MEASURED: what ran on it says nothing about a candidate. A node
that fails its smoke check is quarantined (:class:`Quarantine`), and the next allocation is asked to leave it out.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

#: The share of the cluster's baseline bandwidth a window's inter-node collectives must reach.
BANDWIDTH_FLOOR = 0.85

_TABLE = re.compile(r"InterNodeComm - (?P<op>\w+)-(?P<nodes>\d+)nodes \(GB/s\)")
_SIZE = re.compile(r"^(?P<n>\d+)(?P<unit>[KMG]B)$")


@dataclass(frozen=True)
class SmokeVerdict:
    """The smoke check of a set of nodes: the hosts that passed, and each failing host's reasons."""

    passing: tuple[str, ...]
    failing: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.failing


def read_smoke(reports: Iterable[Mapping[str, object]]) -> SmokeVerdict:
    """The verdict of node_smoke's per-host reports (``{"host", "status", "fail_reasons", ...}``)."""

    passing, failing = [], {}
    for report in reports:
        host = str(report["host"])
        if report.get("status") == "PASS":
            passing.append(host)
        else:
            failing[host] = tuple(str(reason) for reason in report.get("fail_reasons") or ("no PASS status",))
    return SmokeVerdict(tuple(sorted(passing)), failing)


def read_inter_node(report: str) -> dict[tuple[str, int, int], float]:
    """The bandwidths of Primus preflight's Markdown report, in GB/s, by ``(collective, nodes, size in MB)``."""

    out: dict[tuple[str, int, int], float] = {}
    lines = report.splitlines()
    for at, line in enumerate(lines):
        table = _TABLE.search(line)
        if not table:
            continue
        header = [cell.strip() for cell in lines[at + 1].strip().strip("|").split("|")]
        row = [cell.strip() for cell in lines[at + 3].strip().strip("|").split("|")]
        for name, value in zip(header, row):
            size = _SIZE.match(name)
            if size:
                megabytes = int(size["n"]) * {"KB": 1 / 1024, "MB": 1, "GB": 1024}[size["unit"]]
                out[(table["op"], int(table["nodes"]), int(megabytes))] = float(value)
    return out


def window_verdict(
    smoke: SmokeVerdict,
    bandwidths: Mapping[tuple[str, int, int], float],
    baseline: Mapping[tuple[str, int, int], float],
    quarantined: Iterable[str] = (),
) -> tuple[bool, tuple[str, ...]]:
    """Whether a window may be measured on, and why not: a failed or quarantined node, or an inter-node collective
    under :data:`BANDWIDTH_FLOOR` of the baseline's at the same size and node count. A collective the baseline lacks is
    not judged (the first windows on a cluster write its baseline)."""

    reasons = [f"{host}: node smoke failed ({', '.join(why)})" for host, why in sorted(smoke.failing.items())]
    reasons += [f"{host} is quarantined" for host in sorted(set(quarantined) & set(smoke.passing))]
    for key, measured in sorted(bandwidths.items()):
        expected = baseline.get(key)
        if expected and measured < BANDWIDTH_FLOOR * expected:
            op, nodes, size = key
            reasons.append(f"{op} over {nodes} nodes at {size} MB: {measured:.1f} GB/s, baseline {expected:.1f}")
    return not reasons, tuple(reasons)


class Quarantine:
    """The nodes not to measure on, kept in a JSON file: ``{host: {"reason": ..., "at": ...}}``."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def hosts(self) -> frozenset[str]:
        if not self._path.is_file():
            return frozenset()
        return frozenset(json.loads(self._path.read_text()))

    def add(self, host: str, reason: str) -> None:
        held = json.loads(self._path.read_text()) if self._path.is_file() else {}
        held[host] = {"reason": reason, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(held, indent=1) + "\n")


__all__ = [
    "BANDWIDTH_FLOOR",
    "Quarantine",
    "SmokeVerdict",
    "read_inter_node",
    "read_smoke",
    "window_verdict",
]
