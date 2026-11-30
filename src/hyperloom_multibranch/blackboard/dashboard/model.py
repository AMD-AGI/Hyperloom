# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What the dashboard shows, as JSON-ready data built from one blackboard snapshot.

* ``branches``: each branch's progress, its head's gain over the baseline, and, when the progress rows are scored
  (pass :class:`FrontierScoring`'s rows to show them), its stall evidence: the judged tests since its last commit
  against the stop bar, the gain its merged commits brought, the trend, and what holds it under the safety envelope
  or makes it a stop candidate;
* ``playbook``: the scheduling playbook the session plays, as its manifest records it, and the breach it fell back on;
* ``stranded``: the branches that lead integration by more than the merge bar while commits of theirs failed to merge,
  with those commits (:func:`~hyperloom_multibranch.blackboard.rsi.stranded.stranded_leads`);
* ``spend``: the session's GPU hours, the card hours its leases held outside the tests and its LLM dollars so far, its
  specialists', judge's and resolver's together, and the tokens of the LLM calls whose model the price sheet does not
  list, which the dollars leave out;
* ``in_flight``: tests requested and neither measured nor withdrawn yet, and the claims held now;
* ``directions``: every direction an intent named, the states it was tried on, its best gain, the running branches
  whose head carries one of its commits and the branches holding a claim on it;
* ``hypotheses``: every hypothesis a specialist logged, at its latest version;
* ``queue``: the toolbox's queue lengths, latest cold start and latest housekeeping failure, when the caller passes
  ``Toolbox.queue_state()``;
* ``lineage`` and ``splits``: every commit, every branch, and the branches split off for a correctness fix;
* ``sandboxes``: per measurement environment, the tests run there and their GPU time;
* ``environment_changes``: where a node's image, GPU model, power cap or partition mode moved between its results;
* ``quarantined``: the nodes and GPU sets out of service.

The run entry point decides when to rebuild it; :func:`write_dashboard` writes ``dashboard.json`` and
``dashboard.html`` atomically, so a reader never sees half a page.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hyperloom_common.io import atomic_write_bytes, atomic_write_json
from hyperloom_common.timeutil import epoch_iso
from hyperloom.common.gain_math import gain_pct
from hyperloom_multibranch.contracts.blackboard.records import BranchProgress, BlackboardSnapshot
from hyperloom_multibranch.contracts.blackboard.vocab import ClaimStatus, LineageKind
from hyperloom_multibranch.contracts.toolbox import QueueState
from hyperloom_multibranch.blackboard.codec import encode
from hyperloom_multibranch.blackboard.dashboard.page import render_html
from hyperloom_multibranch.blackboard.knowledge.breakdown import measurement_usage, session_spend
from hyperloom_multibranch.blackboard.rsi.analysis import direction_occupancy, hypothesis_ledger
from hyperloom_multibranch.blackboard.rsi.frontier import (
    CANDIDATE_COMPONENT,
    MERGED_GAIN_COMPONENT,
    PENDING_CONFIRM_HOLD,
    STALL_BAR_COMPONENT,
    STALLED_COMPONENT,
    TREND_COMPONENT,
    envelope_hold,
)
from hyperloom_multibranch.blackboard.rsi.playbook import FALLBACK_KEY, PLAYBOOK_KEY
from hyperloom_multibranch.blackboard.rsi.stranded import stranded_leads

SCHEMA_VERSION = "multibranch-dashboard-1"
DASHBOARD_JSON = "dashboard.json"
DASHBOARD_HTML = "dashboard.html"


def _gain(values: Mapping[str, float], baseline: Mapping[str, float], metric: str) -> float | None:
    return gain_pct(values.get(metric), baseline.get(metric, 0.0))


def _evidence(row: BranchProgress) -> dict[str, Any] | None:
    """The stall evidence a scored row carries: the judged tests since its last commit that did not fail to merge
    against the stop bar, the gain its merged commits brought, the trend, and what holds it, a candidate waiting for
    its confirm or the safety envelope (:func:`~.frontier.envelope_hold`), or makes it a candidate; ``None`` for a row
    without it, as in a session that plays no playbook."""

    if row.frontier is None or STALLED_COMPONENT not in row.frontier.components:
        return None
    components = row.frontier.components
    held = [what for what in (PENDING_CONFIRM_HOLD if row.pending else "", envelope_hold(components)) if what]
    return {
        "stalled_tests": components.get(STALLED_COMPONENT),
        "stall_bar": components.get(STALL_BAR_COMPONENT),
        "merged_gain_pct": components.get(MERGED_GAIN_COMPONENT),
        "trend_pct": components.get(TREND_COMPONENT),
        "held_by": held,
        "stop_candidate": bool(components.get(CANDIDATE_COMPONENT)),
    }


def _branches(snapshot: BlackboardSnapshot, rows: Sequence[BranchProgress], metric: str) -> list[dict[str, Any]]:
    baseline = snapshot.baseline.values if snapshot.baseline is not None else {}
    return [
        {
            "branch": row.branch,
            "running": row.running,
            "start_commit": row.start_commit,
            "head_commit": row.head_commit,
            "tests": row.tests,
            "commits": row.commits,
            "judged_since_commit": row.judged_since_commit,
            "gpu_hours": row.gpu_seconds / 3600.0,
            "held_card_hours": row.held_card_seconds / 3600.0,
            "llm_usd": row.llm_usd,
            "head_value": dict(row.head_value),
            "gain_pct": _gain(row.head_value, baseline, metric),
            "frontier": encode(row.frontier),
            "evidence": _evidence(row),
        }
        for row in rows
    ]


def _playbook(snapshot: BlackboardSnapshot) -> dict[str, str] | None:
    """The scheduling playbook the session plays, as its manifest records it, and the breach it fell back on."""

    versions = snapshot.fingerprints[-1].policy_versions if snapshot.fingerprints else {}
    played = versions.get(PLAYBOOK_KEY)
    return {"label": played, "fallback": versions.get(FALLBACK_KEY, "")} if played else None


def _in_flight(snapshot: BlackboardSnapshot) -> dict[str, Any]:
    waiting = [record for record in snapshot.records if record.in_flight]
    return {
        "tests": [
            {
                "request_id": record.request_id,
                "kind": record.request.kind.value,
                "branch": record.request.branch,
                "parent_commit": record.request.parent_commit,
                "purpose": record.request.purpose.value,
                "requested_at": epoch_iso(record.requested_at),
                "waiting_s": max(0.0, snapshot.taken_at - record.requested_at),
            }
            for record in waiting
        ],
        "claims": [
            {
                "branch": claim.holder,
                "parent_commit": claim.key.parent_commit,
                "target": claim.intent.target,
                "mechanism": claim.intent.mechanism,
                "request_id": claim.request_id,
                "expires_in_s": None if claim.request_id else max(0.0, claim.expires_at - snapshot.taken_at),
            }
            for claim in snapshot.claims
            if claim.status is ClaimStatus.HELD
        ],
    }


def _directions(snapshot: BlackboardSnapshot) -> list[dict[str, Any]]:
    return [
        {
            "target": item.target,
            "mechanism": item.mechanism,
            "layer": item.layer.value,
            "tried_on": list(item.tried_on),
            "outcomes": list(item.outcomes),
            "best_gain_pct": item.best_gain_pct,
            "committed_on": list(item.committed_on),
            "claimed_by": list(item.claimed_by),
        }
        for item in direction_occupancy(snapshot)
    ]


def _hypotheses(snapshot: BlackboardSnapshot) -> list[dict[str, Any]]:
    return [
        {
            "branch": row.branch,
            "status": row.status.value,
            "statement": row.statement,
            "evidence": list(row.evidence),
            "updated_at": epoch_iso(row.updated_at),
            "entry_id": row.latest_entry,
        }
        for row in hypothesis_ledger(snapshot)
    ]


def _environment_changes(snapshot: BlackboardSnapshot) -> list[dict[str, Any]]:
    return [
        {
            "node": change.node,
            "request_id": change.request_id,
            "at": epoch_iso(change.at),
            "changed": {name: list(values) for name, values in change.changed.items()},
        }
        for change in snapshot.environment_changes
    ]


def _queue(queue: QueueState) -> dict[str, Any]:
    # String keys only: dashboard.json must read back equal to what was built.
    return {
        "queued": queue.queued,
        "running": queue.running,
        "queued_by_priority": {str(priority): count for priority, count in sorted(queue.queued_by_priority.items())},
        "queued_by_branch": dict(sorted(queue.queued_by_branch.items())),
        "running_by_branch": dict(sorted(queue.running_by_branch.items())),
        "cold_start_seconds": queue.cold_start_seconds,
        "housekeeping_failure": queue.housekeeping_failure,
    }


def build_dashboard(
    snapshot: BlackboardSnapshot,
    progress: Sequence[BranchProgress] | None = None,
    *,
    metric: str = "",
    queue: QueueState | None = None,
) -> dict[str, Any]:
    """The dashboard of ``snapshot``; ``progress`` defaults to the snapshot's rows, ``metric`` names the gains."""

    rows = snapshot.progress if progress is None else progress
    profile, baseline = snapshot.profile, snapshot.baseline
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": epoch_iso(snapshot.taken_at),
        "metric": metric,
        "session": encode(profile),
        "baseline": encode(baseline),
        "branches": _branches(snapshot, rows, metric),
        "playbook": _playbook(snapshot),
        "stranded": encode(stranded_leads(snapshot, metric)),
        "spend": session_spend(snapshot),
        "in_flight": _in_flight(snapshot),
        "directions": _directions(snapshot),
        "hypotheses": _hypotheses(snapshot),
        "queue": _queue(queue) if queue is not None else None,
        "lineage": encode(snapshot.lineage),
        "splits": [
            {"branch": node.branch, "from_branch": node.from_branch, "start_commit": node.start_commit}
            for node in snapshot.lineage.branches
            if node.origin is LineageKind.SPLIT
        ],
        "sandboxes": encode(measurement_usage(snapshot.records)),
        "environment_changes": _environment_changes(snapshot),
        "quarantined": encode(snapshot.quarantined),
    }


@dataclass(frozen=True)
class DashboardFiles:
    json: Path
    html: Path


def write_dashboard(directory: Path, dashboard: Mapping[str, Any]) -> DashboardFiles:
    """Write the dashboard data and its page into ``directory``, each atomically, once the page is rendered; a lone
    surrogate in the dashboard's text, which UTF-8 cannot encode, goes on the page as a character reference."""

    files = DashboardFiles(directory / DASHBOARD_JSON, directory / DASHBOARD_HTML)
    page = render_html(dashboard).encode("utf-8", errors="xmlcharrefreplace")
    atomic_write_json(files.json, dict(dashboard))
    atomic_write_bytes(files.html, page)
    return files


__all__ = ["DASHBOARD_HTML", "DASHBOARD_JSON", "SCHEMA_VERSION", "DashboardFiles", "build_dashboard", "write_dashboard"]
