# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``session_breakdown.json`` for a multi-branch session: the blackboard's facts, laid out for people and the RSI.

The single-lineage breakdown describes one lineage of phases. A multi-branch session is a tree of branches, so this
export has its own schema version and its own sections; the single-lineage blocks it can fill keep their keys and value
formats, and those a tree of branches has nothing for (``timeline``, ``workflow``, ``variants``, ``outcome.validation``
and ``outcome.anchoring_eval``, among others) are left out rather than written empty:

* ``outcome``: why the session stopped, its ``status`` (``completed`` exactly when the session exits 0, ``aborted``
  when it was stopped from outside the optimization, ``failed`` otherwise), the furthest of ``prelude``, ``explore``
  and ``final`` it entered (``stage_reached``), the root's baseline, and FINAL's reproduced value of the commit it
  chose on the session's metric with the value's gain and ``graded_on`` naming the axis it is on, each null when FINAL
  chose none. Both are laid out as the single-lineage breakdown lays out a measurement, the output axis under
  ``output_throughput`` and the graded axes under ``perf``; FINAL's value is on the session's metric alone, so an
  AgentX session's final ``output_throughput`` is null. CLOSE writes it once it has stopped everything; a second
  signal can still cut the rest of CLOSE short, so ``MB-report.json`` is authoritative for how CLOSE ended.
* ``metadata``: the session profile, the manifest fingerprint of each activity, and ``session``, the block Pulse reads
  for both flows (the session id, the source revision the session ran on, when the session started and when it stopped
  everything, and the Claw session, framework image and node a hosted run is given). ``task_config``, ``grading`` and
  ``versions`` are the single-lineage blocks of the same names, projected from the session profile and absent without
  one. In a hosted run it also holds, as written, what the run leaves in the session directory:
  ``hosted_measurement``, and the records ``measurement_sandboxes`` (one per test, keyed by
  ``request_id`` as ``tests`` are). From the agent runner's samples it holds ``specialist_resources``, one record per
  specialist, and ``container_resources``, the container's last reading. ``base_launch`` is where the session's frozen
  base was resolved from, its image and its topology, from ``MB-toolbox/base_launch.json``, with the locations in
  ``source`` stripped of credentials as the single-lineage breakdown's are.
* ``baseline``: the root's recorded values, dispersion and thresholds.
* ``lineage``: every commit and branch, with when each was made, opened or stopped, and a commit's recipe digest when
  its writer named it.
* ``branches`` and ``committed``: each branch's progress, and each commit with its gain and merge state.
* ``spend`` and ``card_holds``: the tests' GPU hours, the card hours leases held outside the tests and the LLM dollars;
  and each lease of cards outside the tests, an autonomous branch's, a dev sandbox's or a tool job's, with when its
  cards went back and the card hours it held, totalled by the branch charged and by kind.
* ``tests``: every test record: request, result with its attempts and GPU time, judgement, conclusion, commit, times.
* ``measurement_nodes``: per node, GPU model, backend and image, the tests run there, their GPU time and failed
  attempts; ``environment_changes``: where a node's image, GPU model, power cap or partition mode moved between its
  results; ``builds``: by branch and component, the native builds the tests paid for, with their build seconds, and
  those they reused, and the session's totals.
* ``agent_manifests``: by autonomous branch, the manifest of the third-party agent that drove it, credentials dropped.
* ``close``: the commit final selection chose and its recipe, how the scheduler chose it, and the Recipe KB
  write-back, as the single-lineage export reports it; when the scheduler passes them, what CLOSE's knowledge steps
  did (``knowledge``: the Experiences, the learnings and the archived search tree) and how the session's merges went
  (``merges``: the integrator's conflict statistics); given the session's metric, each branch whose lead over
  integration was stranded, for how many minutes and at what peak (``stranded``).
* ``conc_sweep_summary``: the concurrency sweep's ``MB-reports/conc_sweep_summary.json``, verbatim. Not built here:
  the sweep runs after CLOSE and adds it (:func:`carry_conc_sweep`) each time it rewrites its report; a later CLOSE
  rebuilds the breakdown without it, and the sweep that follows writes it again.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from hyperloom_common.io import atomic_write_json
from hyperloom_common.jsonio import read_json, read_json_strict, read_jsonl
from hyperloom_common.timeutil import epoch_iso, iso_z
from hyperloom.common.perf_metric import GRADED_AXIS_KEYS, GRADED_OUTPUT, graded_axes_of, is_agentx_mode, snapshot_axis
from hyperloom.contracts.measurement import BuildPayment
from hyperloom.recipe_kb.models import RemoteWriteResult
from hyperloom.launch.session_base import base_launch_metadata
from hyperloom.agent_runtime.resources import (
    CONTAINER_RECORD_KIND,
    RESOURCES_RELATIVE_PATH,
    SPECIALIST_RECORD_KIND,
)
from hyperloom.measure.pins import IMAGE_REF_VAR
from hyperloom_multibranch.contracts.blackboard.peers import SandboxFacts
from hyperloom_multibranch.contracts.blackboard.records import (
    SECONDS_PER_HOUR,
    BlackboardSnapshot,
    SessionProfile,
    TestRecord,
)
from hyperloom_multibranch.blackboard.codec import encode
from hyperloom_multibranch.blackboard.knowledge.recipe_writeback import FinalRecipe
from hyperloom_multibranch.blackboard.knowledge.stranded_spans import stranded_spans

log = logging.getLogger(__name__)

SCHEMA_VERSION = "multibranch-2"
EXPORTER_VERSION = "hyperloom-multibranch-breakdown-3"
FILENAME = "session_breakdown.json"
#: The environment variables a hosted run's ``metadata.session`` reads, by key; a run Claw did not host leaves them null.
#: ``image`` is the reference of the framework image the session runs (the active image), which Pulse keys its
#: leaderboard on.
SESSION_VARIABLES = {
    "claw_session_id": "CLAW_SESSION_ID",
    "image": IMAGE_REF_VAR,
    "node_name": "NODE_NAME",
}
#: The :data:`SESSION_VARIABLES` key of the Claw session a hosted run belongs to, which the manifest records too.
CLAW_SESSION_KEY = "claw_session_id"
#: The records a hosted run appends in the session directory, by the ``metadata`` key the breakdown copies them under.
HOSTED_RECORDS = {"measurement_sandboxes": Path("hosted/measurement_sandboxes.jsonl")}
#: The documents a hosted run writes in the session directory, by the ``metadata`` key the breakdown copies them under.
HOSTED_DOCUMENTS = {
    "hosted_measurement": Path("hosted/measurement_stats.json"),
}
_ABSENT = object()


@dataclass
class MeasurementUsage:
    """What one measurement environment ran: tests, their GPU time, and the attempts that failed and were retried."""

    node: str
    gpu_model: str
    backend: str
    image_digest: str
    tests: int = 0
    gpu_seconds: float = 0.0
    failed_attempts: int = 0


def _environment(sandbox: SandboxFacts | None) -> tuple[str, str, str, str]:
    """Node, GPU model, backend and image; all empty for a test that never reached a sandbox."""

    if sandbox is None:
        return ("", "", "", "")
    return (sandbox.node_name or "", sandbox.gpu_model or "", sandbox.backend, sandbox.image_digest or "")


def measurement_usage(records: Iterable[TestRecord]) -> tuple[MeasurementUsage, ...]:
    """Usage per measurement environment, sorted by node, GPU model, backend and image."""

    usage: dict[tuple[str, str, str, str], MeasurementUsage] = {}
    for record in records:
        if record.result is None:
            continue
        key = _environment(record.result.sandbox)
        row = usage.setdefault(key, MeasurementUsage(*key))
        row.tests += 1
        row.gpu_seconds += record.result.gpu_seconds
        row.failed_attempts += sum(attempt.failure is not None for attempt in record.result.attempts)
    return tuple(usage[key] for key in sorted(usage))


def session_spend(snapshot: BlackboardSnapshot) -> dict[str, object]:
    """The tests' GPU hours, the card hours leases held outside the tests, the LLM dollars so far, and the tokens of the
    LLM calls the dollars leave out for want of a price."""

    return {
        "gpu_hours": snapshot.gpu_hours,
        "held_card_hours": snapshot.held_card_hours,
        "llm_usd": snapshot.llm_usd,
        "llm_unpriced_tokens": encode(snapshot.llm_unpriced_tokens),
    }


def card_holds(snapshot: BlackboardSnapshot) -> dict[str, object]:
    """The leases of cards outside the tests: each with when its cards went back, why the last one did, and the card
    hours it held by the snapshot; and those card hours by the branch charged and by the lease's kind."""

    leases: list[dict[str, object]] = []
    by_branch: dict[str, float] = {}
    by_kind: dict[str, float] = {}
    for hold in snapshot.card_holds:
        hours = hold.card_seconds(snapshot.taken_at) / SECONDS_PER_HOUR
        reason = hold.end_reason.value if hold.end_reason is not None else None
        returned = {str(card): at for card, at in sorted(hold.returned.items())}
        leases.append({"lease": encode(hold.start), "returned": returned, "end_reason": reason, "card_hours": hours})
        by_branch[hold.start.branch_id] = by_branch.get(hold.start.branch_id, 0.0) + hours
        by_kind[hold.start.kind.value] = by_kind.get(hold.start.kind.value, 0.0) + hours
    return {"leases": leases, "card_hours_by_branch": by_branch, "card_hours_by_kind": by_kind}


def session_variable(key: str, environ: Mapping[str, str]) -> str | None:
    """What the variable :data:`SESSION_VARIABLES` names for ``key`` holds in ``environ``, stripped; ``None`` where it
    is unset or blank. The one reader of those variables, so the breakdown and the manifest cannot read them apart."""

    return (environ.get(SESSION_VARIABLES[key]) or "").strip() or None


def claw_session_id(environ: Mapping[str, str]) -> str | None:
    """The Claw session ``environ`` names (:data:`CLAW_SESSION_KEY`); ``None`` for a run Claw did not host."""

    return session_variable(CLAW_SESSION_KEY, environ)


def leg_claw_session_id(recorded: str | None, environ: Mapping[str, str]) -> str | None:
    """The Claw session a session records once a leg runs under ``environ``: the one ``environ`` gives
    (:func:`claw_session_id`), as the id follows the leg that runs, and ``recorded`` when it gives none. The one rule
    the manifest and the breakdown apply, so the two cannot name different Claw sessions."""

    return claw_session_id(environ) or recorded


def session_metadata(
    snapshot: BlackboardSnapshot, environ: Mapping[str, str], place: SessionPlace, ended_at: float | None
) -> dict[str, object]:
    """The ``metadata.session`` block: the session id, the source revision the session ran on as ``place`` records
    it, and what :data:`SESSION_VARIABLES` name; null where unset. The Claw session is the one
    :func:`leg_claw_session_id` gives for the one ``place`` records, the exporting process's when it has one. The
    other variables are the exporting process's. ``created_at_utc`` and ``ended_at_utc`` are ``place.started_at`` and
    ``ended_at`` (clock seconds) as the single-lineage block writes them, second-precision ISO-8601 UTC; null where
    not known."""

    session_id = snapshot.profile.session_id if snapshot.profile is not None else None
    named = {key: session_variable(key, environ) for key in SESSION_VARIABLES}
    named[CLAW_SESSION_KEY] = leg_claw_session_id(place.claw_session_id, environ)
    return {
        "session_id": session_id,
        "code_revision": place.code_revision or None,
        **named,
        "created_at_utc": _utc(place.started_at),
        "ended_at_utc": _utc(ended_at),
    }


def _utc(at: float | None) -> str | None:
    return None if at is None else iso_z(epoch_iso(at))


_SIGNATURE_FIELDS = ("conc", "isl", "osl", "precision", "tp")


def workload_signature(config: Mapping[str, object], benchmark_mode: str) -> str:
    """A 12-character digest of the workload ``config`` names for a ``benchmark_mode`` session, empty when it names
    none of ``conc``, ``isl``, ``osl``, ``precision`` and ``tp``.

    ``benchmark_mode`` is in the digest so an AgentX and a synthetic session at one shape never share it.
    """
    fields = {name: config.get(name) for name in _SIGNATURE_FIELDS}
    if not any(str(value or "").strip() for value in fields.values()):
        return ""
    payload = {
        "benchmark_mode": "agentx" if is_agentx_mode(benchmark_mode) else "synthetic",
        **{name: "" if value is None else str(value).strip() for name, value in fields.items()},
    }
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(text.encode("utf-8"), usedforsecurity=False).hexdigest()[:12]


def task_metadata(profile: SessionProfile | None, metric: str, benchmark_mode: str) -> dict[str, object]:
    """The single-lineage ``task_config``, ``grading`` and ``versions`` blocks, as far as ``profile`` fills them: the
    workload with the single-lineage digest of it, the ``benchmark_mode`` it was measured in and the ``metric`` it was
    graded on, and the framework it was served by. No profile, as before PRELUDE writes it, gives none of them."""
    if profile is None:
        return {}
    grading: dict[str, object] = {"benchmark_mode": benchmark_mode, "objective": metric}
    if profile.dataset:
        grading["prompt_dataset"] = True
    task_config = {
        "model_name": Path(profile.model.rstrip("/")).name,
        "model_path": profile.model,
        "framework_name": profile.framework,
        "framework_version": profile.framework_version,
        "gpu_type": profile.hardware,
        "tp": profile.tp,
        "conc": profile.conc,
        "isl": profile.isl,
        "osl": profile.osl,
        "precision": profile.precision,
        "architecture": {"model_type": profile.model_type, "architectures": list(profile.architectures)},
    }
    signature = workload_signature(task_config, benchmark_mode)
    if signature:
        task_config["workload_signature"] = signature
    versions = {"framework": profile.framework or None, "framework_version": profile.framework_version or None}
    return {"task_config": task_config, "grading": grading, "versions": versions}


def _rows(path: Path) -> list[dict[str, object]] | None:
    """The object rows of the JSON lines file ``path``, without a row that is no JSON object, as a half-written last
    line is; ``None`` when there is no such file."""

    return read_jsonl(path) if path.is_file() else None


def hosted_records(session_dir: Path | None) -> dict[str, object]:
    """What a hosted run left in ``session_dir``, as written, by its ``metadata`` key: each :data:`HOSTED_DOCUMENTS`
    file's document, and each :data:`HOSTED_RECORDS` file's rows. A file that is not there gives no key; a document
    that is no JSON gives none either, and a row that is no JSON, as a half-written last line is, is left out."""

    if session_dir is None:
        return {}
    found: dict[str, object] = {}
    for key, relative in HOSTED_DOCUMENTS.items():
        document = read_json(session_dir / relative, _ABSENT)
        if document is not _ABSENT:
            found[key] = document
    for key, relative in HOSTED_RECORDS.items():
        rows = _rows(session_dir / relative)
        if rows is not None:
            found[key] = rows
    return found


def agent_resources(runner_dir: Path | None) -> dict[str, object]:
    """What the agent runner sampled under ``runner_dir``, the session directory it was given, by its ``metadata``
    key: each specialist's record as ``specialist_resources``, and as ``container_resources`` the container's last
    reading, whose peaks and kill count cover the run up to it. No samples give neither key, and no container reading
    gives no ``container_resources``."""

    rows = _rows(runner_dir / RESOURCES_RELATIVE_PATH) if runner_dir is not None else None
    if rows is None:
        return {}
    found: dict[str, object] = {
        "specialist_resources": [row for row in rows if row.get("kind") == SPECIALIST_RECORD_KIND]
    }
    readings = [row for row in rows if row.get("kind") == CONTAINER_RECORD_KIND]
    if readings:
        found["container_resources"] = readings[-1]
    return found


def base_launch_record(toolbox_dir: Path | None) -> dict[str, object]:
    """The base the session froze in ``toolbox_dir`` as ``base_launch``: where it was resolved from, its image and its
    topology. No file gives no key; neither does one that cannot be read, is no base launch or fails its digest check,
    which is logged."""

    if toolbox_dir is None:
        return {}
    try:
        found = base_launch_metadata(toolbox_dir)
    except (OSError, ValueError):
        log.warning("breakdown: the base launch in %s cannot be read; no base_launch", toolbox_dir, exc_info=True)
        return {}
    return {} if found is None else {"base_launch": found}


def _final(final: FinalRecipe | None) -> dict[str, object] | None:
    if final is None:
        return None
    return {"commit_id": final.commit_id, "recipe_digest": final.recipe.digest(), "recipe": final.recipe.to_document()}


@dataclass(frozen=True)
class SessionEnding:
    """How the session ended, for the breakdown's ``outcome``: the reason it stopped, its status, the furthest phase it
    entered, when it stopped everything (clock seconds; ``None`` before it has), and FINAL's reproduced value of the
    commit it chose on the session's metric with that value's gain over the baseline in percent, ``None`` when FINAL
    chose none."""

    stop_reason: str
    status: str
    stage_reached: str
    ended_at: float | None = None
    final_value: float | None = None
    final_gain_pct: float | None = None


def _graded(values: Mapping[str, float]) -> dict[str, object]:
    """``values`` laid out as the single-lineage breakdown lays out a measurement: the output axis under
    ``output_throughput``, and under ``perf`` every graded axis, null where ``values`` does not measure it."""

    axes = graded_axes_of(values)
    return {"output_throughput": values.get(GRADED_OUTPUT), "perf": {key: axes.get(key) for key in GRADED_AXIS_KEYS}}


def session_outcome(snapshot: BlackboardSnapshot, ending: SessionEnding, metric: str) -> dict[str, object]:
    """The ``outcome`` block: ``ending``, the root's recorded baseline, and FINAL's value of the commit it chose on
    ``metric``, each laid out by :func:`_graded`; ``graded_on`` names the axis FINAL's value is under."""

    baseline = snapshot.baseline.values if snapshot.baseline is not None else {}
    final = {} if ending.final_value is None else {metric: ending.final_value}
    return {
        "stop_reason": ending.stop_reason,
        "status": ending.status,
        "stage_reached": ending.stage_reached,
        "baseline": _graded(baseline),
        "final": {
            **_graded(final),
            "gain_pct": ending.final_gain_pct,
            "graded_on": snapshot_axis(metric) if final else None,
        },
    }


@dataclass(frozen=True)
class CloseOutcome:
    """What CLOSE did, for the breakdown's ``close`` section.

    ``final`` is the commit final selection chose; ``selection`` is how the scheduler chose it, such as its candidates
    and their measurements, as JSON-ready data. ``knowledge`` is what CLOSE's knowledge steps did, as the
    ``rsi.session`` close reports them (``KnowledgeClose.steps()``), and ``merges`` how the session's merges went,
    as the integrator counts them, JSON-ready; ``close`` has each only when given. ``metric`` is the session's: given
    it, ``close`` holds the stranded leads' spans on it (:func:`stranded_spans`). ``ending`` is how the session ended,
    which the breakdown's ``outcome`` is written from only when given, and ``benchmark_mode`` the single-lineage mode
    the session's workload is measured in, which ``metadata.grading`` names.
    """

    final: FinalRecipe | None = None
    selection: Mapping[str, object] | None = None
    kb_write_back: RemoteWriteResult | None = None
    knowledge: Mapping[str, object] | None = None
    merges: Mapping[str, object] | None = None
    metric: str = ""
    ending: SessionEnding | None = None
    benchmark_mode: str = ""


@dataclass(frozen=True)
class SessionPlace:
    """Where the breakdown reads a session's other records, and what the session ran under.

    ``session_dir`` is where a hosted run's records are read from and ``runner_dir`` the agent runner's session
    directory; ``code_revision`` is the source revision the session's manifest recorded at start, which a process that
    exports another run's session, such as ``final-only``, does not have in its environment, and ``claw_session_id``
    the Claw session the manifest records, which the breakdown names when the exporting process is given none.
    ``toolbox_dir`` is the directory the session froze its base launch in, and ``started_at`` when the session started
    as its manifest records it (clock seconds).
    """

    session_dir: Path | None = None
    runner_dir: Path | None = None
    code_revision: str | None = None
    claw_session_id: str | None = None
    toolbox_dir: Path | None = None
    started_at: float | None = None


def _close_section(snapshot: BlackboardSnapshot, outcome: CloseOutcome) -> dict[str, object]:
    close: dict[str, object] = {
        "final": _final(outcome.final),
        "selection": dict(outcome.selection or {}),
        "kb_write_back": encode(outcome.kb_write_back),
    }
    if outcome.knowledge is not None:
        close["knowledge"] = dict(outcome.knowledge)
    if outcome.merges is not None:
        close["merges"] = dict(outcome.merges)
    if outcome.metric:
        close["stranded"] = encode(stranded_spans(snapshot, outcome.metric))
    return close


def build_breakdown(
    snapshot: BlackboardSnapshot, outcome: CloseOutcome | None = None, place: SessionPlace | None = None
) -> dict[str, object]:
    """The breakdown document of ``snapshot``, stamped with the time the snapshot was taken; ``outcome`` is what CLOSE
    did and ``place`` where the session's other records are, each empty by default."""

    outcome, place = outcome or CloseOutcome(), place or SessionPlace()
    ending = outcome.ending
    session = session_metadata(snapshot, os.environ, place, None if ending is None else ending.ended_at)
    ending_block = {} if ending is None else {"outcome": session_outcome(snapshot, ending, outcome.metric)}
    return {
        "schema_version": SCHEMA_VERSION,
        "exporter_version": EXPORTER_VERSION,
        "exported_at_utc": epoch_iso(snapshot.taken_at),
        **ending_block,
        "metadata": {
            "session_profile": encode(snapshot.profile),
            "manifest_fingerprints": encode(snapshot.fingerprints),
            "session": session,
            **task_metadata(snapshot.profile, outcome.metric, outcome.benchmark_mode),
            **hosted_records(place.session_dir),
            **agent_resources(place.runner_dir),
            **base_launch_record(place.toolbox_dir),
        },
        "baseline": encode(snapshot.baseline),
        "lineage": encode(snapshot.lineage),
        "branches": encode(snapshot.progress),
        "spend": session_spend(snapshot),
        "card_holds": card_holds(snapshot),
        "committed": encode(snapshot.committed),
        "tests": encode(snapshot.records),
        "measurement_nodes": encode(measurement_usage(snapshot.records)),
        "builds": build_usage(snapshot.records),
        "environment_changes": encode(snapshot.environment_changes),
        "agent_manifests": encode(snapshot.agent_manifests),
        "close": _close_section(snapshot, outcome),
    }


@dataclass
class BuildUsage:
    """What one branch's tests built of one component: the builds they paid for, the CPU seconds those took, and the
    builds they reused."""

    branch: str
    component: str
    paid: int = 0
    build_seconds: float = 0.0
    reused: int = 0


def build_usage(records: Iterable[TestRecord]) -> dict[str, object]:
    """The native builds the session's tests needed: by branch and component, the paid builds with their build seconds
    and the reused ones, counted only, and the totals. A result that names no builds, as one written before builds
    were, adds none."""

    found: dict[tuple[str, str], BuildUsage] = {}
    for record in records:
        for charge in record.result.builds if record.result is not None else ():
            branch = record.request.branch
            usage = found.setdefault((branch, charge.component), BuildUsage(branch, charge.component))
            if charge.payment is BuildPayment.PAID:
                usage.paid += 1
                usage.build_seconds += charge.build_seconds
            else:
                usage.reused += 1
    rows = [found[key] for key in sorted(found)]
    total = {
        "paid": sum(row.paid for row in rows),
        "build_seconds": sum(row.build_seconds for row in rows),
        "reused": sum(row.reused for row in rows),
    }
    return {"by_branch": encode(rows), "total": total}


def write_breakdown(directory: Path, breakdown: Mapping[str, object]) -> Path:
    """Write ``breakdown`` atomically as ``directory / FILENAME`` and return the path."""

    path = directory / FILENAME
    atomic_write_json(path, dict(breakdown))
    return path


def carry_conc_sweep(directory: Path, report: Mapping[str, object]) -> None:
    """Carry the concurrency sweep's ``report`` as ``conc_sweep_summary`` in the breakdown in ``directory``.

    The section is ``report`` as its JSON file holds it (anything JSON cannot hold written as its ``str``), so it equals
    that file value for value.

    Raises:
        OSError: ``directory`` holds no breakdown, or it cannot be read or replaced.
        ValueError: The breakdown is not a JSON object.
    """
    breakdown = read_json_strict(directory / FILENAME, require_dict=True)
    carried = json.loads(json.dumps(report, default=str))
    write_breakdown(directory, {**breakdown, "conc_sweep_summary": carried})


__all__ = [
    "CLAW_SESSION_KEY",
    "EXPORTER_VERSION",
    "FILENAME",
    "HOSTED_DOCUMENTS",
    "HOSTED_RECORDS",
    "SCHEMA_VERSION",
    "SESSION_VARIABLES",
    "BuildUsage",
    "CloseOutcome",
    "MeasurementUsage",
    "SessionEnding",
    "SessionPlace",
    "agent_resources",
    "build_breakdown",
    "build_usage",
    "card_holds",
    "carry_conc_sweep",
    "claw_session_id",
    "hosted_records",
    "leg_claw_session_id",
    "measurement_usage",
    "session_metadata",
    "session_outcome",
    "session_spend",
    "session_variable",
    "task_metadata",
    "workload_signature",
    "write_breakdown",
]
