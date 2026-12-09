# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Session artifacts written by Hyperloom's own writers, for the Inspector's contract tests.

Each helper calls the producer that writes the artifact in a real ``hyperloom optimize`` session (the message bus,
the task registry, the LLM-call ledger, the journal, the session lock, the manifest, ``SharedState``, the baseline
timeline recorder) and never spells the artifact's format itself. A contract test reads what a helper wrote with the
Inspector's reader, so a change to a producer's format fails that test instead of passing a hand-written fixture.

Every helper reaches its producer through an :class:`Upstream` module, imported on first use: some take seconds to
import cold, and the rest of the Inspector suite should not pay for them at collection. A producer name that is gone
fails the test with its own message ("re-point this fixture"), unlike a broken contract, whose message
:func:`contract_message` writes.
"""

from __future__ import annotations

import argparse
import functools
import importlib
import os
import sqlite3
from contextlib import asynccontextmanager, closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

#: The session id the helpers stamp on ledger and conversation rows.
SESSION_ID = "contract-session"

#: The model the helpers' sessions are made for.
MODEL = "/models/Qwen3-8B"


class Upstream:
    """An upstream module the helpers below take producers from, imported when a name is first read from it.

    A name that cannot be read (the module or the name is gone) fails the calling test as a fixture to re-point, not as
    a broken contract: the producer moved or was renamed, and what the Inspector reads may well be unchanged.
    """

    def __init__(self, module: str) -> None:
        self.module = module

    def __getattr__(self, name: str) -> Any:
        try:
            return getattr(importlib.import_module(self.module), name)
        except (ImportError, AttributeError) as exc:
            raise pytest.fail.Exception(
                f"upstream producer {self.module}.{name} is gone ({exc}): re-point this fixture in "
                "src/hyperloom/inspector/tests/producers.py; no Inspector contract is known to be broken",
                pytrace=False,
            ) from exc


_PATHS = Upstream("hyperloom.inference_optimizer.session.paths")
_CONNECTION = Upstream("hyperloom.orchestrator.bus.storage.connection")
_MESSAGE_BUS = Upstream("hyperloom.orchestrator.bus.message_bus")
_TASK_REGISTRY = Upstream("hyperloom.orchestrator.state.task_registry")
_LLM_TRACE = Upstream("hyperloom.inference_optimizer.trace.llm_trace")
_TASK_PROGRESS = Upstream("hyperloom.inference_optimizer.trace.task_progress")
_SUB_AGENT_RUNNER = Upstream("hyperloom.orchestrator.loop.sub_agent_runner")
_RESOURCE_LOCK = Upstream("hyperloom.orchestrator.bus.resource_lock")
_ROUND_STORE = Upstream("hyperloom.orchestrator.state.round_store")


def contract_message(producer: str, inspector_file: str, detail: str) -> str:
    """An assertion message that names the producer that changed and the Inspector file to update."""
    return (
        f"{detail}\nProducer: {producer}. Inspector reader to update: src/hyperloom/inspector/{inspector_file} "
        "(then this contract test)."
    )


def watch(session_dir: Path, *, replay: bool = False) -> Any:
    """The Inspector's watcher over *session_dir*, polled once (no resource sampling, no token file)."""
    from hyperloom.inspector.watcher import Watcher, WatchOptions

    watcher = Watcher(session_dir, WatchOptions(replay=replay, sample_metrics=False))
    watcher.poll()
    return watcher


class RecordingDict(dict):
    """A dict that records every key read from it, so a test can list the keys an Inspector reader asks for.

    Equality stays the dict's: which keys were read is bookkeeping, not part of the value.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.read: set[str] = set()

    def get(self, key: Any, default: Any = None) -> Any:
        self.read.add(key)
        return super().get(key, default)

    def __getitem__(self, key: Any) -> Any:
        self.read.add(key)
        return super().__getitem__(key)

    def __contains__(self, key: object) -> bool:
        self.read.add(key)
        return super().__contains__(key)


def new_session(root: Path) -> Path:
    """A session for :data:`MODEL` made as ``hyperloom optimize`` makes one (``paths.make_session_dir``), in a workspace
    at *root*; the environment it sets is put back."""
    with mock.patch.dict(os.environ, {_PATHS.ENV_USER_DATA_PATH: str(root)}):
        return _PATHS.make_session_dir(MODEL)


def create_coordinator_db(db_path: Path) -> None:
    """An empty coordinator database at *db_path* with the schema ``schema.ensure_schema`` makes (the Coordinator's
    ``SqliteConnection`` runs it; that connection is not used here, as it leaves the database in WAL mode)."""
    ensure_schema = Upstream("hyperloom.orchestrator.bus.storage.schema").ensure_schema
    with closing(sqlite3.connect(db_path)) as conn:
        ensure_schema(conn)
        conn.commit()


# ----- coordinator database: the bus and the task registry -----------------------------------------------------


@dataclass
class Coordinator:
    """The session's coordinator database opened as the Coordinator opens it, with its bus and task registry."""

    path: Path
    db: Any
    bus: Any
    tasks: Any


@asynccontextmanager
async def coordinator_db(session_dir: Path, state: Any = None):
    """Open the coordinator database as ``Coordinator._open_persistence`` does: where ``state_file.database_target``
    puts it for *state* (a fresh :func:`new_state` when none is given: the session's shared database), with
    Hyperloom's connection (which runs ``ensure_schema``)."""
    database_target = Upstream("hyperloom.orchestrator.state.state_file").database_target
    path, file_mode = database_target(session_dir, new_state() if state is None else state)
    db = _CONNECTION.SqliteConnection(path, file_mode=file_mode)
    try:
        yield Coordinator(path=path, db=db, bus=_MESSAGE_BUS.MessageBus(db), tasks=_TASK_REGISTRY.TaskRegistry(db))
    finally:
        db.close()


@dataclass
class TaskRun:
    """One delegated task: its executor reports *progress* notes while it runs and returns *result*."""

    kind: str
    params: dict = field(default_factory=dict)
    progress: list[dict] = field(default_factory=list)
    result: dict = field(default_factory=dict)
    task_id: str | None = None


async def queue_task(coord: Coordinator, run: TaskRun) -> Any:
    """Create the task, still ``queued``, with ``TaskRegistry.create_or_return_existing``; returns the ``Task``."""
    key = f"contract-{run.kind}-{run.task_id or len(run.params)}"
    task, _ = await coord.tasks.create_or_return_existing(
        _TASK_REGISTRY.TaskSpec(kind=run.kind, params=run.params, idempotency_key=key, task_id=run.task_id)
    )
    return task


async def run_task(coord: Coordinator, run: TaskRun) -> Any:
    """Queue the task and run it with ``SubAgentRunner.run_task``, as the dispatcher does: its executor reports the
    progress notes with ``task_progress.report_progress`` and returns ``run.result``, and the runner writes the outcome
    on the task row. Returns the final ``Task``."""
    task = await queue_task(coord, run)

    async def executor(_ctx: Any) -> dict:
        for note in run.progress:
            await _TASK_PROGRESS.report_progress(**note)
        return run.result

    runner = _SUB_AGENT_RUNNER.SubAgentRunner(
        _RESOURCE_LOCK.SqliteLeaseBackend(coord.db), coord.tasks, _ROUND_STORE.RoundStore(coord.db)
    )
    runner.register_executor(run.kind, executor)
    await runner.run_task(task)
    return await coord.tasks.get(task.task_id)


async def announce_result(coord: Coordinator, task: Any) -> None:
    """Put the ``delegated_result`` announcement on the bus with ``MessageBus.append_and_seq``.

    The payload is built as ``orchestrator/loop/dispatcher.py`` builds it after a task settles; that dict is a literal
    there, with no function to call.
    """
    announcement = {"task_id": task.task_id, "kind": task.kind, "state": task.state}
    await coord.bus.append_and_seq(_MESSAGE_BUS.Message.new("coordinator", "*", "delegated_result", announcement))


def variant_progress_notes(names: list[str], statuses: list[str], throughputs: list[float | None]) -> list[dict]:
    """The grid runner's progress notes for variants that landed (``_grid_runner._variant_progress_note``)."""
    grid_base = Upstream("hyperloom.orchestrator.actions.executors.grid._grid_base")
    progress_note = Upstream("hyperloom.orchestrator.actions.executors.grid._grid_runner")._variant_progress_note
    grid = [grid_base.GridVariant(name=n, extra_server_args="", extra_envs={}) for n in names]
    landed = [
        grid_base.VariantResult(name=n, extra_server_args="", extra_envs={}, status=s, output_throughput=t)
        for n, s, t in zip(names, statuses, throughputs)
    ]
    return [progress_note(grid, landed, i) for i in range(len(names))]


# ----- ledgers under reports/trace -------------------------------------------------------------------------------


def append_ledger_row(session_dir: Path, **fields: Any) -> None:
    """One ``reports/trace/llm_calls.jsonl`` row through ``append_llm_call`` (closed schema validated)."""
    record = _LLM_TRACE.LLMCallRecord(session_id=SESSION_ID, **fields)
    _LLM_TRACE.append_llm_call(session_dir=session_dir, record=record)


def append_conversation_row(session_dir: Path, **fields: Any) -> None:
    """One ``reports/trace/conversations.jsonl`` row through ``append_conversation`` (closed schema validated)."""
    trace = Upstream("hyperloom.inference_optimizer.trace.conversation_trace")
    trace.append_conversation(session_dir=session_dir, record=trace.ConversationRecord(session_id=SESSION_ID, **fields))


# ----- session files ---------------------------------------------------------------------------------------------


def write_journal(session_dir: Path, entries: list[dict]) -> Any:
    """``reports/optimization_journal.json`` through ``Journal.load_or_create`` and ``append_entry``."""
    module = Upstream("hyperloom.inference_optimizer.session.optimization_journal")
    journal = module.Journal.load_or_create(
        session_dir, module.Journal(session_id=SESSION_ID, model="m", hardware="MI355X")
    )
    for entry in entries:
        journal.append_entry(module.JournalEntry(**entry))
    return journal


def write_failure_packet(session_dir: Path, failure_id: str) -> None:
    """One ``reports/failures/<failure_id>.json`` packet through ``failure_packets.write_failure``."""
    Upstream("hyperloom.orchestrator.state.failure_packets").write_failure(session_dir, {"failure_id": failure_id})


def acquire_lock(session_dir: Path) -> Any:
    """``runtime/optimizer.lock`` and ``runtime/pod_history.jsonl`` through ``SessionLock.acquire``; release it."""
    return Upstream("hyperloom.inference_optimizer.session.lock").SessionLock(session_dir).acquire()


def write_manifest(session_dir: Path, model: str) -> dict:
    """``manifest.json`` through ``manifest.write_manifest``, for a run of *model*."""
    write = Upstream("hyperloom.inference_optimizer.session.manifest").write_manifest
    args = argparse.Namespace(model=model, max_hours=2.0, reference_script="recipe.sh")
    return write(session_dir, args=args, session_id=SESSION_ID)


def new_state(**fields: Any) -> Any:
    """A ``SharedState`` as the Coordinator starts one (about 8 s to import cold)."""
    return Upstream("hyperloom.orchestrator.state.shared_state").SharedState(session_id=SESSION_ID, **fields)


def record_phase(state: Any, to_phase: str, reason: str, ts_unix: float) -> dict:
    """One ``phase_history`` row through ``machine_state.record_phase_transition``, stamped at *ts_unix*."""
    from datetime import datetime, timezone

    machine = Upstream("hyperloom.orchestrator.phases.machine_state")
    ts = datetime.fromtimestamp(ts_unix, tz=timezone.utc).isoformat(timespec="seconds")
    clock = machine.PhaseClock(ts=ts, ts_unix=ts_unix)
    return machine.record_phase_transition(state, to_phase=to_phase, reason=reason, at=clock)


def record_specialist_round(state: Any, task_id: str, done: dict) -> None:
    """A finished specialist's ``specialist_rounds`` row, built from its done payload *done* by
    ``SpecialistDispatchCollaborator.build_specialist_round_entry`` (which stamps ``completed_at`` and reads only
    ``shared_state``) and recorded with ``SharedState.record_specialist_round``, as the dispatcher does."""
    dispatch = Upstream("hyperloom.orchestrator.specialists.dispatch").SpecialistDispatchCollaborator
    task = argparse.Namespace(task_id=task_id, params={})
    host = argparse.Namespace(shared_state=state)
    entry = dispatch.build_specialist_round_entry(host, task=task, done_payload=done, source=f"specialist:{task_id}")
    state.record_specialist_round(entry)


def promote_baseline(state: Any, result: dict) -> None:
    """A promoted baseline's run facts (its accuracy among them) recorded on *state* as the coordinator records them
    when the baseline lands (``BaselinePromotionMixin._promote_anchor_run_facts``, which reads only ``shared_state``)."""
    mixin = Upstream("hyperloom.orchestrator.loop._baseline_promotion").BaselinePromotionMixin
    mixin._promote_anchor_run_facts(argparse.Namespace(shared_state=state), result, {})


def keep_variant(state: Any, name: str, accuracy: float | None) -> None:
    """A kept explore variant's ``optimization_stack`` row through ``CurrentBestLiftMixin._append_stack_entry``, the
    stack's one append, its *accuracy* the promoting lane's verdict (``None``: not gated), stamped now. The mixin's
    request and launch tuples are private; they are what ``_lift_current_best`` builds."""
    lift = Upstream("hyperloom.orchestrator.loop._current_best_lift")
    mixin = lift.CurrentBestLiftMixin
    host = argparse.Namespace(shared_state=state)
    host._stack_entry = functools.partial(mixin._stack_entry, host)
    host._variant_authorship = functools.partial(mixin._variant_authorship, host)
    request = lift._LiftRequest("explore", 1000.0, {"name": name, "accuracy": accuracy}, "", {})
    mixin._append_stack_entry(host, request, lift._ResolvedLaunch(name, "", "", "", False), None)


def record_baseline(session_dir: Path, task_id: str, measured: dict) -> None:
    """The baseline's ``reports/sbd_v6/timeline`` event, through the recorder a dispatched baseline gets
    (``make_baseline_recorder`` and ``finish``), in a session bound as startup binds it."""
    event = Upstream("hyperloom.inference_optimizer.breakdown.recorder.baseline_event")
    sink_type = Upstream("hyperloom.inference_optimizer.breakdown.recorder.event_sink").EventSink
    session_scope = Upstream("hyperloom.inference_optimizer.session.session_binding").session_scope
    with session_scope(session_dir):
        request = event.BaselineRequest(task_id=task_id, task_kind="baseline", framework="vllm", params={})
        sink = sink_type(event.baseline_event_id("prelude", 0), producer=event.PRODUCER)
        event.make_baseline_recorder(sink, request).finish(measured)


# ----- specialists ------------------------------------------------------------------------------------------------


def specialist_backend_error(**ending: Any) -> str:
    """The failure reason the specialist runner records for a subprocess that ended as *ending*
    (``SpecialistSubprocessResult`` fields), through ``runner._subprocess_backend_error``."""
    result = Upstream("hyperloom.orchestrator.specialists.subprocess_types").SpecialistSubprocessResult(**ending)
    return Upstream("hyperloom.orchestrator.specialists.runner")._subprocess_backend_error(result)


def producer_says_failed(runner_status: str, reason: str) -> bool:
    """Whether ``failure_class.classify_specialist_failure`` calls the specialist's ending a failure."""
    failure_class = Upstream("hyperloom.orchestrator.specialists.failure_class")
    ftype, _retry = failure_class.classify_specialist_failure(runner_status, reason)
    kinds = failure_class.SpecialistFailureType
    return ftype in (kinds.TIMEOUT, kinds.STALE_HEARTBEAT, kinds.CRASH)


def harvest_specialist_trace(process_log: Path, config_dir: Path) -> Any:
    """What the dispatcher recovers from a Claude CLI specialist's *process_log* and the CLI's own session record
    under *config_dir* (``trace_harvest.harvest_agent_trace``)."""
    harvest = Upstream("hyperloom.orchestrator.specialists.trace_harvest").harvest_agent_trace
    return harvest("claude", process_log.parent, process_log, {"CLAUDE_CONFIG_DIR": str(config_dir)})


def specialist_turn_record(task_id: str, turn: int, usage: dict) -> Any:
    """The ledger record the specialist runner makes for one turn of task *task_id*
    (``SpecialistRunner._trace_specialist_llm_call``: an ``LLMCallSite`` and ``LLMCallRecord.from_metadata``)."""
    site = _LLM_TRACE.LLMCallSite(session_id=SESSION_ID, component="specialist", task_id=task_id, turn=turn)
    return _LLM_TRACE.LLMCallRecord.from_metadata(site, usage)


def append_specialist_turns(session_dir: Path, task_id: str, usages: list) -> None:
    """One ledger row per turn through ``append_llm_call``, as the specialist runner writes a recovered run."""
    for turn, usage in enumerate(usages, start=1):
        _LLM_TRACE.append_llm_call(session_dir=session_dir, record=specialist_turn_record(task_id, turn, dict(usage)))


# ----- benchmark results ----------------------------------------------------------------------------------------


def dataset_client_result() -> dict:
    """A raw benchmark result as Hyperloom's dataset client saves it (``summarize`` keyed by ``_result``)."""
    client = Upstream("inference_suite.load.dataset_client")
    outputs = [
        client.RequestOutput(success=True, latency=2.0, ttft=0.1, prompt_len=100, output_tokens=50) for _ in range(4)
    ]
    sent = client.Pass(outputs=outputs, duration=4.0, start_unix=1000.0, end_unix=1004.0)
    metrics = client.summarize(outputs, sent.duration, [99.0])
    return client._result(argparse.Namespace(num_prompts=4), sent, metrics, {"status": "passed"})
