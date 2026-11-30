# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The runner's main flow: wait for the sheet, check it, rebuild the environment, run the test, sign the result."""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.metadata
import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
import traceback
from collections.abc import Mapping, MutableMapping
from typing import Any
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from hyperloom.common.benchmark_config import BenchmarkPoint, BenchmarkPointError
from hyperloom.common.outside_facts import ROCR_VISIBLE_DEVICES_ENV
from hyperloom.common.outside_facts.rule_pack import rule_pack_identity
from hyperloom.contracts.measurement import AttachmentRef, FailureClass
from hyperloom.measure import signing
from hyperloom.measure.docs import DocumentError
from hyperloom.measure.failures import (
    DISK_FULL,
    FOREIGN_PROCESS_ON_CARD,
    FRAMEWORK_VERSION_MISMATCH,
    RUNNER_ERROR,
    Disposition,
    FailureClassification,
    FailureEvidence,
    classify_test_failure,
    is_disk_full,
)
from hyperloom.measure.local import LocalMeasurementBackend, TestCallRefused
from hyperloom.measure.manifest import encode_manifest, manifest_notes, ManifestFile, RESULT_SCHEMA
from hyperloom.measure.phases import (
    BOOTSTRAP,
    ENV_REBUILD,
    PREFLIGHT,
    RESULT_SIGNING,
    RUNNER_START,
    SHEET_WAIT,
    PhaseRecorder,
    manifest_document,
)
from hyperloom.measure.pins import IMAGE_DIGEST_VAR
from hyperloom.measure.jit.native.config import store_from_environment
from hyperloom.measure.jit.native.laying import NamedBuild, NativeLayError, SheetBuilds, sheet_builds
from hyperloom.measure.jit import serve as jit_serve
from hyperloom.measure.jit.session import JitCacheSession
from hyperloom.measure.runner import hardware
from hyperloom.measure.runner.card_watch import BEFORE_TEST, CardWatch
from hyperloom.measure.attachments import AttachmentError, place_attachments
from hyperloom.measure.farm import (
    Farm,
    FarmError,
    FrameworkVersionMismatch,
    build_farm,
    built_roots,
    inherited_environment,
    lay_profile_patch,
    patched_configs,
    patched_sources,
    prepend_base_bins,
    record_unpatched,
    server_environment,
    server_python,
    verify_farm,
)
from hyperloom.measure.runner.jit import (
    JIT_CACHE_ENV,
    STAGING_DIR,
    ColdStart,
    Surroundings,
    build_session,
    card_arch,
    cold_start,
)
from hyperloom.measure.runner.datasets_cache import DatasetsNeeded, datasets_needed, local_datasets_cache
from hyperloom.measure.runner.import_outcome import clear_import_notes, install_import_watch, refine_imports
from hyperloom.measure.runner.jit_outcome import refine_outcome
from hyperloom.measure.runner.native.prewarm import preflight_build
from hyperloom.measure.runner.own_jit import OWN_AITER_JIT_DIR, own_aiter_jit
from hyperloom.measure.runner.rebuild_watchdog import raise_rebuild_watchdog
from hyperloom.measure.runner.trace_fit import fit_failed_output, fit_traces
from hyperloom.measure.runner.own_tmp import own_tmpdir
from hyperloom.measure.runner.inventory import OutputRejected, drop_agentx_runtime, inventory, write_farm_inventory
from hyperloom.measure.runner.platform_env import align_platform_env, take_topology
from hyperloom.measure.runner.rewrite import Placement, rewrite_config
from hyperloom.measure.runner.rounds import write_rounds
from hyperloom.measure.runner.service import Progress, RunnerFailure, join_notes, wait_for_file, write_status
from hyperloom.measure.runner.snapshot import SnapshotError, check_snapshot
from hyperloom.measure.runner.cache_layout import CACHE_ENV, DEFAULT_CACHE_DIR
from hyperloom.measure.runner.tools import (
    INFERENCEX_STORE,
    TOOL_CHECKOUTS_DIR,
    StagingMismatch,
    ToolError,
    ensure_inference_suite,
    ensure_inferencex,
)
from hyperloom.measure.socket import RoundPlan, SessionFacts, TestCall
from hyperloom.measure.spec import SPEC_SCHEMA, MeasurementSpec, fingerprint, spec_sha256
from hyperloom.measure.surface import extract_surface
from hyperloom.orchestrator.actions.cancel_channel import CancelScope
from hyperloom.orchestrator.actions.executors import TOOL_CACHE_ENV
from hyperloom.orchestrator.actions.executors._aiter_serving_once import build_image_own_once
from hyperloom.sandbox.card_occupancy import card_guard, own_sandbox_processes
from inference_suite.contracts import NormalisedManifest
from inference_suite.frameworks import Framework, FrameworkKind, framework_facts
from inference_suite import inferencex_root

__all__ = ["run"]

log = logging.getLogger(__name__)

_START_FAILED = "runner_start_failed"
#: Below the test's compile directory: what the host served of the compiled-code cache, read as the session's store.
_SERVED_DIR = "jit-served"
_SPEC_REJECTED = "spec_rejected"
_NODE_FAULT = "node_fault"
_FAILED = "failed"
_PROFILE = "profile"
_FILES_DIR = "files"
_KEY_ENV = "HYPERLOOM_SIGNING_KEY_FILE"
#: The unix times the start-up script began and ended, which the script sets (``measure.runner.bootstrap``).
_BOOTSTRAP_STARTED_ENV = "HYPERLOOM_BOOTSTRAP_STARTED_UNIX"
_BOOTSTRAP_ENDED_ENV = "HYPERLOOM_BOOTSTRAP_ENDED_UNIX"
_TIMED_OUT_RC = 124


@dataclass
class _Context:
    in_dir: Path
    out_dir: Path
    work: Path
    cache: Path
    environ: MutableMapping[str, str]
    started: float
    #: Watches the visible cards for a process that is not this sandbox's; the signed result states what it saw.
    cards: CardWatch
    #: Checks that could not be made on this machine; a successful run says so in ``status.json``.
    notes: list[str] = field(default_factory=list)
    #: The phases of this run on this machine's clock; the signed result states them.
    phases: PhaseRecorder = field(default_factory=PhaseRecorder)
    #: The directory the test's compilers write below, on this host's temporary disk; made once the sheet names the
    #: test (:func:`_compile_dir`) and removed when the run ends.
    compile: Path | None = None
    #: The normalised manifest of the published inference_suite staging this runner ran a v2 sheet on (:func:`_prepare`).
    staging: NormalisedManifest | None = None

    @property
    def files(self) -> Path:
        return self.out_dir / _FILES_DIR

    def read_blob(self, address: str) -> bytes:
        name = address.removeprefix("sha256:")
        try:
            return (self.in_dir / "blobs" / name).read_bytes()
        except OSError as exc:
            raise FarmError(f"blob {address} is not in /in/blobs") from exc


def _version() -> str:
    explicit = os.environ.get("HYPERLOOM_CODE_REVISION")
    if explicit:
        return explicit
    try:
        return importlib.metadata.version("hyperloom-inference_optimizer")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _visible(environ: MutableMapping[str, str]) -> list[int]:
    return [int(p) for p in environ.get(ROCR_VISIBLE_DEVICES_ENV, "").split(",") if p.strip().isdigit()]


def _load_key(environ: MutableMapping[str, str]):
    path = environ.pop(_KEY_ENV, "")
    if not path:
        raise RunnerFailure(_START_FAILED, f"{_KEY_ENV} is not set")
    try:
        key = signing.load_private_key(Path(path))
    except (signing.SigningError, OSError) as exc:
        raise RunnerFailure(_START_FAILED, f"signing key unusable: {exc}") from exc
    # The key lives in this process from here on. A file left on disk would be readable by everything the test runs
    # as this account (the inference server, a repro case), which could then sign a result of its own.
    try:
        Path(path).unlink(missing_ok=True)
    except OSError as exc:
        raise RunnerFailure(_START_FAILED, f"signing key file cannot be removed: {type(exc).__name__}") from exc
    return key


def _parse(raw: bytes) -> MeasurementSpec:
    try:
        return MeasurementSpec.from_bytes(raw)
    except DocumentError as exc:
        raise RunnerFailure(_SPEC_REJECTED, str(exc)) from exc


def _check_model(yaml_text: str, hashes: dict[str, str]) -> None:
    try:
        model = BenchmarkPoint.from_document(yaml.safe_load(yaml_text), source="the sheet's point").model
    except BenchmarkPointError as exc:
        raise RunnerFailure(_SPEC_REJECTED, str(exc)) from exc
    if hashes and not model:
        raise RunnerFailure(_SPEC_REJECTED, "the sheet hashes model files but its point names no model")
    for relative, wanted in hashes.items():
        try:
            actual = hashlib.sha256((Path(model) / relative).read_bytes()).hexdigest()
        except OSError as exc:
            raise RunnerFailure(_SPEC_REJECTED, f"model file {relative} unreadable: {exc}") from exc
        if actual != wanted:
            raise RunnerFailure(_SPEC_REJECTED, f"model file {relative} differs from the recorded hash")


_SERVING = frozenset(item.value for item in Framework if framework_facts(item).kind is FrameworkKind.SERVING)


def _check_runs_on_inference_suite(spec: MeasurementSpec) -> None:
    """A sheet measures a server on inference_suite: a scriptable session writes no sheet, so a point that serves
    nothing is refused here rather than handed to the benchmark backend."""
    for index, point in enumerate(spec.config):
        try:
            framework = BenchmarkPoint.from_document(yaml.safe_load(point.yaml), source=f"point {index}").framework
        except BenchmarkPointError as exc:
            raise RunnerFailure(_SPEC_REJECTED, str(exc)) from exc
        if framework.strip().lower() not in _SERVING:
            raise RunnerFailure(
                _SPEC_REJECTED, f"point {index}: {framework!r} serves nothing; a {SPEC_SCHEMA} sheet measures a server"
            )


def _check_runtime(spec: MeasurementSpec) -> None:
    runtime = spec.environment.runtime
    if runtime is None:
        return
    try:
        check_snapshot(Path(runtime.snapshot), runtime.manifest_sha256)
    except SnapshotError as exc:
        raise RunnerFailure(_SPEC_REJECTED, str(exc)) from exc


def _check_cards_free(ctx: _Context, visible: list[int]) -> None:
    """No process holds a visible card yet, and the card's memory is free.

    The process list says who holds a card, so it goes first: a card that is held fails as ``foreign_process_on_card``,
    naming the process, and only a card whose memory is taken by something it does not list fails as a start failure.
    """
    if not visible:
        ctx.notes.append(f"{ROCR_VISIBLE_DEVICES_ENV} names no card; the cards were not checked for other processes")
    ctx.cards.check(BEFORE_TEST)
    ctx.cards.enforce_guard()
    _check_vram_free(ctx, visible)


def _check_vram_free(ctx: _Context, visible: list[int]) -> None:
    """A visible GPU that still holds memory once the last test's server had time to release it is not free for the
    test."""
    busy = hardware.released_gpus(visible)
    if busy is None:
        ctx.notes.append("GPU memory use could not be read; the visible GPUs were not checked for free memory")
    elif busy:
        raise RunnerFailure(
            _START_FAILED, f"GPU {', '.join(map(str, busy))} already holds memory: the card is not free"
        )


def _image_problems(ctx: _Context, wanted: str) -> list[str]:
    """The image the sheet is for against the digest the machine is told it runs; no container can state its own."""
    actual = ctx.environ.get(IMAGE_DIGEST_VAR, "").strip()
    if not actual:
        ctx.notes.append(f"{IMAGE_DIGEST_VAR} is not set; the image digest was not compared with the sheet's")
        return []
    return [] if actual == wanted else [f"the machine runs image {actual}, the sheet is for {wanted}"]


def _preflight(ctx: _Context, spec: MeasurementSpec, visible: list[int]):
    facts = hardware.read_gpu_facts(visible)
    problems = _image_problems(ctx, spec.image.digest)
    if facts is None:
        ctx.notes.append("the GPUs' card, power cap and partition mode could not be read; they were not compared")
    else:
        h = spec.hardware
        problems += hardware.check_hardware(
            facts,
            card=h.card,
            gpu_count=h.gpu_count,
            power_cap_w=h.power_cap_w,
            partition_mode=h.partition_mode,
        )
    if problems:
        raise RunnerFailure("preflight_mismatch", "; ".join(problems))
    return facts


def _surface_sha256(points: list[Path]) -> str:
    """The hash of the measurement surface of the YAML the test will execute.

    The points of a sheet differ only in what the concurrency level decides, so the first speaks for all of them.
    """
    return extract_surface(yaml.safe_load(points[0].read_text()) or {}).sha256


def _prepare(ctx: _Context, spec: MeasurementSpec) -> tuple[list[Path], Path, Farm | None]:
    """Tools, attachments, farm and the rewritten YAML; returns the point path and the InferenceX checkout."""
    try:
        runner_cache = Path(ctx.environ.get(CACHE_ENV) or DEFAULT_CACHE_DIR)
        inferencex = ensure_inferencex(
            spec.tools.inferencex, ctx.cache, runner_cache / TOOL_CHECKOUTS_DIR / INFERENCEX_STORE
        )
        if spec.tools.staging is not None:
            staged = ensure_inference_suite(runner_cache, spec.tools.staging)
            ctx.environ[TOOL_CACHE_ENV], ctx.staging = str(staged.tool_cache), staged.normalised
    except StagingMismatch as exc:
        raise RunnerFailure("preflight_mismatch", str(exc)) from exc
    except ToolError as exc:
        raise RunnerFailure(_START_FAILED, str(exc)) from exc
    try:
        placed = place_attachments(spec.attachments, ctx.work / "attach", ctx.read_blob)
        python = server_python(yaml.safe_load(spec.config[0].yaml) or {}, default="python3")
        inherited = inherited_environment(ctx.environ, spec.process_env, spec.unset_envs)
        farm = build_farm(
            built_roots(spec.environment.roots, _sheet_builds(spec, ctx.environ)),
            ctx.work / "farm",
            python=python,
            read_blob=ctx.read_blob,
            inherited=inherited,
        )
        unpatched = (
            lay_profile_patch(farm, yaml.safe_load(spec.config[0].yaml) or {}) if spec.kind == _PROFILE else None
        )
        if unpatched:
            ctx.notes.append(unpatched)
        if farm is not None:
            install_import_watch(farm)
        placement = Placement(
            placed=placed,
            pid_dir=ctx.work / "pids",
            inferencex_path=inferencex,
            visible_devices=ctx.environ.get(ROCR_VISIBLE_DEVICES_ENV),
            farm=farm,
            path=ctx.environ.get("PATH"),
            inherited=inherited,
        )
        points = [
            rewrite_config(point.yaml, ctx.work / f"point_{index}.yaml", placement)
            for index, point in enumerate(spec.config)
        ]
        if unpatched:
            for point in points:
                record_unpatched(point)
        if farm is not None:
            for point in points:
                verify_farm(farm, server_environment(yaml.safe_load(point.read_text())), python=python, cwd=ctx.work)
    except FrameworkVersionMismatch as exc:
        # Before the generic refusal: the sheet is sound, the image this sandbox runs is not the one it was compiled on.
        raise RunnerFailure(FRAMEWORK_VERSION_MISMATCH, str(exc)) from exc
    except (AttachmentError, FarmError, NativeLayError, ValueError) as exc:
        raise RunnerFailure(_SPEC_REJECTED, str(exc)) from exc
    return points, inferencex, farm


def _prepend_base_bins(environ: MutableMapping[str, str]) -> None:
    try:
        prepend_base_bins(environ)
    except FarmError as exc:
        raise RunnerFailure(_START_FAILED, str(exc)) from exc


def _sheet_builds(spec: MeasurementSpec, environ: Mapping[str, str]) -> SheetBuilds | None:
    """The native builds the sheet names, read from the store this runner's environment names."""
    named = tuple(NamedBuild(b.root_id, b.key, b.manifest_sha256) for b in spec.environment.builds)
    return sheet_builds(named, store_from_environment(environ) if named else None, spec.image.digest)


def _case_attachments(spec: MeasurementSpec) -> tuple[AttachmentRef, ...]:
    """The attachments a repro test's case is looked for in, as unpacked under ``attach/<id>/``; no other kind has any."""
    if spec.kind != "repro":
        return ()
    return tuple(AttachmentRef(a.id, a.kind, a.blob.removeprefix("sha256:")) for a in spec.attachments)  # type: ignore[arg-type]


def _call(ctx: _Context, spec: MeasurementSpec, points: list[Path], inferencex: Path, progress: Progress) -> TestCall:
    p = spec.procedure
    remaining = p.deadline_unix - time.time() if p.deadline_unix else p.timeout_sec
    try:
        rounds = RoundPlan(warmup_rounds=p.warmup_rounds, measure_rounds=p.measure_rounds)
    except ValueError as exc:
        raise RunnerFailure(_SPEC_REJECTED, str(exc)) from exc
    ctx.files.mkdir(parents=True, exist_ok=True)
    return TestCall(
        points=tuple(points),
        output_dir=ctx.files,
        timeout_sec=int(max(1, min(p.timeout_sec, remaining))),
        cwd=str(ctx.work),
        task_id=spec.request_id,
        kind=spec.kind,  # type: ignore[arg-type]
        prep=p.prep,  # type: ignore[arg-type]
        rounds=rounds,
        accuracy=p.accuracy,
        silence_timeout_sec=p.silence_timeout_sec,
        boot_budget_sec=p.boot_budget_sec,
        on_output=progress.touch,
        env_overrides=dict(spec.process_env),
        unset_envs=spec.unset_envs,
        session_facts=SessionFacts((), str(inferencex), ctx.staging, p.base_launch),
        attachments=_case_attachments(spec),
        phases=ctx.phases,
        short_prompts=p.short_prompts,
        long_context=p.long_context,
        checkpoint=p.checkpoint,
    )


def _less_spent(call: TestCall, spec: MeasurementSpec, spent: float) -> TestCall:
    """``call`` with the seconds its datasets' link tree took (``datasets_cache``) taken off its timeout; a sheet's
    deadline counted them already. Called only when a tree was built, so a test without one keeps its sheet's timeout."""
    return dataclasses.replace(call, timeout_sec=int(max(1, min(call.timeout_sec, spec.procedure.timeout_sec - spent))))


def _datasets_needed(ctx: _Context, spec: MeasurementSpec) -> DatasetsNeeded:
    """The datasets the test loads through ``datasets`` (``datasets_cache``), named through this runner's staging."""
    tool_cache = ctx.environ.get(TOOL_CACHE_ENV) if ctx.staging is not None else None
    base = spec.procedure.base_launch
    return datasets_needed(
        (point.yaml for point in spec.config),
        base_client_env=dict(base.client.env) if base is not None and base.client is not None else {},
        accuracy=spec.procedure.accuracy,
        staged_root=inferencex_root(Path(tool_cache)) if tool_cache else None,
    )


def _execute(call: TestCall):
    """Run the test; a timeout is an outcome, not an exception, from here on."""
    try:
        return LocalMeasurementBackend().run_test(call), False
    except subprocess.TimeoutExpired:
        return None, True
    except TestCallRefused as exc:
        raise RunnerFailure(_SPEC_REJECTED, str(exc)) from exc


def _execute_watched(ctx: _Context, call: TestCall):
    """Run the test while the card watch looks at its cards; enforcing, the watch ends it at the first look that finds a
    process outside it, through the cancellation the test is handed."""
    end = CancelScope()
    call = dataclasses.replace(call, cancel=end)
    with own_tmpdir(call, ctx.environ), ctx.cards.watching(lambda: end.cancel(reason=FOREIGN_PROCESS_ON_CARD)):
        return _execute(call)


def _verdict_of(outcome) -> FailureClassification:
    """The backend's verdict when it gave a failure class, else a classification of the outcome's stderr.

    The backend read the server log and the benchmark's stderr of every failed round, which hold the causes the outcome's
    own stderr lacks and which this process does not know the paths of.
    """
    if outcome.failure_class is not None and outcome.failure_reason:
        failure_class = FailureClass(getattr(outcome.failure_class, "value", outcome.failure_class))
        return FailureClassification(Disposition.FAILED, failure_class, outcome.failure_reason)
    return classify_test_failure(returncode=outcome.returncode, evidence=FailureEvidence(logs=(outcome.stderr,)))


def _outcome_document(outcome, timed_out: bool) -> dict:
    if timed_out:
        verdict = classify_test_failure(returncode=_TIMED_OUT_RC, timed_out=True)
        rc, out, err = _TIMED_OUT_RC, "", "the test exceeded its time limit"
    else:
        rc, out, err = outcome.returncode, outcome.stdout, outcome.stderr
        verdict = _verdict_of(outcome)
    failed = verdict.disposition is not Disposition.SUCCEEDED
    failure_class = verdict.failure_class.value if verdict.failure_class else None
    return {
        "returncode": rc,
        "timed_out": timed_out,
        "error_class": verdict.failure_reason if failed and failure_class is None else None,
        "failure_class": failure_class,
        "failure_reason": verdict.failure_reason if failure_class else None,
        "stdout_tail": out[-4000:],
        "stderr_tail": err[-4000:],
    }


def _check_node(ctx: _Context, before, after, visible: list[int], facts) -> None:
    if facts is not None:
        now = hardware.read_gpu_facts(visible)
        if now is None:
            raise RunnerFailure(_NODE_FAULT, "the GPUs cannot be read after the test, as they could before it")
        if len(now) < len(facts):
            raise RunnerFailure(_NODE_FAULT, "fewer GPUs are visible after the test")
    if before is None or after is None:
        unread = " and ".join(when for when, counts in (("before", before), ("after", after)) if counts is None)
        ctx.notes.append(f"ECC counts could not be read {unread} the test; there is no ECC verdict")
        return
    for gpu, was in before.items():
        if after.get(gpu) and after[gpu].uncorrectable > was.uncorrectable:
            raise RunnerFailure(_NODE_FAULT, f"GPU {gpu} reported new uncorrectable ECC errors")


@dataclass(frozen=True)
class _Signed:
    """The sheet being answered and the key that signs the answer."""

    spec: MeasurementSpec
    raw: bytes
    key: Any


@dataclass(frozen=True)
class _Findings:
    """What the run observed and the bundle records besides the outcome."""

    files: Any
    facts: Any
    changed: Any
    timing: dict
    visible: list[int]
    surface_sha256: str
    jit_cache: dict | None = None


def _tool_facts(ctx: _Context) -> dict[str, str | None]:
    """What the manifest says the test ran: the sha256 of the normalised manifest of this runner's staging."""
    return {"inference_suite_staging": None if ctx.staging is None else ctx.staging.sha256()}


def _write_bundle(ctx: _Context, signed: _Signed, outcome: dict, found: _Findings) -> None:
    spec, raw, key = signed.spec, signed.raw, signed.key
    files, facts, changed, timing, visible = found.files, found.facts, found.changed, found.timing, found.visible
    pem = signing.public_key_pem(key)
    first = facts[0] if facts else None
    statement = ctx.cards.statement()
    document: dict = {"outcome": outcome}
    document.update(
        {
            "schema": RESULT_SCHEMA,
            "request_id": spec.request_id,
            "spec_fingerprint": fingerprint(spec, hyperloom_version=_version()),
            "spec_sha256": spec_sha256(raw),
            "surface_sha256": found.surface_sha256,
            "runner": {
                "sandbox_id": ctx.environ.get("E2B_SANDBOX_ID", ""),
                "signing_key_fingerprint": signing.public_key_fingerprint(pem),
                "node_name": ctx.environ.get("NODE_NAME"),
                "image_digest": spec.image.digest,
                "gpu_model": (first.card.name or None) if first else None,
                "power_cap_w": first.power_cap_w if first else None,
                "partition_mode": first.partition_mode if first else None,
                "hyperloom_version": _version(),
                **_tool_facts(ctx),
                "inferencex_commit": spec.tools.inferencex,
                "gpu_ids": visible,
                "rule_pack": rule_pack_identity(),
                "card_occupancy": None if statement is None else statement.to_document(),
            },
            "platform_env_changed": list(changed),
            "timing": timing,
            "files": [f.to_document() for f in files],
        }
    )
    if found.jit_cache is not None:
        document["jit_cache"] = found.jit_cache
    if ctx.notes:
        document["notes"] = manifest_notes(ctx.notes)
    manifest = encode_manifest(document)
    (ctx.out_dir / "manifest.json").write_bytes(manifest)
    (ctx.out_dir / "manifest.sig").write_text(signing.sign(manifest, key), encoding="ascii")


def _compile_dir(ctx: _Context, test: str) -> Path:
    """The test's directory on this host's temporary disk (``TMPDIR`` honoured) its compilers write below, made on the
    first call: a CK module build writes thousands of files, which crawls on the shared storage the sandbox's scratch
    lies on. ``run`` removes it when the test ends, after the cache collected what the compilers added."""
    if ctx.compile is None:
        name = re.sub(r"[^0-9A-Za-z_.-]", "_", test)[:64]
        ctx.compile = Path(tempfile.mkdtemp(prefix=f"hl-jit-{name}-"))
    return ctx.compile


def _drop_compile_dir(ctx: _Context) -> None:
    if ctx.compile is not None:
        shutil.rmtree(ctx.compile, ignore_errors=True)


def _build_image_own_once() -> None:
    """Check aiter's serving modules against the image's own tables for this card before the test's servers are given
    their JIT directories, and build what that moves aside once for this container
    (:func:`~hyperloom.orchestrator.actions.executors._aiter_serving_once.build_image_own_once` with
    :func:`~hyperloom.measure.runner.native.prewarm.preflight_build`): each test's servers build into a directory of
    their own, so a module only they built would be built again by every later test. The test's directories, made after
    this, link what was built. The test's own tables and build variables are not what is checked: the test is not given
    a module they make stale (``own_jit``), and a module moved aside for them would stay out of the image for every later
    test. A check that cannot run is logged and the servers build what they lack, as they would without it. One line
    per test says what the preflight decided, so a log shows it ran even when it moved and built nothing."""
    try:
        preflight = build_image_own_once(preflight_build)
    except OSError as exc:
        log.warning("aiter serving preflight before the test failed: %s", exc)
        return
    if preflight.outcome.get("action") == "invalidate":
        log.warning("aiter serving preflight before the test: %s", preflight.summary())
    else:
        log.info("aiter serving preflight before the test: %s", preflight.summary())


def _jit_session(
    ctx: _Context, spec: MeasurementSpec, points: list[Path], farm: Farm | None, facts
) -> JitCacheSession | None:
    """The test's use of the shared compiled-code cache, or ``None`` when none is configured (``measure.runner.jit``);
    its private directories lie in the test's compile directory, its staged contribution in the output, and what the
    host serves (:func:`_ask_host`) in a directory of the test's own the session reads as its store."""
    compile_dir = _compile_dir(ctx, spec.request_id)
    served = compile_dir / _SERVED_DIR if _served(ctx) else None
    around = Surroundings(ctx.environ, compile_dir / "jit", ctx.out_dir / STAGING_DIR, ctx.read_blob, ctx.notes, served)
    return build_session(spec, points, farm, facts[0] if facts else None, around)


def _served(ctx: _Context) -> bool:
    """Whether the host offered to serve the cache and no ``HYPERLOOM_JIT_CACHE`` names a store to read directly."""
    return not ctx.environ.get(JIT_CACHE_ENV, "").strip() and jit_serve.offered(ctx.in_dir)


def _ask_host(ctx: _Context, spec: MeasurementSpec, session: JitCacheSession | None, progress: Progress) -> None:
    """Ask the host that offered the cache for the keys of this test, now that they are known and before any server
    starts (``measure.jit.serve``)."""
    if session is None or not _served(ctx):
        return
    served = _compile_dir(ctx, spec.request_id) / _SERVED_DIR
    ctx.notes.extend(jit_serve.ask(ctx.in_dir, ctx.out_dir, session.wanted, served, progress.phase))
    progress.phase("preparing")


def _own_directories(
    ctx: _Context, call: TestCall, session: JitCacheSession | None, farm: Farm | None, gfx_arch: str | None
) -> TestCall:
    """``call`` with the test's compiled-code cache, the tables its farm patches and, when the cache gives aiter no JIT
    directory, one of the test's own in its compile directory, so nothing the server builds lands in the image. A point
    that rebuilds stale aiter modules at its first prefill gets a watchdog that waits for the builds
    (``rebuild_watchdog``)."""
    call = dataclasses.replace(
        call,
        jit=session,
        tables_patch=patched_configs(farm),
        framework_changed=farm is not None,
        patched_sources=patched_sources(farm),
    )
    own = own_aiter_jit(call, farm, ctx.environ, _compile_dir(ctx, call.task_id) / OWN_AITER_JIT_DIR, gfx_arch)
    built = session.built_by_server if session is not None else frozenset()
    raised = raise_rebuild_watchdog(call, farm, ctx.environ, built, gfx_arch)
    if raised is not None:
        ctx.notes.append(raised)
    return dataclasses.replace(call, env_overrides={**call.env_overrides, **own})


def _cold_start_timing(cold: ColdStart) -> dict[str, float]:
    """The two parts of a start the result states beside its phases, when the server's logs gave them."""
    timing = {}
    if cold.logs:
        timing["jit_compile_sec"] = round(cold.builds.compile_seconds, 3)
    if cold.model_load_sec is not None:
        timing["model_load_sec"] = cold.model_load_sec
    return timing


def _run_sheet(ctx: _Context, spec_path: Path, key, progress: Progress) -> None:
    raw = spec_path.read_bytes()
    received = time.time()
    ctx.phases.begin(PREFLIGHT, at=received)
    spec = _parse(raw)
    visible = _visible(ctx.environ)
    _check_model(spec.config[0].yaml, dict(spec.model_hashes))
    _check_runs_on_inference_suite(spec)
    _check_runtime(spec)
    facts = _preflight(ctx, spec, visible)
    before = hardware.ecc_counts(visible)
    changed = align_platform_env(ctx.environ, spec.platform_env)
    progress.phase("preparing")
    ctx.phases.begin(ENV_REBUILD)
    points, inferencex, farm = _prepare(ctx, spec)
    surface = _surface_sha256(points)
    _build_image_own_once()
    session = _jit_session(ctx, spec, points, farm, facts)
    _ask_host(ctx, spec, session, progress)
    arch = card_arch(spec, facts[0] if facts else None)
    linking = time.monotonic()
    with local_datasets_cache(
        ctx.environ, ctx.work, lambda: _datasets_needed(ctx, spec), ctx.notes, sheet_env=spec.process_env
    ) as tree:
        call = _call(ctx, spec, points, inferencex, progress)
        if tree is not None:
            call = _less_spent(call, spec, time.monotonic() - linking)
        call = _own_directories(ctx, call, session, farm, arch)
        clear_import_notes(farm)
        ctx.cards.check(BEFORE_TEST)
        ctx.cards.enforce_guard()
        progress.phase("running")
        outcome, timed_out = _execute_watched(ctx, call)
    if outcome is not None:
        ctx.notes.extend(outcome.notes)
    ctx.cards.enforce_guard()
    observed = ctx.cards.observation()
    if observed is not None:
        ctx.notes.append(observed)
    ctx.phases.begin(RESULT_SIGNING)
    progress.phase("collecting")
    drop_agentx_runtime(ctx.files)
    _check_node(ctx, before, hardware.ecc_counts(visible), visible, facts)
    write_farm_inventory(ctx.files, farm)
    write_rounds(ctx.files, outcome)
    document = _outcome_document(outcome, timed_out)
    files = _inventory(ctx, spec, document)
    cold = cold_start(ctx.files)
    report = None if session is None else session.report(cold.builds)
    if report is not None:
        ctx.notes.extend(report.notes)
    timing = _timing(ctx, received, cold)
    _write_bundle(
        ctx,
        _Signed(spec, raw, key),
        refine_imports(refine_outcome(document, session, cold.builds), farm),
        _Findings(files, facts, changed, timing, visible, surface, None if report is None else report.document()),
    )


def _inventory(ctx: _Context, spec: MeasurementSpec, outcome: dict) -> tuple[ManifestFile, ...]:
    """The output's files, first fitted under the size cap as far as they can be (``trace_fit``): a profile's traces,
    then, when ``outcome`` says the test failed, its largest files."""
    cap = spec.outputs.max_total_bytes
    fitted = [fit_traces(ctx.files, cap)]
    if outcome["failure_class"] or outcome["error_class"]:
        fitted.append(fit_failed_output(ctx.files, cap))
    ctx.notes.extend(note for note in fitted if note)
    try:
        return inventory(ctx.files, max_total_bytes=cap)
    except OutputRejected as exc:
        raise RunnerFailure(exc.error_class, str(exc)) from exc


def _timing(ctx: _Context, received: float, cold: ColdStart) -> dict[str, object]:
    """The result's timing: when the run started, received its spec and finished, its phases, which end now, and the
    two parts of its cold start."""
    return {
        "runner_started_unix": ctx.started,
        "spec_received_unix": received,
        "server_ready_unix": None,
        "finished_unix": time.time(),
        "phases": manifest_document(ctx.phases.finish()),
        **_cold_start_timing(cold),
    }


def _unix_time(ctx: _Context, name: str) -> float | None:
    """The unix time the start-up script left in ``name``, when it is one this run could have started after."""
    try:
        said = float(ctx.environ.get(name, ""))
    except ValueError:
        return None
    return said if 0.0 < said <= ctx.started else None


def _begin_phases(ctx: _Context) -> None:
    """Start the run's phases: the start-up script (when it said when it began and ended), the interpreter's start to this
    point, then the wait for the sheet."""
    began, ended = _unix_time(ctx, _BOOTSTRAP_STARTED_ENV), _unix_time(ctx, _BOOTSTRAP_ENDED_ENV)
    if began is not None:
        ctx.phases.begin(BOOTSTRAP, at=began)
        if ended is not None and ended >= began:
            ctx.phases.begin(RUNNER_START, at=ended)
    ctx.phases.begin(SHEET_WAIT, at=ctx.started)


def run(
    in_dir: Path,
    out_dir: Path,
    *,
    scratch: Path,
    environ: MutableMapping[str, str] | None = None,
    spec_wait_sec: float = 600.0,
) -> int:
    """Run one test from ``in_dir/spec.json`` and leave the signed result in ``out_dir``; returns the exit code."""
    environ = os.environ if environ is None else environ
    out_dir.mkdir(parents=True, exist_ok=True)
    work = scratch / "test"
    for sub in ("farm", "attach", "pids"):
        (work / sub).mkdir(parents=True, exist_ok=True)
    try:
        guard = card_guard(environ)
    except ValueError as exc:
        failure = RunnerFailure(_START_FAILED, str(exc))
        write_status(out_dir, state=_FAILED, error_class=failure.error_class, message=str(failure))
        return failure.exit_code
    watch = CardWatch(_visible(environ), own_sandbox_processes(environ), guard)
    ctx = _Context(in_dir, out_dir, work, scratch / "cache", environ, time.time(), watch)
    _begin_phases(ctx)
    with Progress(out_dir, files_dir=ctx.files) as progress:
        try:
            key = _load_key(environ)
            take_topology(environ)
            _prepend_base_bins(environ)
            _check_cards_free(ctx, _visible(environ))
            progress.phase("waiting_spec")
            if not wait_for_file(in_dir / "READY", spec_wait_sec):
                write_status(out_dir, state=_FAILED, error_class="no_spec", message="no instruction sheet arrived")
                return 0
            _run_sheet(ctx, in_dir / "spec.json", key, progress)
        except RunnerFailure as failure:
            write_status(out_dir, state=_FAILED, error_class=failure.error_class, message=str(failure))
            return failure.exit_code
        except Exception as exc:  # the application reads status.json, not a traceback
            log.exception("the runner failed; status.json says how")
            error_class = DISK_FULL if is_disk_full(exc) else RUNNER_ERROR
            message = f"{type(exc).__name__}: {exc} (at {_raised_at(exc)})"
            write_status(out_dir, state=_FAILED, error_class=error_class, message=message)
            return 1
        finally:
            _drop_compile_dir(ctx)
        write_status(out_dir, state="succeeded", message=join_notes(ctx.notes))
    return 0


#: How many of the innermost frames a runner error names: enough to place a crash the result bundle cannot carry,
#: since a runner that failed writes no bundle and its own log stays in the ended sandbox.
_RAISED_AT_FRAMES = 4


def _raised_at(exc: BaseException) -> str:
    """Where ``exc`` was raised: its innermost distinct frames, innermost first, as ``file:line function``."""
    frames: list[str] = []
    for frame in reversed(traceback.extract_tb(exc.__traceback__)):
        where = f"{Path(frame.filename).name}:{frame.lineno} {frame.name}"
        if where not in frames:
            frames.append(where)
        if len(frames) == _RAISED_AT_FRAMES:
            break
    return " < ".join(frames) or "no frame"
