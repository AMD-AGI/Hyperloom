# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The runner's main flow: wait for the sheet, check it, rebuild the environment, run the test, sign the result.

:func:`run` is the whole program. Before a sheet arrives it takes the signing key and checks that its cards are free.
:func:`_run_sheet` then goes through one sheet in four phases the signed result times: the preflight (the sheet parses
and the machine is the one it was compiled for), the rebuild of the environment (the published tools, the attachments,
the farm and the point YAML this sandbox runs), the test itself under the card watch, and the signing of what it left.

A check that cannot be made is noted, never guessed: the notes end up in the signed manifest and, for a run that
succeeded, in ``status.json``. Anything the runner refuses is a :class:`~hyperloom.measure.runner.service.RunnerFailure`
whose ``error_class`` the application reads from ``status.json``; a failed *test* is no failure of the runner and is
signed like any other result.
"""

from __future__ import annotations

import dataclasses
import importlib.metadata
import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
import traceback
from collections.abc import MutableMapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from hyperloom.common.benchmark_config import BenchmarkPoint, BenchmarkPointError
from hyperloom.common.deadline import CancelScope
from hyperloom.common.image_names import IMAGE_DIGEST_VAR
from hyperloom.common.outside_facts import ROCR_VISIBLE_DEVICES_ENV
from hyperloom.common.outside_facts.rule_pack import rule_pack_identity
from hyperloom.contracts.measurement import AttachmentRef, FailureClass
from hyperloom.contracts.power_settings import ObservedSettings
from hyperloom.frameworks.framework_registry import serves_model_package
from hyperloom.measure import signing
from hyperloom.measure.accuracy import QUALITY_REFERENCE_FILE
from hyperloom.measure.attachments import AttachmentError, place_attachments
from hyperloom.measure.docs import DocumentError
from hyperloom.measure.failures import (
    DISK_FULL,
    FOREIGN_PROCESS_ON_CARD,
    FRAMEWORK_VERSION_MISMATCH,
    NODE_FAULT,
    NO_SPEC,
    PREFLIGHT_MISMATCH,
    RUNNER_ERROR,
    RUNNER_START_FAILED,
    SPEC_REJECTED,
    Disposition,
    FailureClassification,
    classify_test_failure,
    is_disk_full,
)
from hyperloom.measure.farm import (
    Farm,
    FarmError,
    FrameworkVersionMismatch,
    build_farm,
    built_roots,
    inherited_environment,
    lay_tree,
    patched_configs,
    patched_sources,
    prepend_base_bins,
    server_environment,
    server_python,
    verify_farm,
)
from hyperloom.measure.jit.native.config import store_from_environment
from hyperloom.measure.jit.native.laying import NativeLayError, sheet_builds
from hyperloom.measure.jit.native.needs import TREE_ROOT
from hyperloom.measure.jit.session import JitCacheSession
from hyperloom.measure.local import LocalMeasurementBackend, TestCallRefused
from hyperloom.measure.manifest import RESULT_SCHEMA, encode_manifest, manifest_notes
from hyperloom.measure.phases import (
    ENV_REBUILD,
    PREFLIGHT,
    RESULT_SIGNING,
    SHEET_WAIT,
    PhaseRecorder,
    manifest_document,
)
from hyperloom.measure.runner import hardware
from hyperloom.measure.runner.cache_layout import CACHE_ENV, DEFAULT_CACHE_DIR
from hyperloom.measure.runner.card_watch import BEFORE_TEST, CardWatch
from hyperloom.measure.runner.datasets_cache import DatasetsNeeded, datasets_needed, local_datasets_cache
from hyperloom.measure.runner.import_outcome import clear_import_notes, install_import_watch, refine_imports
from hyperloom.measure.runner.jit import (
    STAGING_DIR,
    Surroundings,
    build_session,
    card_arch,
    server_builds,
)
from hyperloom.measure.runner.jit_outcome import refine_outcome
from hyperloom.measure.runner.native.prewarm import preflight_build
from hyperloom.measure.runner.output import drop_agentx_runtime, signed_files
from hyperloom.measure.runner.own_jit import OWN_AITER_JIT_DIR, own_aiter_jit
from hyperloom.measure.runner.own_tmp import own_tmpdir
from hyperloom.measure.runner.platform_env import align_platform_env, take_topology
from hyperloom.measure.runner.rebuild_watchdog import raise_rebuild_watchdog
from hyperloom.measure.runner.rewrite import Placement, rewrite_config
from hyperloom.measure.runner.rounds import write_rounds
from hyperloom.measure.runner.service import Progress, RunnerFailure, join_notes, wait_for_file, write_status
from hyperloom.measure.runner.tools import StagingMismatch, ToolError, ensure_inference_suite
from hyperloom.measure.socket import RoundPlan, SessionFacts, TestCall
from hyperloom.measure.spec import SPEC_SCHEMA, MeasurementSpec, fingerprint, spec_sha256
from hyperloom.measure.surface import extract_surface
from hyperloom.measure.user_tree import UserTreeError
from hyperloom.rounds.aiter_serving_once import build_image_own_once
from hyperloom.rounds.suite.rounds import TOOL_CACHE_ENV
from hyperloom.sandbox.card_occupancy import card_guard, own_sandbox_processes
from hyperloom.sandbox.socket import NODE_NAME_ENV, SIGNING_KEY_FILE_ENV
from inference_suite import inferencex_root
from inference_suite.contracts import NormalisedManifest
from inference_suite.frameworks import Framework

__all__ = ["run"]

log = logging.getLogger(__name__)

_FAILED = "failed"
_FILES_DIR = "files"
_TIMED_OUT_RC = 124
_MEASURED = frozenset(item.value for item in Framework)
#: How many of the innermost frames a runner error names: enough to place a crash the result bundle cannot carry,
#: since a runner that failed writes no bundle and its own log stays in the ended sandbox.
_RAISED_AT_FRAMES = 4


@dataclass
class _Context:
    """One run of the runner: where it reads and writes, and what it learns of its machine and notes as it goes."""

    in_dir: Path
    out_dir: Path
    work: Path
    environ: MutableMapping[str, str]
    #: The cards this sandbox may use, as ``ROCR_VISIBLE_DEVICES`` numbers them.
    visible: list[int]
    #: Watches the visible cards for a process that is not this sandbox's; the signed result states what it saw.
    cards: CardWatch
    #: Checks that could not be made on this machine; a successful run says so in ``status.json``.
    notes: list[str] = field(default_factory=list)
    #: The phases of this run on this machine's clock; the signed result states them.
    phases: PhaseRecorder = field(default_factory=PhaseRecorder)
    #: The directory the test's compilers write below, on this host's temporary disk; made once the sheet names the
    #: test (:func:`_compile_dir`) and removed when the run ends.
    compile: Path | None = None
    #: The normalised manifest of the published inference_suite staging this runner runs the sheet on, and the
    #: InferenceX that staging holds; set once the staging is verified (:func:`_prepare`).
    staging: NormalisedManifest = field(init=False)
    inferencex: Path = field(init=False)
    #: What each visible GPU says of itself, ``None`` when it could not be read, and what the test's cards and their
    #: node read as before the test (:func:`_preflight`); the signed result states both.
    facts: list[hardware.GpuFacts] | None = None
    settings: ObservedSettings | None = None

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


# --- before the sheet -------------------------------------------------------------------------------------------------


def _load_key(environ: MutableMapping[str, str]):
    path = environ.pop(SIGNING_KEY_FILE_ENV, "")
    if not path:
        raise RunnerFailure(RUNNER_START_FAILED, f"{SIGNING_KEY_FILE_ENV} is not set")
    try:
        key = signing.load_private_key(Path(path))
    except (signing.SigningError, OSError) as exc:
        raise RunnerFailure(RUNNER_START_FAILED, f"signing key unusable: {exc}") from exc
    # The key lives in this process from here on. A file left on disk would be readable by everything the test runs
    # as this account (the inference server, a repro case), which could then sign a result of its own.
    try:
        Path(path).unlink(missing_ok=True)
    except OSError as exc:
        raise RunnerFailure(RUNNER_START_FAILED, f"signing key file cannot be removed: {type(exc).__name__}") from exc
    return key


def _prepend_base_bins(environ: MutableMapping[str, str]) -> None:
    try:
        prepend_base_bins(environ)
    except FarmError as exc:
        raise RunnerFailure(RUNNER_START_FAILED, str(exc)) from exc


def _check_cards_free(ctx: _Context) -> None:
    """No process holds a visible card yet.

    The card watch's process list says who holds a card, so it goes first: a card that is held fails as
    ``foreign_process_on_card``, naming the process. The shared busy rule
    (:func:`hyperloom.common.kfd_topology.vram_busy`) is applied then, once the last test's server had time to release
    its card: a card the kernel lists a process with more than 1 GiB resident on, or, where that list cannot be read,
    whose used VRAM is above 1% of the card and 1 GiB, fails as a start failure. VRAM that no listed process holds does
    not fail a card while the kernel's list can be read: that list is host-wide, so such memory is the driver's own
    reservation, not another test's.
    """
    if not ctx.visible:
        ctx.notes.append(f"{ROCR_VISIBLE_DEVICES_ENV} names no card; the cards were not checked for other processes")
    ctx.cards.check(BEFORE_TEST)
    ctx.cards.enforce_guard()
    busy = hardware.released_gpus(ctx.visible)
    if busy is None:
        ctx.notes.append("GPU memory use could not be read; the visible GPUs were not checked for free memory")
    elif busy:
        raise RunnerFailure(
            RUNNER_START_FAILED, f"GPU {', '.join(map(str, busy))} already holds memory: the card is not free"
        )


# --- the preflight ----------------------------------------------------------------------------------------------------


def _read_sheet(raw: bytes) -> MeasurementSpec:
    """The sheet ``raw`` holds. Its points are rounds of inference_suite: a point of a framework it does not run is
    refused here rather than handed to the benchmark backend, and so is a model package that is not the tree root."""
    try:
        spec = MeasurementSpec.from_bytes(raw)
    except DocumentError as exc:
        raise RunnerFailure(SPEC_REJECTED, str(exc)) from exc
    trees = [root.id for root in spec.environment.roots if root.kind == TREE_ROOT]
    for index, point in enumerate(spec.config):
        try:
            framework = BenchmarkPoint.from_document(yaml.safe_load(point.yaml), source=f"point {index}").framework
        except BenchmarkPointError as exc:
            raise RunnerFailure(SPEC_REJECTED, str(exc)) from exc
        if framework.strip().lower() not in _MEASURED:
            raise RunnerFailure(
                SPEC_REJECTED, f"point {index}: {framework!r} is no framework a {SPEC_SCHEMA} sheet's rounds run"
            )
        if serves_model_package(framework) and trees != [framework.strip().lower()]:
            raise RunnerFailure(SPEC_REJECTED, f"point {index}: {framework} needs its model package as the tree root")
    return spec


def _preflight(ctx: _Context, spec: MeasurementSpec) -> list[hardware.GpuFacts] | None:
    """Hold the machine to the sheet: its image (the digest the machine is told it runs; no container can state its
    own), its cards and the settings the sheet declares of them. What the cards and their settings read as is kept
    for the signed result; the cards' facts are also returned."""
    problems = []
    actual = ctx.environ.get(IMAGE_DIGEST_VAR, "").strip()
    if not actual:
        ctx.notes.append(f"{IMAGE_DIGEST_VAR} is not set; the image digest was not compared with the sheet's")
    elif actual != spec.image.digest:
        problems.append(f"the machine runs image {actual}, the sheet is for {spec.image.digest}")
    ctx.facts = hardware.read_gpu_facts(ctx.visible)
    if ctx.facts is None:
        ctx.notes.append("the GPUs' card could not be read; it was not compared")
    else:
        problems += hardware.check_hardware(ctx.facts, card=spec.hardware.card, gpu_count=spec.hardware.gpu_count)
    check = hardware.check_settings(spec.hardware.declared, ctx.environ)
    ctx.settings = check.settings
    ctx.notes.extend(check.notes)
    problems += check.problems
    if problems:
        raise RunnerFailure(PREFLIGHT_MISMATCH, "; ".join(problems))
    return ctx.facts


# --- the environment --------------------------------------------------------------------------------------------------


def _prepare(ctx: _Context, spec: MeasurementSpec) -> tuple[list[Path], Farm | None]:
    """The published staging, the attachments, the farm and the rewritten YAML; returns the point paths and the farm."""
    assert spec.tools.staging is not None, "a sheet that parsed names its staging"
    try:
        staged = ensure_inference_suite(Path(ctx.environ.get(CACHE_ENV) or DEFAULT_CACHE_DIR), spec.tools.staging)
    except StagingMismatch as exc:
        raise RunnerFailure(PREFLIGHT_MISMATCH, str(exc)) from exc
    except ToolError as exc:
        raise RunnerFailure(RUNNER_START_FAILED, str(exc)) from exc
    ctx.environ[TOOL_CACHE_ENV], ctx.staging = str(staged.tool_cache), staged.normalised
    ctx.inferencex = inferencex_root(staged.tool_cache)
    try:
        placed = place_attachments(spec.attachments, ctx.work / "attach", ctx.read_blob)
        python = server_python(yaml.safe_load(spec.config[0].yaml) or {})
        inherited = inherited_environment(ctx.environ, spec.process_env, spec.unset_envs)
        farm_dir = ctx.work / "farm"
        named = spec.environment.builds
        builds = sheet_builds(named, store_from_environment(ctx.environ) if named else None, spec.image.digest)
        farm = build_farm(
            built_roots(spec.environment.roots, builds),
            farm_dir,
            python=python,
            read_blob=ctx.read_blob,
            inherited=inherited,
        )
        farm = lay_tree(farm, spec.environment.roots, farm_dir, ctx.environ, ctx.read_blob)
        if farm is not None:
            install_import_watch(farm)
        placement = Placement(
            placed=placed,
            pid_dir=ctx.work / "pids",
            inferencex_path=ctx.inferencex,
            visible_devices=ctx.environ.get(ROCR_VISIBLE_DEVICES_ENV),
            farm=farm,
            path=ctx.environ.get("PATH"),
            inherited=inherited,
            quality_reference=ctx.files / QUALITY_REFERENCE_FILE,
        )
        points = [
            rewrite_config(point.yaml, ctx.work / f"point_{index}.yaml", placement)
            for index, point in enumerate(spec.config)
        ]
        if farm is not None:
            for point in points:
                verify_farm(farm, server_environment(yaml.safe_load(point.read_text())), python=python, cwd=ctx.work)
    except FrameworkVersionMismatch as exc:
        # Before the generic refusal: the sheet is sound, the image this sandbox runs is not the one it was compiled on.
        raise RunnerFailure(FRAMEWORK_VERSION_MISMATCH, str(exc)) from exc
    except (AttachmentError, FarmError, NativeLayError, UserTreeError, ValueError) as exc:
        raise RunnerFailure(SPEC_REJECTED, str(exc)) from exc
    return points, farm


def _surface_sha256(points: list[Path], spec: MeasurementSpec, farm: Farm | None) -> str:
    """The hash of the measurement surface of the YAML the test will execute.

    The points of a sheet differ only in what the concurrency level decides, so the first speaks for all of them.
    A model package keeps the sheet's model identity, never a scratch path. MODEL_PATH stays on the test's copy so
    the tokenizer and configuration hashes are those of the files the clients actually read.
    """
    config = yaml.safe_load(points[0].read_text()) or {}
    if farm and farm.tree and farm.tree.is_model:
        config["benchmark"]["model"] = yaml.safe_load(spec.config[0].yaml)["benchmark"]["model"]
    return extract_surface(config).sha256


def _build_image_own_once() -> None:
    """Check aiter's serving modules against the image's own tables for this card before the test's servers are given
    their JIT directories, and build what that moves aside once for this container
    (:func:`~hyperloom.rounds.aiter_serving_once.build_image_own_once` with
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


# --- the compiled-code cache ------------------------------------------------------------------------------------------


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


def _jit_session(
    ctx: _Context, spec: MeasurementSpec, points: list[Path], farm: Farm | None, facts
) -> JitCacheSession | None:
    """The test's use of the shared compiled-code cache, or ``None`` when none is configured (``measure.runner.jit``);
    its private directories lie in the test's compile directory and its staged contribution in the output."""
    compile_dir = _compile_dir(ctx, spec.request_id)
    around = Surroundings(ctx.environ, compile_dir / "jit", ctx.out_dir / STAGING_DIR, ctx.read_blob, ctx.notes)
    return build_session(spec, points, farm, facts[0] if facts else None, around)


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


# --- the test ---------------------------------------------------------------------------------------------------------


def _case_attachments(spec: MeasurementSpec) -> tuple[AttachmentRef, ...]:
    """The attachments a repro test's case is looked for in, as unpacked under ``attach/<id>/``; no other kind has any."""
    if spec.kind != "repro":
        return ()
    return tuple(AttachmentRef(a.id, a.kind, a.blob.removeprefix("sha256:")) for a in spec.attachments)  # type: ignore[arg-type]


def _call(ctx: _Context, spec: MeasurementSpec, points: list[Path], progress: Progress) -> TestCall:
    p = spec.procedure
    remaining = p.deadline_unix - time.time() if p.deadline_unix else p.timeout_sec
    try:
        rounds = RoundPlan(warmup_rounds=p.warmup_rounds, measure_rounds=p.measure_rounds)
    except ValueError as exc:
        raise RunnerFailure(SPEC_REJECTED, str(exc)) from exc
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
        session_facts=SessionFacts(
            inferencex_path=str(ctx.inferencex),
            staging=ctx.staging,
            base_launch=p.base_launch,
            server_pins=p.server_pins,
        ),
        attachments=_case_attachments(spec),
        phases=ctx.phases,
        checkpoint=p.checkpoint,
    )


def _less_spent(call: TestCall, spec: MeasurementSpec, spent: float) -> TestCall:
    """``call`` with the seconds its datasets' link tree took (``datasets_cache``) taken off its timeout; a sheet's
    deadline counted them already. Called only when a tree was built, so a test without one keeps its sheet's timeout."""
    return dataclasses.replace(call, timeout_sec=int(max(1, min(call.timeout_sec, spec.procedure.timeout_sec - spent))))


def _datasets_needed(ctx: _Context, spec: MeasurementSpec) -> DatasetsNeeded:
    """The datasets the test loads through ``datasets`` (``datasets_cache``), named through this runner's staging."""
    base = spec.procedure.base_launch
    return datasets_needed(
        (point.yaml for point in spec.config),
        base_client_env=dict(base.client.env) if base is not None and base.client is not None else {},
        accuracy=spec.procedure.accuracy,
        staged_root=ctx.inferencex,
    )


def _execute(ctx: _Context, call: TestCall):
    """Run the test in a temporary directory of its own while the card watch looks at its cards; enforcing, the watch
    ends it at the first look that finds a process outside it, through the cancellation the test is handed. A timeout
    is an outcome, not an exception, from here on."""
    end = CancelScope()
    call = dataclasses.replace(call, cancel=end)
    with own_tmpdir(call, ctx.environ), ctx.cards.watching(lambda: end.cancel(reason=FOREIGN_PROCESS_ON_CARD)):
        try:
            return LocalMeasurementBackend().run_test(call), False
        except subprocess.TimeoutExpired:
            return None, True
        except TestCallRefused as exc:
            raise RunnerFailure(SPEC_REJECTED, str(exc)) from exc


def _verdict_of(outcome) -> FailureClassification:
    """The backend's verdict: the failure class it read off the test's logs, else what the return code says.

    The backend classified the test (``measure.local_outcome``) and gives a failure class for every failure; an outcome
    without one succeeded, stopped or is a program error, which its return code alone decides.
    """
    if outcome.failure_class is not None and outcome.failure_reason:
        failure_class = FailureClass(getattr(outcome.failure_class, "value", outcome.failure_class))
        return FailureClassification(Disposition.FAILED, failure_class, outcome.failure_reason)
    return classify_test_failure(returncode=outcome.returncode)


# --- the result -------------------------------------------------------------------------------------------------------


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


def _check_node(ctx: _Context, before, after) -> None:
    """The node after the test against what it read as before it: GPUs that no longer answer, or new uncorrectable ECC
    errors, are a node fault and no result is signed. ``before`` and ``after`` are the ECC counts of the visible GPUs."""
    if ctx.facts is not None:
        now = hardware.read_gpu_facts(ctx.visible)
        if now is None:
            raise RunnerFailure(NODE_FAULT, "the GPUs cannot be read after the test, as they could before it")
        if len(now) < len(ctx.facts):
            raise RunnerFailure(NODE_FAULT, "fewer GPUs are visible after the test")
    if before is None or after is None:
        unread = " and ".join(when for when, counts in (("before", before), ("after", after)) if counts is None)
        ctx.notes.append(f"ECC counts could not be read {unread} the test; there is no ECC verdict")
        return
    for gpu, was in before.items():
        if after.get(gpu) and after[gpu].uncorrectable > was.uncorrectable:
            raise RunnerFailure(NODE_FAULT, f"GPU {gpu} reported new uncorrectable ECC errors")


def _write_bundle(ctx: _Context, spec: MeasurementSpec, key: Any, document: dict) -> None:
    """Write the signed result. ``document`` holds what the test left (its outcome, its files, the surface it ran, the
    sheet's hash, the timing); the sheet it answers, this runner's own facts and its notes are added here."""
    pem = signing.public_key_pem(key)
    first = ctx.facts[0] if ctx.facts else None
    statement = ctx.cards.statement()
    document.update(
        {
            "schema": RESULT_SCHEMA,
            "request_id": spec.request_id,
            "spec_fingerprint": fingerprint(spec, hyperloom_version=_version()),
            "runner": {
                "sandbox_id": ctx.environ.get("E2B_SANDBOX_ID", ""),
                "signing_key_fingerprint": signing.public_key_fingerprint(pem),
                "node_name": ctx.environ.get(NODE_NAME_ENV),
                "image_digest": spec.image.digest,
                "gpu_model": (first.card.name or None) if first else None,
                "power_cap_w": first.power_cap_w if first else None,
                "partition_mode": first.partition_mode if first else None,
                "hyperloom_version": _version(),
                "inference_suite_staging": ctx.staging.sha256(),
                "inferencex_commit": spec.tools.inferencex,
                "gpu_ids": ctx.visible,
                "rule_pack": rule_pack_identity(),
                "card_occupancy": None if statement is None else statement.to_document(),
                **({} if ctx.settings is None else {"power_settings": ctx.settings.to_document()}),
            },
        }
    )
    if ctx.notes:
        document["notes"] = manifest_notes(ctx.notes)
    manifest = encode_manifest(document)
    (ctx.out_dir / "manifest.json").write_bytes(manifest)
    (ctx.out_dir / "manifest.sig").write_text(signing.sign(manifest, key), encoding="ascii")


# --- the flow ---------------------------------------------------------------------------------------------------------


def _run_sheet(ctx: _Context, spec_path: Path, key, progress: Progress) -> None:
    raw = spec_path.read_bytes()
    ctx.phases.begin(PREFLIGHT)
    spec = _read_sheet(raw)
    facts = _preflight(ctx, spec)
    before = hardware.ecc_counts(ctx.visible)
    changed = align_platform_env(ctx.environ, spec.platform_env)
    progress.phase("preparing")
    ctx.phases.begin(ENV_REBUILD)
    points, farm = _prepare(ctx, spec)
    surface = _surface_sha256(points, spec, farm)
    _build_image_own_once()
    session = _jit_session(ctx, spec, points, farm, facts)
    arch = card_arch(spec, facts[0] if facts else None)
    linking = time.monotonic()
    with local_datasets_cache(
        ctx.environ, ctx.work, lambda: _datasets_needed(ctx, spec), ctx.notes, sheet_env=spec.process_env
    ) as tree:
        call = _call(ctx, spec, points, progress)
        if tree is not None:
            call = _less_spent(call, spec, time.monotonic() - linking)
        call = _own_directories(ctx, call, session, farm, arch)
        clear_import_notes(farm)
        ctx.cards.check(BEFORE_TEST)
        ctx.cards.enforce_guard()
        progress.phase("running")
        outcome, timed_out = _execute(ctx, call)
    if outcome is not None:
        ctx.notes.extend(outcome.notes)
    ctx.cards.enforce_guard(test_failed=timed_out or _verdict_of(outcome).disposition is not Disposition.SUCCEEDED)
    observed = ctx.cards.observation()
    if observed is not None:
        ctx.notes.append(observed)
    ctx.phases.begin(RESULT_SIGNING)
    progress.phase("collecting")
    drop_agentx_runtime(ctx.files)
    _check_node(ctx, before, hardware.ecc_counts(ctx.visible))
    write_rounds(ctx.files, outcome)
    document = _outcome_document(outcome, timed_out)
    failed = bool(document["failure_class"] or document["error_class"])
    files, fitted = signed_files(ctx.files, spec.outputs.max_total_bytes, failed=failed)
    ctx.notes.extend(fitted)
    builds = server_builds(ctx.files)
    report = None if session is None else session.report(builds)
    if report is not None:
        ctx.notes.extend(report.notes)
    timing = {"phases": manifest_document(ctx.phases.finish())}
    result = {
        "outcome": refine_imports(refine_outcome(document, session, builds), farm, ctx.files),
        "spec_sha256": spec_sha256(raw),
        "surface_sha256": surface,
        "platform_env_changed": list(changed),
        "timing": timing,
        "files": [f.to_document() for f in files],
    }
    if report is not None:
        result["jit_cache"] = report.document()
    _write_bundle(ctx, spec, key, result)


def _ended(out_dir: Path, failure: RunnerFailure) -> int:
    """Leave ``failure`` in ``status.json``; the code the runner exits with for it."""
    write_status(out_dir, state=_FAILED, error_class=failure.error_class, message=str(failure))
    return failure.exit_code


def run(
    in_dir: Path,
    out_dir: Path,
    *,
    scratch: Path,
    environ: MutableMapping[str, str] | None = None,
    spec_wait_sec: float = 600.0,
) -> int:
    """Run one test from ``in_dir/spec.json`` and leave the signed result in ``out_dir``; returns the exit code.

    ``status.json`` is the last file written, whatever the run ends as: ``succeeded`` with the run's notes once the
    result is signed (also for a test that failed), else ``failed`` with the error class of what the runner refused
    and no result. The exit code is 0 for a signed result and for a sheet that never arrived, the code of the error
    class (:data:`~hyperloom.measure.runner.service.EXIT_CODES`) for a refusal, and 1 for an error of the runner's own.
    """
    environ = os.environ if environ is None else environ
    out_dir.mkdir(parents=True, exist_ok=True)
    work = scratch / "test"
    for sub in ("farm", "attach", "pids"):
        (work / sub).mkdir(parents=True, exist_ok=True)
    try:
        guard = card_guard(environ)
    except ValueError as exc:
        return _ended(out_dir, RunnerFailure(RUNNER_START_FAILED, str(exc)))
    visible = _visible(environ)
    ctx = _Context(in_dir, out_dir, work, environ, visible, CardWatch(visible, own_sandbox_processes(environ), guard))
    ctx.phases.begin(SHEET_WAIT)
    with Progress(out_dir, files_dir=ctx.files) as progress:
        try:
            key = _load_key(environ)
            take_topology(environ)
            _prepend_base_bins(environ)
            _check_cards_free(ctx)
            progress.phase("waiting_spec")
            if not wait_for_file(in_dir / "READY", spec_wait_sec):
                raise RunnerFailure(NO_SPEC, "no instruction sheet arrived")
            _run_sheet(ctx, in_dir / "spec.json", key, progress)
        except RunnerFailure as failure:
            return _ended(out_dir, failure)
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
