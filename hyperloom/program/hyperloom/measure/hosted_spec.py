# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Turn a :class:`~hyperloom.measure.socket.TestCall` into the instruction sheet a runner executes.

The sheet carries everything the runner needs and nothing it should not have: the materialised YAML, the attachments the
call ships, a whitelist of process variables (never a credential), the platform variables of this process, the
environment overlay, and the facts the application knows about the session. Each section is written by the type
:mod:`~hyperloom.measure.spec` reads it as, and the whole document is read back through the sheet's own reader, so a
sheet is built only from what a runner would accept. Anything the sheet cannot say exactly is refused with
:class:`SpecRefused`, never approximated.
"""

from __future__ import annotations

import hashlib
import io
import os
import tarfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from hyperloom_common.gpu_card import GpuCard
from hyperloom.common.benchmark_config import AGENTX_ENV, BenchmarkPoint, BenchmarkPointError
from hyperloom.common.outside_facts import ENV_TP
from hyperloom.contracts.measurement import AttachmentRef
from hyperloom.common.env_safety import filter_untrusted_env_mapping, is_allowed_variant_env_key
from hyperloom_common.credential_names import is_credential_env_name
from hyperloom.measure.attachments import placeholder_ids
from hyperloom.measure.compile import BlobError
from hyperloom.measure.declared_hardware import DeclaredHardware
from hyperloom.measure.docs import DocumentError
from hyperloom_common.jsonio import canonical_json
from hyperloom.measure.spec import (
    DEFAULT_MAX_TOTAL_BYTES,
    PLATFORM_ENV_NAMES,
    SPEC_SCHEMA,
    Attachment,
    Config,
    Environment,
    Hardware,
    ImageRef,
    MeasurementSpec,
    Meta,
    Outputs,
    Procedure,
    ToolCommits,
)
from hyperloom.measure.socket import SessionFacts, TestCall, TestMeta

__all__ = [
    "MAX_ATTACHMENT_BYTES",
    "PROCESS_ENV_WHITELIST",
    "SpecContext",
    "SpecRefused",
    "build_spec",
    "dir_entries",
    "dir_manifest_sha256",
    "gpu_count_of",
]

#: What ``outputs.result_dir`` of every sheet says. The sheet schema requires the field; a test's rounds write into
#: their run_dirs, and nothing is written to or read from the directory it names.
_SHEET_RESULT_DIR = "results"

#: Process variables of the application that a sheet passes on; every other variable stays behind.
PROCESS_ENV_WHITELIST = (
    AGENTX_ENV,
    "HYPERLOOM_AGENTIC_BACKEND",
    "HYPERLOOM_PERF_NOISE_PCT",
)
#: What a request's attachments may hold in all, as blobs, and what one directory attachment may expand to.
_MIB = 1024 * 1024
MAX_ATTACHMENT_BYTES = 64 * _MIB
_HASH_CHUNK_BYTES = _MIB
_POINT_UNREADABLE = "point_unreadable"


class SpecRefused(ValueError):
    """The call cannot be turned into a sheet that says exactly what it asks for; ``reason`` is a short stable name."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail


@dataclass(frozen=True)
class SpecContext:
    """What the application knows about the session that a single call does not carry.

    ``blobs`` is the session's content-addressed blob store (``put``/``get``); attachments are read from it. A runner
    holds its cards to ``card`` and to ``declared``, what the session says they run at. ``platform_env`` and
    ``process_environ`` stand in for this process's environment when given.
    """

    image_ref: str
    image_digest: str
    gpu_type: str
    blobs: Any
    card: GpuCard | None = None
    model_dir: Path | None = None
    max_total_bytes: int | None = None
    platform_env: Mapping[str, str] | None = None
    process_environ: Mapping[str, str] | None = None
    blob_root: str = ""
    declared: DeclaredHardware = DeclaredHardware()


def _read_points(paths: tuple[Path, ...]) -> tuple[list[str], BenchmarkPoint]:
    """The YAML text of each point, every one a mapping, and the first point as its rounds read it."""
    texts, documents = [], []
    for path in paths:
        text = Path(path).read_text(encoding="utf-8")
        try:
            document = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise SpecRefused(_POINT_UNREADABLE, f"{path.name}: not valid YAML ({type(exc).__name__})") from None
        if not isinstance(document, dict):
            raise SpecRefused(_POINT_UNREADABLE, f"{path.name}: the top level is not a mapping")
        texts.append(text)
        documents.append(document)
    try:
        return texts, BenchmarkPoint.from_document(documents[0], source=Path(paths[0]).name)
    except BenchmarkPointError as exc:
        raise SpecRefused(_POINT_UNREADABLE, str(exc)) from None


def gpu_count_of(point: BenchmarkPoint) -> int:
    """The tensor-parallel size of a materialised point, which is how many cards its runner needs."""
    raw = point.envs.get(ENV_TP, 1)
    try:
        count = int(str(raw).strip() or 1)
    except ValueError:
        raise SpecRefused(_POINT_UNREADABLE, f"TP={raw!r} is not an integer") from None
    if count < 1:
        raise SpecRefused(_POINT_UNREADABLE, f"TP={raw!r} asks for no GPU")
    return count


def _process_env(call: TestCall, ctx: SpecContext) -> dict[str, str]:
    """The whitelisted variables of this process, under the overrides the call sets; an override that is not a variant
    variable, or that names a credential, is refused."""
    source = os.environ if ctx.process_environ is None else ctx.process_environ
    env = {name: source[name] for name in PROCESS_ENV_WHITELIST if name in source}
    allowed, dropped = filter_untrusted_env_mapping(call.env_overrides, allow_predicate=is_allowed_variant_env_key)
    secret = sorted(name for name in allowed if is_credential_env_name(name))
    if dropped or secret:
        raise SpecRefused("env_override_refused", f"env_overrides may not set {sorted(dropped) + secret}")
    env.update(allowed)
    return env


def dir_manifest_sha256(entries: list[tuple[str, int, str]]) -> str:
    """The hash of a directory attachment's file list: sorted ``(relative path, size, sha256)`` triples as canonical JSON."""
    return hashlib.sha256(canonical_json([list(entry) for entry in sorted(entries)]).encode()).hexdigest()


def _member_sha256(tar: tarfile.TarFile, member: tarfile.TarInfo) -> str:
    digest = hashlib.sha256()
    source = tar.extractfile(member)
    while source is not None and (chunk := source.read(_HASH_CHUNK_BYTES)):
        digest.update(chunk)
    return digest.hexdigest()


def dir_entries(ref: AttachmentRef, data: bytes) -> list[tuple[str, int, str]]:
    """``(path, size, sha256)`` of each file of a directory attachment, hashed in chunks; what a request's archive
    expands to is bounded here, before the sheet is built or the attachment stored."""
    try:
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:
            members = [m for m in tar.getmembers() if m.isfile()]
            if sum(m.size for m in members) > MAX_ATTACHMENT_BYTES:
                raise SpecRefused(
                    "attachment_too_large", f"attachment {ref.id} expands past {MAX_ATTACHMENT_BYTES} bytes"
                )
            return [(m.name, m.size, _member_sha256(tar, m)) for m in members]
    except tarfile.TarError as exc:
        raise SpecRefused(
            "attachment_unreadable", f"attachment {ref.id}: not a tar archive ({type(exc).__name__})"
        ) from None


def _attachment(ref: AttachmentRef, ctx: SpecContext) -> Attachment:
    """``ref`` as the sheet names it: by its blob, and by its own hash or, for a directory, that of its file list."""
    manifest = dir_manifest_sha256(dir_entries(ref, ctx.blobs.get(ref.sha256))) if ref.kind == "dir" else ref.sha256
    return Attachment(ref.id, ref.kind, f"sha256:{ref.sha256}", manifest)


def _attachments(call: TestCall, ctx: SpecContext) -> dict[str, Attachment]:
    """The attachments the sheet ships, by id: the environment's, then the request's (a repro case).

    Everything the request ships is uploaded to the sandbox and unpacked there, so a blob the store does not hold is
    refused, not sent, and so is a request whose attachments together pass the cap, or one with the id of an
    environment attachment.
    """
    compiled = () if call.environment is None else call.environment.attachments
    shipped = {ref.id: _attachment(ref, ctx) for ref in compiled}
    total = 0
    for ref in call.attachments:
        try:
            total += len(ctx.blobs.get(ref.sha256))
        except (BlobError, KeyError, OSError) as exc:
            raise SpecRefused("attachment_missing", f"attachment {ref.id}: {exc}") from None
        if total > MAX_ATTACHMENT_BYTES:
            raise SpecRefused("attachment_too_large", f"attachment {ref.id}: the request's attachments pass the cap")
    requested = {ref.id: _attachment(ref, ctx) for ref in call.attachments}
    if shipped.keys() & requested.keys():
        raise SpecRefused("attachment_id_taken", "a request attachment has the id of an environment attachment")
    return {**shipped, **requested}


def _meta(meta: TestMeta) -> Meta:
    """The scheduling fields the call carries, a test that names none an exploration of no branch and no commit."""
    return Meta(
        purpose=meta.purpose or "explore",
        branch_id=meta.branch_id or "none",
        parent_commit=meta.parent_commit or "none",
        priority=meta.priority,
        retest_of=meta.retest_of,
    )


def _tools(facts: SessionFacts) -> ToolCommits:
    """The application's staging, which the runner compares with its own, and the InferenceX commit the carried base's
    client, or else the staging, is pinned at."""
    if facts.staging is None:
        raise SpecRefused("tools_unknown", "the test carries no inference_suite staging")
    if facts.base_launch is None:
        raise SpecRefused("base_launch_missing", f"a {SPEC_SCHEMA} sheet carries the session's frozen base launch")
    client = facts.base_launch.client
    return ToolCommits(facts.staging.inferencex if client is None else client.commit, facts.staging)


def _procedure(call: TestCall, facts: SessionFacts, first: BenchmarkPoint, deadline_unix: float) -> Procedure:
    """How the test runs: a point measured once is not warmed up, and any other once unless the call says otherwise."""
    warmup = 1 if call.rounds.warmup_rounds is None else int(call.rounds.warmup_rounds)
    return Procedure(
        prep=call.prep,
        warmup_rounds=0 if first.measured_once else warmup,
        measure_rounds=int(call.rounds.measure_rounds),
        accuracy=bool(call.accuracy),
        timeout_sec=float(call.timeout_sec),
        silence_timeout_sec=float(call.silence_timeout_sec or call.timeout_sec),
        deadline_unix=float(deadline_unix),
        base_launch=facts.base_launch,
        server_pins=facts.server_pins,
        checkpoint=call.checkpoint,
        boot_budget_sec=None if call.boot_budget_sec is None else float(call.boot_budget_sec),
    )


def build_spec(call: TestCall, *, request_id: str, ctx: SpecContext, deadline_unix: float) -> MeasurementSpec:
    """The sheet for ``call`` (one YAML per point); any way it could differ from what was asked is a :class:`SpecRefused`.

    Raises:
        SpecRefused: No point, an attachment the store does not hold or that is too large, an unreadable point, a
            placeholder with no attachment, an environment override that is not allowed, a missing staging, no frozen
            base launch, or a document the sheet schema refuses (a base launch over its size cap or holding a
            credential in the clear among them).
    """
    if not call.points:
        raise SpecRefused("no_points", "a test needs at least one measurement point")
    attachments = _attachments(call, ctx)
    configs, first = _read_points(call.points)
    unknown = sorted({p for text in configs for p in placeholder_ids(text)} - set(attachments))
    if unknown:
        raise SpecRefused("placeholder_unknown", f"the YAML names attachments {unknown} that nothing provides")
    facts = call.session_facts or SessionFacts()
    platform = os.environ if ctx.platform_env is None else ctx.platform_env
    environment = Environment(blob_root=ctx.blob_root or "/") if call.environment is None else call.environment
    sheet = {
        "schema": SPEC_SCHEMA,
        "request_id": request_id,
        "kind": call.kind,
        "meta": _meta(call.meta).to_document(),
        "hardware": Hardware(ctx.gpu_type, gpu_count_of(first), ctx.card, ctx.declared).to_document(),
        "image": ImageRef(ctx.image_ref, ctx.image_digest).to_document(),
        "config": [Config.of(text).to_document() for text in configs],
        "attachments": [attachment.to_document() for attachment in attachments.values()],
        "process_env": _process_env(call, ctx),
        "platform_env": {name: platform[name] for name in PLATFORM_ENV_NAMES if name in platform},
        "unset_envs": list(dict.fromkeys(call.unset_envs)),
        "tools": _tools(facts).to_document(),
        "environment": environment.to_document(),
        "procedure": _procedure(call, facts, first, deadline_unix).to_document(),
        "outputs": Outputs(_SHEET_RESULT_DIR, ctx.max_total_bytes or DEFAULT_MAX_TOTAL_BYTES).to_document(),
    }
    try:
        return MeasurementSpec.from_document(sheet)
    except DocumentError as exc:
        raise SpecRefused("sheet_invalid", str(exc)) from None
