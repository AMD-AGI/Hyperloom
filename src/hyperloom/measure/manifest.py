# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The signed result manifest (``MeasurementResult`` v2) a runner writes to ``/out/manifest.json``.

The runner states the inference_suite staging it ran (``runner.inference_suite_staging``, the sha256 of the staging's
normalised manifest, which is the sheet's).

The manifest is read only after its signature has been verified over the raw bytes (see
:func:`hyperloom.measure.bundle.verify_bundle`); parsing here is strict all the same, because a manifest that is signed
but incoherent is a runner defect that must stop the line rather than reach the record book.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from hyperloom.contracts.measurement import (
    CARD_CLEAN,
    CARD_OCCUPANCY_STATES,
    MAX_PHASE_SECONDS,
    MeasurementError,
    PhaseTiming,
)
from hyperloom.measure.jit_kinds import STATES as JIT_STATES
from hyperloom.measure.docs import (
    PREFIXED_SHA256_RE,
    SHA256_RE,
    DocumentError,
    Reader,
    canonical_json,
    parse_json_object,
    relative_path,
)

RESULT_SCHEMA = "hyperloom.measurement-result/v2"
FAILURE_CLASSES = ("infra", "unclear", "candidate")
#: Names the bundle itself owns; a manifest never lists them as result files.
RESERVED_NAMES = ("manifest.json", "manifest.sig")
_FINGERPRINT_RE = re.compile(r"[0-9a-f]{16}")
#: How many of the runner's notes a manifest carries, and how long each may be.
MAX_NOTES, MAX_NOTE_CHARS = 64, 2000
#: Keys an older runner wrote that nothing reads: a manifest that carries them still loads, and they are passed over.
_RETIRED_RUNNER_KEYS = ("ecc_delta",)
_RETIRED_TIMING_KEYS = (
    "runner_started_unix",
    "spec_received_unix",
    "server_ready_unix",
    "finished_unix",
    "jit_compile_sec",
    "model_load_sec",
)


@dataclass(frozen=True)
class RulePackFacts:
    """The rule pack the runner read (``hyperloom.common.outside_facts.rule_pack.rule_pack_identity``): its own version
    and the digest of its bytes."""

    version: str
    digest: str

    @classmethod
    def parse(cls, value: Any, path: str) -> "RulePackFacts":
        r = Reader(value, path)
        facts = cls(r.text("version") or "", r.text("digest", pattern=PREFIXED_SHA256_RE) or "")
        r.done()
        return facts


@dataclass(frozen=True)
class CardOccupancyFacts:
    """What the runner says of who else used its cards: ``clean``, ``foreign`` with the process it saw (the guard observed
    it, or, enforcing, first saw it after a test that completed) or ``unknown`` with the reason it could not look, how many looks read the list, and ``method``, how a
    look told a holder from the test's own (``None`` when the runner states none)."""

    state: str
    reason: str | None
    checks: int
    method: str | None = None

    @classmethod
    def parse(cls, value: Any, path: str) -> "CardOccupancyFacts":
        r = Reader(value, path)
        state = r.choice("state", CARD_OCCUPANCY_STATES) or ""
        reason = r.text("reason", optional=True)
        facts = cls(state, reason, r.integer("checks", minimum=0) or 0, r.text("method", optional=True))
        r.done()
        if (state != CARD_CLEAN) != (reason is not None):
            raise DocumentError(f"{path}: a card occupancy that is not clean states why, and a clean one has no reason")
        return facts


@dataclass(frozen=True)
class RunnerFacts:
    """What the runner states about itself. ``card_occupancy`` is absent from a manifest a runner without a card
    signed."""

    sandbox_id: str
    signing_key_fingerprint: str
    node_name: str | None
    image_digest: str | None
    gpu_model: str | None
    power_cap_w: float | None
    partition_mode: str | None
    hyperloom_version: str
    inference_suite_staging: str
    inferencex_commit: str
    gpu_ids: tuple[int, ...]
    rule_pack: RulePackFacts
    card_occupancy: CardOccupancyFacts | None = None

    @classmethod
    def parse(cls, value: Any, path: str) -> "RunnerFacts":
        r = Reader(value, path)
        _pass_over(r, _RETIRED_RUNNER_KEYS)
        occupancy = r.optional("card_occupancy")
        facts = cls(
            sandbox_id=r.text("sandbox_id") or "",
            signing_key_fingerprint=r.text("signing_key_fingerprint", pattern=PREFIXED_SHA256_RE) or "",
            node_name=r.text("node_name", optional=True),
            image_digest=r.text("image_digest", optional=True),
            gpu_model=r.text("gpu_model", optional=True),
            power_cap_w=r.number("power_cap_w", minimum=0, optional=True),
            partition_mode=r.text("partition_mode", optional=True),
            hyperloom_version=r.text("hyperloom_version") or "",
            inference_suite_staging=r.text("inference_suite_staging", pattern=SHA256_RE) or "",
            inferencex_commit=r.text("inferencex_commit") or "",
            gpu_ids=r.sequence("gpu_ids", _gpu_id),
            rule_pack=r.section("rule_pack", RulePackFacts.parse),
            card_occupancy=None if occupancy is None else CardOccupancyFacts.parse(occupancy, r.at("card_occupancy")),
        )
        r.done()
        return facts


def _gpu_id(value: Any, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise DocumentError(f"{path}: expected a non-negative integer")
    return value


@dataclass(frozen=True)
class Outcome:
    returncode: int
    timed_out: bool
    error_class: str | None
    failure_class: str | None
    failure_reason: str | None
    stdout_tail: str
    stderr_tail: str

    @classmethod
    def parse(cls, value: Any, path: str) -> "Outcome":
        r = Reader(value, path)
        outcome = cls(
            returncode=r.integer("returncode") or 0,
            timed_out=r.boolean("timed_out"),
            error_class=r.text("error_class", optional=True),
            failure_class=r.choice("failure_class", FAILURE_CLASSES, optional=True),
            failure_reason=r.text("failure_reason", optional=True),
            stdout_tail=r.string("stdout_tail"),
            stderr_tail=r.string("stderr_tail"),
        )
        r.done()
        failed = outcome.returncode != 0 or outcome.timed_out
        if failed and outcome.failure_class is None and outcome.error_class is None:
            raise DocumentError(f"{path}: a failed test carries a failure class")
        if not failed and (outcome.failure_class is not None or outcome.error_class is not None):
            raise DocumentError(f"{path}: a passing test carries no failure class")
        if (outcome.failure_class is None) != (outcome.failure_reason is None):
            raise DocumentError(f"{path}.failure_reason: set exactly when failure_class is set")
        return outcome


#: How many phases a manifest may state: a test of a sweep has a few dozen.
MAX_PHASES = 4096


def _phase(value: Any, path: str) -> PhaseTiming:
    r = Reader(value, path)
    started, seconds = r.number("started_unix", minimum=0) or 0.0, r.number("seconds", minimum=0) or 0.0
    name, point = r.text("name") or "", r.integer("point", minimum=0, optional=True)
    r.done()
    try:
        return PhaseTiming(name, started, seconds, point=point)
    except MeasurementError as exc:
        raise DocumentError(f"{path}: {exc}") from None


def _phases(value: Any, path: str) -> tuple[PhaseTiming, ...]:
    """The runner's phases, lengths on its own clock."""
    if not isinstance(value, list):
        raise DocumentError(f"{path}: expected an array")
    if len(value) > MAX_PHASES:
        raise DocumentError(f"{path}: more than {MAX_PHASES} phases")
    phases = tuple(_phase(item, f"{path}[{index}]") for index, item in enumerate(value))
    if sum(phase.seconds for phase in phases) > MAX_PHASE_SECONDS:
        raise DocumentError(f"{path}: the phases add up to more than a year")
    return phases


@dataclass(frozen=True)
class Timing:
    """The phases of the test, each on the runner's own clock."""

    phases: tuple[PhaseTiming, ...]

    @classmethod
    def parse(cls, value: Any, path: str) -> "Timing":
        r = Reader(value, path)
        _pass_over(r, _RETIRED_TIMING_KEYS)
        timing = cls(phases=_phases(r.raw("phases"), r.at("phases")))
        r.done()
        return timing


def _pass_over(reader: Reader, keys: Sequence[str]) -> None:
    """Accept ``keys`` an older runner wrote without reading their values."""
    for key in keys:
        reader.optional(key)


@dataclass(frozen=True)
class JitContribution:
    """What a test staged for the shared cache of a kind: the hash of the snapshot list it extends and what was new."""

    sha256: str
    files: int
    bytes: int

    @classmethod
    def parse(cls, value: Any, path: str) -> "JitContribution":
        r = Reader(value, path)
        gave = cls(
            r.text("sha256", pattern=SHA256_RE) or "",
            r.integer("files", minimum=0) or 0,
            r.integer("bytes", minimum=0) or 0,
        )
        r.done()
        return gave

    def to_document(self) -> dict[str, Any]:
        return {"sha256": self.sha256, "files": self.files, "bytes": self.bytes}


@dataclass(frozen=True)
class JitKindFacts:
    """How one kind of compiled-code cache went in a test: its key, the state it was found in and what it gave."""

    kind: str
    key: str | None
    state: str
    seed_files: int = 0
    seed_bytes: int = 0
    seed_snapshot: str | None = None
    contribution: JitContribution | None = None

    @classmethod
    def parse(cls, value: Any, path: str) -> "JitKindFacts":
        r = Reader(value, path)
        contribution = r.optional("contribution")
        facts = cls(
            kind=r.text("kind") or "",
            key=r.text("key", pattern=SHA256_RE, optional=True),
            state=r.choice("state", JIT_STATES) or "",
            seed_files=r.integer("seed_files", minimum=0) or 0,
            seed_bytes=r.integer("seed_bytes", minimum=0) or 0,
            seed_snapshot=r.text("seed_snapshot", pattern=SHA256_RE, optional=True),
            contribution=None if contribution is None else JitContribution.parse(contribution, r.at("contribution")),
        )
        r.done()
        return facts

    def to_document(self) -> dict[str, Any]:
        gave = self.contribution
        return {
            "kind": self.kind,
            "key": self.key,
            "state": self.state,
            "seed_files": self.seed_files,
            "seed_bytes": self.seed_bytes,
            "seed_snapshot": self.seed_snapshot,
            "contribution": None if gave is None else gave.to_document(),
        }


@dataclass(frozen=True)
class JitCacheFacts:
    """What the runner signs of the shared compiled-code cache: each kind, how many modules aiter built while the server
    ran (``builds_seen`` is zero when everything it needed was found built), and the seconds spent compiling
    (``jit_compile_sec``: aiter's builds and the monokernel plugin's FlyDSL build)."""

    kinds: tuple[JitKindFacts, ...]
    builds_seen: int
    jit_compile_sec: float

    @classmethod
    def parse(cls, value: Any, path: str) -> "JitCacheFacts":
        r = Reader(value, path)
        facts = cls(
            kinds=r.sequence("kinds", JitKindFacts.parse),
            builds_seen=r.integer("builds_seen", minimum=0) or 0,
            jit_compile_sec=r.number("jit_compile_sec", minimum=0) or 0.0,
        )
        r.done()
        names = [kind.kind for kind in facts.kinds]
        if len(set(names)) != len(names):
            raise DocumentError(f"{path}.kinds: a kind appears twice")
        return facts


@dataclass(frozen=True)
class ManifestFile:
    path: str
    size: int
    sha256: str

    @classmethod
    def parse(cls, value: Any, path: str) -> "ManifestFile":
        r = Reader(value, path)
        entry = cls(
            path=relative_path(r.raw("path"), r.at("path")),
            size=r.integer("size", minimum=0) or 0,
            sha256=r.text("sha256", pattern=SHA256_RE) or "",
        )
        r.done()
        if entry.path in RESERVED_NAMES:
            raise DocumentError(f"{path}.path: {entry.path} belongs to the bundle, not to the result files")
        return entry

    def to_document(self) -> dict[str, Any]:
        return {"path": self.path, "size": self.size, "sha256": self.sha256}


@dataclass(frozen=True)
class ResultManifest:
    request_id: str
    spec_fingerprint: str
    spec_sha256: str
    surface_sha256: str | None
    runner: RunnerFacts
    outcome: Outcome
    platform_env_changed: tuple[str, ...]
    timing: Timing
    files: tuple[ManifestFile, ...]
    jit_cache: JitCacheFacts | None = None
    #: What the runner noted of the test that the rest of the result does not say (a check it could not make, a CPU build
    #: of aiter's modules it used or why not), in its order; absent from a manifest when there is none.
    notes: tuple[str, ...] = ()

    @classmethod
    def from_document(cls, document: Any) -> "ResultManifest":
        r = Reader(document, "manifest")
        if r.text("schema") != RESULT_SCHEMA:
            raise DocumentError(f"manifest.schema: expected {RESULT_SCHEMA}")
        manifest = cls(
            request_id=r.text("request_id") or "",
            spec_fingerprint=r.text("spec_fingerprint", pattern=_FINGERPRINT_RE) or "",
            spec_sha256=r.text("spec_sha256", pattern=SHA256_RE) or "",
            surface_sha256=r.text("surface_sha256", pattern=SHA256_RE, optional=True),
            runner=r.section("runner", RunnerFacts.parse),
            outcome=r.section("outcome", Outcome.parse),
            platform_env_changed=r.sequence("platform_env_changed", _name),
            timing=r.section("timing", Timing.parse),
            files=r.sequence("files", ManifestFile.parse),
            jit_cache=_optional(r, "jit_cache", JitCacheFacts.parse),
            notes=_optional(r, "notes", _notes) or (),
        )
        r.done()
        paths = [entry.path for entry in manifest.files]
        if len(set(paths)) != len(paths):
            raise DocumentError("manifest.files: a path appears twice")
        _refuse_file_under_file(paths)
        return manifest

    @classmethod
    def from_bytes(cls, raw: bytes) -> "ResultManifest":
        return cls.from_document(parse_json_object(raw, what="manifest"))

    def total_size(self) -> int:
        return sum(entry.size for entry in self.files)


def _optional(reader: Reader, key: str, parse: Any) -> Any:
    value = reader.optional(key)
    return None if value is None else parse(value, reader.at(key))


def manifest_notes(notes: Sequence[str]) -> list[str]:
    """The runner's notes as its manifest carries them: the first :data:`MAX_NOTES`, each cut to :data:`MAX_NOTE_CHARS`."""
    return [note[:MAX_NOTE_CHARS] for note in notes[:MAX_NOTES] if note]


def _notes(value: Any, path: str) -> tuple[str, ...]:
    if not isinstance(value, list) or len(value) > MAX_NOTES:
        raise DocumentError(f"{path}: expected an array of at most {MAX_NOTES} notes")
    notes = tuple(_name(item, f"{path}[{index}]") for index, item in enumerate(value))
    if any(len(note) > MAX_NOTE_CHARS for note in notes):
        raise DocumentError(f"{path}: a note is longer than {MAX_NOTE_CHARS} characters")
    return notes


def _name(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value:
        raise DocumentError(f"{path}: expected a non-empty string")
    return value


def _refuse_file_under_file(paths: list[str]) -> None:
    """``a`` and ``a/b`` cannot both be files: the second could never be written next to the first."""
    listed = set(paths)
    for path in paths:
        parts = path.split("/")
        for end in range(1, len(parts)):
            if "/".join(parts[:end]) in listed:
                raise DocumentError(f"manifest.files: {path} lies under another listed file")


def manifest_sha256(raw: bytes) -> str:
    """The identity of a result: the hash of the manifest's raw bytes, which the signature covers."""
    return hashlib.sha256(raw).hexdigest()


def encode_manifest(document: dict[str, Any]) -> bytes:
    """The bytes a runner writes for ``manifest.json``; canonical, so the same result always signs the same bytes."""
    return canonical_json(document).encode("utf-8")
