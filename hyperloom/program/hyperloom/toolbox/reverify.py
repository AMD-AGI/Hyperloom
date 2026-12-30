# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Whether a recorded result still follows from its archived bundle.

Verifying a bundle proves the recorded hashes name an authentic bundle; it does not prove that the recorded numbers are
the bundle's. A blackboard entry whose throughput was edited and whose hashes were left alone verifies perfectly. So
:func:`first_difference` has the backend verify the bundle again from what acceptance journalled, derives from its files
what a result is made from (:mod:`~hyperloom.toolbox.landed_values`) and compares every recorded field with it: it
names the first field that differs, or returns ``None``.
"""

from __future__ import annotations

import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import fields
from pathlib import Path

from hyperloom.contracts.measurement import RequestClasses, RoundValue, TestResult, Validity
from hyperloom.measure.agentx_requests import read_round_classes
from hyperloom.measure.bundle import RecordedBundle
from hyperloom.measure.checkpoint import read_ruling
from hyperloom.measure.hosted import HostedMeasurementBackend, Reverified
from hyperloom.measure.manifest import ResultManifest
from hyperloom.measure.profile_traces import PROFILE_DIR, is_trace_file
from hyperloom.measure.repro import REPRO_DIR, VERDICT_FILE, ReproError, read_verdict
from hyperloom.toolbox.landed_values import (
    concurrency_in,
    jit_cache_states,
    nonfatal_warnings,
    round_values,
    scores,
)

__all__ = ["first_difference"]

_HASH_FIELDS = ("spec_fingerprint", "surface_sha256")
_ROUND_FIELDS = ("phase", "concurrency", "completed_requests", "failed_requests")
_ACCURACY_FIELDS = ("task", "metric", "score", "version")
_REQUEST_CLASSES_FIELDS = tuple(field.name for field in fields(RequestClasses))


def first_difference(backend: HostedMeasurementBackend, result: TestResult) -> str | None:
    """Why ``result`` does not follow from the bundle ``backend`` archived for it, or ``None`` when it does (blocking).

    The bundle is verified again from what acceptance journalled and landed in a directory of its own, its rounds,
    scores and warnings are derived again, and every recorded field is compared. The request classes, the AgentX
    checkpoint's ruling and the compiled-code cache states are compared only in a record that holds them: one that
    holds none, as every one written before they existed, makes no claim. Raises what the backend raises for a bundle
    that does not verify.
    """
    if not result.manifest_sha256 or not result.signing_key_fingerprint:
        return "manifest_sha256: the record names no bundle"
    recorded = RecordedBundle(result.manifest_sha256, result.signing_key_fingerprint)
    with tempfile.TemporaryDirectory(prefix="reverify-") as scratch:
        landed = Path(scratch) / "bundle"
        derived = backend.reverify(result.request_id, recorded, landed)
        concurrencies = tuple(concurrency_in(text) for text in derived.point_yaml)
        return (
            _unlike_values(result, derived, landed, concurrencies)
            or _unlike_warnings(result, derived)
            or _unlike_classes(result, derived, landed, concurrencies)
            or _unlike_checkpoint(result, landed)
            or _unlike_jit_cache(result, derived.manifest)
        )


def _unlike_values(
    result: TestResult, derived: Reverified, landed: Path, concurrencies: tuple[int | None, ...]
) -> str | None:
    """The first hash, round or score of ``result`` that the verified bundle does not support."""
    manifest = derived.manifest
    unlike = _unlike_fields(result, manifest, _HASH_FIELDS)
    if unlike or result.validity is not Validity.SUCCEEDED:
        return unlike or _measured_by_a_failure(result)
    if manifest.outcome.returncode != 0:
        return f"validity: recorded succeeded, the bundle's outcome has return code {manifest.outcome.returncode}"
    if result.profile_location:
        return _unlike_profile(result, manifest)
    if result.repro_verdict or _lists_verdict(manifest):
        return _unlike_repro(result, manifest, landed)
    return _unlike_rounds(result.rounds, round_values(derived.rounds, concurrencies)) or _unlike_items(
        "accuracy", result.accuracy, scores(derived.rounds), _ACCURACY_FIELDS, " scores"
    )


def _measured_by_a_failure(result: TestResult) -> str | None:
    """A result that is not a success holds no measured value; one that does was not made by the runner."""
    if result.rounds:
        return "rounds: a result that did not succeed records measured rounds"
    return "accuracy: a result that did not succeed records scores" if result.accuracy else None


def _unlike_profile(result: TestResult, manifest: ResultManifest) -> str | None:
    """A profile result holds no measured value and names the traces the signed manifest lists."""
    if result.rounds or result.accuracy:
        return "rounds: a profile result records no measured value"
    expected = f"{result.output_dir}/{PROFILE_DIR}"
    if result.profile_location != expected:
        return f"profile_location: recorded {result.profile_location!r}, the bundle's traces are at {expected!r}"
    if not any(f.path.startswith(f"{PROFILE_DIR}/") and is_trace_file(f.path) for f in manifest.files):
        return "profile_location: the bundle lists no trace file"
    return None


def _lists_verdict(manifest: ResultManifest) -> bool:
    return any(f.path == f"{REPRO_DIR}/{VERDICT_FILE}" for f in manifest.files)


def _unlike_repro(result: TestResult, manifest: ResultManifest, landed: Path) -> str | None:
    """A repro result holds no measured value and says what the signed verdict file says, no more and no less."""
    if result.rounds or result.accuracy:
        return "rounds: a repro result records no measured value"
    if not _lists_verdict(manifest):
        return "repro_verdict: the bundle lists no verdict file"
    try:
        signed = read_verdict(landed)
    except ReproError as exc:
        return f"repro_verdict: {exc}"
    if result.repro_verdict != signed:
        return f"repro_verdict: recorded {result.repro_verdict!r}, the bundle says {signed!r}"
    return None


def _unlike_warnings(result: TestResult, derived: Reverified) -> str | None:
    """The warning list of ``result`` when it is not the bundle's, as the field's name and both: a result that did not
    succeed records none, any other the list a result is made with, whatever kind of test it was."""
    held: tuple[str, ...] = ()
    if result.validity is Validity.SUCCEEDED:
        occupancy = derived.manifest.runner.card_occupancy
        state, reason = (occupancy.state, occupancy.reason) if occupancy else ("", None)
        held = nonfatal_warnings(derived.rounds, state, reason, derived.manifest.notes)
    if result.nonfatal_warnings != held:
        return f"nonfatal_warnings: recorded {list(result.nonfatal_warnings)!r}, the bundle has {list(held)!r}"
    return None


def _unlike_classes(
    result: TestResult, derived: Reverified, landed: Path, concurrencies: tuple[int | None, ...]
) -> str | None:
    """The first field of the request classes ``result`` records that the bundle's per-request exports do not support."""
    if not result.request_classes:
        return None
    held = read_round_classes(derived.rounds, landed, concurrencies)
    return _unlike_items("request_classes", result.request_classes, held, _REQUEST_CLASSES_FIELDS)


def _unlike_checkpoint(result: TestResult, landed: Path) -> str | None:
    """Why the AgentX checkpoint ruling ``result`` records is not the one the verified bundle holds."""
    recorded = result.agentx_checkpoint
    if recorded is None:
        return None
    held = read_ruling(landed)
    return None if held == recorded else f"agentx_checkpoint: recorded {recorded}, the bundle holds {held}"


def _unlike_jit_cache(result: TestResult, manifest: ResultManifest) -> str | None:
    """Why the compiled-code cache states ``result`` records are not the ones the verified bundle signs."""
    if not result.jit_cache:
        return None
    held = jit_cache_states(manifest)
    return None if held == result.jit_cache else f"jit_cache: recorded {result.jit_cache}, the bundle signs {held}"


def _unlike_fields(recorded: object, held: object, names: Sequence[str], where: str = "") -> str | None:
    """The first of the fields ``names`` that ``recorded`` and what the bundle ``held`` give differently, named below
    ``where``."""
    for name in names:
        have, want = getattr(recorded, name), getattr(held, name)
        if have != want:
            return f"{where}{name}: recorded {have!r}, the bundle has {want!r}"
    return None


def _unlike_items(
    what: str, recorded: Sequence[object], held: Sequence[object], names: Sequence[str], counted: str = ""
) -> str | None:
    """The first difference between the ``recorded`` items of the field ``what`` and the ones the bundle ``held``: how
    many there are (``counted`` names them after the record's count), else the first field of ``names`` in which two
    of the same place differ."""
    if len(recorded) != len(held):
        return f"{what}: recorded {len(recorded)}{counted}, the bundle has {len(held)}"
    for index, (have, want) in enumerate(zip(recorded, held, strict=True)):
        unlike = _unlike_fields(have, want, names, f"{what}[{index}].")
        if unlike:
            return unlike
    return None


def _unlike_rounds(recorded: Sequence[RoundValue], held: Sequence[RoundValue]) -> str | None:
    """The first round whose recorded value is not the bundle's: a field of it, else a metric, in the metrics' order."""
    if len(recorded) != len(held):
        return f"rounds: recorded {len(recorded)}, the bundle has {len(held)}"
    for index, (have, want) in enumerate(zip(recorded, held, strict=True)):
        where = f"rounds[{index}]."
        unlike = _unlike_fields(have, want, _ROUND_FIELDS, where) or _unlike_metrics(have.metrics, want.metrics, where)
        if unlike:
            return unlike
    return None


def _unlike_metrics(recorded: Mapping[str, float], held: Mapping[str, float], where: str) -> str | None:
    for metric in sorted(set(recorded) | set(held)):
        have, want = recorded.get(metric), held.get(metric)
        if have != want:
            return f"{where}metrics.{metric}: recorded {have!r}, the bundle has {want!r}"
    return None
