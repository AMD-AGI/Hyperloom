# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The evidence of a result: what the rounds and the signed manifest of its landed bundle say, and whether a recorded
result still says the same.

The hosted executor makes an attempt's result from the readings here: the value of each round, the scores, the
warnings and the state of the compiled-code caches. Verifying a bundle again proves the recorded hashes name an
authentic bundle; it does not prove that the recorded numbers are the bundle's. A blackboard entry whose throughput was
edited and whose hashes were left alone verifies perfectly. So :func:`first_difference` has the backend verify the
bundle again from what acceptance journalled, takes the same readings from its files and compares every recorded
field with them: it names the first field that differs, or returns ``None``.
"""

from __future__ import annotations

import math
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import fields
from functools import partial
from pathlib import Path
from typing import Any

import yaml

from hyperloom.common.outside_facts import ENV_CONC
from hyperloom.contracts.measurement import (
    CARD_FOREIGN,
    CARD_UNKNOWN,
    CARD_UNOBSERVABLE,
    AccuracyValue,
    JitCacheState,
    RequestClasses,
    RoundPhase,
    RoundValue,
    TestResult,
    Validity,
)
from hyperloom.measure.agentx_requests import read_round_classes
from hyperloom.measure.bundle import RecordedBundle
from hyperloom.measure.checkpoint import read_ruling
from hyperloom.measure.hosted import HostedMeasurementBackend, Reverified
from hyperloom.measure.manifest import ResultManifest
from hyperloom.measure.profile_traces import PROFILE_DIR, is_trace_file
from hyperloom.measure.repro import REPRO_DIR, VERDICT_FILE, ReproError, read_verdict
from hyperloom.measure.socket import RoundOutcome
from hyperloom.rounds.benchmark_result import extract_benchmark_measurement
from hyperloom.rounds.round_folder import is_round_folder
from hyperloom.rulegate.power import round_power_metrics

_UTF8 = "utf-8"
#: What a result whose cards were not shown to be the test's alone is warned of, by the state its runner signed:
#: ``foreign`` is a result that was kept although a process outside the test was seen on its cards (a runner whose guard
#: observes keeps every such result, one that enforces only one with a holder first seen after a test that completed),
#: ``unknown`` one nobody could look at the cards of, in either mode, and ``unobservable`` one whose runner's view of the
#: machine refused the look and was kept (observing). The runner's reason follows each.
_CARD_WARNINGS = {
    CARD_FOREIGN: "foreign_process_on_card, a process outside the test was seen on its cards and the result kept",
    CARD_UNKNOWN: "card_occupancy_unknown, the test's cards were not shown to be free of other processes",
    CARD_UNOBSERVABLE: "card_occupancy_unobservable, the runner's view of the machine refused it a look at its cards",
}
_HASH_FIELDS = ("spec_fingerprint", "surface_sha256")
_ROUND_FIELDS = ("phase", "concurrency", "completed_requests", "failed_requests")
_ACCURACY_FIELDS = ("task", "metric", "score", "version")
_REQUEST_CLASSES_FIELDS = tuple(field.name for field in fields(RequestClasses))

# -- what a landed bundle says -------------------------------------------------------------------------------------


def concurrency_in(text: str) -> int | None:
    """The concurrency the point whose YAML is ``text`` runs at; ``None`` when it names none that is a count."""
    try:
        document = yaml.safe_load(text) or {}
        value = int(str(document["benchmark"]["envs"][ENV_CONC]))
    except (ValueError, KeyError, TypeError, yaml.YAMLError):
        return None
    return value if value >= 1 else None


def concurrencies_of(points: Iterable[Path]) -> tuple[int | None, ...]:
    """:func:`concurrency_in` of each point file, in order; ``None`` for one that cannot be read."""
    found: list[int | None] = []
    for point in points:
        try:
            found.append(concurrency_in(Path(point).read_text(encoding=_UTF8)))
        except OSError:
            found.append(None)
    return tuple(found)


def round_values(rounds: Iterable[RoundOutcome], concurrencies: tuple[int | None, ...]) -> tuple[RoundValue, ...]:
    """One value per warmup or measured round whose report is readable and valid, in round order; ``concurrencies``
    are those of the test's points, which a round's ``point`` indexes. The metric names are the report's."""
    values = []
    for item in rounds:
        if item.phase not in (RoundPhase.WARMUP, RoundPhase.MEASURE):
            continue
        concurrency = concurrencies[item.point] if item.point < len(concurrencies) else None
        value = _round_value(item.phase, Path(item.output_dir), concurrency)
        if value is not None:
            values.append(value)
    return tuple(values)


def _round_value(phase: RoundPhase, round_dir: Path, concurrency: int | None) -> RoundValue | None:
    """The value of the round that landed in ``round_dir``, its metrics the measurement's finite numbers and the two a
    power budget reads (:func:`round_power_metrics`); ``None`` when its report is missing, unreadable or invalid."""
    if not is_round_folder(round_dir):
        return None
    try:
        measurement: Mapping[str, Any] = extract_benchmark_measurement(round_dir)
    except (OSError, ValueError):
        return None
    if not measurement.get("valid_measurement"):
        return None
    completed = measurement.get("completed_requests")
    requested = measurement.get("requested_requests")
    failed = requested - completed if isinstance(requested, int) and isinstance(completed, int) else None
    metrics = {
        key: float(value)
        for key, value in measurement.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    }
    return RoundValue(
        phase,
        concurrency,
        {**metrics, **round_power_metrics(measurement)},
        completed_requests=completed if isinstance(completed, int) else None,
        failed_requests=max(0, failed) if failed is not None else None,
    )


def scores(rounds: Iterable[RoundOutcome]) -> tuple[AccuracyValue, ...]:
    """The scores of the accuracy rounds, in round order."""
    return tuple(value for r in rounds if r.phase == RoundPhase.ACCURACY for value in r.accuracy)


def card_warnings(state: str, reason: str | None) -> tuple[str, ...]:
    """The warning of a result whose runner signed the card occupancy ``state`` for ``reason``; none for cards shown to
    be the test's alone, and for an attempt that did not say."""
    warned = _CARD_WARNINGS.get(state)
    return (f"{warned}: {reason}",) if warned else ()


def nonfatal_warnings(
    rounds: Iterable[RoundOutcome], card_state: str, card_reason: str | None, notes: Iterable[str]
) -> tuple[str, ...]:
    """The warnings a succeeded result lists: those ``run_grid`` wrote for its rounds, in round order and as written,
    the one its signed card occupancy asks for, and its runner's signed ``notes``."""
    written = (warning for r in rounds for warning in r.nonfatal_warnings)
    return (*written, *card_warnings(card_state, card_reason), *notes)


def jit_cache_states(manifest: ResultManifest) -> tuple[JitCacheState, ...]:
    """The state of each kind of compiled-code cache the signed ``manifest`` states; none when it used none."""
    signed = manifest.jit_cache
    return tuple(JitCacheState(kind.kind, kind.state) for kind in signed.kinds) if signed is not None else ()


# -- whether a recorded result says the same -----------------------------------------------------------------------


def first_difference(backend: HostedMeasurementBackend, result: TestResult) -> str | None:
    """Why ``result`` does not follow from the bundle ``backend`` archived for it, or ``None`` when it does (blocking).

    The bundle is verified again from what acceptance journalled and landed in a directory of its own, its rounds,
    scores and warnings are read again, and every recorded field is compared. The request classes, the AgentX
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
    unlike = _unlike_fields(_HASH_FIELDS, result, manifest)
    if unlike or result.validity is not Validity.SUCCEEDED:
        return unlike or _measured_by_a_failure(result)
    if manifest.outcome.returncode != 0:
        return f"validity: recorded succeeded, the bundle's outcome has return code {manifest.outcome.returncode}"
    if result.profile_location:
        return _unlike_profile(result, manifest)
    if result.repro_verdict or _lists_verdict(manifest):
        return _unlike_repro(result, manifest, landed)
    return _unlike_items("rounds", result.rounds, round_values(derived.rounds, concurrencies), _unlike_round) or (
        _unlike_items(
            "accuracy", result.accuracy, scores(derived.rounds), partial(_unlike_fields, _ACCURACY_FIELDS), " scores"
        )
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
    unlike = partial(_unlike_fields, _REQUEST_CLASSES_FIELDS)
    return _unlike_items("request_classes", result.request_classes, held, unlike)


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


def _unlike_fields(names: Sequence[str], recorded: object, held: object, where: str = "") -> str | None:
    """The first of the fields ``names`` that ``recorded`` and what the bundle ``held`` give differently, named below
    ``where``."""
    for name in names:
        have, want = getattr(recorded, name), getattr(held, name)
        if have != want:
            return f"{where}{name}: recorded {have!r}, the bundle has {want!r}"
    return None


def _unlike_round(recorded: RoundValue, held: RoundValue, where: str) -> str | None:
    """The first field of a round, else its first metric in the metrics' order, that the record gives differently."""
    unlike = _unlike_fields(_ROUND_FIELDS, recorded, held, where)
    if unlike:
        return unlike
    for metric in sorted(set(recorded.metrics) | set(held.metrics)):
        have, want = recorded.metrics.get(metric), held.metrics.get(metric)
        if have != want:
            return f"{where}metrics.{metric}: recorded {have!r}, the bundle has {want!r}"
    return None


def _unlike_items(
    what: str,
    recorded: Sequence[Any],
    held: Sequence[Any],
    unlike_item: Callable[[Any, Any, str], str | None],
    counted: str = "",
) -> str | None:
    """The first difference between the ``recorded`` items of the field ``what`` and the ones the bundle ``held``: how
    many there are (``counted`` names them after the record's count), else what ``unlike_item`` names of the first
    two of one place that differ."""
    if len(recorded) != len(held):
        return f"{what}: recorded {len(recorded)}{counted}, the bundle has {len(held)}"
    for index, (have, want) in enumerate(zip(recorded, held, strict=True)):
        unlike = unlike_item(have, want, f"{what}[{index}].")
        if unlike:
            return unlike
    return None
