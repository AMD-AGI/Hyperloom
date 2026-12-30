# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What the rounds and the signed manifest of a landed bundle say of a test: the value of each round, the scores, the
warnings and the state of the compiled-code caches.

The hosted executor reads them when it turns an attempt into its result, and the re-verification of a recorded result
(:mod:`~hyperloom.toolbox.reverify`) reads them again from the archived bundle, so a record is compared with exactly
what a result is made from.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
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
    RoundPhase,
    RoundValue,
)
from hyperloom.measure.manifest import ResultManifest
from hyperloom.measure.socket import RoundOutcome
from hyperloom.rounds.benchmark_result import extract_benchmark_measurement
from hyperloom.rounds.round_folder import is_round_folder
from hyperloom.rulegate.power import round_power_metrics

__all__ = [
    "card_warnings",
    "concurrencies_of",
    "concurrency_in",
    "jit_cache_states",
    "nonfatal_warnings",
    "round_values",
    "scores",
]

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
