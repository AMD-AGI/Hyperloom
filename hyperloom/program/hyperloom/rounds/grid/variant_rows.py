# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The records a grid variant's rounds pass between stages, and the rows a variant's ending is recorded as."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, NamedTuple, NoReturn

from hyperloom_common.secret_values import redact_secret_values

from ..benchmark_result import served_complete_protocol
from .grid_base import GridVariant, SuiteRoundExit, VariantResult

log = logging.getLogger(__name__)


class _VariantAborted(Exception):
    """A variant ended before its result was assembled, carrying what the grid records for it."""

    def __init__(self, result: VariantResult) -> None:
        super().__init__(result.error_class)
        self.result = result


class _VariantSlot(NamedTuple):
    """The variant and the directory its rounds write to."""

    variant: GridVariant
    path: Path


class _VariantFailure(NamedTuple):
    """Why the variant ended; ``error`` is the row's own message when it says more than the marker's ``recorded``
    summary."""

    error_class: str
    recorded: str
    error: str | None = None


class _RoundAttempt(NamedTuple):
    """One variant's run of one round, and what it left behind.

    ``server_survivors`` are the servers the variant booted that outlived its teardown.
    """

    at: _VariantSlot
    returncode: int | None
    started_unix: float
    server_log: Path
    server_survivors: tuple[int, ...]


class _VariantRounds(NamedTuple):
    """The config one variant's rounds share, whether a discarded bench precedes its measured one, and the time they
    are granted.

    ``benchmark_timeout_sec`` is sized from ``cfg_path`` and not from the variant spec,
    because that config is where every layer of the launch env has already landed.
    """

    cfg_path: Path
    warms_up: bool
    benchmark_timeout_sec: float


class _BenchmarkPass(NamedTuple):
    """One benchmark pass of one variant, and what it left behind.

    ``server_survivors`` are the servers the pass booted that outlived the teardown that
    followed it; a pass whose servers the next round still needs leaves it empty. ``in_held_test`` is whether the
    pass ran as a round of a held test, whose measured bench the eval follows.
    """

    proc: SuiteRoundExit
    started_unix: float
    server_survivors: tuple[int, ...] = ()
    in_held_test: bool = False


class _MeasuredVariant(NamedTuple):
    """One variant's measured round and the warmup it discarded."""

    rounds: _VariantRounds
    round: _BenchmarkPass
    warmup_tput: float | None


class _VariantOutcome(NamedTuple):
    """A measured variant together with what its round's report turned out to say."""

    measured: _MeasuredVariant
    measurement: dict[str, Any]
    warnings: list[str]


def _abort_variant(at: _VariantSlot, failure: _VariantFailure, **fields: Any) -> NoReturn:
    _write_variant_abort_marker(
        at.path,
        variant_name=at.variant.name,
        error_class=failure.error_class,
        error_summary=failure.recorded,
    )
    raise _VariantAborted(
        VariantResult(
            name=at.variant.name,
            status="failed",
            error=failure.recorded if failure.error is None else failure.error,
            error_class=failure.error_class,
            **fields,
        )
    )


def _write_variant_abort_marker(
    slot: Path,
    *,
    variant_name: str,
    error_class: str,
    error_summary: str,
) -> None:
    """Write ``abort_reason.json`` into the variant slot directory."""
    try:
        slot.mkdir(parents=True, exist_ok=True)
        marker = {
            "variant": variant_name,
            "error_class": error_class,
            "error": (error_summary or "")[:2000],
            "extra_args": "",
            "aborted_at_utc": time.strftime(
                "%Y-%m-%dT%H:%M:%SZ",
                time.gmtime(),
            ),
        }
        (slot / "abort_reason.json").write_text(
            json.dumps(marker, indent=2, sort_keys=True),
            encoding="utf-8",
        )
    except OSError as exc:
        log.warning(
            "_grid_runner: failed to write abort_reason.json at %s: %s",
            slot,
            exc,
        )


def _kept_nonzero_exit(at: _VariantSlot, outcome: _VariantOutcome) -> str | None:
    """The exit code this measurement is kept despite, or None when the round exited clean."""
    returncode = outcome.measured.round.proc.returncode
    if returncode == 0:
        return None
    nonzero_error = redact_secret_values(outcome.measured.round.proc.detail[-2000:])
    measurement = outcome.measurement
    if not served_complete_protocol(measurement):
        log.warning(
            "grid_runner: variant %s aborted: round_nonzero_after_valid_measurement (rc=%d, served %s of %s requests)",
            at.variant.name,
            returncode,
            measurement.get("completed_requests"),
            measurement.get("requested_requests"),
        )
        workspace = outcome.measured.round.proc.run_dir
        _abort_variant(
            at,
            _VariantFailure("round_nonzero_after_valid_measurement", nonzero_error),
            workspace=str(workspace),
            returncode=returncode,
            nonfatal_warnings=outcome.warnings,
            server_log_path=None,
        )
    # Every request the client recorded as requested was served, so the exit code came from
    # something the round had already finished with. The cause stays on the result: a reader
    # comparing this point to its neighbours is owed the reason it is not a clean zero.
    outcome.warnings.append(f"nonzero_rc_after_complete_protocol:{returncode}")
    log.warning(
        "grid_runner: variant %s exited %d after serving its whole protocol "
        "(%s of %s requests); keeping the measurement: %s",
        at.variant.name,
        returncode,
        measurement.get("completed_requests"),
        measurement.get("requested_requests"),
        nonzero_error,
    )
    return nonzero_error


def _measured_row(at: _VariantSlot, outcome: _VariantOutcome) -> VariantResult:
    nonzero_kept_error = _kept_nonzero_exit(at, outcome)
    measurement = outcome.measurement
    workspace = outcome.measured.round.proc.run_dir
    row = VariantResult(
        name=at.variant.name,
        status="succeeded",
        output_throughput=measurement.get("output_throughput"),
        workspace=str(workspace),
        returncode=outcome.measured.round.proc.returncode,
        nonfatal_warnings=outcome.warnings,
        error=nonzero_kept_error,
        server_log_path=None,
    )
    log.info("grid_runner: variant %s tput=%.1f tok/s", at.variant.name, row.output_throughput or 0.0)
    return row
