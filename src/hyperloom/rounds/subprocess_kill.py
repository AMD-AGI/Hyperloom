# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A round's time budgets, and the sentinel returncodes of a round the run stopped."""

from __future__ import annotations

import math
import os
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from hyperloom_common.proctree import STOP_GATE_POLL_SECONDS, TERM_GRACE_SEC

from hyperloom.common.benchmark_config import read_benchmark_point


# How long the reaper waits to collect the SIGKILL'd child before giving up on it.
_REAP_COLLECT_SECONDS: float = 1.0

# How long draining a reaped child's capture threads is given.
_CAPTURE_DRAIN_SECONDS: float = 2.0

# What stopping a running round costs, end to end, from the moment something asks it to: noticing at the poll,
# SIGTERM'ing the tree, waiting out the grace before SIGKILL, collecting the child, and draining its pipes.
COOPERATIVE_REAP_BUDGET_SEC: float = (
    STOP_GATE_POLL_SECONDS + TERM_GRACE_SEC + _REAP_COLLECT_SECONDS + _CAPTURE_DRAIN_SECONDS
)


# Sentinel ``returncode`` when the session wall-clock budget ran out mid-round and the tree was reaped.
SESSION_TIME_EXHAUSTED_RETURNCODE: int = -915

# Sentinel ``returncode`` when the orchestrator cancelled the action this child was launched for -- a shutdown, or a
# budget that is spent.
ORCHESTRATOR_CANCELLED_RETURNCODE: int = -917

# Sentinel ``returncode`` and ``error_class`` of an AgentX round its checkpoint stopped for trailing the reference.
AGENTX_EARLY_STOP_RETURNCODE: int = -919
AGENTX_EARLY_STOP_ERROR_CLASS: str = "agentx_early_stop"

# The operator's two grants. They are the operator's to set, read from the process env and
# validated there once by preflight, so nothing re-reads them from an env a variant composed.
BENCHMARK_TIMEOUT_ENV = "INFERENCE_OPTIMIZER_BENCHMARK_TIMEOUT_SEC"
BENCHMARK_SILENCE_TIMEOUT_ENV = "INFERENCE_OPTIMIZER_BENCHMARK_SILENCE_TIMEOUT_SEC"
# The boot budget of the test the invocation runs. It is private to the measurement backend, which sets it from
# ``TestCall.boot_budget_sec`` and removes it from a test that has none, so an exported value never reaches such a test.
BOOT_BUDGET_ENV = "INFERENCE_OPTIMIZER_BOOT_BUDGET_SEC"


def default_benchmark_timeout_sec(env: Mapping[str, str] | None = None) -> float:
    """The hard cap the workload this env names needs, before any operator override.

    A grant has to bound the work the invocation was composed to do, so an
    agentic run's cap is sized to its own workload: an MLPerf run works through a
    fixed trajectory count rather than a fixed window, and a canonical run warms
    up one set of requests per lane before it opens its window, so both grow with
    a size the caller pinned. The stock default reaped a healthy 150-trajectory
    baseline at 38%, and reaped a canonical CONC 20 rung 1.3s after its profiling
    phase completed.

    Sizing reads only workload pins -- the backend, the flow, ``CONC`` -- but it
    reads them as the run will: a pin it cannot parse raises
    :class:`~hyperloom_common.env.EnvValueError` here rather than sizing the
    grant for a workload the round will refuse to start.
    """
    from hyperloom.common.agentx_workload import (
        canonical_benchmark_timeout_sec,
        is_mlperf_backend,
        mlperf_benchmark_timeout_sec,
    )
    from hyperloom.common.benchmark_config import agentx_enabled

    source = os.environ if env is None else env
    stock = 7800.0
    if is_mlperf_backend(source):
        return max(stock, mlperf_benchmark_timeout_sec(source))
    if agentx_enabled(source):
        return max(stock, canonical_benchmark_timeout_sec(source))
    return stock


def resolve_benchmark_timeouts(env: Mapping[str, str] | None = None) -> tuple[float, float]:
    """Resolve the invocation's silence and hard caps, rejecting invalid overrides.

    The defaults are what the workload needs; an explicit
    ``INFERENCE_OPTIMIZER_BENCHMARK_TIMEOUT_SEC`` still wins. Both names are the
    operator's, so ``env`` has to be an env the operator set: preflight validates
    the process env once and this rejects what it cannot parse. A per-variant env
    is sized with ``default_benchmark_timeout_sec`` instead.
    """
    source = os.environ if env is None else env

    def positive(name: str, default: float) -> float:
        raw = source.get(name, str(default))
        try:
            value = float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be finite and positive, got {raw!r}") from exc
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive, got {raw!r}")
        return value

    return (
        positive(BENCHMARK_SILENCE_TIMEOUT_ENV, 600.0),
        positive(BENCHMARK_TIMEOUT_ENV, default_benchmark_timeout_sec(source)),
    )


def composed_benchmark_timeout_sec(config_path: Path) -> float:
    """The hard cap the rounds of one materialized config are granted, sized to the env that config launches with.

    The workload a round has to get through is named by the composed env, not by the
    variant spec: the pin that sizes it -- a sweep's ``CONC``, an agentic flow -- is as
    often inherited from the base YAML or from the recipe's base layer as it is set by
    the variant, and a variant may equally clear one the base pinned. Sizing the grant
    from the variant's own deltas alone would grant the time some other, usually
    smaller, run needs, so it is read back off the config the round is launched from.

    Only the size comes from that env. The hard cap's override is the operator's grant,
    read and validated once against the process env; a config's value for that name is
    the workload's own and is never parsed as a grant here. A round whose config clears
    the override runs on the size its workload needs. A config that names a workload pin
    this cannot read raises, as launching that round would: the caller owns the blast
    radius of one unusable config, and the grid runner ends that variant on it.
    """
    point = read_benchmark_point(config_path)
    envs = dict(os.environ)
    envs.update({str(k): str(v) for k, v in point.envs.items()})
    if point.agentx:
        # AgentX keeps the variant's deltas in its launch overrides and applies them over the
        # inherited env when it starts; the same order here, so the cap is sized to the env the
        # round runs under rather than to the one it inherited.
        for name in point.agentx_launch.unset_env:
            envs.pop(name, None)
        envs.update({str(k): str(v) for k, v in point.agentx_launch.env.items()})
    if BENCHMARK_TIMEOUT_ENV in envs and BENCHMARK_TIMEOUT_ENV in os.environ:
        return resolve_benchmark_timeouts()[1]
    return default_benchmark_timeout_sec(envs)


def resolve_boot_budget_sec() -> float | None:
    """The boot budget :data:`BOOT_BUDGET_ENV` names, ``None`` when it is unset or empty.

    Raises:
        ValueError: When it is set to something other than a finite, positive number of seconds.
    """
    raw = os.environ.get(BOOT_BUDGET_ENV, "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{BOOT_BUDGET_ENV} must be finite and positive, got {raw!r}") from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{BOOT_BUDGET_ENV} must be finite and positive, got {raw!r}")
    return value


def sync_agentx_phase_wait(envs: dict[str, Any], timeout_sec: float) -> None:
    """Move an exported ``AGENTX_PHASE_WAIT_TIMEOUT_S`` to the cap; the client accepts only an unsigned integer."""
    if "AGENTX_PHASE_WAIT_TIMEOUT_S" in envs:
        envs["AGENTX_PHASE_WAIT_TIMEOUT_S"] = str(math.ceil(timeout_sec))


def session_deadline_to_remaining_sec(session_deadline_sec: float | None) -> float | None:
    """Convert an in-process session deadline into seconds still left on it."""
    if session_deadline_sec is None:
        return None
    return float(session_deadline_sec) - time.monotonic()


class AgentxCheckpointMissed(Exception):
    """The round's checkpoint median trailed its reference by more than the allowed drop."""


__all__ = [
    "AGENTX_EARLY_STOP_ERROR_CLASS",
    "AGENTX_EARLY_STOP_RETURNCODE",
    "BENCHMARK_SILENCE_TIMEOUT_ENV",
    "BENCHMARK_TIMEOUT_ENV",
    "AgentxCheckpointMissed",
    "COOPERATIVE_REAP_BUDGET_SEC",
    "ORCHESTRATOR_CANCELLED_RETURNCODE",
    "SESSION_TIME_EXHAUSTED_RETURNCODE",
    "composed_benchmark_timeout_sec",
    "default_benchmark_timeout_sec",
    "resolve_benchmark_timeouts",
    "session_deadline_to_remaining_sec",
    "sync_agentx_phase_wait",
]
