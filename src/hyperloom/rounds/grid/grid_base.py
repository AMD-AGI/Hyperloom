# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Shared value types and helpers for a grid run.

A grid round of a session that froze a base launch (:func:`..suite.rounds.suite_route`) runs through
:func:`run_grid_suite_round`: as a round of the held test it names (:class:`..suite.held_test.HeldPass`), or else on a
server held as the point's ``server_lifecycle`` block says (:func:`..suite.rounds.point_server`). Either way the round
is handed back the way the grid reads a finished benchmark process: a round a cancel stopped exits with the sentinel
the grid reads as the run's own stop, any other failed step exits ``1``, and the grid records it under that step's
error class (:func:`failed_step_class`).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

import yaml

from hyperloom_common.coerce import to_str_list
from hyperloom.common.failure_signature import argparse_refusal
from hyperloom.common.env_safety import BLOCKED_EXTERNAL_ENV_NAMES
from hyperloom.common.failure_signature import ARGV_INVALID
from hyperloom.launch.server_args import (
    SGLANG_MOE_RUNNER_BACKEND_RE,
    moe_runner_requires_aiter,
    remove_moe_runner_backend_arg,
)

from inference_suite import RoundResult, stop
from inference_suite.contracts import FailedStep

from ..workload.agentx_checkpoint import AgentxCheckpoint, read_checkpoint
from ..failed_step import failed_step_error_class
from ..round_stops import AGENTX_EARLY_STOP_RETURNCODE, STOPPED_BY_FAILED_STEP
from ..subprocess_kill import sync_agentx_phase_wait
from ..suite.held_test import HeldPass, HeldRound
from ..suite.rounds import RUN_DIR_PREFIX, SuiteRound, SuiteRoute, point_server
from ..suite.rounds import run_suite_round

log = logging.getLogger(__name__)


#: The point YAML a grid variant's rounds run from, in the variant's slot beside the rounds' workspaces.
VARIANT_CONFIG_FILE = "config.yaml"
#: The directory of a variant's slot that its discarded warmup round runs in.
WARMUP_ROUND_DIR = "warmup_round"
_SLOT_PREFIX = "variant_"
#: The index every slot name carries, as the slots of landed tests spell it.
_SLOT_INDEX = "00"


def safe(name: str) -> str:
    """Filesystem-safe slug for variant directory names."""
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name)[:60]


def variant_slot(output_root: Path, name: str) -> Path:
    """The directory below ``output_root`` that the variant named ``name`` runs its rounds in."""
    return output_root / f"{_SLOT_PREFIX}{_SLOT_INDEX}_{safe(name)}"


def grid_run_dirs(output_root: Path) -> list[Path]:
    """Every inference_suite run_dir the rounds of ``run_grid`` calls left below ``output_root``, in no promised order.

    A round runs in a run_dir of its own below the directory it is given (``suite.rounds``), and ``run_grid`` gives it
    a variant's slot, or for a discarded warmup pass a directory of the slot's; so the run_dirs are those directories'
    ``suite_run_*`` children. A directory that cannot be listed holds none.
    """
    found: list[Path] = []
    for slot in _subdirectories(output_root, f"{_SLOT_PREFIX}*"):
        for parent in (slot / WARMUP_ROUND_DIR, slot):
            found.extend(_subdirectories(parent, f"{RUN_DIR_PREFIX}*"))
    return found


def _subdirectories(directory: Path, pattern: str) -> list[Path]:
    try:
        return sorted(path for path in directory.glob(pattern) if path.is_dir())
    except OSError:
        return []


def sync_benchmark_timeout(config_path: Path, timeout_sec: float) -> None:
    """Hold the round of the point at ``config_path`` to the same cap as the enclosing benchmark process."""
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    bench = cfg["benchmark"]
    bench["timeout_seconds"] = timeout_sec
    if bench.get("server_lifecycle"):
        bench["server_lifecycle"]["server_ready_timeout_s"] = timeout_sec
    envs = bench.setdefault("envs", {})
    envs["PYTHONUNBUFFERED"] = "1"
    sync_agentx_phase_wait(envs, timeout_sec)
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


@dataclass(frozen=True)
class GridRound:
    """One benchmark round of a grid: the config and directories it runs with, and its stop gates.

    ``held`` is the round of a held test this round runs as: the test then says how the round holds the server, which
    seed its load draws and whether it evaluates, and ``server_already_ready``, ``warmup`` and ``boot_only`` say
    nothing. Without it the round holds its server as its point's ``server_lifecycle`` block says:
    ``server_already_ready`` is whether an earlier round left the round's server up, ``warmup`` whether the round is a
    discarded one, and ``boot_only`` whether it only brings its server up for the rounds after it, which an
    inference_suite round does without a load, and ``port`` is the port that server answers on, whatever the point
    names. ``checkpoint`` stops an AgentX round that trails its reference at the checkpoint.
    """

    config_path: Path
    output_dir: Path
    timeout_sec: int
    server_already_ready: bool = False
    warmup: bool = False
    boot_only: bool = False
    checkpoint: AgentxCheckpoint | None = None
    held: HeldPass | None = None
    port: int | None = None


_FAILED_RETURNCODE = 1


@dataclass(frozen=True)
class SuiteRoundExit:
    """How a grid round on inference_suite ended: its exit code, the run_dir holding its report, and, when it failed,
    the report's failure detail."""

    returncode: int
    run_dir: Path
    detail: str = ""


def run_grid_suite_round(
    route: SuiteRoute,
    round_: GridRound,
    *,
    env_drop: frozenset[str],
) -> SuiteRoundExit:
    """Run ``round_`` on ``route``; ``env_drop`` names host variables its processes do not inherit.

    Raises:
        SuiteRoundRefused: When the round is refused before it runs.
    """
    sync_benchmark_timeout(round_.config_path, round_.timeout_sec)
    if round_.held is None:
        ran = _run_on_point_server(route, round_, env_drop)
    else:
        ran = round_.held.run(route, _held_round(round_, env_drop))
    report, run_dir = ran.report, ran.layout.root
    if report.failed_step is None:
        return SuiteRoundExit(0, run_dir)
    detail = report.failure_detail or report.failed_step.value
    if _stopped_by_checkpoint(round_):
        return SuiteRoundExit(AGENTX_EARLY_STOP_RETURNCODE, run_dir, detail)
    stopped = STOPPED_BY_FAILED_STEP.get(report.failed_step)
    return SuiteRoundExit(_FAILED_RETURNCODE if stopped is None else stopped.returncode, run_dir, detail)


def _held_round(round_: GridRound, env_drop: frozenset[str]) -> HeldRound:
    """What ``round_`` says to the held test it runs on; the test's owner stops the server."""
    return HeldRound(
        config_path=round_.config_path,
        round_dir=round_.output_dir,
        env_drop=env_drop,
        checkpoint=round_.checkpoint,
    )


def _run_on_point_server(route: SuiteRoute, round_: GridRound, env_drop: frozenset[str]) -> RoundResult:
    """Run ``round_`` on a server held as its point's ``server_lifecycle`` block says, stopped after when it says so."""
    server = point_server(round_.config_path, finds_server=round_.server_already_ready)
    request = SuiteRound(
        config_path=round_.config_path,
        round_dir=round_.output_dir,
        lifecycle=server.lifecycle,
        warmup=round_.warmup,
        boot_only=round_.boot_only,
        env_drop=env_drop,
        checkpoint=round_.checkpoint,
        port=round_.port,
    )
    try:
        return run_suite_round(route, request)
    finally:
        if server.stop_after is not None and (survivors := stop(server.stop_after).survivors):
            log.error("grid: pids %s outlived SIGKILL; %s keeps their record", survivors, server.stop_after)


def _stopped_by_checkpoint(round_: GridRound) -> bool:
    """Whether the ruling the round's checkpoint wrote into its slot stopped it; the round runner clears a stale one."""
    return round_.checkpoint is not None and bool((read_checkpoint(round_.output_dir) or {}).get("stopped"))


def failed_step_class(measurement: Mapping[str, Any]) -> str | None:
    """The error class of the step a run_dir's round failed at, or ``None`` for a round that failed at no step."""
    step = measurement.get("failed_step")
    return None if step is None else failed_step_error_class(FailedStep(step), measurement.get("failure_detail") or "")


@dataclass
class GridVariant:
    """The round a grid runs: its name, and the environment names the round's launch unsets."""

    name: str
    unset_envs: list[str] | tuple[str, ...] | set[str] | str | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        self.unset_envs = to_str_list(self.unset_envs)


@dataclass
class VariantResult:
    """One bench run's parsed result."""

    name: str
    status: str
    valid_measurement: bool | None = None
    diagnostic_only: bool | None = None
    workload_identity: str | None = None
    output_throughput: float | None = None
    request_throughput: float | None = None
    total_token_throughput: float | None = None
    completed_requests: int | None = None
    duration_seconds: float | None = None
    ttft_mean_ms: float | None = None
    e2el_mean_ms: float | None = None
    gpu_power_avg_w: float | None = None
    gpu_power_by_gpu_w: dict[str, float] | None = None
    tpot_mean_ms: float | None = None
    input_throughput: float | None = None
    tpot_p90_ms: float | None = None
    intvty_p90: float | None = None
    intvty_p50: float | None = None
    intvty_p50_checkpoint: float | None = None
    request_error_rate: float | None = None
    workspace: str | None = None
    report_path: str | None = None
    raw_result_path: str | None = None
    reported_success: bool | None = None
    returncode: int | None = None
    nonfatal_warnings: list[str] = field(default_factory=list)
    error: str | None = None
    # Short failure-classification tag; empty for successes.
    error_class: str = ""
    note: str = ""
    # Wall-clock seconds the round consumed.
    runtime_sec: float | None = None
    server_log_path: str | None = None
    launch_evidence: dict[str, Any] = field(default_factory=dict)
    launch_evidence_path: str | None = None
    # Hard cap this run was held to, published by whoever granted it; None when no run was granted one.
    # Readers report this number rather than deriving their own, which would describe a different run.
    granted_cap_sec: float | None = None
    # Last, so callers that pass the earlier fields by position keep their bindings.
    tpot_p50_ms: float | None = None


class RoundError(NamedTuple):
    """Why a grid round measured nothing, and under which class it is recorded."""

    summary: str
    error_class: str


def argv_refusal(server_log: str | None) -> RoundError | None:
    """The round as its server's argument parser refused it, when the server's log says it did."""
    if not server_log:
        return None
    try:
        refusal = argparse_refusal(Path(server_log).read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return None
    return None if refusal is None else RoundError(refusal, ARGV_INVALID)


def apply_base_env(envs, base_extra_envs, base_unset_envs):
    """Apply the accepted environment edits to ``envs`` and return the base launch's environment."""
    for k in to_str_list(base_unset_envs):
        if k.strip().upper() in BLOCKED_EXTERNAL_ENV_NAMES:
            continue
        envs.pop(k, None)
    for k, v in (base_extra_envs or {}).items():
        envs[str(k)] = str(v)
    return dict(envs)


def apply_variant_env(envs, variant, base_extra_envs, base_unset_envs):
    """Apply accepted environment edits, then unset the variant's names; return the base launch's environment."""
    # Composed base-then-variant, so a variant unsetting a key the base sets
    # removes it: the last layer to name a key is the one that decides it.
    base_envs = apply_base_env(envs, base_extra_envs, base_unset_envs)
    for k in getattr(variant, "unset_envs", []) or []:
        # Unsetting a pin retargets the benchmark rather than toggling a knob.
        if str(k).strip().upper() in BLOCKED_EXTERNAL_ENV_NAMES:
            log.warning("grid: refusing to unset pinned env %s for variant %s", k, variant.name)
            continue
        envs.pop(str(k), None)
    return base_envs


def runnable_moe_backend_args(combined: str, *, args_env: str, model_path: str | None, variant: GridVariant) -> str:
    """``combined`` with a MoE runner backend this checkpoint cannot run dropped."""
    if not combined or not SGLANG_MOE_RUNNER_BACKEND_RE.search(combined):
        return combined
    if args_env != "EXTRA_SGLANG_ARGS" or not moe_runner_requires_aiter(combined, model_path):
        return combined
    log.warning(
        "grid: dropping inherited --moe-runner-backend for variant %s: "
        "this checkpoint's MoE quant scheme is only implemented on the "
        "aiter runner and would crash on the first forward pass.",
        variant.name,
    )
    return remove_moe_runner_backend_arg(combined)


def pin_xdit_tool_path(envs: dict[str, Any], framework: Any) -> None:
    """Put the ROCm and venv tool directories ahead of a xDiT launch's ``PATH``."""
    if str(framework or "").strip().lower() != "xdit":
        return
    parts = [p for p in str(envs.get("PATH", "") or "").split(":") if p]
    for essential in ("/opt/rocm/bin", "/venv/bin"):
        if essential not in parts:
            parts.insert(0, essential)
    envs["PATH"] = ":".join(parts)
