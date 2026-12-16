#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Sweep the AMD compute-partition modes and report which one the workload wants.

Sets each requested mode on one card in turn, runs the same fixed benchmark on
every partition that mode creates, and sums the result. The comparison it prints
is the one an operator needs before committing a multi-hour optimization
session: under which shape does this workload go fastest, and what does that
cost in per-request latency.

**The fan-out is the whole point.** A partition gets a fraction of the card, so
a benchmark that loads one partition and ignores the rest measures a fraction of
the card. Measured on this node, one MI355X in ``CPX`` presents eight 32-CU
partitions -- a single-partition run reports roughly an eighth of the card's
throughput, making ``CPX`` look catastrophic when in aggregate it may well win.
Every figure here is therefore the sum over a mode's partitions with all of them
loaded at once, and a mode whose partitions cannot all be loaded is reported as
unmeasured rather than as slow.

**Why the privileged set lives here and not in the session.** Changing the
mode is a card-wide privileged operation that evicts every process holding a GPU
context. That is reasonable between benchmarks in an operator-run script and
unreasonable inside an optimization loop that also runs agent-authored code, so
``hyperloom`` itself only ever *reads* the mode -- see
``hyperloom.common.gpu_partition`` -- and refuses at launch any session whose
streams will not fit one partition. This script is the other half of that
split: the boundary that establishes the shape the session then treats as
fixed for the whole session.

**Device indices are not portable between tools, so partitions are matched on CU
count.** Measured on an 8-card MI355X node with card 0 in ``CPX``: ``amd-smi``
orders by PCI address and calls the eight partitions devices 0-7, while HSA/HIP
enumerates whole cards first and calls them devices 7-14. A device list computed
with one tool and handed to the other is wrong, and wrong invisibly -- the
benchmark runs to completion, on the wrong silicon. Partitions are selected here
the way :func:`~hyperloom.common.gpu_partition.partition_device_predicate`
documents: by matching the expected CU count, in the HIP index space the
benchmark itself will use, and narrowed to the card being swept so that an
identical CU count on a neighbouring card cannot be mistaken for a partition.

Only the target card is repartitioned; the rest of the node is left alone. That
keeps total silicon constant across the sweep, which is what makes the modes
comparable to each other.

Usage::

    # print the plan, touch nothing
    python3 scripts/partition_mode_sweep.py --suite-config round.yaml --dry-run

    # sweep the modes the card reports it supports, one inference_suite round per partition
    python3 scripts/partition_mode_sweep.py \\
        --suite-config /path/to/round.yaml \\
        --modes SPX,DPX,QPX,CPX \\
        --output-dir /shared/partition-sweep

    # own invocation; it must leave an inference_suite run_dir at {run_dir}
    python3 scripts/partition_mode_sweep.py \\
        --benchmark-command 'my_bench --gpu {device} --run-dir {run_dir}' \\
        --per-stream-gib 20.7

Each partition's round runs the ``--suite-config`` round on that partition's HIP device, on the config's port plus
the partition index, with GPU telemetry off: ``amd-smi`` indices are not HIP indices, so a per-device sample would
be attributed to the wrong silicon.

Exit codes:

    0  the sweep completed and a winner was reported
    1  the sweep ran but no mode produced a valid measurement
    2  the request was refused before anything was changed
    3  the sweep finished but the card could not be restored to its entry mode
    4  the sweep stopped on an error it does not model, after reporting whatever
       it had already measured and restoring the card

Every path out of a started sweep goes through the restore and the report,
including an unexpected exception, so ``3`` stays reachable and the modes
measured before a failure are never lost to it.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import signal
import subprocess  # nosec B404 - fixed argv, never a shell.
import sys
import time
import traceback
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, NamedTuple, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
# The folders this checkout keeps its packages in: ``src``, and the folders one and two levels below ``hyperloom``
# that hold a package and are none themselves. Said here because nothing of the app can be imported before it.
_PACKAGE_FOLDERS = {
    marker.parents[1]
    for place in ("src/*", "hyperloom/*/*", "hyperloom/*/*/*")
    for marker in _REPO_ROOT.glob(f"{place}/__init__.py")
    if not (marker.parents[1] / "__init__.py").is_file()
}
for _folder in sorted(_PACKAGE_FOLDERS, reverse=True):
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))

import yaml  # noqa: E402

from hyperloom_common import gpu_card  # noqa: E402
from hyperloom_common.coerce import to_float  # noqa: E402
from hyperloom_common.jsonio import read_json_strict  # noqa: E402
from hyperloom_common.visible_devices import pin_cards  # noqa: E402
from hyperloom.rounds.round_measurement import round_measurement  # noqa: E402
from hyperloom.common.gpu_partition import (  # noqa: E402
    MODE_PARTITION_COUNTS,
    PARTITION_COUNT_ENV,
    PARTITION_CU_ENV,
    PARTITION_MODE_ENV,
    PARTITION_STREAMS_ENV,
    PARTITION_TOTAL_STREAMS_ENV,
    PartitionError,
    PartitionLayout,
    fits_in_partition,
    layout_for,
    parse_mode,
    partition_device_predicate,
)
from inference_suite.contracts import LifecycleMode, Report, RunLayout, SuiteConfig  # noqa: E402
from inference_suite.contracts.launch import Launch  # noqa: E402

#: Read timeout for an ``amd-smi`` query. Generous because a card mid-transition
#: answers slowly, and a spurious timeout here reads as a hardware fault.
_READ_TIMEOUT_S = 30.0

#: Timeout for the set itself.
_SET_TIMEOUT_S = 120.0

#: How long to keep retrying a set the card refuses because it still holds
#: processes. The condition clears on its own once the previous benchmark's
#: contexts are torn down, so the correct response is to wait rather than fail:
#: this script's own predecessor run is the most likely holder.
_DRAIN_TIMEOUT_S = 120.0
_DRAIN_POLL_S = 2.0

#: Pause between a successful set and trusting the enumeration. The set returns
#: before the new devices appear; measured here at one to two seconds, so this
#: is that with margin. Without it the first device scan after a set sees the
#: old topology and the run is attributed to the wrong mode.
_SETTLE_S = 5.0

#: Substrings marking a refusal as "busy, try again" rather than "wrong".
#: Matched narrowly so that permanent failures -- unknown mode, missing binary,
#: denied permission -- fail fast instead of retrying for two minutes.
#: ``AMDSMI_STATUS_BUSY`` is the authoritative one; the human-readable half of
#: the message is not stable enough to match on alone.
_BUSY_MARKERS = ("amdsmi_status_busy", "device busy", "resident process", "try again")

#: What ``amd-smi process`` puts in ``process_list`` when a GPU is idle: a bare
#: string where a caller would reasonably expect a list of dicts. Parsed
#: explicitly because treating it as a process would make every sweep refuse to
#: start on a perfectly free node.
_NO_PROCESS_MARKER = "no running processes"

#: Throughput fields summed across partitions, in preference order for the
#: headline figure. Named to match ``hyperloom.rounds.round_measurement``.
_THROUGHPUT_FIELDS = ("output_throughput", "total_token_throughput", "request_throughput")

#: The per-request latency every round measurement carries.
_LATENCY_FIELD = "e2el_mean_ms"

#: Where a partition's round writes, under that partition's output dir.
_ROUND_DIR = "round"

#: The per-partition suite config the sweep writes beside the round.
_PARTITION_CONFIG = "suite_config.yaml"

#: Host GPU masks a round's server could inherit; any of them would stack on the
#: per-partition HIP mask the round composes and move it onto other silicon.
_GPU_MASK_ENVS = frozenset({"ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"})


class SweepError(RuntimeError):
    """Raised when the sweep cannot proceed and nothing has been left changed."""


@dataclass(frozen=True)
class HsaAgent:
    """One GPU agent as HSA/HIP enumerates it."""

    index: int
    cu: int
    bus: int
    device: int
    function: int

    @property
    def bdf(self) -> str:
        """Human-readable ``bus:device.function``."""
        return f"{self.bus:02x}:{self.device:02x}.{self.function}"


@dataclass
class PartitionRun:
    """One benchmark process on one partition."""

    partition_index: int
    hsa_device: int
    output_dir: Path
    returncode: int | None = None
    measurement: dict[str, Any] = field(default_factory=dict)
    error: str = ""

    @property
    def run_dir(self) -> Path:
        """The inference_suite run_dir this partition's round writes."""
        return self.output_dir / _ROUND_DIR

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.error and bool(self.measurement)


@dataclass
class ModeResult:
    """What one mode produced, or why it produced nothing."""

    mode: str
    layout: PartitionLayout | None = None
    runs: list[PartitionRun] = field(default_factory=list)
    skipped: str = ""
    error: str = ""

    @property
    def measured(self) -> bool:
        """Whether every partition returned a usable measurement."""
        return bool(self.runs) and all(run.ok for run in self.runs)

    def total(self, fields: Sequence[str] = _THROUGHPUT_FIELDS) -> float | None:
        """Sum the first available throughput field across partitions."""
        for name in fields:
            values = [to_float(run.measurement.get(name)) for run in self.runs]
            if values and all(v is not None for v in values):
                return sum(v for v in values if v is not None)
        return None

    def worst_latency_ms(self) -> float | None:
        """The slowest partition's mean latency."""
        values = [to_float(run.measurement.get(_LATENCY_FIELD)) for run in self.runs]
        present = [v for v in values if v is not None]
        return max(present) if present and len(present) == len(values) else None


# ------------------------------------------------------------------ amd-smi


def _sudo_prefix(use_sudo: bool) -> list[str]:
    """Return the privilege prefix for a mutating call."""
    return ["sudo", "-n"] if use_sudo else []


def _amd_smi_json(args: Sequence[str], timeout_s: float = _READ_TIMEOUT_S, *, sudo: bool = False) -> object:
    """Run an ``amd-smi`` subcommand with ``--json`` and parse its output."""
    cmd = [*_sudo_prefix(sudo), "amd-smi", *args, "--json"]
    try:
        proc = subprocess.run(  # nosec B603 B607 - fixed argv, no shell.
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except FileNotFoundError as exc:
        raise SweepError("amd-smi not found; this sweep needs it on PATH") from exc
    except subprocess.TimeoutExpired as exc:
        raise SweepError(f"amd-smi {' '.join(args)} timed out after {timeout_s:.0f}s") from exc
    if proc.returncode != 0:
        raise SweepError(f"amd-smi {' '.join(args)} failed ({proc.returncode}): {proc.stderr.strip()}")
    try:
        return json.loads(proc.stdout)
    except ValueError as exc:
        raise SweepError(f"amd-smi {' '.join(args)} returned unparseable JSON") from exc


def _is_busy(detail: str) -> bool:
    """Whether a failed set was refused because the card was still occupied."""
    low = (detail or "").lower()
    return any(marker in low for marker in _BUSY_MARKERS)


def current_modes(payload: object) -> dict[int, str]:
    """Extract GPU id to mode from an ``amd-smi partition --json`` payload."""
    rows: list[dict] = []
    if isinstance(payload, dict):
        raw = payload.get("current_partition")
        if isinstance(raw, list):
            rows = [r for r in raw if isinstance(r, dict)]
    elif isinstance(payload, list):
        rows = [r for r in payload if isinstance(r, dict)]
    modes: dict[int, str] = {}
    for row in rows:
        try:
            gpu_id = int(row.get("gpu_id"))
        except (TypeError, ValueError):
            continue
        mode = str(row.get("accelerator_type") or "").strip().upper().rstrip("*")
        if mode and mode != "N/A":
            modes[gpu_id] = mode
    return modes


def read_mode(gpu_id: int) -> str:
    """Read one card's live compute-partition mode."""
    modes = current_modes(_amd_smi_json(["partition"]))
    if gpu_id not in modes:
        raise SweepError(f"amd-smi reported no compute-partition state for GPU {gpu_id}")
    return modes[gpu_id]


def supported_modes(payload: object) -> tuple[str, ...]:
    """Extract the modes a card reports it can enter, in profile order."""
    rows: list[dict] = []
    if isinstance(payload, dict):
        raw = payload.get("partition_profiles")
        if isinstance(raw, list):
            rows = [r for r in raw if isinstance(r, dict)]
    elif isinstance(payload, list):
        rows = [r for r in payload if isinstance(r, dict)]
    seen: list[str] = []
    for row in rows:
        # The table is sparse: a profile's first row names it, and the rows after it continue the same profile with
        # its other resources under blank identity fields.
        mode = str(row.get("accelerator_type") or "").strip().upper().rstrip("*")
        if mode and mode != "N/A" and mode in MODE_PARTITION_COUNTS and mode not in seen:
            seen.append(mode)
    return tuple(seen)


def _live_processes(listing: object, *, gpu_id: int) -> int:
    """Count the entries of one card's ``process_list`` that are real processes."""
    if isinstance(listing, str):
        entries: list[object] = [listing]
    elif isinstance(listing, list):
        entries = list(listing)
    else:
        raise SweepError(
            f"amd-smi process gave GPU {gpu_id} a process_list of type "
            f"{type(listing).__name__}; expected a list or the idle string"
        )
    live = 0
    for entry in entries:
        info = entry.get("process_info", entry) if isinstance(entry, dict) else entry
        if isinstance(info, str):
            # Only the known idle sentinel means idle.
            if _NO_PROCESS_MARKER not in info.lower():
                live += 1
        elif isinstance(info, dict):
            if str(info.get("name") or "").strip():
                live += 1
        else:
            raise SweepError(
                f"amd-smi process gave GPU {gpu_id} a process entry of type "
                f"{type(info).__name__}; expected a mapping or a string"
            )
    return live


def resident_processes(payload: object) -> dict[int, int]:
    """Count real processes holding a context on each GPU."""
    if not isinstance(payload, list):
        raise SweepError(
            f"amd-smi process returned {type(payload).__name__}, not the expected list of "
            f"per-GPU rows, so which cards are in use cannot be read from it"
        )
    counts: dict[int, int] = {}
    for row in payload:
        if not isinstance(row, dict):
            raise SweepError(f"amd-smi process returned a {type(row).__name__} where a GPU row was expected")
        missing = [key for key in ("gpu", "process_list") if key not in row]
        if missing:
            raise SweepError(f"amd-smi process returned a GPU row without {' or '.join(missing)}")
        try:
            gpu_id = int(row["gpu"])
        except (TypeError, ValueError) as exc:
            raise SweepError(f"amd-smi process reported a GPU id of {row['gpu']!r}, which is not a number") from exc
        counts[gpu_id] = _live_processes(row["process_list"], gpu_id=gpu_id)
    return counts


def card_bus(payload: object, gpu_id: int) -> int:
    """Read the PCI bus byte of one card from an ``amd-smi list`` payload."""
    rows = payload if isinstance(payload, list) else []
    for row in rows:
        if not isinstance(row, dict):
            continue
        try:
            if int(row.get("gpu")) != gpu_id:
                continue
        except (TypeError, ValueError):
            continue
        bdf = str(row.get("bdf") or "")
        match = re.search(r"(?:[0-9a-fA-F]{4}:)?([0-9a-fA-F]{2}):([0-9a-fA-F]{2})\.(\d)", bdf)
        if match:
            return int(match.group(1), 16)
    raise SweepError(f"amd-smi list reported no PCI address for GPU {gpu_id}")


def set_mode(
    gpu_id: int,
    mode: str,
    *,
    sudo: bool,
    drain_timeout_s: float = _DRAIN_TIMEOUT_S,
    settle_s: float = _SETTLE_S,
) -> str:
    """Set one card's compute-partition mode and verify it took effect."""
    canonical = parse_mode(mode)
    if canonical not in MODE_PARTITION_COUNTS:
        raise SweepError(f"unknown compute-partition mode {mode!r}")
    if read_mode(gpu_id) == canonical:
        return canonical

    cmd = [*_sudo_prefix(sudo), "amd-smi", "set", "-g", str(gpu_id), "--compute-partition", canonical]
    deadline = time.monotonic() + max(0.0, drain_timeout_s)
    waited = False
    while True:
        try:
            proc = subprocess.run(  # nosec B603 B607 - fixed argv, no shell.
                cmd,
                capture_output=True,
                text=True,
                timeout=_SET_TIMEOUT_S,
                # Some builds ask for confirmation; answer rather than block.
                input="Y\n",
                check=False,
            )
        except FileNotFoundError as exc:
            raise SweepError("amd-smi not found; this sweep needs it on PATH") from exc
        except subprocess.TimeoutExpired as exc:
            raise SweepError(f"setting {canonical} on GPU {gpu_id} timed out") from exc
        if proc.returncode == 0:
            break
        detail = (proc.stderr or proc.stdout).strip()
        if _is_busy(detail) and time.monotonic() < deadline:
            if not waited:
                print(f"  GPU {gpu_id} busy; waiting for it to drain before setting {canonical}")
                waited = True
            time.sleep(_DRAIN_POLL_S)
            continue
        hint = (
            f" The card still held processes after {drain_timeout_s:.0f}s."
            if _is_busy(detail)
            else " A card with resident processes refuses to repartition; stop them first."
        )
        raise SweepError(f"setting {canonical} on GPU {gpu_id} failed ({proc.returncode}): {detail}.{hint}")

    time.sleep(max(0.0, settle_s))
    observed = read_mode(gpu_id)
    if observed != canonical:
        raise SweepError(
            f"GPU {gpu_id} reports {observed} after being set to {canonical}. The command "
            f"returned success but the mode did not change, so any measurement now would be "
            f"attributed to the wrong mode. Most often this is a permission failure that "
            f"amd-smi did not report as one -- try --sudo."
        )
    return observed


# ------------------------------------------------------- HIP enumeration


def parse_hsa_agents(text: str) -> tuple[HsaAgent, ...]:
    """Parse ``rocminfo`` output into GPU agents in HIP index order."""
    agents: list[HsaAgent] = []
    block: dict[str, str] = {}
    index = 0

    def _flush(block: dict[str, str]) -> None:
        nonlocal index
        if block.get("Device Type") != "GPU":
            return
        try:
            cu = int(block.get("Compute Unit", ""))
            bdfid = int(block.get("BDFID", ""))
        except ValueError:
            return
        agents.append(
            HsaAgent(
                index=index,
                cu=cu,
                bus=(bdfid >> 8) & 0xFF,
                device=(bdfid >> 3) & 0x1F,
                function=bdfid & 0x7,
            )
        )
        index += 1

    for line in text.splitlines():
        if re.match(r"^Agent \d+", line):
            _flush(block)
            block = {}
            continue
        match = re.match(r"\s+(Device Type|Compute Unit|BDFID):\s*(.+?)\s*$", line)
        if match and match.group(1) not in block:
            block[match.group(1)] = match.group(2)
    _flush(block)
    return tuple(agents)


def read_hsa_agents() -> tuple[HsaAgent, ...]:
    """Run ``rocminfo`` and parse its GPU agents."""
    try:
        proc = subprocess.run(  # nosec B603 B607 - fixed argv, no shell.
            ["rocminfo"],
            capture_output=True,
            text=True,
            timeout=_READ_TIMEOUT_S,
            check=False,
        )
    except FileNotFoundError as exc:
        raise SweepError("rocminfo not found; it is how HIP device order is read") from exc
    except subprocess.TimeoutExpired as exc:
        raise SweepError("rocminfo timed out") from exc
    if proc.returncode != 0:
        raise SweepError(f"rocminfo failed ({proc.returncode}): {proc.stderr.strip()}")
    return parse_hsa_agents(proc.stdout)


def partition_cu_on_bus(agents: Sequence[HsaAgent], bus: int) -> int:
    """The CU count the swept card's devices report, once they agree."""
    counts = {a.cu for a in agents if a.bus == bus}
    if not counts:
        raise SweepError(f"HIP reports no GPU on bus {bus:02x}")
    if len(counts) > 1:
        raise SweepError(
            f"devices on bus {bus:02x} report different CU counts ({sorted(counts)}), which a "
            f"settled card does not do -- the enumeration was read mid-transition"
        )
    return counts.pop()


def read_device_gib(gpu_id: int) -> float:
    """The memory amd-smi device ``gpu_id`` reports, in GiB."""
    return gpu_card.cards_of(_amd_smi_json(["static"]))[gpu_id].memory_mib / 1024


def card_total_gib(device_gib: float | None, device_mode: str) -> float | None:
    """Scale one device's HBM back up to the whole card's."""
    if not device_gib or device_gib <= 0:
        return None
    return device_gib * MODE_PARTITION_COUNTS.get(parse_mode(device_mode), 1)


def select_partition_devices(
    agents: Sequence[HsaAgent],
    layout: PartitionLayout,
    *,
    bus: int,
) -> tuple[int, ...]:
    """Return the HIP indices of the swept card's partitions."""
    is_partition = partition_device_predicate(layout.cu_per_partition)
    found = tuple(a.index for a in agents if a.bus == bus and is_partition(a.cu))
    if len(found) != layout.partitions:
        on_bus = [f"{a.bdf}={a.cu}CU" for a in agents if a.bus == bus]
        raise SweepError(
            f"{layout.mode} implies {layout.partitions} partitions of "
            f"{layout.cu_per_partition} CU on bus {bus:02x}, but HIP reports "
            f"{len(found)}: {', '.join(on_bus) or 'nothing on that bus'}. "
            f"Benchmarking now would measure the wrong silicon."
        )
    return found


# ------------------------------------------------------------- the fan-out


def build_partition_command(
    template: Sequence[str],
    *,
    device: int,
    output_dir: Path,
    layout: PartitionLayout,
    partition_index: int,
) -> list[str]:
    """Substitute per-partition values into a benchmark command template."""
    values = {
        "device": str(device),
        "output_dir": str(output_dir),
        "run_dir": str(output_dir / _ROUND_DIR),
        "mode": layout.mode,
        "partitions": str(layout.partitions),
        "partition_index": str(partition_index),
        "cu": str(layout.cu_per_partition),
    }
    out: list[str] = []
    for token in template:
        for key, value in values.items():
            token = token.replace("{" + key + "}", value)
        out.append(token)
    return out


def suite_command(python_exe: str = sys.executable) -> list[str]:
    """The inference_suite round each partition runs, with placeholders for the fan-out."""
    return [
        python_exe,
        "-m",
        "inference_suite",
        "run",
        "--config",
        "{output_dir}/" + _PARTITION_CONFIG,
        "--run-dir",
        "{run_dir}",
    ]


def read_suite_config(path: Path) -> SuiteConfig:
    """The round every partition runs, refused unless one copy per partition can run side by side."""
    try:
        config = SuiteConfig.from_document(yaml.safe_load(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise SweepError(f"cannot read the suite config {path}: {exc}") from exc
    if len(config.server.gpus) != 1:
        raise SweepError(f"a partition is one device, but {path} serves on GPUs {list(config.server.gpus)}")
    if config.lifecycle.mode is not LifecycleMode.OWN:
        raise SweepError(
            f"{path} has lifecycle {config.lifecycle.mode.value}; the sweep needs own, so every server is gone "
            f"before the next mode is set"
        )
    if config.profile.enabled:
        raise SweepError(f"{path} profiles its round, and a profiled round is never a measurement")
    masks = sorted(_GPU_MASK_ENVS.intersection(config.server.env_inherit))
    if masks:
        raise SweepError(f"{path} lets the server inherit {', '.join(masks)}, which would move it off its partition")
    return config


def partition_config(config: SuiteConfig, run: PartitionRun) -> SuiteConfig:
    """``config`` as ``run``'s partition runs it: its device, its own port, its run_dir, no GPU telemetry."""
    server = replace(config.server, gpus=(run.hsa_device,), port=config.server.port + run.partition_index)
    return replace(
        config,
        server=server,
        telemetry=replace(config.telemetry, gpu=replace(config.telemetry.gpu, enabled=False)),
        paths=replace(config.paths, run_dir=str(run.run_dir)),
    )


def partition_env(
    base: dict[str, str],
    layout: PartitionLayout,
    *,
    device: int,
    streams_per_partition: int,
) -> dict[str, str]:
    """Environment for one partition's benchmark process."""
    env = dict(base)
    pin_cards(env, [device])
    env[PARTITION_MODE_ENV] = layout.mode
    env[PARTITION_COUNT_ENV] = str(layout.partitions)
    env[PARTITION_CU_ENV] = str(layout.cu_per_partition)
    env[PARTITION_STREAMS_ENV] = str(streams_per_partition)
    env[PARTITION_TOTAL_STREAMS_ENV] = str(layout.partitions * streams_per_partition)
    return env


def read_measurement(run_dir: Path) -> dict[str, Any]:
    """One partition's round measurement, or ``{}`` when it left no report.

    Raises ``OSError`` or ``ValueError`` for a report or launch off its contract.
    """
    layout = RunLayout(run_dir)
    if not layout.report.is_file():
        return {}
    report = Report.from_document(read_json_strict(layout.report))
    launch = Launch.from_document(read_json_strict(layout.launch)) if layout.launch.is_file() else None
    return round_measurement(report, launch)


def _measure(run: PartitionRun) -> None:
    """Record ``run``'s measurement, or why it is not one."""
    try:
        measurement = read_measurement(run.run_dir)
    except (OSError, ValueError) as exc:
        run.error = f"unreadable round under {run.run_dir}: {exc}"
        return
    if not measurement:
        run.error = f"no round report under {run.run_dir}"
    elif not measurement["valid_measurement"]:
        run.error = (
            f"round {measurement['run_status']} is not a valid measurement "
            f"({measurement['failed_step']}: {measurement['failure_detail']})"
        )
    else:
        run.measurement = measurement


@dataclass(frozen=True)
class BenchmarkWorkload:
    """The benchmark every partition of every mode runs, where its output goes and how long it may take."""

    template: Sequence[str]
    output_root: Path
    streams_per_partition: int
    timeout_s: float
    suite_config: SuiteConfig | None = None


def run_mode(layout: PartitionLayout, devices: Sequence[int], *, workload: BenchmarkWorkload) -> list[PartitionRun]:
    """Run the benchmark on every partition at once and collect each result."""
    base = dict(os.environ)
    runs: list[PartitionRun] = []
    procs: list[tuple[PartitionRun, subprocess.Popen[str] | None, Any]] = []

    for position, device in enumerate(devices):
        out_dir = workload.output_root / layout.mode.lower() / f"partition{position}"
        out_dir.mkdir(parents=True, exist_ok=True)
        run = PartitionRun(partition_index=position, hsa_device=device, output_dir=out_dir)
        runs.append(run)
        cmd = build_partition_command(
            workload.template,
            device=device,
            output_dir=out_dir,
            layout=layout,
            partition_index=position,
        )
        env = partition_env(base, layout, device=device, streams_per_partition=workload.streams_per_partition)
        log = None
        try:
            if workload.suite_config is not None:
                document = partition_config(workload.suite_config, run).to_document()
                (out_dir / _PARTITION_CONFIG).write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
            log = (out_dir / "benchmark.log").open("w", encoding="utf-8")
            proc = subprocess.Popen(  # nosec B603 - argv built from a template, no shell.
                cmd,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
            )
        except (OSError, ValueError) as exc:
            if log is not None:
                log.close()
            run.error = f"could not launch: {exc}"
            procs.append((run, None, None))
            continue
        procs.append((run, proc, log))

    deadline = time.monotonic() + max(1.0, workload.timeout_s)
    for run, proc, log in procs:
        if proc is None:
            continue
        remaining = max(1.0, deadline - time.monotonic())
        try:
            run.returncode = proc.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=30)
            run.error = f"exceeded the {workload.timeout_s:.0f}s budget"
            run.returncode = -1
        finally:
            if log is not None:
                log.close()
        if run.error:
            continue
        if run.returncode != 0:
            run.error = f"exited {run.returncode}; see {run.output_dir / 'benchmark.log'}"
            continue
        _measure(run)
    return runs


# ------------------------------------------------------------- reporting


def render(results: Sequence[ModeResult], *, entry_mode: str) -> list[str]:
    """Render the comparison an operator reads to choose a mode."""
    lines = ["", "=" * 78, "Compute-partition sweep", "=" * 78, ""]
    measured = [r for r in results if r.measured and r.total() is not None]
    baseline = next((r for r in measured if r.mode == entry_mode), None)
    best = max(measured, key=lambda r: r.total(), default=None)

    lines.append(f"{'mode':<6} {'parts':>5} {'CU':>5} {'throughput':>13} {'vs entry':>9} {'worst lat':>11}")
    lines.append("-" * 78)
    for result in results:
        if not result.measured or result.total() is None:
            why = result.skipped or result.error or "not measured"
            lines.append(f"{result.mode:<6} {'-':>5} {'-':>5} {'-':>13} {'-':>9} {'-':>11}   {why}")
            continue
        layout = result.layout
        total = result.total()
        rel = ""
        if baseline is not None and baseline.total() > 0:
            rel = f"{total / baseline.total():.2f}x"
        latency = result.worst_latency_ms()
        lines.append(
            f"{result.mode:<6} {layout.partitions:>5} "
            f"{layout.cu_per_partition:>5} "
            f"{total:>13.1f} {rel:>9} {(f'{latency:.1f} ms' if latency else '-'):>11}"
        )
    lines.append("")

    if best is None:
        lines.append("No mode produced a measurement, so there is nothing to choose between.")
        lines.append("")
        return lines

    lines.append(f"Fastest measured mode: {best.mode} at {best.total():.1f} aggregate throughput.")
    if baseline is not None and best.mode != baseline.mode:
        gain = best.total() / (baseline.total() or 1.0)
        best_lat = best.worst_latency_ms()
        base_lat = baseline.worst_latency_ms()
        lines.append(
            f"That is {gain:.2f}x the {baseline.mode} the card was in when this started."
            + (
                f" Worst-partition latency moves from {base_lat:.1f} ms to {best_lat:.1f} ms."
                if best_lat and base_lat
                else ""
            )
        )
    lines.append("")
    lines.append(
        "Throughput is the sum over a mode's partitions, all loaded together; a mode is\n"
        "reported only when every one of its partitions returned a measurement. The\n"
        "latency column is the worst partition's mean, not the average of them.\n"
        "\n"
        "This chooses a mode. It does not tune one: run a session in the winning\n"
        "mode to do that, and pass --compute-partition-mode so the session refuses to\n"
        "start if the card is not actually in it."
    )
    lines.append("")
    return lines


def summary_json(results: Sequence[ModeResult], *, entry_mode: str, gpu_id: int) -> dict[str, Any]:
    """Machine-readable form of the same comparison."""
    return {
        "gpu": gpu_id,
        "entry_mode": entry_mode,
        "modes": [
            {
                "mode": r.mode,
                "measured": r.measured,
                "skipped": r.skipped,
                "error": r.error,
                "partitions": r.layout.partitions if r.layout else None,
                "cu_per_partition": r.layout.cu_per_partition if r.layout else None,
                "gib_per_partition": r.layout.gib_per_partition if r.layout else None,
                "aggregate_throughput": r.total(),
                "worst_partition_latency_ms": r.worst_latency_ms(),
                "partition_runs": [
                    {
                        "partition_index": run.partition_index,
                        "hsa_device": run.hsa_device,
                        "returncode": run.returncode,
                        "error": run.error,
                        "output_throughput": to_float(run.measurement.get("output_throughput")),
                        "e2el_mean_ms": to_float(run.measurement.get("e2el_mean_ms")),
                    }
                    for run in r.runs
                ],
            }
            for r in results
        ],
    }


# ------------------------------------------------------------------- main


def resolve_modes(requested: str | None, available: Sequence[str]) -> tuple[str, ...]:
    """Parse the requested mode list, defaulting to what the card reports."""
    if not (requested or "").strip():
        if available:
            return tuple(available)
        raise SweepError(
            "the card reported no partition profiles, so there is no mode list to "
            "default to; name the modes with --modes (and try --sudo, since the "
            "profile query needs privilege)"
        )
    modes: list[str] = []
    for raw in str(requested).replace(",", " ").split():
        # parse_mode refuses an unknown spelling with PartitionError.
        try:
            mode = parse_mode(raw)
        except PartitionError as exc:
            raise SweepError(f"unknown compute-partition mode {raw!r}") from exc
        if mode not in MODE_PARTITION_COUNTS:
            raise SweepError(f"unknown compute-partition mode {raw!r}")
        if mode not in modes:
            modes.append(mode)
    if available:
        rejected = [m for m in modes if m not in available]
        if rejected:
            raise SweepError(
                f"the card does not report support for {', '.join(rejected)}; it lists {', '.join(available)}"
            )
    return tuple(modes)


def _restore_entry_mode(gpu_id: int, entry_mode: str, *, sudo: bool) -> bool:
    """Put the card back in the mode it was found in. True if it could not be."""
    try:
        if read_mode(gpu_id) == entry_mode:
            return False
    except (SweepError, OSError, ValueError) as exc:
        print(f"note: could not read GPU {gpu_id}'s mode ({exc}); attempting the restore anyway")
    try:
        print(f"\nrestoring {entry_mode} on GPU {gpu_id}")
        set_mode(gpu_id, entry_mode, sudo=sudo)
    except Exception as exc:  # noqa: BLE001 - isolation boundary: the entry-mode restore; main exits 3
        traceback.print_exc()
        print(
            f"ERROR: could not restore {entry_mode} on GPU {gpu_id}: {exc}\n"
            f"The card is NOT in the mode it started in. Anything that runs on it now "
            f"will be measured under a shape nobody asked for.",
            file=sys.stderr,
        )
        return True
    return False


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gpu", type=int, default=0, help="Card to repartition and sweep (default 0).")
    ap.add_argument(
        "--modes",
        default="",
        help="Comma-separated modes to try, in order. Default: every mode the card reports.",
    )
    source = ap.add_mutually_exclusive_group()
    source.add_argument(
        "--suite-config",
        type=Path,
        help="inference_suite round config every partition runs, on its own device and port.",
    )
    source.add_argument(
        "--benchmark-command",
        help="Command to run per partition; it must leave an inference_suite run_dir at {run_dir}. "
        "{device} {output_dir} {run_dir} {mode} {partitions} {partition_index} {cu} are substituted.",
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=Path("partition-sweep"),
        help="Where per-partition benchmark output and the summary go; must be absent or empty.",
    )
    ap.add_argument(
        "--streams-per-partition",
        type=int,
        default=2,
        help="Concurrent streams the entrypoint should place on each partition (default 2).",
    )
    ap.add_argument(
        "--per-stream-gib",
        type=float,
        default=0.0,
        help="Per-stream HBM footprint. When given, modes whose partitions provably cannot hold "
        "the streams are skipped instead of being run into an out-of-memory failure.",
    )
    ap.add_argument(
        "--timeout",
        type=float,
        default=3600.0,
        help="Per-mode budget in seconds for the whole fan-out (default 3600).",
    )
    ap.add_argument("--sudo", action="store_true", help="Route privileged amd-smi calls through 'sudo -n'.")
    ap.add_argument("--dry-run", action="store_true", help="Print the plan and exit without changing anything.")
    ap.add_argument(
        "--allow-busy",
        action="store_true",
        help="Proceed even though processes hold a context on the swept card; the set evicts them. "
        "Skips the check entirely, so it is also the way past an amd-smi process payload this "
        "script cannot parse.",
    )
    return ap.parse_args(argv)


class _Card(NamedTuple):
    """What the sweep has to know about the card before it changes anything."""

    entry_mode: str
    bus: int
    total_gib: float | None
    modes: tuple[str, ...]


class _Sweep(NamedTuple):
    """What the sweep produced, and what it could not put back."""

    results: list[ModeResult]
    unexpected: str | None
    restore_failed: bool


def _inspect_card(args: argparse.Namespace) -> _Card:
    """Read the card's current shape and the modes this sweep may set.

    Refuses a card that is in use, and equally one whose use cannot be
    established: repartitioning evicts every context on it, so "unknown" is
    not "idle".
    """
    entry_mode = read_mode(args.gpu)
    bus = card_bus(_amd_smi_json(["list"]), args.gpu)
    card_gib = card_total_gib(read_device_gib(args.gpu), entry_mode)
    try:
        available = supported_modes(_amd_smi_json(["partition", "-a", "-g", str(args.gpu)], sudo=args.sudo))
    except SweepError as exc:
        print(f"note: could not read partition profiles ({exc}); not restricting the mode list")
        available = ()
    modes = resolve_modes(args.modes, available)
    # Scoped to the swept card because that is the only card a set touches.
    if not (args.allow_busy or args.dry_run):
        busy = resident_processes(_amd_smi_json(["process"]))
        if args.gpu not in busy:
            raise SweepError(
                f"amd-smi process listed no GPU {args.gpu}, so whether the card is in use "
                f"is unknown. Repartitioning evicts every context on it, so this refuses "
                f"rather than assume it is idle. Pass --allow-busy to sweep anyway."
            )
        if busy[args.gpu]:
            raise SweepError(
                f"{busy[args.gpu]} process(es) still hold a context on GPU {args.gpu}. "
                f"Repartitioning evicts them, so this refuses rather than killing "
                f"someone's work. Stop them, or pass --allow-busy if they are yours."
            )
    return _Card(entry_mode=entry_mode, bus=bus, total_gib=card_gib, modes=tuple(modes))


def _sweep_modes(args: argparse.Namespace, card: _Card, *, workload: BenchmarkWorkload) -> _Sweep:
    """Set each mode in turn and benchmark it, then put the card back.

    A signal finishes the mode in flight rather than abandoning the card
    mid-sweep, because the restore is what the next job on this node depends
    on. The restore runs whatever ended the sweep.
    """
    results: list[ModeResult] = []
    unexpected: str | None = None
    interrupted = {"flag": False}

    def _on_signal(signum: int, _frame: Any) -> None:
        interrupted["flag"] = True
        print(f"\nsignal {signum} received; finishing the current mode, then restoring {card.entry_mode}.")

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, _on_signal)

    try:
        for mode in card.modes:
            if interrupted["flag"]:
                results.append(ModeResult(mode=mode, skipped="interrupted before this mode ran"))
                continue
            result = ModeResult(mode=mode)
            results.append(result)
            print(f"\n--- {mode} ---")
            try:
                _benchmark_mode(args, card, result, workload=workload)
            except (SweepError, PartitionError) as exc:
                result.error = str(exc)
                print(f"  failed: {exc}")
            except Exception as exc:  # noqa: BLE001 - isolation boundary: the mode in flight; restore and report still run
                # Everything this script anticipates arrives as a SweepError or a PartitionError.
                unexpected = f"{type(exc).__name__}: {exc}"
                result.error = f"unexpected error: {unexpected}"
                print(f"  aborted: {result.error}", file=sys.stderr)
                traceback.print_exc()
                break
    finally:
        restore_failed = _restore_entry_mode(args.gpu, card.entry_mode, sudo=args.sudo)

    return _Sweep(results=results, unexpected=unexpected, restore_failed=restore_failed)


def _benchmark_mode(args: argparse.Namespace, card: _Card, result: ModeResult, *, workload: BenchmarkWorkload) -> None:
    """Set one mode and run the workload once per partition, recording both."""
    set_mode(args.gpu, result.mode, sudo=args.sudo)
    agents = read_hsa_agents()
    cu = partition_cu_on_bus(agents, card.bus)
    gib = None if card.total_gib is None else card.total_gib / MODE_PARTITION_COUNTS[result.mode]
    layout = layout_for(result.mode, cu_per_partition=cu, gib_per_partition=gib)
    result.layout = layout
    if args.per_stream_gib > 0 and not fits_in_partition(args.per_stream_gib, layout, args.streams_per_partition):
        result.skipped = (
            f"{args.streams_per_partition} x {args.per_stream_gib:.1f} GiB will not fit a "
            f"{layout.gib_per_partition:.1f} GiB partition"
        )
        print(f"  skipped: {result.skipped}")
        return
    devices = select_partition_devices(agents, layout, bus=card.bus)
    print(f"  {layout.partitions} partition(s) of {layout.cu_per_partition} CU at HIP devices {list(devices)}")
    result.runs = run_mode(layout, devices, workload=workload)
    ok = sum(1 for r in result.runs if r.ok)
    print(f"  {ok}/{len(result.runs)} partition(s) reported")
    for run in result.runs:
        if run.error:
            print(f"    partition {run.partition_index} (HIP {run.hsa_device}): {run.error}")


def _write_report(sweep: _Sweep, *, entry_mode: str, gpu_id: int, output_root: Path) -> str | None:
    """Render and persist the sweep, and say what went wrong writing it.

    A full disk or an unrenderable result must not cost the caller the exit
    code, which is the one thing it cannot reconstruct for itself -- least of
    all the code saying the card was left in the wrong mode.
    """
    summary = output_root / "sweep_summary.json"
    try:
        print("\n".join(render(sweep.results, entry_mode=entry_mode)))
        summary.write_text(
            json.dumps(summary_json(sweep.results, entry_mode=entry_mode, gpu_id=gpu_id), indent=2, sort_keys=True)
            + "\n",
            encoding="utf-8",
        )
        print(f"wrote {summary}")
    except OSError as exc:
        traceback.print_exc()
        print(f"ERROR: could not write the report to {summary}: {exc}", file=sys.stderr)
        return sweep.unexpected or f"{type(exc).__name__}: {exc}"
    return sweep.unexpected


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)

    suite_config: SuiteConfig | None = None
    if args.benchmark_command:
        template: list[str] = shlex.split(args.benchmark_command)
    elif args.suite_config:
        template = suite_command()
        try:
            suite_config = read_suite_config(args.suite_config)
        except SweepError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
    else:
        print("ERROR: one of --suite-config or --benchmark-command is required.", file=sys.stderr)
        return 2
    if args.streams_per_partition < 1:
        print("ERROR: --streams-per-partition must be at least 1.", file=sys.stderr)
        return 2
    output_root = args.output_dir.expanduser().resolve()
    # Each partition's round refuses a non-empty run_dir, so a reused root would cycle the card and measure nothing.
    if output_root.exists() and any(output_root.iterdir()):
        print(f"ERROR: --output-dir {output_root} is not empty; give each sweep a fresh directory.", file=sys.stderr)
        return 2

    try:
        card = _inspect_card(args)
    except (SweepError, PartitionError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except Exception:  # noqa: BLE001 - outermost CLI main: card inspection before any change
        # Nothing has been set at this point, so there is no card to restore -- but the exit code still has to mean
        # something. 2 is for a refusal this script decided on, so an unmodelled failure gets its own code rather than
        # borrowing that one.
        traceback.print_exc()
        print("ERROR: unexpected error while reading the card; nothing was changed.", file=sys.stderr)
        return 4

    print(f"GPU {args.gpu} on PCI bus {card.bus:02x} is in {card.entry_mode}; sweeping {', '.join(card.modes)}.")
    if args.dry_run:
        print("\n--dry-run: nothing will be set. Planned per mode:")
        for mode in card.modes:
            partitions = MODE_PARTITION_COUNTS[mode]
            print(f"  {mode:<4} set GPU {args.gpu}, then {partitions} concurrent benchmark(s), one per partition")
        print(f"\nCommand template: {' '.join(template)}")
        print(f"Would restore {card.entry_mode} on exit.")
        return 0

    output_root.mkdir(parents=True, exist_ok=True)
    workload = BenchmarkWorkload(
        template=template,
        output_root=output_root,
        streams_per_partition=args.streams_per_partition,
        timeout_s=args.timeout,
        suite_config=suite_config,
    )
    sweep = _sweep_modes(args, card, workload=workload)
    unexpected = _write_report(sweep, entry_mode=card.entry_mode, gpu_id=args.gpu, output_root=output_root)

    # A card left in the wrong shape outranks everything else: it mislabels whatever runs on the node next, not just
    # this sweep.
    if sweep.restore_failed:
        return 3
    if unexpected:
        print(f"ERROR: sweep stopped on an unexpected error ({unexpected}).", file=sys.stderr)
        return 4
    return 0 if any(r.measured for r in sweep.results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
