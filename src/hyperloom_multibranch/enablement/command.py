# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Run one enablement on this machine's cards, from its settings to the handover it leaves.

:func:`prepared` checks, before anything is written, what a run needs of this machine: LLM access, the image its
tests are measured on, the model, the framework's source and the agent CLI. :func:`run` then builds the bench in the
run's directory, drives the repair until the combo is enabled, the repair stops, the hours run out or a stop signal
arrives, and writes the handover whichever it was.

The image the tests are measured on is pinned once more after each install a round makes in this environment
(:class:`_Stages`): the stack its packages were replaced on is another stack, whatever a launcher named it, so from
there the run measures under the identity of the stack this machine runs.

``<out>/handover`` is what the run hands over. Everything else below ``<out>`` is its working files: the bench's
session directory under ``work`` (and, after each install, a new one under ``work-N``), with the tests' output, the
specialists' sessions and the bring-up records, and the run's log.
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from hyperloom.bringup import resolve_trees
from hyperloom.common.launch_info import LaunchInfo, emit_launch_info
from hyperloom.inference_optimizer.session.paths import workspace_root
from hyperloom.inference_optimizer.session.session_paths import fs_safe_id
from hyperloom.measure.compile import LocalBlobStore
from hyperloom.measure.pins import IMAGE_DIGEST_VAR, IMAGE_REF_VAR, PinnedImage
from hyperloom.measure.stack_identity import StackProbeError, stack_identity
from hyperloom_multibranch.enablement.driver import Combo, Driver, Ending
from hyperloom_multibranch.enablement.grading import Records
from hyperloom_multibranch.enablement.handover import VERDICT_FILE, handover_dir, write_handover
from hyperloom_multibranch.enablement.installs import Installer
from hyperloom_multibranch.enablement.settings import EnablementSettings
from hyperloom_multibranch.enablement.setup_commands import SetupRunner, run_in_shell
from hyperloom_multibranch.enablement.verdict import StopReason
from hyperloom_multibranch.scheduling.clock import Clock
from hyperloom_multibranch.scheduling.layout import SESSION_TIMESTAMP_FORMAT, SessionLayout, create_session
from hyperloom_multibranch.scheduling.local_peers import (
    LocalCards,
    MeasurementHost,
    machine_cards,
    measurement_host,
    require_framework_package,
    require_local_model,
    specialist_command,
)
from hyperloom_multibranch.scheduling.processes import adopting_orphans
from hyperloom_multibranch.scheduling.session_environment import (
    name_local_storage,
    require_llm_access,
    require_workload_switch,
)
from hyperloom_multibranch.scheduling.session_image import pin_local_image, record_stack
from hyperloom_multibranch.scheduling.settings import session_early_stop
from hyperloom_multibranch.scheduling.specialist_reach import require_specialist_reach
from hyperloom_multibranch.scheduling.stops import StopSignals

if TYPE_CHECKING:
    from hyperloom_multibranch.enablement.bench import Stage
    from hyperloom_multibranch.specialist.agent_session import AgentCommand

log = logging.getLogger(__name__)

#: Created exclusively in the run's directory for as long as a run works in it; holds the pid that took it.
LOCK_FILE = "enablement.lock"
LOG_FILE = "enablement.log"
OUT_PREFIX = "enablement-"
_WORK_DIR = "work"
_RECORDS_DIR = "bringup"
_ROUNDS_DIR = "rounds"
_SECONDS_PER_HOUR = 3600.0


@dataclass(frozen=True)
class Prepared:
    """A run that may start: its settings, the directory it is left in, what its tests are measured on and the agent
    CLI its specialists run."""

    settings: EnablementSettings
    out: Path
    host: MeasurementHost
    pinned: PinnedImage
    command: AgentCommand


def prepared(settings: EnablementSettings) -> Prepared:
    """Check what a run of ``settings`` needs of this machine, and pin the image its tests are measured on. Writes
    nothing but the storage a local session names for its runners.

    Raises:
        ValueError: The environment names another workload than the settings, or an agent backend that cannot run.
        EnvironmentIncomplete: The LLM credentials or the local storage are not usable.
        PeersUnavailable: The image cannot be pinned, or the model, the framework's source, the cards or the agent CLI
            are not on this machine.
    """
    workload = settings.workload
    require_workload_switch(workload, os.environ)
    require_llm_access(os.environ)
    pinned = pin_local_image(workload.framework, None)
    workspace = workspace_root()
    name_local_storage(os.environ, workspace, None)
    require_local_model(workload)
    host = measurement_host(os.environ, LocalCards(machine_cards()))
    require_framework_package(workload.framework)
    command = specialist_command(os.environ)
    stamp = datetime.now(tz=timezone.utc).strftime(SESSION_TIMESTAMP_FORMAT)
    out = settings.out or workspace / fs_safe_id(workload.model_basename) / f"{OUT_PREFIX}{stamp}"
    return Prepared(settings, out.absolute(), host, pinned, command)


def run(ready: Prepared, launch_info_file: Path | None) -> int:
    """Run ``ready`` to its handover and return the exit code its verdict gives: 0 for an enabled combo, 1 otherwise.
    The caller holds :data:`LOCK_FILE` in ``ready.out``."""
    with adopting_orphans():
        return asyncio.run(_run(ready, launch_info_file))


@dataclass
class _Stages:
    """Builds the measuring half of the run's session on the stack this machine runs: on the image ``ready`` pinned
    first, then, after an install, on the stack as it is pinned then. ``pinned`` is the image the tests are measured
    on now, ``layout`` the directory of the session they are measured in, and ``blobs`` the one store every stage's
    patches are kept in."""

    ready: Prepared
    pinned: PinnedImage
    layout: SessionLayout = field(init=False)
    blobs: LocalBlobStore = field(init=False)
    _built: list[Stage] = field(default_factory=list, init=False)

    def first(self) -> Stage:
        return self._on(self.ready.host)

    async def again(self) -> Stage:
        for name in (IMAGE_REF_VAR, IMAGE_DIGEST_VAR):
            os.environ.pop(name, None)
        self.pinned = await asyncio.to_thread(pin_local_image, self.ready.settings.workload.framework, None)
        return self._on(measurement_host(os.environ, LocalCards(machine_cards())))

    def _on(self, host: MeasurementHost) -> Stage:
        from hyperloom_multibranch.enablement.bench import BenchSetup, stage_on

        settings, built = self.ready.settings, self._built
        workload = settings.workload
        work = self.ready.out / (f"{_WORK_DIR}-{len(built)}" if built else _WORK_DIR)
        self.layout = create_session(work, workload.model_basename, Clock())
        record_stack(self.layout, self.pinned)
        require_specialist_reach(self.layout.branches)
        if not built:
            self.blobs = LocalBlobStore(self.layout.blobs)
        setup = BenchSetup(
            self.layout,
            workload,
            self.blobs,
            settings.reference_script,
            settings.inferencex_commit,
            session_early_stop(os.environ),
        )
        built.append(stage_on(host, setup, built[0].measured.frozen.launch if built else None))
        return built[-1]

    def stack_changed(self) -> str:
        """The facts of the stack the tests are measured on that this machine no longer shows, ``""`` for none; an
        image the launcher named is its statement, which no probe checks."""
        if self.pinned.stack is None:
            return ""
        before = self.pinned.stack.facts
        try:
            now = stack_identity(self.ready.settings.workload.framework).facts
        except StackProbeError as exc:
            return f"the stack can no longer be identified: {exc}"
        return ", ".join(sorted(name for name in before.keys() | now.keys() if before.get(name) != now.get(name)))

    def facts(self) -> Mapping[str, str]:
        """The facts of the stack this machine runs now, none when a launcher named the image the tests are measured
        on. Blocks."""
        if self.pinned.stack is None:
            return {}
        return stack_identity(self.ready.settings.workload.framework).facts


async def _run(ready: Prepared, launch_info_file: Path | None) -> int:
    from hyperloom_multibranch.enablement.bench import LocalBench

    out, workload = ready.out, ready.settings.workload
    handler = logging.FileHandler(out / LOG_FILE, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.getLogger().addHandler(handler)
    _announce(ready, launch_info_file)
    stages = _Stages(ready, ready.pinned)
    bench = await LocalBench.on(stages.first(), ready.command, stages.again)
    try:
        rounds = stages.layout.root / _ROUNDS_DIR
        driver = Driver(
            bench,
            Combo(workload, await asyncio.to_thread(resolve_trees)),
            Records(out, stages.layout.root / _RECORDS_DIR),
            rounds,
            SetupRunner(rounds, run_in_shell),
            Installer(workload.framework, rounds),
            stages.stack_changed,
        )
        ending = await _until_stopped(driver, ready.settings.max_hours)
    finally:
        await bench.close()
    facts = await asyncio.to_thread(stages.facts) if ending.left.steps or ending.left.files else {}
    directory = write_handover(out, ending, stages.blobs, facts)
    verdict = ending.verdict
    reason = "" if verdict.stop_reason is None else f" ({verdict.stop_reason.value}: {verdict.detail})"
    log.info("enablement: %s%s; handed over in %s", "enabled" if verdict.enabled else "not enabled", reason, directory)
    return verdict.exit_code


def _announce(ready: Prepared, launch_info_file: Path | None) -> None:
    """Tell a launcher that started this process detached where the run is left: its directory on one stdout line,
    then the launch line, whose ``manifest`` is the verdict the run will write."""
    out, workload = ready.out, ready.settings.workload
    print(out, flush=True)
    info = LaunchInfo(
        pid=os.getpid(),
        session_dir=out,
        session_id=out.name,
        run_log=str(out / LOG_FILE),
        manifest=handover_dir(out) / VERDICT_FILE,
        gpu_type=workload.gpu_type,
        framework=workload.framework,
        model=workload.model,
    )
    emit_launch_info(info, launch_info_file=launch_info_file)


async def _until_stopped(driver: Driver, max_hours: float) -> Ending:
    """The ending ``driver`` reaches, or the one it is cut short with when a stop signal arrives or ``max_hours``
    (0 for no limit) pass first."""
    signals = StopSignals()
    signals.install()
    repair, stop = asyncio.ensure_future(driver.run()), asyncio.ensure_future(signals.wait())
    try:
        timeout = max_hours * _SECONDS_PER_HOUR or None
        await asyncio.wait({repair, stop}, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
    finally:
        stop.cancel()
        signals.uninstall()
    if repair.done():
        return repair.result()
    repair.cancel()
    await asyncio.gather(repair, return_exceptions=True)
    if signals.received is not None:
        return driver.stopped(StopReason.SIGNAL, f"stopped by signal {signals.received}")
    return driver.stopped(StopReason.TIME_EXHAUSTED, f"the {max_hours:g} hours of --max-hours passed")


__all__ = ["LOCK_FILE", "LOG_FILE", "Prepared", "prepared", "run"]
