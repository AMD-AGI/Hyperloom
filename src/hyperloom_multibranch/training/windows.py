# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A multi-node window: nodes booked for one batch of measurements, checked, measured on with no agent in the loop,
and given back.

A window measures its arms, the root first, on the same nodes (:func:`run_window`):

1. **Book.** One rgpu session of :attr:`WindowPlan.nodes` nodes on the plan's cluster, its quarantined nodes left
   out.
2. **Preflight.** Primus's node smoke on every node and, across several nodes, its inter-node all-reduce and all-to-all
   bandwidth (the bench script's ``smoke`` and ``netcheck`` modes), judged by :func:`~.preflight.window_verdict`
   against the cluster's :class:`~.preflight.NetBaseline` and :class:`~.preflight.Quarantine`. A window that fails is
   NOT MEASURED: its failing nodes are quarantined (the next booking leaves them out), nothing is measured, and the
   nodes are given back at once.
3. **Warm-up.** One short throughput run of the root, discarded: the container's first run compiles. A root that
   fails it twice (out of memory, a layout the framework refuses) stops the window: every run would fail the same way.
4. **Measure.** :attr:`WindowPlan.repeats` rounds of one throughput run of every arm, each round's order rotated so no
   arm always runs first; an arm whose run failed (a run the nodes failed is run once more by the runner) is measured
   no more, and the root's doing so, or the window's charged GPU-hours reaching its cap, stops the window; an arm's gain is the mean of its paired ratios to the root's run in the same round, and the
   bar is the training rule's, from the spread of the root's runs (:func:`~.rulegate.training.training_bar_pct`).
5. **Loss check.** With :attr:`WindowPlan.loss_check`, two loss runs of the root and one of each other arm: a change
   whose numerics depend on the data- or expert-parallel width shows here first.
6. **Release**, whatever happened, and, once the nodes were held, ``window.json`` with the arms' readings and verdicts, the preflight, the queue
   wait and the GPU-hours the window cost (at the cluster's charge: a large-QoS hour counts twice on cluster-b).

An arm is a tree with the root's commit as its root (a campaign's kept tree, or the root itself) and, for a sweep of
host settings such as the communication library's, environment the window adds to its runs.

``python -m hyperloom_multibranch.training.windows`` runs one window from the command line.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import statistics
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hyperloom_multibranch.rulegate.inferencex import DispersionThreshold
from hyperloom_multibranch.rulegate.training import TrainingBaseline, training_bar_pct
from hyperloom.contracts.measurement import FailureClass
from hyperloom.contracts.measurement import LossCurve
from hyperloom_multibranch.training.executor import LOSS, NETCHECK, PERF, SMOKE, RunFailed, loss_curve
from hyperloom_multibranch.training.planner import TrainingJob
from hyperloom_multibranch.training.preflight import (
    NetBaseline,
    Quarantine,
    SmokeVerdict,
    read_inter_node,
    read_smoke,
    window_verdict,
)
from hyperloom_multibranch.training.runner import Runner, RunnerConfig, perf, transport_of
from hyperloom_multibranch.training.transport import Transport

logger = logging.getLogger(__name__)

MEASURED, NOT_MEASURED = "measured", "not measured"
FASTER, SLOWER, SAME = "faster", "slower", "same"
#: The iterations of the warm-up run.
WARMUP_ITERS = "10"
#: The seconds before a failed run is run again.
RETRY_PAUSE = 30


@dataclass(frozen=True)
class Arm:
    """One configuration a window measures: its name, its tree and the environment the window adds to its runs."""

    name: str
    tree: Path
    envs: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class WindowPlan:
    """What a window books and measures: its name, its nodes, their cluster and account, the allocation's hours, what
    an hour of one GPU there is charged as, the GPUs of a node, the measuring rounds, whether it checks the arms'
    loss and over how many iterations, its arms, the root first, and the charged GPU-hours past which it starts no more
    runs (None: no cap)."""

    def charged(self, seconds: float) -> float:
        """What holding the window's nodes for ``seconds`` is charged, in GPU-hours."""

        return seconds / 3600 * self.nodes * self.gpus_per_node * self.charge

    name: str
    nodes: int
    cluster: str
    arms: tuple[Arm, ...]
    account: str = ""
    hours: float = 2.0
    charge: float = 1.0
    gpus_per_node: int = 8
    repeats: int = 3
    loss_check: bool = True
    max_gpu_hours: float | None = None
    loss_iters: int = 10

    def __post_init__(self) -> None:
        if len(self.arms) < 2 or len({arm.name for arm in self.arms}) != len(self.arms):
            raise ValueError("a window measures the root and at least one other arm, each by a name of its own")
        if self.repeats < 2:
            raise ValueError("a window's bar needs at least two runs of the root")


class RunLengths:
    """How long a throughput run took at a scale (its nodes and its ``HL_SCALE_ARGS``), kept in a JSON file:
    ``{scale: [seconds, ...]}``, the most recent :data:`KEPT_LENGTHS` of each."""

    def __init__(self, path: Path) -> None:
        self._path = path

    @staticmethod
    def scale(nodes: int, scale_args: str) -> str:
        return f"{nodes}|{scale_args}"

    def seconds(self, scale: str) -> float | None:
        """The median length of a throughput run at ``scale``, None before one was measured there."""

        held = json.loads(self._path.read_text()).get(scale) if self._path.is_file() else None
        return statistics.median(held) if held else None

    def add(self, scale: str, seconds: float) -> None:
        held = json.loads(self._path.read_text()) if self._path.is_file() else {}
        held[scale] = [*held.get(scale, []), round(seconds, 1)][-KEPT_LENGTHS:]
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(held, indent=1) + "\n")


#: The run lengths kept for each scale.
KEPT_LENGTHS = 10


@dataclass(frozen=True)
class WindowState:
    """What windows on a cluster share: its network baseline, its quarantined nodes and the run lengths measured at
    each scale."""

    baseline: NetBaseline
    quarantine: Quarantine
    lengths: RunLengths

    @classmethod
    def at(cls, directory: Path) -> WindowState:
        return cls(
            NetBaseline(directory / "net-baseline.json"),
            Quarantine(directory / "quarantine.json"),
            RunLengths(directory / "run-lengths.json"),
        )


def rounds(names: Sequence[str], repeats: int) -> list[list[str]]:
    """The order of each measuring round: every arm once, rotated by one each round."""

    return [[*names[r % len(names) :], *names[: r % len(names)]] for r in range(repeats)]


def paired_gains(readings: Mapping[str, Sequence[float | None]], root: str) -> dict[str, float | None]:
    """Each arm's gain over the root, in percent: the mean of its ratios to the root's reading in the same round, over
    the rounds where both were measured (None when there are none)."""

    gains: dict[str, float | None] = {}
    for name, values in readings.items():
        if name == root:
            continue
        ratios = [value / base for value, base in zip(values, readings[root]) if value is not None and base is not None]
        gains[name] = 100.0 * (statistics.fmean(ratios) - 1.0) if ratios else None
    return gains


def verdict(gain: float | None, bar_pct: float) -> str | None:
    if gain is None:
        return None
    return FASTER if gain >= bar_pct else SLOWER if gain <= -bar_pct else SAME


def _smoke(runner: Runner, root: Arm, out: Path) -> SmokeVerdict:
    try:
        runner.run(root.tree, SMOKE, TrainingJob(()), out)
    except RunFailed as failed:
        logger.warning("the node smoke check failed to run: %s", failed)
    # The last node's outputs are both the run's and that node's: one report per host.
    reports = list({path.name: json.loads(path.read_text()) for path in (out / SMOKE).rglob("smoke/*.json")}.values())
    if not reports:
        return SmokeVerdict((), {"(every node)": ("the node smoke check wrote no report",)})
    return read_smoke(reports)


def _netcheck(runner: Runner, root: Arm, out: Path) -> dict[tuple[str, int, int], float]:
    try:
        runner.run(root.tree, NETCHECK, TrainingJob(()), out)
    except RunFailed as failed:
        logger.warning("the inter-node preflight failed to run: %s", failed)
    reports = sorted((out / NETCHECK).rglob("preflight.md"))
    return read_inter_node(reports[0].read_text()) if reports else {}


def preflight(runner: Runner, plan: WindowPlan, state: WindowState, out: Path) -> dict[str, Any]:
    """The window's preflight: its smoke verdict, its inter-node bandwidths, and whether it may be measured on. A
    window that may records its bandwidths in the cluster's baseline; one that may not quarantines its failing nodes."""

    smoke = _smoke(runner, plan.arms[0], out)
    bandwidths = _netcheck(runner, plan.arms[0], out) if plan.nodes > 1 and smoke.ok else {}
    ok, reasons = window_verdict(smoke, bandwidths, state.baseline.values(), state.quarantine.hosts())
    if plan.nodes > 1 and smoke.ok and not bandwidths:
        ok, reasons = False, (*reasons, "the inter-node preflight reported no bandwidth")
    if ok:
        state.baseline.record(bandwidths)
    for host, why in smoke.failing.items():
        if host != "(every node)":
            state.quarantine.add(host, "; ".join(why))
    return {
        "ok": ok,
        "reasons": list(reasons),
        "passing": list(smoke.passing),
        "failing": {host: list(why) for host, why in smoke.failing.items()},
        "bandwidths": {f"{op}|{nodes}|{size}": value for (op, nodes, size), value in bandwidths.items()},
    }


def _arm_runner(base: Runner, arm: Arm, transport: Transport) -> Runner:
    if not arm.envs:
        return base
    return Runner(dataclasses.replace(base.config, envs={**base.config.envs, **arm.envs}), transport, base.home)


class _Stop(Exception):
    """The window measures no more: its reason."""


def measure(
    runners: Mapping[str, Runner],
    arms: Sequence[Arm],
    plan: WindowPlan,
    out: Path,
    started: float,
    lengths: RunLengths | None = None,
) -> dict[str, Any]:
    """The arms' throughput and peak memory, :func:`rounds` of one run each; the root's runs set the bar.

    An arm whose run failed (the runner having run once more a run the nodes failed) is measured no more; when that
    arm is the root, or the window's charged GPU-hours reach :attr:`WindowPlan.max_gpu_hours`, the window stops
    (``stopped`` says why). Each run's length is kept in ``lengths``; once the first is known, a window whose runs
    would not all end within its cap and its allocation stops at once (:func:`_fits`), rather than when either cuts it
    short."""

    trees = {arm.name: arm.tree for arm in arms}
    readings: dict[str, list[float | None]] = {arm.name: [None] * plan.repeats for arm in arms}
    peaks: dict[str, float] = {}
    failures: dict[str, list[str]] = {}
    dropped: set[str] = set()
    root = arms[0].name

    config = runners[root].config
    scale = RunLengths.scale(config.nodes, config.envs.get("HL_SCALE_ARGS", ""))
    planned = plan.repeats * len(arms) + (len(arms) + 1 if plan.loss_check else 0)
    done = 0

    def run(name: str, r: int) -> None:
        nonlocal done
        if plan.max_gpu_hours is not None and plan.charged(time.time() - started) >= plan.max_gpu_hours:
            raise _Stop(f"the window reached its cap of {plan.max_gpu_hours:g} charged GPU-hours")
        # The runner runs once more a run the nodes failed: a failure here is the arm's own, or the nodes' twice.
        begun = time.time()
        summary = perf(runners[name], trees[name], out / f"r{r + 1}-{name}", None)
        done += 1
        if summary["status"] == "ok":
            if lengths is not None:
                lengths.add(scale, time.time() - begun)
            if done == 1:
                _fits(plan, time.time() - started, time.time() - begun, planned - done)
            readings[name][r] = float(summary["tokens_per_sec_per_gpu"])
            if "peak_mem_gb" in summary:
                peaks[name] = max(peaks.get(name, 0.0), float(summary["peak_mem_gb"]))
            return
        failures.setdefault(name, []).append(f"{summary.get('blame')}: {summary.get('error')}")
        dropped.add(name)
        if name == root:
            raise _Stop("the root failed: no arm can be compared")

    stopped = None
    try:
        for r, order in enumerate(rounds([arm.name for arm in arms], plan.repeats)):
            for name in order:
                if name not in dropped:
                    run(name, r)
    except _Stop as stop:
        stopped = str(stop)
    root_runs = [value for value in readings[root] if value is not None]
    bar = training_bar_pct(DispersionThreshold(tuple(root_runs))) if len(root_runs) >= 2 else None
    gains = paired_gains(readings, root)
    return {
        "readings": readings,
        "peaks": peaks,
        "failures": failures,
        "dropped": sorted(dropped),
        "stopped": stopped,
        "bar_pct": bar,
        "gains_pct": gains,
        "verdicts": {name: verdict(gain, bar) if bar is not None else None for name, gain in gains.items()},
    }


def _fits(plan: WindowPlan, elapsed: float, run_seconds: float, runs_left: int) -> None:
    """Raises :class:`_Stop` when ``runs_left`` more runs of ``run_seconds`` each would end the window past its cap of
    charged GPU-hours or past its allocation's hours: a window either cuts short has spent its hours on a comparison
    it cannot finish."""

    ends = elapsed + runs_left * run_seconds
    if plan.max_gpu_hours is not None and plan.charged(ends) > plan.max_gpu_hours:
        raise _Stop(
            f"at {run_seconds:.0f} s a run, its {runs_left} runs left would end the window at "
            f"{plan.charged(ends):.0f} charged GPU-hours, past its cap of {plan.max_gpu_hours:g}"
        )
    if ends > plan.hours * 3600:
        raise _Stop(
            f"at {run_seconds:.0f} s a run, its {runs_left} runs left would end the window "
            f"{ends / 3600:.1f} h after its nodes were ready, past their {plan.hours:g} h"
        )


def loss_check(runners: Mapping[str, Runner], arms: Sequence[Arm], out: Path, iters: int) -> dict[str, Any]:
    """Two loss runs of the root, the reference, and one of each other arm, held to it, each ``iters`` iterations."""

    root = arms[0]
    length = {"HL_ITERS": str(iters)}
    try:
        curves = [
            loss_curve(runners[root.name].run(root.tree, LOSS, TrainingJob((), length), out / f"{root.name}-{n}"))
            for n in (1, 2)
        ]
    except RunFailed as failed:
        return {"error": f"the root's loss runs failed: {failed}"}
    reference = TrainingBaseline.of_runs(curves, None)
    checked: dict[str, Any] = {}
    for arm in arms[1:]:
        runner = runners[arm.name]
        try:
            job, _ = runner.job(arm.tree)
            job = dataclasses.replace(job, envs={**job.envs, **length})
            diverged = reference.diverged(loss_curve(runner.run(arm.tree, LOSS, job, out / arm.name)))
        except RunFailed as failed:
            checked[arm.name] = {"passed": False, "reason": failed.reason}
            continue
        checked[arm.name] = {"passed": not diverged, "reason": ", ".join(diverged)}
    return checked


def _warm_up(runner: Runner, root: Arm, out: Path, record: dict[str, Any]) -> bool:
    """One short run of the root, discarded; whether the window goes on. A root that fails here twice (an
    out-of-memory, a layout the framework refuses) would fail every measured run: the window stops."""

    for attempt in (1, 2):
        try:
            runner.run(root.tree, PERF, TrainingJob((), {"HL_ITERS": WARMUP_ITERS}), out / f"try{attempt}")
            return True
        except RunFailed as failed:
            logger.warning("the window's warm-up run %s failed: %s", attempt, failed)
            if failed.failure is not FailureClass.CANDIDATE:
                return True
            record["stopped"] = f"the root's warm-up failed: {failed.reason}"
            time.sleep(RETRY_PAUSE)
    return False


#: What a held window measures once its preflight passed: given its arms' runners, its record to fill and the time
#: its nodes were ready.
Measurement = Callable[[Mapping[str, Runner], dict[str, Any], float], None]


def _held(plan: WindowPlan, config: RunnerConfig, state: WindowState, out: Path, measurement: Measurement) -> dict:
    """Book the window's nodes, check them, run ``measurement`` on them, release them, and write the record."""

    out.mkdir(parents=True, exist_ok=True)
    config = dataclasses.replace(
        config,
        nodes=plan.nodes,
        cluster=plan.cluster,
        account=plan.account,
        hours=plan.hours,
        record=str(out / "rgpu_session"),
        memory_gb=0.0,
        exclude=tuple(sorted(state.quarantine.hosts())),
    )
    transport = transport_of(config, out)
    base = Runner(config, transport, out)
    record: dict[str, Any] = {"name": plan.name, "nodes": plan.nodes, "cluster": plan.cluster, "status": NOT_MEASURED}
    booked = time.time()
    ready = None
    try:
        transport.start()
        ready = time.time()
        record["queue_seconds"] = transport.queue_seconds if transport.queue_seconds is not None else ready - booked
        record["hosts"] = list(transport.hosts)
        record["preflight"] = preflight(base, plan, state, out / "preflight")
        if record["preflight"]["ok"]:
            measurement({arm.name: _arm_runner(base, arm, transport) for arm in plan.arms}, record, ready)
    finally:
        transport.close()
        held = (time.time() - ready) / 3600 if ready is not None else 0.0
        record["held_hours"] = held
        record["gpu_hours"] = held * plan.nodes * plan.gpus_per_node * plan.charge
        # A window that never got its nodes leaves no record: booked again, it runs.
        if ready is not None:
            (out / "window.json").write_text(json.dumps(record, indent=1) + "\n")
    return record


def run_window(plan: WindowPlan, config: RunnerConfig, state: WindowState, out: Path) -> dict[str, Any]:
    """Book, check, measure and release one window that compares its arms with its root (see the module docstring);
    returns and writes its record."""

    def compare(runners: Mapping[str, Runner], record: dict[str, Any], ready: float) -> None:
        if not _warm_up(runners[plan.arms[0].name], plan.arms[0], out / "warmup", record):
            return
        record.update(measure(runners, plan.arms, plan, out / "runs", ready, state.lengths))
        if plan.loss_check and not record["stopped"]:
            record["loss"] = loss_check(runners, plan.arms, out / "loss", plan.loss_iters)
        root_runs = [value for value in record["readings"][plan.arms[0].name] if value is not None]
        record["status"] = MEASURED if len(root_runs) >= 2 else NOT_MEASURED

    return _held(plan, config, state, out, compare)


def trial(
    runners: Mapping[str, Runner],
    arms: Sequence[Arm],
    plan: WindowPlan,
    out: Path,
    started: float,
    lengths: RunLengths | None = None,
) -> dict:
    """Each arm on its own: :attr:`WindowPlan.repeats` rounds of one throughput run each, its speed and peak memory.
    An arm that fails is tried no more: a layout that runs out of memory or that the framework refuses fails the same
    way every time. No arm is a reference, so none failing stops the trial; its cap does. Each run's length is kept in
    ``lengths`` at its arm's scale."""

    readings: dict[str, list[float | None]] = {arm.name: [None] * plan.repeats for arm in arms}
    peaks: dict[str, float] = {}
    failures: dict[str, str] = {}
    stopped = None
    for r in range(plan.repeats):
        for arm in arms:
            if arm.name in failures:
                continue
            if plan.max_gpu_hours is not None and plan.charged(time.time() - started) >= plan.max_gpu_hours:
                stopped = f"the window reached its cap of {plan.max_gpu_hours:g} charged GPU-hours"
                break
            begun = time.time()
            summary = perf(runners[arm.name], arm.tree, out / f"r{r + 1}-{arm.name}", None)
            if summary["status"] != "ok":
                failures[arm.name] = f"{summary.get('blame')}: {summary.get('error')}"
                continue
            if lengths is not None:
                lengths.add(RunLengths.scale(plan.nodes, arm.envs.get("HL_SCALE_ARGS", "")), time.time() - begun)
            readings[arm.name][r] = float(summary["tokens_per_sec_per_gpu"])
            if "peak_mem_gb" in summary:
                peaks[arm.name] = max(peaks.get(arm.name, 0.0), float(summary["peak_mem_gb"]))
        if stopped:
            break
    return {"readings": readings, "peaks": peaks, "failures": failures, "stopped": stopped}


#: A convergence run's verdict: the kept tree's mean loss over its last tenth of iterations may exceed the root's by at
#: most this much (Primus's convergence gate).
CONVERGENCE_TOLERANCE = 0.05


def tail_loss(curve: LossCurve) -> float | None:
    """The mean loss over the last tenth of a curve's iterations (at least one), None without a finite one."""

    values = [value for value in curve.loss if value is not None]
    tail = values[-max(1, len(values) // 10) :]
    return statistics.fmean(tail) if tail else None


def converge(runners: Mapping[str, Runner], arms: Sequence[Arm], iters: int, repeats: int, out: Path) -> dict[str, Any]:
    """``repeats`` long loss runs of each arm, real data and real routing, ``iters`` iterations, in rounds of one each.
    A mixture of experts trained with real routing is not deterministic: runs of one tree differ (0.39 between four
    runs of GPT-OSS-120B's 1-node proxy at 300 iterations). An arm passes when its mean tail loss exceeds the root's by
    at most :data:`CONVERGENCE_TOLERANCE` or the noise, the widest spread between runs of one arm, whichever is wider."""

    tails: dict[str, list[float | None]] = {arm.name: [] for arm in arms}
    failures: dict[str, list[str]] = {}
    for r in range(repeats):
        for arm in arms:
            runner = runners[arm.name]
            try:
                job, _ = runner.job(arm.tree)
                job = dataclasses.replace(job, envs={**job.envs, "HL_ITERS": str(iters)})
                curve = loss_curve(runner.run(arm.tree, LOSS, job, out / f"r{r + 1}-{arm.name}"))
                tails[arm.name].append(tail_loss(curve))
            except RunFailed as failed:
                failures.setdefault(arm.name, []).append(failed.reason)
                tails[arm.name].append(None)
    noise, checked = convergence_verdict(tails, arms[0].name)
    return {"iters": iters, "tail_loss": tails, "noise": noise, "failures": failures, "convergence": checked}


def convergence_verdict(
    tails: Mapping[str, Sequence[float | None]], root: str
) -> tuple[float, dict[str, dict[str, Any]]]:
    """The noise of convergence runs (the widest spread between runs of one arm) and each other arm's verdict: its mean
    tail loss less the root's, passing within :data:`CONVERGENCE_TOLERANCE` or the noise, whichever is wider."""

    measured = {name: [tail for tail in values if tail is not None] for name, values in tails.items()}
    noise = max((max(values) - min(values) for values in measured.values() if len(values) >= 2), default=0.0)
    allowed = max(CONVERGENCE_TOLERANCE, noise)
    checked = {}
    for name, own in measured.items():
        if name == root:
            continue
        delta = statistics.fmean(own) - statistics.fmean(measured[root]) if own and measured[root] else None
        checked[name] = {"delta": delta, "allowed": allowed, "passed": delta is not None and delta <= allowed}
    return noise, checked


def run_convergence(
    plan: WindowPlan, config: RunnerConfig, state: WindowState, out: Path, iters: int
) -> dict[str, Any]:
    """Book, check and release a window that trains each arm ``iters`` iterations on real data, :attr:`WindowPlan.repeats`
    times (:func:`converge`); measured when a root's run gave a tail loss."""

    def converged(runners: Mapping[str, Runner], record: dict[str, Any], ready: float) -> None:
        record.update(converge(runners, plan.arms, iters, plan.repeats, out / "runs"))
        measured = any(tail is not None for tail in record["tail_loss"][plan.arms[0].name])
        record["status"] = MEASURED if measured else NOT_MEASURED

    return _held(plan, config, state, out, converged)


def run_trials(plan: WindowPlan, config: RunnerConfig, state: WindowState, out: Path) -> dict[str, Any]:
    """Book, check and release a window that measures each of its arms on its own (:func:`trial`); returns and writes
    its record, measured when any arm was."""

    def tried(runners: Mapping[str, Runner], record: dict[str, Any], ready: float) -> None:
        record.update(trial(runners, plan.arms, plan, out / "runs", ready, state.lengths))
        measured = any(value is not None for values in record["readings"].values() for value in values)
        record["status"] = MEASURED if measured else NOT_MEASURED

    return _held(plan, config, state, out, tried)


def _arm(spec: str, root: Path) -> Arm:
    """``NAME=TREE`` (a tree) or ``NAME:ENV=VALUE,ENV=VALUE`` (the root with environment)."""

    if ":" in spec.split("=", 1)[0]:
        name, _, envs = spec.partition(":")
        return Arm(name, root, dict(pair.split("=", 1) for pair in envs.split(",")))
    name, _, tree = spec.partition("=")
    return Arm(name, Path(tree).resolve())


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m hyperloom_multibranch.training.windows", description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="the window's directory")
    parser.add_argument("--runner-config", type=Path, required=True, help="a campaign's runner.json (its root, bench)")
    parser.add_argument("--state", type=Path, required=True, help="the cluster's baseline and quarantine directory")
    parser.add_argument("--root", type=Path, required=True, help="the root's tree")
    parser.add_argument("--arm", action="append", required=True, help="NAME=TREE or NAME:ENV=VALUE[,ENV=VALUE]")
    parser.add_argument("--nodes", type=int, required=True)
    parser.add_argument("--cluster", required=True)
    parser.add_argument("--account", default="")
    parser.add_argument("--hours", type=float, default=2.0)
    parser.add_argument("--charge", type=float, default=1.0, help="what one GPU-hour there is charged as")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--no-loss-check", action="store_true")
    parser.add_argument("--env", action="append", default=[], help="NAME=VALUE every run of the window is given")
    options = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    config = RunnerConfig.load(options.runner_config)
    config = dataclasses.replace(config, envs={**config.envs, **dict(env.split("=", 1) for env in options.env)})
    root = options.root.resolve()
    plan = WindowPlan(
        name=options.out.name,
        nodes=options.nodes,
        cluster=options.cluster,
        arms=(Arm("root", root), *(_arm(spec, root) for spec in options.arm)),
        account=options.account,
        hours=options.hours,
        charge=options.charge,
        repeats=options.repeats,
        loss_check=not options.no_loss_check,
    )
    record = run_window(plan, config, WindowState.at(options.state), options.out.resolve())
    print(json.dumps({key: record.get(key) for key in ("status", "gains_pct", "verdicts", "bar_pct", "gpu_hours")}))
    return 0 if record["status"] == MEASURED else 1


if __name__ == "__main__":
    sys.exit(main())
