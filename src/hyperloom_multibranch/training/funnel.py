# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The multi-node funnel: a recipe trained on N nodes, optimized on one and confirmed on several.

``python -m hyperloom_multibranch.training.funnel`` runs one campaign in a session directory, tier by tier; a tier
whose record exists is not run again, so a stopped funnel resumes where it was:

- **Prior art** (``prior.json``). How far the checkout and the image are behind upstream, and what upstream changed
  or is changing in the recipe's files (:mod:`.prior`): reported first, so a campaign does not optimize a recipe
  upstream already tuned.
- **Canary** (``t0/canary.json``). Whether the cluster can run the campaign (:mod:`.canary`): a shared directory that
  is shared, the GPUs, a recipe that trains, on one node in minutes; a canary that refuses stops the funnel.
- **T0, the layout** (``t0/``). With ``--search-layouts``, the target's parallel layout is chosen
  (:mod:`.layouts`): every legal layout projected, the best measured as proxies in a window, the fastest that fits at
  the target kept. Without it, the recipe's layout as given.
- **Proxy** (``proxy.json``). The target layout and its shape-faithful proxies (:func:`~.proxy.build_proxy`): one
  node for the search, ``--window-nodes`` for the window. Every run is given its proxy's layout and scale in
  ``HL_SCALE_ARGS`` (:func:`~.proxy.layout_args`).
- **T1, the search** (``t1/``). An Arbor campaign on one node (:mod:`.arbor`), every run at the 1-node proxy's scale
  (``HL_SCALE_ARGS``), every candidate's peak estimated at the target and held to the target's memory, the agents told
  what the proxy is.
- **Promotion.** The kept tree goes on when its final check passed and its gain clears the campaign's bar at the
  proxy and, through Amdahl's law with a projection's compute share (:meth:`~.projection.Projection.target_gain`), at
  the target; and when the cluster's calibration has not paused promotions (:func:`calibration`).
- **T2, the window** (``t2/``). The root and the kept tree on ``--window-nodes`` nodes at that proxy's
  scale, its real cross-node traffic included (:func:`~.windows.run_window`), within the GPU-hour budget.
- **Sweep** (``sweep/``). With ``--sweep``, the kept tree under host variants (communication settings, bucket sizes,
  overlap) against itself in one window; the fastest found faster is kept as the run's host settings.
- **Convergence** (``convergence/``). With ``--convergence-iters``, the root and the kept tree (with those host
  settings) trained that many iterations ``--convergence-repeats`` times each on real data at the target's scale, the
  kept tree's mean tail loss held to the root's within 0.05 or the runs' own spread, whichever is wider.
- **T3, the target** (``t3/``). With ``--t3-cluster``, the root and the kept tree, with those host settings, at the
  target's full scale, for a tree T2 found faster with its loss unchanged.

Each window's gain beside the gain the tier below predicted is a calibration pair, kept per cluster in
``<state>/calibration.jsonl``; once :data:`CALIBRATION_MIN_PAIRS` exist, a rank correlation under
:data:`CALIBRATION_FLOOR` pauses promotion, since the proxy no longer predicts what the nodes do.

The funnel runs in a session of its own, its output in ``<session>/funnel.log`` (``--foreground`` keeps it attached).
``funnel.json`` and ``funnel.md`` report every tier: its gain, its verdict, the GPU-hours it held and what they were
charged as, the agents' spend, and the GPU-hours holding the target's nodes for the search would have cost.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import math
import os
import re
import statistics
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hyperloom_multibranch.training.arbor import detach
from hyperloom_multibranch.training.canary import run_canary
from hyperloom_multibranch.training.layouts import (
    LAYOUT_RUN_SECONDS,
    LayoutSearch,
    LayoutSpace,
    WindowRun,
    layout_of,
    search_layouts,
)
from hyperloom_multibranch.training.prior import PriorArt, prior_art
from hyperloom_multibranch.training.prior import render as render_prior
from hyperloom_multibranch.training.projection import read_projection
from hyperloom_multibranch.training.proxy import Layout, Proxy, build_proxy, gain_at_target, layout_args
from hyperloom_multibranch.training.runner import Runner, RunnerConfig, transport_of
from hyperloom_multibranch.training.workload import recipe_layout, recipe_settings
from hyperloom_multibranch.training.windows import (
    FASTER,
    MEASURED,
    Arm,
    WindowPlan,
    RunLengths,
    WindowState,
    run_convergence,
    run_window,
)

logger = logging.getLogger(__name__)

#: The pairs a cluster's calibration needs before it can pause promotion, and the rank correlation under which it does.
CALIBRATION_MIN_PAIRS = 5
CALIBRATION_FLOOR = 0.6
#: A window's preflight, warm-up and release, beside its measured runs, in hours.
WINDOW_OVERHEAD_HOURS = 0.25
#: How much longer a run of the window's scale takes than one of the search's (more nodes start and rendezvous).
WINDOW_RUN_FACTOR = 1.3
#: How many times a window its preflight refused is booked again.
REBOOKS = 2
#: How far past its expected cost a window may run before it starts no more runs.
WINDOW_OVERRUN = 1.5
#: A convergence run's startup, and how much slower its steps are than the throughput run's (real routing, real data).
CONVERGENCE_STARTUP_SECONDS = 600
#: Measured on GPT-OSS-120B FP8 at 8 MI355X nodes: a loss run's step (real routing, full recompute) took 2.3 times the
#: throughput run's.
CONVERGENCE_LOSS_FACTOR = 2.5
#: A target window's run may take this many times its expected length before it is ended as hung.
TARGET_RUN_TIMEOUT = 3


def proxy_directives(target: Layout, proxy: Proxy, memory_gb: float) -> list[str]:
    """What the agents are told about the proxy they measure."""

    p = proxy.proxy
    return [
        f"Host rule: every run measures a shape-faithful proxy of a {target.nodes}-node training run on one node: "
        f"{p.num_layers} of the target's {target.num_layers} layers and global batch {p.global_batch} for "
        f"{target.global_batch}, so each GPU computes the same {p.microbatches} micro-batches of the same shapes per "
        "step as at the target. A gain in per-GPU work transfers; cross-node communication is not measured here. "
        "What the proxy does not show: " + "; ".join(proxy.deviations) + ".",
        "Host rule: a candidate's peak memory is estimated at the target (its memory projection there, plus what its "
        f"measured peak on the proxy exceeds the proxy's projection by). The target's GPUs have {memory_gb:g} GB: a "
        "change whose estimate exceeds both that and the root's is refused as out_of_memory_at_target. The proxy "
        "holds more optimizer state per GPU than the target and fewer layers' activations, so its own free memory "
        "says nothing of the target's: read target_peak_gb in the bench's result.",
    ]


def rank_correlation(pairs: Sequence[tuple[float, float]]) -> float | None:
    """Spearman's rank correlation of ``pairs``; None for fewer than three, or when either side has no spread."""

    if len(pairs) < 3:
        return None

    def ranks(values: Sequence[float]) -> list[float]:
        order = sorted(range(len(values)), key=values.__getitem__)
        out = [0.0] * len(values)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
                j += 1
            for k in range(i, j + 1):
                out[order[k]] = (i + j) / 2
            i = j + 1
        return out

    xs, ys = ranks([x for x, _ in pairs]), ranks([y for _, y in pairs])
    if len(set(xs)) < 2 or len(set(ys)) < 2:
        return None
    return statistics.correlation(xs, ys)


def calibration(path: Path, tiers: str) -> dict[str, Any]:
    """The cluster's calibration of ``tiers`` (``"T1->T2"``): its pairs' count, their rank correlation, and whether it
    pauses promotion."""

    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []
    pairs = [(row["predicted"], row["measured"]) for row in rows if row["tiers"] == tiers]
    rho = rank_correlation(pairs)
    paused = len(pairs) >= CALIBRATION_MIN_PAIRS and rho is not None and rho < CALIBRATION_FLOOR
    return {"tiers": tiers, "pairs": len(pairs), "rank_correlation": rho, "paused": paused}


def record_pair(path: Path, tiers: str, recipe: str, predicted: float, measured: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"tiers": tiers, "recipe": recipe, "predicted": predicted, "measured": measured, "at": time.time()}
    with path.open("a") as handle:
        handle.write(json.dumps(row) + "\n")


def promotion(final: dict[str, Any], root: dict[str, Any], compute_share: float | None, paused: bool) -> dict[str, Any]:
    """Whether the search's kept tree goes to a window, and why."""

    gain = final.get("gain_pct")
    bar = root["bar_pct"]
    predicted = None
    if gain is not None:
        predicted = gain if compute_share is None else gain_at_target(gain, compute_share)
    reasons = []
    if not (final.get("check") or {}).get("passed"):
        reasons.append(f"its final check did not pass ({(final.get('check') or {}).get('reason') or 'no check'})")
    if gain is None or gain < bar:
        reasons.append(f"its gain {_pct(gain)} is under the bar {bar:.2f}%")
    elif predicted is not None and predicted < bar:
        reasons.append(f"its gain at the target, {predicted:.2f}%, is under the bar {bar:.2f}%")
    if paused:
        reasons.append("the cluster's calibration paused promotion")
    return {
        "promote": not reasons,
        "gain_pct": gain,
        "predicted_target_pct": predicted,
        "bar_pct": bar,
        "reasons": reasons,
    }


def _pct(value: float | None) -> str:
    return "none" if value is None else f"{value:.2f}%"


def window_hours(lengths: dict[str, Any], arms: int, repeats: int, loss_check: bool) -> float:
    """A window's expected length: its overhead, a warm-up and ``repeats`` rounds of ``arms`` throughput runs, and its
    loss runs, of the run lengths ``lengths`` gives (:meth:`_Windows.lengths`)."""

    perf_runs = 1 + repeats * arms
    loss_runs = (arms + 1) if loss_check else 0
    seconds = perf_runs * lengths["perf_seconds"] + loss_runs * lengths["loss_seconds"]
    return WINDOW_OVERHEAD_HOURS + seconds / 3600


#: The share of a proxy run that is its startup (launch, initialization, compiles), for a root measured before its
#: startup was (``startup_seconds``).
STARTUP_SHARE = 0.5


def work(layout: Layout, search: Layout) -> float:
    """How many times the search proxy's step each GPU of ``layout`` computes in its step: the layers of its stage
    times the micro-batch slots of its pipeline (its micro-batches and the pipeline's fill)."""

    def per_gpu(each: Layout) -> float:
        return each.num_layers / each.pp * (each.microbatches + each.pp - 1)

    return per_gpu(layout) / per_gpu(search)


def at_scale(root: dict[str, Any], scale: float) -> dict[str, Any]:
    """The search's root run lengths for runs whose steps compute ``scale`` times as much (:func:`work`): their steps
    scaled, their startup not."""

    startup = root.get("startup_seconds", STARTUP_SHARE * root["perf_seconds"])
    lengths = {mode: startup + max(0.0, root[mode] - startup) * scale for mode in ("perf_seconds", "loss_seconds")}
    return {**root, **lengths}


def _t1_command(options: argparse.Namespace, session: Path, proxy: Proxy, target: Layout) -> list[str]:
    envs = [
        *options.env,
        f"HL_SCALE_ARGS={layout_args(proxy.proxy)}",
        f"HL_TARGET_NODES={target.nodes}",
        f"HL_TARGET_ARGS={layout_args(target)}",
    ]
    if target.pp > 1:
        envs.append(f"HL_TARGET_STAGE_RANKS={','.join(map(str, target.stage_ranks))}")
    command = [
        sys.executable,
        "-m",
        "hyperloom_multibranch.training.arbor",
        "--foreground",
        "--session",
        str(session),
        "--checkout",
        str(options.checkout),
        "--bench",
        str(options.bench),
        "--arbor",
        str(options.arbor),
        "--framework",
        options.framework,
        "--rgpu-cluster",
        options.cluster,
        "--gpu-type",
        options.gpu_type,
        "--hours",
        f"{options.t1_hours:g}",
        "--goal",
        options.goal,
        "--memory-gb",
        f"{options.memory_gb:g}",
        # The allocation outlasts the search by its release; a cluster's own limit can exceed what its QoS grants.
        "--rgpu-hours",
        f"{math.ceil(options.t1_hours) + 1}",
    ]
    if options.account:
        command += ["--rgpu-account", options.account]
    for env in envs:
        command += ["--env", env]
    for directive in proxy_directives(target, proxy, options.memory_gb):
        command += ["--directive", directive]
    return command


def _summary_of(record: dict[str, Any] | None) -> dict[str, Any] | None:
    if record is None:
        return None
    keys = (
        "status",
        "nodes",
        "cluster",
        "gains_pct",
        "verdicts",
        "bar_pct",
        "peaks",
        "loss",
        "gpu_hours",
        "queue_seconds",
    )
    out = {key: record.get(key) for key in keys}
    out["preflight_ok"] = (record.get("preflight") or {}).get("ok")
    out["preflight_reasons"] = (record.get("preflight") or {}).get("reasons")
    return out


def _confirmed(record: dict[str, Any] | None, converges_later: bool) -> bool:
    """Whether a window confirmed the kept tree: found it faster, and passed its loss check. A check the root's own
    loss runs failed (the root out of memory under real routing) says nothing of the kept tree: when a convergence run
    follows, that run is the tree's numerics check; otherwise the tree is not confirmed."""

    if record is None or record.get("status") != MEASURED:
        return False
    checks = record.get("loss")
    root_failed = checks is not None and "error" in checks
    loss_ok = checks is None or bool((checks.get("kept") or {}).get("passed")) or (root_failed and converges_later)
    return (record.get("verdicts") or {}).get("kept") == FASTER and loss_ok


@dataclass
class _Windows:
    """The funnel's windows: where they are kept, the search's runner config they start from, the environment a
    multi-node run adds, the cluster's state, the GPU-hours they may spend together and have spent."""

    session: Path
    search: Path
    net_envs: dict[str, str]
    state: WindowState
    budget: float
    spent: float = 0.0

    def book(
        self, plan: WindowPlan, config: RunnerConfig, expected_hours: float, run: WindowRun = run_window
    ) -> dict[str, Any] | str:
        """The window's record (a recorded window is not run again), or why the budget cannot pay for it. Its runs
        are ``config``'s, with the environment of a multi-node run. A window its preflight refused (a failing node,
        a slow network) measured nothing: it is kept beside the window as ``<name>.refused-<n>`` and booked again,
        its failing nodes left out by their quarantine, at most :data:`REBOOKS` times."""

        out = self.session / plan.name
        for attempt in range(REBOOKS + 1):
            if (out / "window.json").is_file():
                record = json.loads((out / "window.json").read_text())
            else:
                booked = self._run(plan, config, expected_hours, run, out)
                if isinstance(booked, str):
                    return booked
                record = booked
            self.spent += record.get("gpu_hours") or 0.0
            if (record.get("preflight") or {}).get("ok", True) or attempt == REBOOKS:
                return record
            out.rename(out.with_name(f"{plan.name}.refused-{attempt + 1}"))
        return record

    def _run(
        self, plan: WindowPlan, config: RunnerConfig, expected_hours: float, run: WindowRun, out: Path
    ) -> dict[str, Any] | str:
        cost = plan.charged(expected_hours * 3600)
        if self.spent + cost > self.budget:
            return f"its expected {cost:.1f} GPU-hours exceed the budget's {self.budget:g}"
        # A window that runs past what it was expected to cost stops: what is left of the budget, at most half
        # again its expected cost.
        cap = min(self.budget - self.spent, WINDOW_OVERRUN * cost)
        plan = dataclasses.replace(plan, max_gpu_hours=cap)
        config = dataclasses.replace(config, envs={**config.envs, **self.net_envs}, root_target_gb=None)
        try:
            return run(plan, config, self.state, out)
        except RuntimeError as refused:
            # rgpu refused or could not hold the allocation: nothing ran, nothing was spent.
            return f"its nodes were not booked: {refused}"

    def lengths(self, nodes: int, scale: str, estimate: dict[str, Any]) -> dict[str, Any]:
        """The run lengths of a window on ``nodes`` at ``scale``: those its runs took there before, else ``estimate``
        (the search root's, :func:`at_scale`) lengthened by :data:`WINDOW_RUN_FACTOR`."""

        measured = self.state.lengths.seconds(RunLengths.scale(nodes, scale))
        if measured is not None:
            return {"perf_seconds": measured, "loss_seconds": measured, "measured": True}
        return {mode: WINDOW_RUN_FACTOR * estimate[mode] for mode in ("perf_seconds", "loss_seconds")}

    def scaled(self, scale: str) -> RunnerConfig:
        """The search's runner config, its runs at ``scale`` with no memory gate."""

        config = RunnerConfig.load(self.search / "runner.json")
        envs = {key: value for key, value in config.envs.items() if key not in _SEARCH_ONLY_ENVS}
        return dataclasses.replace(config, envs={**envs, "HL_SCALE_ARGS": scale})


#: What only the search's runs are given: its scale and its memory gate's target.
_SEARCH_ONLY_ENVS = ("HL_SCALE_ARGS", "HL_TARGET_NODES", "HL_TARGET_ARGS", "HL_TARGET_STAGE_RANKS")


def _calibrate(windows: _Windows, record: dict[str, Any], predicted: float | None, path: Path, recipe: str) -> None:
    """Record a measured T2 window's gain beside the gain the search predicted for it, once."""

    marker = windows.session / "t2" / "calibrated"
    measured = (record.get("gains_pct") or {}).get("kept")
    if record.get("status") != MEASURED or marker.exists():
        return
    if measured is not None and predicted is not None:
        record_pair(path, "T1->T2", recipe, predicted, measured)
    marker.touch()


def _with_variant(scale: str, variant: dict[str, Any]) -> dict[str, str]:
    """An arm's environment: its scale with a host variant's overrides after it, and the variant's environment."""

    args = f"{scale} {variant['args']}".strip() if variant.get("args") else scale
    return {"HL_SCALE_ARGS": args, **variant.get("envs", {})}


def _sweep(
    options: argparse.Namespace,
    windows: _Windows,
    target: Layout,
    proxy: Layout,
    search: Layout,
    root: dict[str, Any],
    kept: Path,
) -> tuple[dict[str, Any] | str, dict[str, Any]]:
    """The kept tree under each of the sweep file's host variants (``{name: {"args": overrides, "envs": {...}}}``:
    communication settings, bucket sizes, overlap), measured against it in one window, on the target's nodes when the
    layouts were tried there and on the window's otherwise. Returns the window's record (or why it was not booked) and
    the fastest variant its window found faster, with its name (empty when none was)."""

    variants = json.loads(options.sweep.read_text())
    at_target = options.layouts_at_target
    scale = layout_args(target if at_target else proxy)
    arms = (Arm("kept", kept, _with_variant(scale, {})),) + tuple(
        Arm(name, kept, _with_variant(scale, variant)) for name, variant in variants.items()
    )
    nodes = target.nodes if at_target else options.window_nodes
    lengths = windows.lengths(nodes, scale, at_scale(root, work(target if at_target else proxy, search)))
    hours = window_hours(lengths, len(arms), options.repeats, loss_check=False)
    plan = WindowPlan(
        "sweep", nodes, options.cluster, arms, options.account,
        max(1.0, math.ceil(2 * hours)), repeats=options.repeats, loss_check=False,
    )  # fmt: skip
    booked = windows.book(plan, windows.scaled(scale), hours)
    if isinstance(booked, str):
        return booked, {}
    faster = {
        name: gain for name, gain in (booked.get("gains_pct") or {}).items() if booked["verdicts"].get(name) == FASTER
    }
    if not faster:
        return booked, {}
    best = max(faster, key=faster.get)
    return booked, {"name": best, "gain_pct": faster[best], **variants[best]}


def _keep(
    report: dict[str, Any], records: dict[str, dict[str, Any] | None], tier: str, booked: dict[str, Any] | str
) -> bool:
    """Keep a tier's window record, or the reason it was not booked in the report; whether it was booked."""

    if isinstance(booked, str):
        report[f"{tier}_skipped"] = booked
        return False
    records[tier] = booked
    return True


def _window_tier(
    options: argparse.Namespace,
    windows: _Windows,
    proxy: Layout,
    search: Layout,
    root: dict[str, Any],
    arms: tuple[Arm, Arm],
) -> dict[str, Any] | str:
    """The root and the kept tree at the window proxy's scale, its loss checked."""

    lengths = windows.lengths(options.window_nodes, layout_args(proxy), at_scale(root, work(proxy, search)))
    hours = window_hours(lengths, len(arms), options.repeats, True)
    plan = WindowPlan(
        "t2", options.window_nodes, options.cluster, arms, options.account, max(1.0, math.ceil(2 * hours)),
        repeats=options.repeats, loss_iters=options.window_loss_iters,
    )  # fmt: skip
    return windows.book(plan, windows.scaled(layout_args(proxy)), hours)


def _convergence_of(record: dict[str, Any] | None) -> dict[str, Any] | None:
    if record is None:
        return None
    keys = ("status", "nodes", "iters", "tail_loss", "convergence", "failures", "gpu_hours")
    return {key: record.get(key) for key in keys}


def _convergence_window(
    options: argparse.Namespace,
    windows: _Windows,
    layout: Layout,
    tokens_per_gpu: float,
    arms: tuple[Arm, Arm],
) -> dict[str, Any] | str:
    """The root and the kept tree trained ``--convergence-iters`` iterations each on real data in ``layout`` (the
    target's, or the search proxy's: ``--convergence-at``), the run lengths reckoned from the root's
    ``tokens_per_gpu`` there."""

    tokens = layout.global_batch * int(dict(env.split("=", 1) for env in options.env).get("PRIMUS_SEQ_LENGTH", 4096))
    step = tokens / (tokens_per_gpu * layout.gpus)
    run_seconds = CONVERGENCE_STARTUP_SECONDS + options.convergence_iters * step * CONVERGENCE_LOSS_FACTOR
    hours = WINDOW_OVERHEAD_HOURS + options.convergence_repeats * len(arms) * run_seconds / 3600
    plan = WindowPlan(
        "convergence", layout.nodes, options.cluster, arms, options.account, max(1.0, math.ceil(1.5 * hours)),
        repeats=options.convergence_repeats, loss_check=False,
    )  # fmt: skip
    config = windows.scaled(layout_args(layout))
    config = dataclasses.replace(
        config, timeouts=dataclasses.replace(config.timeouts, loss_sec=int(TARGET_RUN_TIMEOUT * run_seconds))
    )
    return windows.book(
        plan,
        config,
        hours,
        lambda plan, config, state, out: run_convergence(plan, config, state, out, options.convergence_iters),
    )


def _target_window(
    options: argparse.Namespace,
    windows: _Windows,
    target: Layout,
    root: dict[str, Any],
    search: Layout,
    arms: tuple[Arm, Arm],
) -> dict[str, Any] | str:
    """The root and the kept tree on the target's nodes, full depth, its runs timed out at
    :data:`TARGET_RUN_TIMEOUT` times their expected length."""

    deep = windows.lengths(target.nodes, layout_args(target), at_scale(root, work(target, search)))
    hours = window_hours(deep, len(arms), 2, False)
    plan = WindowPlan(
        "t3", target.nodes, options.t3_cluster, arms, options.t3_account, max(1.0, math.ceil(2 * hours)),
        charge=options.t3_charge, repeats=2, loss_check=False,
    )  # fmt: skip
    config = windows.scaled(layout_args(target))
    timeout = int(TARGET_RUN_TIMEOUT * deep["perf_seconds"])
    config = dataclasses.replace(config, timeouts=dataclasses.replace(config.timeouts, perf_sec=timeout))
    return windows.book(plan, config, hours)


def _search(options: argparse.Namespace, t1: Path, search: Proxy, target: Layout) -> None:
    if (t1 / "final.json").is_file():
        return
    with open(t1.parent / "t1.log", "ab") as log:
        command = _t1_command(options, t1, search, target)
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, env=os.environ)


def _layout_search(options: argparse.Namespace, recipe: Layout, run_seconds: float | None = None) -> LayoutSearch:
    root = subprocess.run(
        ["git", "-C", str(options.checkout), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    config = RunnerConfig(
        framework=options.framework,
        cluster=options.cluster,
        record="",
        owner=f"hyperloom-funnel-{options.session.resolve().name}",
        bench=str(options.bench.resolve()),
        root=root,
        account=options.account,
        hours=2.0,
        envs={**dict(env.split("=", 1) for env in options.env), "HL_PROJECTION_ARGS": options.projection_args},
    )
    space = LayoutSpace(
        tp=tuple(options.layout_tp), pp=tuple(options.layout_pp), ep=tuple(options.layout_ep),
        micro_batch=tuple(options.layout_micro_batch), vpp=tuple(options.layout_vpp),
        splits=options.layout_splits, head_layers=options.layout_head_layers,
    )  # fmt: skip
    depths = (options.proxy_layers, 2 * options.proxy_layers)
    nodes = recipe.nodes if options.layouts_at_target else options.window_nodes
    return LayoutSearch(
        recipe, space, options.memory_gb, options.checkout.resolve(), config, nodes, depths, best=options.layout_arms,
        run_seconds=run_seconds or LAYOUT_RUN_SECONDS,
    )  # fmt: skip


def _prior_art(options: argparse.Namespace, session: Path) -> PriorArt:
    """What upstream has beyond the checkout for the recipe (:mod:`.prior`), read once and kept in ``prior.json``."""

    path = session / "prior.json"
    if path.is_file():
        return PriorArt(**{k: tuple(v) if isinstance(v, list) else v for k, v in json.loads(path.read_text()).items()
                           if k != "stale"})  # fmt: skip
    recipe = dict(env.split("=", 1) for env in options.env).get("HL_CONFIG", "")
    rgpu_project = options.checkout / ".rgpu.yaml"
    image = re.search(r"^image:\s*(\S+)", rgpu_project.read_text(), re.MULTILINE) if rgpu_project.is_file() else None
    prior = prior_art(options.checkout.resolve(), recipe, image[1] if image else "")
    path.write_text(json.dumps(prior.to_document(), indent=1) + "\n")
    for line in render_prior(prior):
        logger.info("%s", line)
    return prior


def _canary(options: argparse.Namespace, session: Path, recipe: Layout) -> dict[str, Any]:
    """Whether the cluster can run the campaign (:mod:`.canary`), asked once on one node at the recipe's search
    proxy's scale and kept in ``canary.json``. Its node is kept for the layout search's projections, which run next
    on the same session; without a layout search it is given back."""

    out = session / "t0"
    if (out / "canary.json").is_file():
        return json.loads((out / "canary.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    proxy = build_proxy(recipe, 1, num_layers=options.proxy_layers, microbatches=options.proxy_microbatches).proxy
    base = _layout_search(options, recipe).config
    envs = {**base.envs, "HL_SCALE_ARGS": layout_args(proxy)}
    config = dataclasses.replace(base, nodes=1, record=str(out / "rgpu_session"), memory_gb=0.0, envs=envs)
    transport = transport_of(config, out)
    record: dict[str, Any] | None = None
    try:
        record = run_canary(Runner(config, transport, out), options.checkout.resolve(), out, options.gpus_per_node)
    finally:
        if record is None or not record["ok"] or not options.search_layouts:
            transport.close()
    for line in [*record["problems"], *record["warnings"]]:
        logger.warning("canary: %s", line)
    return record


#: The target's sizes an option may change from the recipe's.
_SIZES = ("tp", "pp", "ep", "cp", "vpp", "micro_batch", "global_batch", "num_layers")


def _target(options: argparse.Namespace) -> Layout:
    """The recipe's layout at the target's nodes (:mod:`.workload`), with the sizes the options change."""

    env = dict(item.split("=", 1) for item in options.env)
    settings = recipe_settings(options.checkout, env["HL_CONFIG"], env)
    target = recipe_layout(settings, options.target_nodes, options.gpus_per_node)
    target = target.reshaped(**{size: getattr(options, size) for size in _SIZES if getattr(options, size) is not None})
    target.check()
    return target


def _base_report(
    options: argparse.Namespace,
    target: Layout,
    search: Proxy,
    window: Proxy,
    final: dict[str, Any],
    root: dict[str, Any],
    share: float | None,
    promoted: dict[str, Any],
) -> dict[str, Any]:
    peak = root.get("target_peak_gb")
    return {
        "recipe": options.recipe,
        "target": dataclasses.asdict(target),
        "proxy": {"search": dataclasses.asdict(search.proxy), "window": dataclasses.asdict(window.proxy)},
        "deviations": list(search.deviations),
        "memory": {
            "target_gb": options.memory_gb,
            "root_target_peak_gb": peak,
            "fits": None if peak is None else peak <= options.memory_gb,
        },
        "compute_share": share,
        "t1": {
            "gain_pct": final.get("gain_pct"),
            "bar_pct": root["bar_pct"],
            "check": final.get("check"),
            "hours": final.get("hours"),
            "gpu_hours": (final.get("hours") or 0.0) * options.gpus_per_node,
            "llm_usd": final.get("llm_usd"),
            "kept": final.get("kept"),
        },
        "promotion": promoted,
    }


def _confirmed_tiers(
    options: argparse.Namespace,
    windows: _Windows,
    target: Layout,
    proxy: Layout,
    search: Layout,
    root: dict[str, Any],
    t1: Path,
    root_arm: Arm,
    records: dict[str, dict[str, Any] | None],
    report: dict[str, Any],
) -> None:
    """The tiers after a window confirmed the kept tree: the host-settings sweep, the convergence run and the target
    window, each kept in ``records`` (or the reason it was not booked in ``report``)."""

    variant: dict[str, Any] = {}
    if options.sweep:
        booked, variant = _sweep(options, windows, target, proxy, search, root, t1 / "workspace")
        _keep(report, records, "sweep", booked)
        report["host_settings"] = variant or None
    if options.convergence_iters:
        if options.convergence_at == "search":
            layout, tokens_per_gpu = search, root["mean"]
        else:
            layout, tokens_per_gpu = (
                target,
                statistics.fmean(v for v in records["t2"]["readings"]["root"] if v is not None),
            )
        kept = Arm("kept", t1 / "workspace", _with_variant(layout_args(layout), variant))
        booked = _convergence_window(options, windows, layout, tokens_per_gpu, (root_arm, kept))
        _keep(report, records, "convergence", booked)
    if options.t3_cluster:
        kept = Arm("kept", t1 / "workspace", _with_variant(layout_args(target), variant))
        _keep(report, records, "t3", _target_window(options, windows, target, root, search, (root_arm, kept)))


def run_funnel(options: argparse.Namespace) -> dict[str, Any]:
    session = options.session.resolve()
    session.mkdir(parents=True, exist_ok=True)
    calibration_file = options.state.resolve() / "calibration.jsonl"
    windows = _Windows(
        session,
        session / "t1",
        # The funnel's environment as it is now, not as the search's runs were given it: a window started after a
        # change of --env (a loss run's recompute) runs with it.
        dict(env.split("=", 1) for env in [*options.env, *options.net_env]),
        WindowState.at(options.state.resolve()),
        options.budget_gpu_hours,
    )
    target = _target(options)
    prior = _prior_art(options, session)
    canary = _canary(options, session, target)
    if not canary["ok"]:
        report = {"recipe": options.recipe, "prior_art": prior.to_document(), "canary": canary}
        (session / "funnel.json").write_text(json.dumps(report, indent=1) + "\n")
        (session / "funnel.md").write_text(
            "\n".join([f"# Multi-node funnel: {options.recipe}", "", "The cluster's canary refused the campaign:",
                       *(f"- {problem}" for problem in canary["problems"])]) + "\n"
        )  # fmt: skip
        return report
    chosen = None
    if options.search_layouts:
        measured = windows.state.lengths.seconds(RunLengths.scale(target.nodes, layout_args(target)))
        chosen = search_layouts(_layout_search(options, target, measured), session / "t0", windows.book)
        if chosen.get("chosen"):
            target = layout_of(chosen)
    search = build_proxy(target, 1, num_layers=options.proxy_layers, microbatches=options.proxy_microbatches)
    window = build_proxy(target, options.window_nodes, num_layers=options.window_layers or options.proxy_layers)
    (session / "proxy.json").write_text(
        json.dumps({"search": search.to_document(), "window": window.to_document()}, indent=1) + "\n"
    )
    t1 = session / "t1"
    _search(options, t1, search, target)
    final = json.loads((t1 / "final.json").read_text())
    root = json.loads((t1 / "root.json").read_text())
    share = read_projection(options.projection.read_text()).compute_share if options.projection else None
    promoted = promotion(final, root, share, calibration(calibration_file, "T1->T2")["paused"])
    report = _base_report(options, target, search, window, final, root, share, promoted)
    report["layout"] = chosen
    report["canary"] = canary
    report["prior_art"] = prior.to_document()
    arms = (Arm("root", t1 / "root-tree"), Arm("kept", t1 / "workspace"))
    records: dict[str, dict[str, Any] | None] = {"t2": None, "sweep": None, "convergence": None, "t3": None}
    if promoted["promote"]:
        booked = _window_tier(options, windows, window.proxy, search.proxy, root, arms)
        if _keep(report, records, "t2", booked):
            _calibrate(windows, booked, promoted["predicted_target_pct"], calibration_file, options.recipe)
    if _confirmed(records["t2"], converges_later=bool(options.convergence_iters)):
        _confirmed_tiers(options, windows, target, window.proxy, search.proxy, root, t1, arms[0], records, report)
    report["t2"], report["t3"] = _summary_of(records["t2"]), _summary_of(records["t3"])
    report["sweep"] = _summary_of(records["sweep"])
    report["convergence"] = _convergence_of(records["convergence"])
    report["calibration"] = calibration(calibration_file, "T1->T2")
    tiers = {"t0": ((chosen or {}).get("window") or {}).get("gpu_hours") or 0.0, "t1": report["t1"]["gpu_hours"]}
    tiers.update({name: (record or {}).get("gpu_hours", 0.0) for name, record in records.items()})
    report["gpu_hours"] = {**tiers, "total": sum(tiers.values())}
    report["hold_target_gpu_hours"] = (final.get("hours") or 0.0) * target.nodes * options.gpus_per_node
    (session / "funnel.json").write_text(json.dumps(report, indent=1) + "\n")
    (session / "funnel.md").write_text(render(report))
    return report


def _measured_peaks(report: dict[str, Any]) -> str:
    """The peaks a window at the target's scale measured, beside the estimate, which a projection's bias can carry far
    from them."""

    record = report.get("t3") or report.get("t2")
    if not record or record.get("nodes") != report["target"]["nodes"] or not record.get("peaks"):
        return ""
    peaks = ", ".join(f"{name} {peak:g}" for name, peak in record["peaks"].items())
    return f"; measured at the target's scale: {peaks} GB"


def _window_rows(report: dict[str, Any]) -> list[str]:
    """The report table's rows of the windows: the target's and the convergence run."""

    lines: list[str] = []
    for tier in ("t2", "t3"):
        record = report.get(tier)
        if record is None:
            continue
        gain = (record.get("gains_pct") or {}).get("kept")
        bar = record.get("bar_pct")
        verdict = (record.get("verdicts") or {}).get("kept") or record["status"]
        lines.append(
            f"| {tier.upper()} window ({record['nodes']} nodes) | {_pct(gain)} | {_pct(bar)} | {verdict} | "
            f"{record.get('gpu_hours') or 0.0:.1f} |"
        )
    convergence = report.get("convergence")
    if convergence and convergence.get("convergence"):
        kept = convergence["convergence"].get("kept") or {}
        delta = kept.get("delta")
        lines.append(
            f"| Convergence ({convergence['nodes']} nodes, {convergence['iters']} iterations) | "
            f"loss {'none' if delta is None else f'{delta:+.4f}'} | 0.05 | "
            f"{'passed' if kept.get('passed') else 'failed'} | {convergence.get('gpu_hours') or 0.0:.1f} |"
        )
    return lines


def render(report: dict[str, Any]) -> str:
    """``funnel.json`` as a page a person reads."""

    target, t1, promoted = report["target"], report["t1"], report["promotion"]
    lines = [
        f"# Multi-node funnel: {report['recipe']}",
        "",
        f"Target: {target['nodes']} nodes, TP{target['tp']} PP{target['pp']} EP{target['ep']} CP{target['cp']}, "
        f"global batch {target['global_batch']}, {target['num_layers']} layers. Search proxy: "
        f"{report['proxy']['search']['num_layers']} layers, global batch {report['proxy']['search']['global_batch']} "
        f"on 1 node; window proxy: global batch {report['proxy']['window']['global_batch']} on "
        f"{report['proxy']['window']['nodes']} nodes.",
        "",
        "| Tier | Gain | Bar | Verdict | GPU-hours |",
        "|---|---|---|---|---|",
        f"| T1 search (1 node) | {_pct(t1['gain_pct'])} | {t1['bar_pct']:.2f}% | "
        f"{'check passed' if (t1['check'] or {}).get('passed') else 'check failed'} | {t1['gpu_hours']:.1f} |",
    ]
    lines += _window_rows(report)
    memory = report["memory"]
    lines += [
        "",
        f"Promotion: {'promoted' if promoted['promote'] else 'not promoted: ' + '; '.join(promoted['reasons'])}.",
        f"Predicted gain at the target: {_pct(promoted['predicted_target_pct'])}"
        + (f" (compute share {report['compute_share']:.3f})." if report["compute_share"] else " (no projection)."),
        f"Memory at the target: the root's estimated peak {memory['root_target_peak_gb']} GB per GPU of "
        f"{memory['target_gb']:g} GB" + _measured_peaks(report) + ".",
        f"GPU-hours: {report['gpu_hours']['total']:.1f} in all; holding the target's nodes for the search would have "
        f"cost {report['hold_target_gpu_hours']:.1f}. Agents' spend: ${t1['llm_usd'] or 0:.2f}.",
        f"Calibration (T1->T2): {report['calibration']['pairs']} pairs, rank correlation "
        f"{report['calibration']['rank_correlation']}.",
        "",
        *render_prior(
            PriorArt(
                **{k: tuple(v) if isinstance(v, list) else v for k, v in report["prior_art"].items() if k != "stale"}
            )
        ),
        "",
        "What the proxy does not show:",
        *(f"- {deviation}" for deviation in report["deviations"]),
    ]
    for key in ("t2_skipped", "t3_skipped"):
        if key in report:
            lines.append(f"\n{key.split('_')[0].upper()} skipped: {report[key]}.")
    return "\n".join(lines) + "\n"


def parse(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """The funnel's options from its command line."""

    parser = argparse.ArgumentParser(prog="python -m hyperloom_multibranch.training.funnel", description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True, help="the cluster's baseline, quarantine, calibration")
    parser.add_argument("--recipe", required=True, help="the recipe's name in the reports")
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--bench", type=Path, required=True)
    parser.add_argument("--arbor", type=Path, required=True)
    parser.add_argument("--framework", default="primus")
    parser.add_argument("--cluster", required=True, help="the cluster of the search and the windows")
    parser.add_argument("--account", default="")
    parser.add_argument("--gpu-type", default="MI325X")
    parser.add_argument("--goal", default="training throughput at the target scale")
    parser.add_argument("--env", action="append", default=[], help="NAME=VALUE every run is given (HL_CONFIG, ...)")
    parser.add_argument("--net-env", action="append", default=[], help="NAME=VALUE every multi-node run is given")
    parser.add_argument("--target-nodes", type=int, required=True)
    parser.add_argument("--gpus-per-node", type=int, default=8)
    target = parser.add_argument_group(
        "target", "the target's sizes where they differ from the recipe's (HL_CONFIG, read from --checkout)"
    )
    target.add_argument("--tp", type=int)
    target.add_argument("--pp", type=int)
    target.add_argument("--ep", type=int)
    target.add_argument("--cp", type=int)
    target.add_argument("--vpp", type=int, help="virtual pipeline stages per pipeline rank (1: none)")
    target.add_argument("--micro-batch", type=int)
    target.add_argument("--global-batch", type=int)
    target.add_argument("--num-layers", type=int, help="the target model's layers")
    parser.add_argument("--proxy-layers", type=int, required=True, help="the search proxy's layers")
    parser.add_argument(
        "--proxy-microbatches",
        type=int,
        help="the search proxy's micro-batches per rank (default: the target's); fewer make each search run cheaper",
    )
    parser.add_argument(
        "--window-layers", type=int, help="the window proxy's layers (default --proxy-layers; the target's: full depth)"
    )
    parser.add_argument("--window-loss-iters", type=int, default=10, help="the iterations of a window's loss runs")
    parser.add_argument("--memory-gb", type=float, required=True, help="one target GPU's memory")
    parser.add_argument("--projection", type=Path, help="a projection performance log of the target")
    parser.add_argument("--t1-hours", type=float, default=6.0)
    parser.add_argument("--window-nodes", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--budget-gpu-hours", type=float, default=64.0, help="what the windows may spend together")
    parser.add_argument("--t3-cluster", default="", help="the target window's cluster; empty: no target window")
    parser.add_argument("--t3-account", default="")
    parser.add_argument("--t3-charge", type=float, default=1.0, help="what one GPU-hour there is charged as")
    parser.add_argument("--search-layouts", action="store_true", help="choose the target's parallel layout first")
    parser.add_argument("--layout-tp", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--layout-pp", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--layout-ep", type=int, nargs="+", default=[8, 16, 32])
    parser.add_argument("--layout-micro-batch", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--layout-vpp", type=int, nargs="+", default=[1])
    parser.add_argument("--layout-arms", type=int, default=2, help="the projected layouts the layout window measures")
    parser.add_argument(
        "--layout-splits",
        type=int,
        default=0,
        help="other splits of a pipelined target's layers into its stages to project, the most even in time first",
    )
    parser.add_argument(
        "--layout-head-layers",
        type=float,
        default=2.0,
        help="what the last stage's output layer and loss cost, in transformer layers (the splits balance it)",
    )
    parser.add_argument(
        "--layouts-at-target",
        action="store_true",
        help="try the layouts on the target's own nodes, full depth, rather than as proxies on --window-nodes",
    )
    parser.add_argument(
        "--projection-args",
        default="",
        help="the performance projection's own options (e.g. --gpu-arch mi325x --enable-deepep --sync-free-stage 2)",
    )
    parser.add_argument(
        "--sweep",
        type=Path,
        help="host variants of the kept tree to measure after its window ({name: {args, envs}}): communication "
        "settings, bucket sizes, overlap; the fastest found faster goes to the target window",
    )
    parser.add_argument(
        "--convergence-iters",
        type=int,
        default=0,
        help="train the root and the kept tree this many iterations each on real data at the target, after its "
        "window confirmed the tree (0: no convergence run)",
    )
    parser.add_argument(
        "--convergence-at",
        choices=("target", "search"),
        default="target",
        help="where the convergence runs train: the target's nodes and depth, or the search proxy's one node (the same "
        "kernels and numerics on every layer, at a fraction of the GPU-hours)",
    )
    parser.add_argument(
        "--convergence-repeats",
        type=int,
        default=2,
        help="the convergence runs of each tree: their spread is the noise the trees' gap is held to",
    )
    parser.add_argument("--foreground", action="store_true", help="stay attached to this shell")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    options = parse(argv)
    if not options.foreground and not detach(options.session.resolve() / "funnel.log"):
        return 0
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    report = run_funnel(options)
    print(json.dumps({key: report.get(key) for key in ("promotion", "t2", "t3", "gpu_hours")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
