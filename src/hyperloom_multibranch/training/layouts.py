# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Choosing a multi-node run's parallel layout: enumerated, projected, measured on a few nodes, chosen.

The layout (tensor, pipeline, expert parallel sizes and the micro-batch) decides what each GPU holds and computes,
and so whether the target fits at all and how fast it can go; the kernels a search tunes come after it. A layout is
chosen in three steps:

1. **Enumerate** (:func:`candidates`): every combination of :class:`LayoutSpace` that the target's GPUs, depth and
   global batch admit, an uneven pipeline's first and last stages included (:func:`~.proxy.stage_layers`).
2. **Project** (:func:`project_layouts`): Primus's simulated memory and performance projection of each, at the target,
   in one run of the bench script's ``projection`` mode (no GPU is used). A layout whose simulated memory alone exceeds
   the target's is dropped; the rest are ranked by projected tokens/s/GPU (:func:`rank`).
3. **Measure** (:func:`window_arms`): the best projected layouts that the window's nodes can express, each as a
   shape-faithful proxy (:func:`~.proxy.build_proxy`: the same per-GPU work and micro-batches per rank, the depth
   cut) at two depths, measured against the recipe's own layout in one window, rounds rotated. A shallow proxy
   overweights a pipeline's one-sided stages (the output layer and loss on the last), so each layout's speed relative
   to the recipe's is carried to the target's depth (:func:`at_depth`). Each layout's measured peak beside its
   simulated one gives its memory gap, which carries its target projection to an estimate
   (:func:`~.projection.target_peak_gb`).

:func:`choose` takes the fastest measured layout at the target's depth whose estimated peak fits, or, with no window
measured, the best projected one; ``layout.json`` records every projection, the window and the choice.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import zlib
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hyperloom_multibranch.rulegate.inferencex import DispersionThreshold
from hyperloom_multibranch.rulegate.training import training_bar_pct
from hyperloom_multibranch.training.executor import PROJECTION
from hyperloom_multibranch.training.planner import TrainingJob
from hyperloom_multibranch.training.projection import read_memory, read_step
from hyperloom_multibranch.training.proxy import Layout, build_proxy, layout_args, stage_layers
from hyperloom_multibranch.training.runner import Runner, RunnerConfig, transport_of
from hyperloom_multibranch.training.transport import LAUNCH_DIR
from hyperloom_multibranch.training.windows import MEASURED, Arm, WindowPlan, run_trials, run_window

#: The share of the target's memory a chosen layout's estimated peak may reach: the rest absorbs the estimate's error.
MEMORY_HEADROOM = 0.95
#: A layout window's run of one arm, startup included, in seconds: what its expected cost is reckoned from.
LAYOUT_RUN_SECONDS = 360
#: A window's preflight, warm-up and release, in hours.
LAYOUT_WINDOW_OVERHEAD_HOURS = 0.3
#: The file in the tree the projection mode reads its layouts from.
PROJECTIONS_FILE = f"{LAUNCH_DIR}/projections.txt"


@dataclass(frozen=True)
class LayoutSpace:
    """The sizes a layout search tries, and how many other splits of a pipelined target's layers into its stages
    (:func:`pipeline_splits`), with what the last stage's output layer and loss cost in transformer layers."""

    tp: tuple[int, ...] = (1, 2)
    pp: tuple[int, ...] = (1, 2, 4)
    ep: tuple[int, ...] = (8, 16, 32)
    micro_batch: tuple[int, ...] = (1, 2)
    vpp: tuple[int, ...] = (1,)
    splits: int = 0
    head_layers: float = 2.0


def name_of(layout: Layout) -> str:
    vpp = f"-vpp{layout.vpp}" if layout.vpp > 1 else ""
    split = f"-split{zlib.crc32(layout.pipeline_layout.encode()):08x}" if layout.pipeline_layout else ""
    return f"tp{layout.tp}-pp{layout.pp}{vpp}-ep{layout.ep}-cp{layout.cp}-mb{layout.micro_batch}{split}"


def pipeline_splits(target: Layout, head_layers: float, count: int) -> list[Layout]:
    """Up to ``count`` other explicit splits of ``target``'s layers into its pipeline stages, the most even in time
    first. A pipeline's step waits for its slowest stage: the last also runs the output layer and the loss
    (``head_layers`` transformer layers' worth), so it holds fewer layers; the others share the rest evenly, the later
    ones taking the remainder, since a later stage keeps fewer micro-batches in flight and so needs less activation
    memory. Whether a split fits is the projection's to say."""

    if target.pp < 2 or count < 1:
        return []
    ranked: dict[str, tuple[float, int, int]] = {}
    for last in range(1, target.num_layers - target.pp + 2):
        base, extra = divmod(target.num_layers - last, target.pp - 1)
        if base < 1:
            continue
        stages = [base] * (target.pp - 1 - extra) + [base + 1] * extra
        costs = [*stages, last + head_layers]
        slowest = max(costs)
        text = "|".join(("E" if s == 0 else "") + f"t*{n}" for s, n in enumerate([*stages, last])) + ",L"
        # Of splits as even in time, the one with the fewest stages at its most layers: the most memory to spare.
        ranked[text] = (slowest, sum(cost == slowest for cost in costs), stages.count(max(stages)))
    best = sorted((text for text in ranked if text != target.pipeline_layout), key=ranked.__getitem__)[:count]
    return [dataclasses.replace(target, pipeline_layout=text) for text in best]


def _legal(layout: Layout) -> bool:
    try:
        layout.check()
        if not layout.pipeline_layout:
            stage_layers(layout.num_layers, layout.pp)
    except ValueError:
        return False
    return True


def candidates(target: Layout, space: LayoutSpace) -> list[Layout]:
    """Every layout of ``space`` the target's GPUs, depth and global batch admit, the target's own first."""

    out = [target, *pipeline_splits(target, space.head_layers, space.splits)]
    for tp, pp, ep, mb, vpp in itertools.product(space.tp, space.pp, space.ep, space.micro_batch, space.vpp):
        layout = target.reshaped(tp=tp, pp=pp, ep=ep, micro_batch=mb, vpp=vpp)
        if layout not in out and _legal(layout):
            out.append(layout)
    return out


@dataclass(frozen=True)
class Projected:
    """A layout's projection: its simulated memory per GPU and tokens/s/GPU, or why it has none."""

    layout: Layout
    memory_gb: float | None = None
    tokens_per_gpu: float | None = None
    error: str = ""


def _read(directory: Path, layout: Layout) -> Projected:
    try:
        memory = read_memory((directory / "memory.log").read_text(errors="replace")).total_gb
        tokens = read_step((directory / "performance.log").read_text(errors="replace")).tokens_per_gpu
    except (OSError, ValueError) as unread:
        return Projected(layout, error=f"{unread}: {_cause(directory)}")
    return Projected(layout, memory, tokens)


def _cause(directory: Path) -> str:
    """What a failed projection's logs say: their last error line, else their last line."""

    lines = [
        line.strip()
        for name in ("memory.log", "performance.log")
        if (directory / name).is_file()
        for line in (directory / name).read_text(errors="replace").splitlines()
        if line.strip()
    ]
    errors = [line for line in lines if "Error" in line]
    return (errors or lines or ["no log"])[-1][-300:]


def project_layouts(runner: Runner, tree: Path, layouts: Iterable[Layout], out: Path) -> dict[str, Projected]:
    """Each layout's projection at its own nodes and depth (``<nodes>n-<name>-l<layers>``), from one run of the bench
    script's ``projection`` mode for the layouts ``out`` holds no projection of yet. Raises :class:`RunFailed` when
    that run fails."""

    named = {_projection_name(layout): layout for layout in layouts}
    done = out / PROJECTION / "projections"
    missing = {name: layout for name, layout in named.items() if not (done / name / "performance.log").is_file()}
    if missing:
        listing = tree / PROJECTIONS_FILE
        listing.parent.mkdir(parents=True, exist_ok=True)
        listing.write_text(
            "".join(
                f"{name}|{layout.nodes}|{','.join(map(str, layout.stage_ranks)) if layout.pp > 1 else ''}|"
                f"{layout_args(layout)}\n"
                for name, layout in missing.items()
            )
        )
        runner.run(tree, PROJECTION, TrainingJob((), {"HL_PROJECTIONS": PROJECTIONS_FILE}), out)
    return {name: _read(done / name, layout) for name, layout in named.items()}


def _projection_name(layout: Layout) -> str:
    return f"{layout.nodes}n-{name_of(layout)}-l{layout.num_layers}"


@dataclass(frozen=True)
class Ranked:
    """A layout as projected at the target: whether its simulated memory fits, and its projected tokens/s/GPU."""

    name: str
    layout: Layout
    memory_gb: float | None
    tokens_per_gpu: float | None
    fits: bool
    error: str = ""


def rank(projected: Iterable[Projected], memory_gb: float) -> list[Ranked]:
    """The target's layouts, those whose simulated memory fits first, each group by projected tokens/s/GPU."""

    ranked = [
        Ranked(
            name_of(p.layout),
            p.layout,
            p.memory_gb,
            p.tokens_per_gpu,
            p.memory_gb is not None and p.tokens_per_gpu is not None and p.memory_gb <= memory_gb,
            p.error,
        )
        for p in projected
    ]
    return sorted(ranked, key=lambda r: (not r.fits, -(r.tokens_per_gpu or 0.0)))


@dataclass(frozen=True)
class LayoutArm:
    """One arm of a layout window: the layout at the target, its proxy on the window's nodes, and the proxy's depth."""

    arm: Arm
    layout: Layout
    proxy: Layout

    @property
    def depth(self) -> int:
        return self.proxy.num_layers


def window_arms(
    ranked: Sequence[Ranked], recipe: Layout, nodes: int, depths: Sequence[int], tree: Path, best: int
) -> list[LayoutArm]:
    """The window's arms: the recipe's layout first, then the ``best`` fitting layouts the window's ``nodes`` can
    express as a proxy of their own, each at every one of ``depths`` (``<layout>@<layers>``). A layout whose pipeline
    the nodes cannot hold at every depth, or whose proxies are another layout's, is not measured: only its projection
    speaks for it."""

    arms: list[LayoutArm] = []
    seen: set[str] = set()
    layouts = 0
    for layout in [recipe] + [r.layout for r in ranked if r.fits and r.layout != recipe]:
        try:
            proxies = [build_proxy(layout, nodes, num_layers=depth).proxy for depth in depths]
        except ValueError:
            continue
        key = " ".join(layout_args(proxy) for proxy in proxies)
        if any(proxy.pp != layout.pp for proxy in proxies) or key in seen:
            continue
        seen.add(key)
        for proxy in proxies:
            arm = Arm(f"{name_of(layout)}@{proxy.num_layers}", tree, {"HL_SCALE_ARGS": layout_args(proxy)})
            arms.append(LayoutArm(arm, layout, proxy))
        layouts += 1
        if layouts == best + 1:
            break
    return arms


def _mean(values: Sequence[float | None]) -> float | None:
    measured = [value for value in values if value is not None]
    return sum(measured) / len(measured) if measured else None


def at_depth(ratios: Mapping[int, float], layers: int) -> float:
    """A layout's speed relative to the recipe's at ``layers``, from its ratios measured at shallower depths: a
    pipeline's one-sided stages (the embedding on the first, the output layer and loss on the last) weigh less the
    more layers a stage holds, so the ratio is fitted as ``a + b / depth`` through the two deepest measured and read at
    ``layers``; one measured depth is taken as it is."""

    depths = sorted(ratios)
    if len(depths) == 1:
        return ratios[depths[0]]
    shallow, deep = depths[-2], depths[-1]
    b = (ratios[shallow] - ratios[deep]) / (1 / shallow - 1 / deep)
    return ratios[deep] - b / deep + b / layers


def gap_at(gaps: Mapping[int, float], layers: int) -> float:
    """What a layout's measured peak exceeds its simulated one by at ``layers``, from the gaps its proxies measured:
    the simulation leaves out memory each layer holds, so the gap is fitted as a line through the two deepest proxies
    and read at ``layers``; one proxy's gap is taken as it is."""

    depths = sorted(gaps)
    if len(depths) == 1:
        return gaps[depths[0]]
    shallow, deep = depths[-2], depths[-1]
    per_layer = (gaps[deep] - gaps[shallow]) / (deep - shallow)
    return gaps[deep] + per_layer * (layers - deep)


def _estimate(
    own: Sequence[LayoutArm], peaks: Mapping[str, float], proxies: Mapping[str, Projected], target: Ranked | None
) -> float | None:
    """A layout's estimated peak at the target: its projection there plus the gap its proxies measured, carried to
    the target's depth (:func:`gap_at`)."""

    if not (target and target.memory_gb):
        return None
    gaps = {}
    for arm in own:
        simulated = proxies.get(_projection_name(arm.proxy))
        if arm.arm.name in peaks and simulated and simulated.memory_gb:
            gaps[arm.depth] = peaks[arm.arm.name] - simulated.memory_gb
    return target.memory_gb + gap_at(gaps, target.layout.num_layers) if gaps else None


def _measured(
    own: Sequence[LayoutArm],
    record: Mapping[str, Any],
    recipe: Mapping[int, float | None],
    proxies: Mapping[str, Projected],
    target: Ranked | None,
    memory_gb: float,
) -> dict[str, Any]:
    """What a window measured of one layout's arms: its speed at each depth, its ratios to the recipe's there and at
    the target's depth, its deepest proxy's peak, and its estimated peak at the target."""

    tokens = {arm.depth: _mean(record["readings"].get(arm.arm.name, ())) for arm in own}
    ratios = {
        depth: value / recipe[depth] for depth, value in tokens.items() if value is not None and recipe.get(depth)
    }
    deepest = max(own, key=lambda arm: arm.depth)
    peak = (record.get("peaks") or {}).get(deepest.arm.name)
    estimate = _estimate(own, record.get("peaks") or {}, proxies, target)
    return {
        "name": name_of(deepest.layout),
        "tokens_per_gpu": {str(depth): value for depth, value in tokens.items()},
        "ratio_to_recipe": {str(depth): value for depth, value in ratios.items()},
        "ratio_at_target": at_depth(ratios, deepest.layout.num_layers) if ratios else None,
        "peak_gb": peak,
        "target_peak_gb": estimate,
        "fits": estimate is not None and estimate <= MEMORY_HEADROOM * memory_gb,
    }


def choose(
    ranked: Sequence[Ranked],
    arms: Sequence[LayoutArm],
    record: Mapping[str, Any] | None,
    proxies: Mapping[str, Projected],
    memory_gb: float,
) -> dict[str, Any]:
    """The layout to train: among the window's measured layouts, the fastest at the target's depth (:func:`at_depth`
    of its ratios to the recipe's layout at each measured depth) whose estimated peak at the target (its projection
    there plus the gap its deepest proxy measured) is within :data:`MEMORY_HEADROOM` of ``memory_gb``; without a
    measured window, the best projected layout that fits."""

    targets = {r.name: r for r in ranked}
    measured = []
    if record is not None and record.get("status") == MEASURED:
        recipe = {
            arm.depth: _mean(record["readings"].get(arm.arm.name, ())) for arm in arms if arm.layout == arms[0].layout
        }
        for name in dict.fromkeys(name_of(arm.layout) for arm in arms):
            own = [arm for arm in arms if name_of(arm.layout) == name]
            measured.append(_measured(own, record, recipe, proxies, targets.get(name), memory_gb))
    fitting = [row for row in measured if row["fits"] and row["ratio_at_target"] is not None]
    projected = [r for r in ranked if r.fits]
    if fitting:
        name = max(fitting, key=lambda row: row["ratio_at_target"])["name"]
        how = "the fastest measured layout at the target's depth whose estimated peak at the target fits"
    elif projected:
        name = projected[0].name
        how = "the best projected layout that fits (no measured layout fits, or no window was measured)"
    else:
        return {"chosen": None, "how": "no layout's projected memory fits the target", "measured": measured}
    return {"chosen": name, "layout": dataclasses.asdict(targets[name].layout), "how": how, "measured": measured}


def trial_arms(ranked: Sequence[Ranked], recipe: Layout, tree: Path, best: int) -> list[LayoutArm]:
    """A trial at the target's own nodes: the recipe's layout and the ``best`` projected layouts that fit, each as it
    is, full depth."""

    layouts = [recipe] + [r.layout for r in ranked if r.fits and r.layout != recipe][:best]
    return [
        LayoutArm(Arm(name_of(layout), tree, {"HL_SCALE_ARGS": layout_args(layout)}), layout, layout)
        for layout in layouts
    ]


def _fastest_with_room(fitting: Sequence[Mapping[str, Any]], record: Mapping[str, Any]) -> tuple[str, str]:
    """Among layouts that fit, the fastest; but of those whose speed is within the trial's noise of it (the training
    rule's bar from the spread of each layout's runs), the one that leaves the most memory: what a search changes next
    needs room, and a speed the noise cannot tell apart buys nothing."""

    fastest = max(fitting, key=lambda row: row["tokens_per_gpu"])
    spreads = [
        DispersionThreshold(tuple(runs))
        for runs in (
            [value for value in record["readings"].get(row["name"], ()) if value is not None] for row in fitting
        )
        if len(runs) >= 2
    ]
    bar = max((training_bar_pct(spread) for spread in spreads), default=0.0)
    floor = fastest["tokens_per_gpu"] * (1 - bar / 100)
    tied = [row for row in fitting if row["tokens_per_gpu"] >= floor]
    roomiest = min(tied, key=lambda row: row["peak_gb"])
    if roomiest is fastest:
        return fastest["name"], "the fastest layout measured at the target whose peak fits"
    return roomiest["name"], (
        f"within the trial's noise ({bar:.1f}%) of the fastest layout measured at the target, "
        f"{fastest['name']}, and the one of them that leaves the most memory"
    )


def choose_from_trials(
    ranked: Sequence[Ranked], arms: Sequence[LayoutArm], record: Mapping[str, Any] | None, memory_gb: float
) -> dict[str, Any]:
    """The layout to train from a trial at the target: of those whose measured peak is within :data:`MEMORY_HEADROOM`
    of ``memory_gb``, the fastest, or of those the trial's noise cannot tell from it the one that leaves the most memory
    (:func:`_fastest_with_room`); without one, the best projected layout that fits."""

    measured = []
    if record is not None and record.get("status") == MEASURED:
        for arm in arms:
            tokens = _mean(record["readings"].get(arm.arm.name, ()))
            peak = (record.get("peaks") or {}).get(arm.arm.name)
            measured.append(
                {
                    "name": arm.arm.name,
                    "tokens_per_gpu": tokens,
                    "peak_gb": peak,
                    "failure": (record.get("failures") or {}).get(arm.arm.name),
                    "fits": tokens is not None and peak is not None and peak <= MEMORY_HEADROOM * memory_gb,
                }
            )
    fitting = [row for row in measured if row["fits"]]
    targets = {r.name: r for r in ranked}
    if fitting:
        name, how = _fastest_with_room(fitting, record)
    elif any(r.fits for r in ranked):
        name = next(r.name for r in ranked if r.fits)
        how = "the best projected layout that fits (no layout measured at the target fits)"
    else:
        return {"chosen": None, "how": "no layout's projected memory fits the target", "measured": measured}
    return {"chosen": name, "layout": dataclasses.asdict(targets[name].layout), "how": how, "measured": measured}


def layout_record(ranked: Sequence[Ranked], decision: Mapping[str, Any], window: Mapping[str, Any] | None) -> dict:
    return {
        "projected": [
            {
                "name": r.name,
                "memory_gb": r.memory_gb,
                "tokens_per_gpu": r.tokens_per_gpu,
                "fits": r.fits,
                "error": r.error,
            }
            for r in ranked
        ],
        "window": None
        if window is None
        else {key: window.get(key) for key in ("status", "readings", "peaks", "gains_pct", "bar_pct", "gpu_hours")},
        **decision,
    }


@dataclass(frozen=True)
class LayoutSearch:
    """What a layout search needs: the recipe's own layout, the sizes to try, the target's memory per GPU, the tree it
    runs, the runner config of its runs (the recipe, the bench script, the cluster), the window's nodes and the
    proxies' depths (two: a pipeline's measured cost is carried to the target's depth), how many projected layouts the
    window measures, its measuring rounds, and the length of one of its runs (one measured at the target's scale,
    else :data:`LAYOUT_RUN_SECONDS`)."""

    recipe: Layout
    space: LayoutSpace
    memory_gb: float
    tree: Path
    config: RunnerConfig
    window_nodes: int
    depths: tuple[int, ...]
    best: int = 3
    repeats: int = 2
    run_seconds: float = LAYOUT_RUN_SECONDS

    @property
    def at_target(self) -> bool:
        """Whether the window holds the target's own nodes: its layouts are then tried as they are, full depth."""

        return self.window_nodes >= self.recipe.nodes


#: Runs a booked window: :func:`~.windows.run_window` (arms against the root) or :func:`~.windows.run_trials`.
WindowRun = Callable[..., "dict[str, Any]"]
#: Books a window: the plan, the runner config of its runs, its expected hours and how it runs; its record, or why it
#: was not run.
Booker = Callable[[WindowPlan, RunnerConfig, float, WindowRun], "dict[str, Any] | str"]


def search_layouts(search: LayoutSearch, out: Path, book: Booker) -> dict[str, Any]:
    """Project every candidate layout and the proxies of the best, on one node (released after), measure those
    proxies in one window, choose (:func:`choose`) and write ``layout.json``; returns its record. A recorded search
    is not run again."""

    path = out / "layout.json"
    if path.is_file():
        return json.loads(path.read_text())
    config = dataclasses.replace(search.config, nodes=1, record=str(out / "rgpu_session"), memory_gb=0.0)
    transport = transport_of(config, out)
    runner = Runner(config, transport, out)
    try:
        projected = project_layouts(runner, search.tree, candidates(search.recipe, search.space), out / "target")
        if all(p.error for p in projected.values()):
            # A broken projection (its dependency missing, the framework's arguments refused) says nothing about
            # any layout: the search stops rather than go on with the recipe's untested.
            raise RuntimeError(f"no layout could be projected: {next(iter(projected.values())).error}")
        ranked = rank(projected.values(), search.memory_gb)
        if search.at_target:
            arms, proxies = trial_arms(ranked, search.recipe, search.tree, search.best), {}
        else:
            arms = window_arms(ranked, search.recipe, search.window_nodes, search.depths, search.tree, search.best)
            proxies = project_layouts(runner, search.tree, [arm.proxy for arm in arms], out / "proxies")
    finally:
        transport.close()
    window: dict[str, Any] | str | None = None
    if len({name_of(arm.layout) for arm in arms}) > 1:
        runs = 1 + search.repeats * len(arms)
        hours = LAYOUT_WINDOW_OVERHEAD_HOURS + runs * search.run_seconds / 3600
        plan = WindowPlan(
            "t0-layouts",
            search.window_nodes,
            search.config.cluster,
            tuple(arm.arm for arm in arms),
            search.config.account,
            max(1.0, round(2 * hours)),
            repeats=search.repeats,
            loss_check=False,
        )
        window = book(plan, search.config, hours, run_trials if search.at_target else run_window)
    measured = window if isinstance(window, dict) else None
    if search.at_target:
        decision = choose_from_trials(ranked, arms, measured, search.memory_gb)
    else:
        decision = choose(ranked, arms, measured, proxies, search.memory_gb)
    record = layout_record(ranked, decision, measured)
    if isinstance(window, str):
        record["window_skipped"] = window
    save(path, record)
    return record


def layout_of(record: Mapping[str, Any]) -> Layout:
    return Layout(**record["layout"])


def save(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1) + "\n")


__all__ = [
    "MEMORY_HEADROOM",
    "LayoutArm",
    "LayoutSearch",
    "LayoutSpace",
    "Projected",
    "Ranked",
    "at_depth",
    "gap_at",
    "candidates",
    "pipeline_splits",
    "choose_from_trials",
    "choose",
    "layout_of",
    "layout_record",
    "name_of",
    "project_layouts",
    "rank",
    "save",
    "search_layouts",
    "trial_arms",
    "window_arms",
]
