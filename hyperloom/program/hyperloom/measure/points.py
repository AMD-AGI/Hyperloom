# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Measurement points: the YAML each test is run from, generated from the canonical configuration.

A point is the canonical measurement configuration with the recipe's launch settings, the concurrency level and the
``RUN_EVAL`` switch the request names, rendered by ``materialize_benchmark_config``. An AgentX canonical
(``benchmark.agentx`` enabled) is rendered as that function renders one: the launch goes into
``agentx.launch_overrides``, the concurrency into ``benchmark.envs.CONC``, and a point replays or evaluates. The
result is read back and held to the request before it is handed out: a launch variable the renderer dropped, a
``RUN_EVAL`` or concurrency that is not the requested one, or a surface that differs from the canonical one refuses
the request instead of measuring something else.
"""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

import yaml

from hyperloom.common.benchmark_config import BenchmarkPoint, read_benchmark_point
from hyperloom.common.env_safety import filter_untrusted_env_mapping, is_allowed_variant_env_key
from hyperloom.common.session_files import shared_options
from hyperloom_common.io import atomic_write_text
from hyperloom.common.outside_facts import (
    ENV_CONC,
    ENV_EP,
    ENV_EVAL_ONLY,
    ENV_ISL,
    ENV_MAX_MODEL_LEN,
    ENV_OSL,
    ENV_RANDOM_RANGE_RATIO,
    ENV_RUN_EVAL,
    ENV_TP,
)
from hyperloom.contracts.measurement import AttachmentRef, TestKind, TestRequest
from hyperloom.contracts.recipe import LaunchConfig, Recipe, RecipeError
from hyperloom.frameworks import framework_registry
from hyperloom.launch.server_args import merge_server_args
from hyperloom.measure.accuracy import QUALITY_REFERENCE_FILE
from hyperloom.measure.attachments import attachment_placeholder
from hyperloom.measure.compile import CompiledEnvironment, EnvironmentCompiler
from hyperloom.measure.eval_context import check_eval_context
from hyperloom.measure.checkpoint import CheckpointPlan
from hyperloom.measure.surface import (
    MeasurementSurface,
    SurfaceViolation,
    check_launch_envs,
    check_point,
    check_surface,
    extract_surface,
    measurement_envs,
    point_values,
)
from hyperloom.rounds.workload.workload_envs import (
    BenchmarkTarget,
    LaunchLayer,
    MaterializeOptions,
    PromptDatasetError,
    WorkloadShape,
    default_baseline_config,
    materialize_benchmark_config,
)
from hyperloom.rounds.agentx_point import enable_profile
from hyperloom.launch.server_pins import ServerPins
from hyperloom.launch.frozen_base import ServerBase, launch_change, server_base, server_base_at
from inference_suite.argv import argv_flag_occurrences, canonical_flag_name, flag_occurrences
from inference_suite import runner_owned
from inference_suite.contracts import BaseLaunch

_UTF8 = "utf-8"


class PointError(RecipeError):
    """A point cannot be generated the way the request describes it."""


@dataclass(frozen=True)
class QualityGate:
    """How a scriptable test's image-quality gate runs: against ``reference``, which the test ships as an attachment,
    or, with none, establishing it at :data:`~hyperloom.measure.accuracy.QUALITY_REFERENCE_FILE` below its output. A
    directory reference is the directory the image was written in; the script is named the image's place in it, as
    the test that established it was, so what it kept beside that path is beside it again."""

    reference: AttachmentRef | None = None

    def render_options(self) -> dict[str, Any]:
        """The rendering options that make a point's script compare with the reference, or write it."""
        if self.reference is None:
            return {"establish_quality_ref": True, "quality_ref": str(QUALITY_REFERENCE_FILE)}
        placed = attachment_placeholder(self.reference.id)
        if self.reference.kind == "dir":
            placed = f"{placed}/{QUALITY_REFERENCE_FILE.name}"
        return {"quality_ref": placed}

    def environment(self, environment: CompiledEnvironment) -> CompiledEnvironment:
        """``environment`` with the reference among its attachments, when the gate compares with one."""
        if self.reference is None:
            return environment
        return replace(environment, attachments=(*environment.attachments, self.reference))


@dataclass(frozen=True)
class CanonicalMeasurement:
    """The active canonical measurement configuration: a base YAML, how it is rendered, and its surface.

    ``materialize`` holds the keyword arguments the base is rendered with (workload shape, model path, GPU type,
    InferenceX path, benchmark script), the same for every test of the session. ``frozen_base`` is the session's
    frozen base launch, whose source launch at a level a point at that level is seeded with; ``None`` seeds every
    level alike. ``quality`` is how a scriptable test's quality gate runs; ``None`` for none. ``pinned_envs`` are the
    variables the session renders into every point itself (an operator's ``--extra-env`` pins and the checkout they
    run), which no recipe and no compiled environment may set. ``pins`` are the server flags the session holds, which
    a point seeded with the source's launch at its level holds too.
    """

    config_path: Path
    surface: MeasurementSurface
    primary_concurrency: int
    materialize: Mapping[str, Any] = field(default_factory=dict)
    frozen_base: BaseLaunch | None = None
    quality: QualityGate | None = None
    pinned_envs: frozenset[str] = frozenset()
    pins: ServerPins = ServerPins()

    def seed_at(self, level: int) -> dict[str, Any]:
        """The rendering options that seed a point at ``level`` with the source's own launch there."""
        if self.frozen_base is None:
            return {}
        return {"server_base": server_base_at(self.frozen_base, level, self.pins)}

    def served_base(self) -> ServerBase:
        """The server half of the frozen base launch this measurement was taken on; empty for one taken on no base."""
        return ServerBase() if self.frozen_base is None else server_base(self.frozen_base)

    def seeded_by_session(self) -> CanonicalMeasurement:
        """This canonical with every level seeded with the session's own launch, as every test but a concurrency
        sweep's is rendered."""
        return replace(self, frozen_base=None)

    @property
    def agentx(self) -> bool:
        """Whether the base configuration is a native AgentX benchmark, the round library's own test for its
        workload."""

        return read_benchmark_point(self.config_path).agentx


def _render(canonical: CanonicalMeasurement, out_dir: Path, name: str, **overrides: Any) -> dict[str, Any]:
    """The base configuration rendered by ``materialize_benchmark_config``, at the ``CONC`` the pins name.

    An AgentX benchmark carries its concurrency in ``benchmark.envs``, not in the server environment the pins feed, so
    ``CONC`` is taken out of them and written there, and so is a ``RUN_EVAL`` that is on, with ``EVAL_ONLY`` beside it.
    The AgentX materializer hands every variable it is given to the server, so the variables are held to the allowlist
    the InferenceX renderer applies first; one that does not pass is missing from the point, and
    :func:`_check_launch_present` refuses it. ``inferencex_path`` names the InferenceX
    checkout the point runs from; the renderer reads it from ``INFERENCEX_PATH`` alone, so it is written over that.
    """

    options = {**canonical.materialize, **overrides, "out_name": name}
    inferencex = str(options.pop("inferencex_path", None) or "").strip()
    workload: dict[str, Any] = {}
    if canonical.agentx:
        pins = dict(options.get("extra_envs") or {})
        workload[ENV_CONC] = int(pins.pop(ENV_CONC))
        evaluation = pins.pop(ENV_RUN_EVAL, _NO_EVALUATION)
        if evaluation != _NO_EVALUATION:
            workload.update({ENV_RUN_EVAL: evaluation, ENV_EVAL_ONLY: evaluation})
        options["extra_envs"], _ = filter_untrusted_env_mapping(pins, allow_predicate=is_allowed_variant_env_key)
    try:
        path = materialize_benchmark_config(canonical.config_path, out_dir, **_materialize_args(options))
    except PromptDatasetError as exc:
        raise PointError(str(exc)) from exc
    with path.open(encoding=_UTF8) as handle:
        config = yaml.safe_load(handle) or {}
    config["benchmark"]["envs"].update(workload)
    if inferencex:
        config["benchmark"]["inferencex_path"] = inferencex
    if workload or inferencex:
        atomic_write_text(path, yaml.safe_dump(config, sort_keys=False), options=shared_options(config))
    return config


def _materialize_args(options: Mapping[str, Any]) -> dict[str, Any]:
    """``options``, keyword by keyword, as the launch, target and options values the renderer takes them in."""

    left = dict(options)
    split = {
        name: kind(**{item.name: left.pop(item.name) for item in fields(kind) if item.name in left})
        for name, kind in (("launch", LaunchLayer), ("target", BenchmarkTarget), ("options", MaterializeOptions))
    }
    if left:
        raise TypeError(f"the renderer takes no {', '.join(sorted(left))}")
    return split


def _reference(canonical: CanonicalMeasurement, pins: Mapping[str, str], seed: Mapping[str, Any]) -> dict[str, Any]:
    """The canonical configuration rendered with ``pins`` on ``seed``, which a generated point is compared with."""

    scratch = Path(tempfile.mkdtemp(prefix="hl-ref-"))
    try:
        return _render(canonical, scratch, "reference.yaml", extra_envs=pins, **seed)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


#: ``RUN_EVAL`` of a point that runs no evaluation round.
_NO_EVALUATION = "false"
#: The file :func:`default_canonical` renders the canonical measurement to, in its ``out_dir``.
CANONICAL_FILE = "canonical.yaml"


def default_canonical(
    out_dir: Path,
    *,
    primary_concurrency: int,
    config_path: Path | None = None,
    frozen_base: BaseLaunch | None = None,
    **materialize: Any,
) -> CanonicalMeasurement:
    """Render the shipped baseline configuration at the primary operating point and take its surface.

    ``materialize`` names the workload ``shape`` the session runs at, with the rest of what the base is rendered with.
    The evaluation settings are part of the surface, so an InferenceX canonical is rendered with ``RUN_EVAL`` on; an
    AgentX one replays and evaluates nothing.
    """

    base = config_path or default_baseline_config()
    if frozen_base is not None:
        materialize = {"server_base": server_base(frozen_base), **materialize}
    canonical = CanonicalMeasurement(base, MeasurementSurface({}), primary_concurrency, materialize, frozen_base)
    evaluation = {} if canonical.agentx else {ENV_RUN_EVAL: "true"}
    config = _render(canonical, out_dir, CANONICAL_FILE, extra_envs={ENV_CONC: str(primary_concurrency), **evaluation})
    surface = extract_surface(config)
    return CanonicalMeasurement(base, surface, primary_concurrency, materialize, frozen_base)


def _check_launch_envs(canonical: CanonicalMeasurement, names: Sequence[str]) -> None:
    """Refuse a launch environment that sets a measurement variable or one the session pins for every point."""

    check_launch_envs(names)
    if pinned := sorted(canonical.pinned_envs.intersection(names)):
        raise SurfaceViolation(
            f"the launch environment sets {', '.join(pinned)}, which the session pins for every point"
        )


def _concurrencies(requested: Sequence[int], canonical: CanonicalMeasurement) -> tuple[int, ...]:
    levels = tuple(requested) or (canonical.primary_concurrency,)
    if any(isinstance(c, bool) or not isinstance(c, int) or c <= 0 for c in levels) or len(set(levels)) != len(levels):
        raise PointError(f"concurrency must be distinct positive integers, got {list(levels)}")
    return levels


def launch_carriers(config: Mapping[str, Any]) -> tuple[Mapping[str, Any], str | None]:
    """Where a rendered point carries the recipe's launch: the variables, and the text holding its server arguments.

    The text is ``None`` for a framework the registry does not know. An AgentX point carries both in
    ``agentx.launch_overrides``; any other in ``benchmark.envs``.
    """

    point = BenchmarkPoint.from_document(config)
    if point.agentx:
        return point.server_envs, " ".join(point.agentx_launch.append_args)
    spec = framework_registry.FRAMEWORKS.get(point.framework.lower())
    return point.server_envs, None if spec is None else str(point.server_envs.get(spec.extra_args_env, ""))


#: The engine seed a measured launch runs with when neither the recipe nor the base launch names one. Unpinned, the engine
#: draws a fresh one at every start, and under speculative decoding's rejection sampling the accept length, and with it
#: the throughput, moves with that draw, so two cold starts of one recipe would not measure the same launch.
MEASUREMENT_SEED = 0


def _seeded(server_args: str, reference: Mapping[str, Any]) -> str:
    """``server_args`` with the framework's seed option set to :data:`MEASUREMENT_SEED`, unless they or the launch
    the base ``reference`` rendering carries already name one, or the framework takes none.

    An AgentX point composed on the session's frozen base (``replace_args``) carries the base's whole argv, the
    recipe's own seed included, so that seed is seen and kept. One with no base composed launches the argv its recipe
    resolves when the round runs, which no rendering shows; a seed appended after the recipe's own would win in the
    engine's argument parser, so nothing is added and the recipe keeps whatever it sets.
    """

    point = BenchmarkPoint.from_document(reference)
    spec = framework_registry.FRAMEWORKS.get(point.framework.lower())
    flag = None if spec is None else spec.seed_flag
    if flag is None or (point.agentx and not point.agentx_launch.replace_args):
        return server_args
    _, carried = launch_carriers(reference)
    named = {name for name, _value in flag_occurrences(f"{server_args} {carried or ''}")}
    if canonical_flag_name(flag) in named:
        return server_args
    return merge_server_args(server_args, f"{flag} {MEASUREMENT_SEED}")


def _check_removals(config: Mapping[str, Any], launch: LaunchConfig) -> None:
    """Every option the recipe removes from the launch the framework resolves must be among an AgentX point's
    removals, or the round would launch with it. Any other point carries its whole launch in the recipe's own arguments,
    so a removal it could not make is refused, not left on.

    An AgentX launch composed on the session base (``replace_args``) carries the base's whole argv, so a removal is
    made by leaving the option out of it; the round removes from the base what that argv lacks.
    """

    if not launch.remove_args:
        return
    names = ", ".join(launch.remove_args)
    point = BenchmarkPoint.from_document(config)
    if not point.agentx:
        raise PointError(f"only an AgentX point removes options of the launch it resolves, so {names} would stay")
    if point.agentx_launch.replace_args:
        carried = {name for name, _value in argv_flag_occurrences(point.agentx_launch.append_args)}
        kept = sorted(name for name in launch.remove_args if canonical_flag_name(name) in carried)
    else:
        removed = set(point.agentx_launch.remove_args)
        kept = sorted(name for name in launch.remove_args if name not in removed)
    if kept:
        raise PointError(f"the renderer did not remove launch arguments {', '.join(kept)}")


def _check_launch_present(config: Mapping[str, Any], launch: LaunchConfig, envs: Mapping[str, str]) -> None:
    """Every variable and argument the recipe launches with must be in the YAML, or the test would not use it, and
    every option it removes must be removed (:func:`_check_removals`)."""

    _check_removals(config, launch)
    present, carried = launch_carriers(config)
    missing = sorted(name for name, value in {**launch.envs, **envs}.items() if str(present.get(name)) != value)
    if missing:
        raise PointError(f"the renderer dropped or changed launch variables {', '.join(missing)}")
    if carried is None:
        return
    flags = {token.split("=", 1)[0] for token in launch.server_args.split() if token.startswith("--")}
    absent = sorted(flag for flag in flags if flag not in carried)
    if absent:
        raise PointError(f"the renderer dropped launch arguments {', '.join(absent)}")


def _rendered_point(
    canonical: CanonicalMeasurement, out_dir: Path, name: str, launch: LaunchConfig, pins: Mapping[str, str]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The point of ``launch`` at the level and evaluation ``pins`` name, rendered in ``out_dir`` as ``name`` on the
    source's launch there, its engine seed pinned (:func:`_seeded`), and the rendering of no launch it is compared
    with."""

    seed = canonical.seed_at(int(pins[ENV_CONC]))
    reference = _reference(canonical, pins, seed)
    config = _render(
        canonical,
        out_dir,
        name,
        extra_server_args=_seeded(launch.server_args, reference),
        extra_envs={**launch.envs, **pins},
        remove_args=launch.remove_args,
        **seed,
        **({} if canonical.quality is None else canonical.quality.render_options()),
    )
    return config, reference


@dataclass(frozen=True)
class ServedLaunch:
    """The server arguments and environment a test's server starts with, as its point carries them."""

    args: str
    env: Mapping[str, str]


def served_launch(canonical: CanonicalMeasurement, launch: LaunchConfig) -> ServedLaunch:
    """What a test of a recipe of ``launch`` starts its server with at the primary concurrency: its point rendered as
    every test but a sweep's is (:meth:`CanonicalMeasurement.seeded_by_session`, :func:`_rendered_point`) and read back
    (:func:`launch_carriers`), its environment less what the measurement and the runner set themselves: the
    variables of the workload, the evaluation and the request (:func:`measurement_envs`), the round's shape
    (:attr:`WorkloadShape.ENVS`), those the runner owns on the session's base, and the one carrying the arguments.
    Raises as :func:`generate_points` does for a launch no point can be rendered with."""

    owned = () if canonical.frozen_base is None else runner_owned(canonical.frozen_base).env
    session = canonical.seeded_by_session()
    pins = {ENV_CONC: str(session.primary_concurrency), ENV_RUN_EVAL: _NO_EVALUATION}
    scratch = Path(tempfile.mkdtemp(prefix="hl-served-"))
    try:
        config, _ = _rendered_point(session, scratch, "served.yaml", launch, pins)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    envs, args = launch_carriers(config)
    carrier = framework_registry.FRAMEWORKS.get(BenchmarkPoint.from_document(config).framework.lower())
    measured = {*measurement_envs(envs), *WorkloadShape.ENVS, *owned}
    if carrier is not None:
        measured.add(carrier.extra_args_env)
    env = {str(name): str(value) for name, value in envs.items() if name not in measured and value is not None}
    return ServedLaunch(args or "", env)


def generate_points(
    environment: CompiledEnvironment,
    canonical: CanonicalMeasurement,
    out_dir: Path,
    *,
    concurrency: Sequence[int] = (),
    accuracy: bool = False,
) -> tuple[Path, ...]:
    """One YAML per concurrency level, all sharing one service, each checked against its request.

    Raises :class:`~hyperloom.measure.surface.SurfaceViolation` when the recipe or the rendered point changes the
    measurement surface, :class:`PointError` when the rendered point does not carry the recipe's launch settings, and
    :class:`~hyperloom.measure.eval_context.EvalContextError` when an accuracy point's launch serves less context than
    its evaluation runs in; an AgentX one's evaluation takes its context from the launch itself.
    """

    launch = environment.recipe.launch
    if canonical.frozen_base is not None:  # levels seeded with the source's launch take what the recipe restates there
        change = launch_change(canonical.frozen_base, launch.server_args, launch.envs, launch.remove_args)
        launch = replace(launch, server_args=change.args, envs=dict(change.env))
    _check_launch_envs(canonical, [*launch.envs, *environment.envs])
    out_dir.mkdir(parents=True, exist_ok=True)
    points = []
    for index, level in enumerate(_concurrencies(concurrency, canonical)):
        pins = {ENV_CONC: str(level), ENV_RUN_EVAL: "true" if accuracy else _NO_EVALUATION}
        name = f"point-{index}-c{level}.yaml"
        config, reference = _rendered_point(
            canonical, out_dir, name, replace(launch, envs={**launch.envs, **environment.envs}), pins
        )
        check_surface(config, canonical.surface)
        check_point(config, concurrency=level, accuracy=accuracy, reference=point_values(reference))
        _check_launch_present(config, launch, environment.envs)
        if flag := framework_registry.hal_statistics_flag(_framework(canonical)):
            _, args = launch_carriers(config)
            hal = [
                key
                for key, value in flag_occurrences(args)
                if key in (canonical_flag_name(flag), "device-profiling-mode", "device-profiling-output")
                and value.lower() not in ("false", "0")
            ]
            if hal:
                raise PointError(
                    f"HAL profiling is reserved for profile tests, not the measured launch: {hal[0]} is set"
                )
        if accuracy and not canonical.agentx:
            envs, carried = launch_carriers(config)
            check_eval_context(envs, carried or "")
        points.append(out_dir / name)
    return tuple(points)


#: Surface fields a profile point may change: the profile run lowers its output length to fit the capture window.
_PROFILE_SURFACE_EXEMPT = (f"envs.{ENV_OSL}",)
#: What the profile point takes from the canonical rendering, so the profile configuration's own defaults for the
#: workload (a different input length, another TP) cannot make it profile a workload the tests do not run.
_PROFILE_PINNED = (ENV_TP, ENV_EP, ENV_ISL, ENV_RANDOM_RANGE_RATIO, ENV_MAX_MODEL_LEN)


def _framework(canonical: CanonicalMeasurement) -> str:
    return str(canonical.surface.fields.get("benchmark.framework") or framework_registry.DEFAULT_FRAMEWORK)


def _profile_canonical(canonical: CanonicalMeasurement) -> CanonicalMeasurement:
    """The canonical measurement rendered from the shipped profile configuration of its framework."""

    framework = _framework(canonical)
    path = default_baseline_config().parent / framework_registry.shipped_config_name("profile", framework)
    return CanonicalMeasurement(path, canonical.surface, canonical.primary_concurrency, canonical.materialize)


#: The steps an AgentX profile captures with the PyTorch profiler when its point names no count: half the default (256)
#: :func:`~hyperloom.rounds.agentx_point.enable_profile` fills in, because a large multi-GPU MoE point can otherwise
#: write more trace than a result may carry.
AGENTX_PROFILE_STEPS = 128


def _limit_agentx_capture(point: Path) -> None:
    """Give the AgentX profile ``point`` the capture window of :data:`AGENTX_PROFILE_STEPS` steps, unless it names one."""
    config = yaml.safe_load(point.read_text(encoding=_UTF8)) or {}
    profiler = config.setdefault("benchmark", {}).setdefault("profiler", {}).setdefault("torch_profiler", {})
    if "num_steps" in profiler:
        return
    profiler["num_steps"] = AGENTX_PROFILE_STEPS
    point.write_text(yaml.safe_dump(config, sort_keys=False), encoding=_UTF8)


def generate_profile_point(
    environment: CompiledEnvironment, canonical: CanonicalMeasurement, out_dir: Path
) -> tuple[Path, ...]:
    """The one point of a ``profile`` test: the recipe's launch on the shipped profile configuration.

    A HAL profile adds dispatch timing and shutdown statistics to the ordinary point. For torch the profile configuration
    turns the profiler on (``PROFILE=1``, ``PROFILE_EXTRA_BODY``, the framework's
    capture flags) and the renderer sizes the capture window from the workload.
    The point runs at the primary concurrency without accuracy; apart from the output length the measurement surface
    must still be the canonical one. An AgentX workload profiles the point it measures: the round captures the traces
    when the point's ``profiler.torch_profiler`` is enabled.
    """

    if canonical.agentx:
        (point,) = generate_points(environment, canonical, out_dir, concurrency=(canonical.primary_concurrency,))
        _limit_agentx_capture(point)
        enable_profile(point)
        return (point,)
    framework = _framework(canonical)
    if flag := framework_registry.hal_statistics_flag(framework):
        (point,) = generate_points(environment, canonical, out_dir)
        config = yaml.safe_load(point.read_text(encoding=_UTF8))
        envs = config["benchmark"]["envs"]
        key = framework_registry.extra_args_env(framework)
        # The statistics switch alone reports host queues. Drain the finite device event buffer during prefill.
        timing = "--device_profiling_mode=dispatch-events,executable-metadata --device_profiling_flush_interval_ms=5"
        envs[key] = merge_server_args(envs.get(key), f"{timing} {flag}=true")
        atomic_write_text(point, yaml.safe_dump(config, sort_keys=False), options=shared_options(config))
        return (point,)
    launch = environment.recipe.launch
    if canonical.frozen_base is not None:  # levels seeded with the source's launch take what the recipe restates there
        change = launch_change(canonical.frozen_base, launch.server_args, launch.envs, launch.remove_args)
        launch = replace(launch, server_args=change.args, envs=dict(change.env))
    _check_launch_envs(canonical, [*launch.envs, *environment.envs])
    out_dir.mkdir(parents=True, exist_ok=True)
    level = canonical.primary_concurrency
    pins = {ENV_CONC: str(level), ENV_RUN_EVAL: _NO_EVALUATION}
    rendered = _reference(canonical, pins, canonical.seed_at(level))
    reference = BenchmarkPoint.from_document(rendered).envs
    workload = {name: str(reference[name]) for name in _PROFILE_PINNED if reference.get(name) is not None}
    config = _render(
        _profile_canonical(canonical),
        out_dir,
        "point-profile.yaml",
        extra_server_args=_seeded(launch.server_args, rendered),
        extra_envs={**_scriptable_program(canonical, reference), **launch.envs, **environment.envs, **workload, **pins},
        remove_args=launch.remove_args,
    )
    check_surface(config, canonical.surface, ignore=_PROFILE_SURFACE_EXEMPT)
    check_point(config, concurrency=level, accuracy=False, reference={})
    _check_launch_present(config, launch, environment.envs)
    return (out_dir / "point-profile.yaml",)


def _scriptable_program(canonical: CanonicalMeasurement, reference: Mapping[str, Any]) -> dict[str, str]:
    """The variables of the canonical point ``reference`` a scriptable framework's profile takes, the recipe's set over
    them: its shipped profile configuration runs another program (torch.compile on, fewer runs), and the profile must
    trace the one the tests time. None for a serving framework, whose profile configuration is its own."""

    if not framework_registry.is_scriptable(_framework(canonical)):
        return {}
    given = {name: str(value) for name, value in reference.items() if value is not None}
    return filter_untrusted_env_mapping(given, allow_predicate=is_allowed_variant_env_key)[0]


@dataclass(frozen=True)
class AcceptedMeasurement:
    """What acceptance produces for a test request: its environment and the points it runs, and the AgentX checkpoint
    the toolbox decided the test runs (``None`` for none)."""

    environment: CompiledEnvironment
    points: tuple[Path, ...]
    checkpoint: CheckpointPlan | None = None


def accept_measurement(
    request: TestRequest,
    parent_recipe: Recipe,
    compiler: EnvironmentCompiler,
    canonical: CanonicalMeasurement,
    out_dir: Path,
) -> AcceptedMeasurement:
    """Acceptance after the request's own checks: compile, generate the points, check the measurement surface.

    ``parent_recipe`` is the recipe of ``request.parent_commit``. Any refusal is a
    :class:`~hyperloom.contracts.recipe.RecipeError`, raised before the request is queued.
    """

    environment = compiler.compile(parent_recipe, request.delta)
    if request.kind is TestKind.PROFILE:
        return AcceptedMeasurement(environment, generate_profile_point(environment, canonical, out_dir))
    if request.accuracy and canonical.agentx and request.kind is not TestKind.ACCURACY:
        raise PointError("an AgentX replay carries no evaluation: leave accuracy out, an accuracy test runs it alone")
    points = generate_points(
        environment, canonical, out_dir, concurrency=request.concurrency, accuracy=request.accuracy
    )
    return AcceptedMeasurement(canonical.quality.environment(environment) if canonical.quality else environment, points)


__all__ = [
    "AGENTX_PROFILE_STEPS",
    "CANONICAL_FILE",
    "AcceptedMeasurement",
    "CanonicalMeasurement",
    "PointError",
    "QualityGate",
    "ServedLaunch",
    "accept_measurement",
    "default_canonical",
    "generate_points",
    "generate_profile_point",
    "launch_carriers",
    "served_launch",
]
