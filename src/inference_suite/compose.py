# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Compose a round's launch from its frozen base and the config's layers.

The order is fixed: base, user removals, user additions, candidate removals, candidate additions, the golden layer (when
the round applies it), the guard (the round's model path, address, GPU mask or HRX card assignment, the framework's own ready timeout and its crash-dump switch), the runner's layer
(with the framework's metrics flag when the round scrapes ``/metrics``), then the profiler layer of a profile round. A
layer's flag beats every earlier group of the same flag; a later alias of it wins only because the engine applies the
last one. Neither the user nor the candidate may set what the guard or the runner owns, nor, under a golden layer, what
golden owns; such a layer is refused, not overridden, so the refusal names whose layer it was. The framework's own
ready timeout and crash-dump switch are the exception: recipes raise the timeout for a slow start, and a round's user
layer re-states its base's environment, so the guard's value replaces whatever a layer below set. A flag the server
config pins must end the composition at its pinned values, and no layer may set a flag it pins unset; a launch that
does either is refused, naming the layer that changed, removed or set the flag.

The server runs as the framework's server module under ``server.framework_python``, the interpreter the version probe
and the parser check run, never the base's entrypoint through ``PATH``; a native server (llama.cpp's) runs as its
entrypoint, the program its version probe ran. A base whose entrypoint is not its framework's server command names a
program the round would not run, so it is refused. The guard names the model as the server loads it: the model
directory, or the one model file in it for a framework that loads a file.
"""

from __future__ import annotations

import math
import shlex
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from hyperloom_common.visible_devices import GPU_MASK_ENV_NAMES, ROCR_LEVEL_VARS, pin_cards
from inference_suite.argv import (
    PinDecision,
    argv_flag_occurrences,
    canonical_flag_name,
    decide_pin,
    flag_groups,
    is_flag,
    normalize_argv,
    parse_removal_specs,
    unset_pin_setter,
)
from inference_suite.contracts.base_launch import BaseLaunch, EnvValue, RunnerOwned
from inference_suite.contracts.config import GoldenUse, LaunchDelta, RunnerLayer, ServerConfig, SuiteConfig
from inference_suite.contracts.launch import (
    ClientInvocation,
    EvalInvocation,
    FrameworkCheck,
    Launch,
    LaunchArg,
    LaunchEnv,
    LaunchError,
    LayerSource,
    Removal,
    ToolPins,
    VersionCheck,
)
from inference_suite.contracts.report import FailedStep
from inference_suite.frameworks import (
    Framework,
    FrameworkFacts,
    HRX_GPU_SCHEME_MASK_ENVS,
    ModelFileError,
    ServerCommand,
    ServerFlags,
    framework_facts,
)
from inference_suite.golden import GOLDEN_OWNED_ENV_PREFIXES, golden_owned_settings, is_golden_owned_flag

#: The mask that names the server's cards, by their machine numbers. ROCr enumerates only these, so no process of the
#: server opens another card: under a HIP mask alone ROCr opens every GPU and keeps memory on each, which a test running
#: beside the round on the other cards takes for a foreign holder of its own.
GPU_MASK_ENV = ROCR_LEVEL_VARS[0]
#: Every device mask a launch's processes read: the visible-devices masks, which the guard sets and clears
#: (``pin_cards``), and HRX's, through which the guard assigns the cards of a server that reads no ROCr mask
#: (``FrameworkFacts.gpu_assignment_env``). No layer may set any.
_DEVICE_MASK_ENVS = (*GPU_MASK_ENV_NAMES, "HAL_AMD_GPU_ASSIGNMENT", *HRX_GPU_SCHEME_MASK_ENVS)
#: What the guard sets a framework's ready timeout (``FrameworkFacts.ready_timeout_env``) to: the largest value an
#: InferenceX recipe sets, and above Hyperloom's default boot limit (7200 s), so the round's ``boot_sec`` ends a slow
#: start and names the step before the server gives up on its own. ``boot_sec`` leaves aiter builds out and the
#: server's clock does not, so a start whose builds outlast the difference still meets the server's limit first. One
#: value for every round without a boot budget, so a server a later round reuses runs the launch that round composes;
#: a round with one follows its budget (:func:`ready_timeout_sec`).
READY_TIMEOUT_SEC = 10800
#: How far past a round's boot budget (``Deadlines.boot_budget_sec``) the guard holds the framework's ready timeout:
#: the headroom :data:`READY_TIMEOUT_SEC` keeps over the default boot limit (10800 s over 7200 s), so a budgeted boot
#: still ends at the budget as ``server_boot_timeout``, with the same allowance for aiter builds its clock leaves out.
READY_MARGIN_SEC = 3600


@dataclass(frozen=True)
class RoundFacts:
    """What the round established before composing: the installed framework, the tools staged, the client and eval."""

    config_sha256: str
    installed_version: str
    version_check: VersionCheck
    tool_pins: Mapping[str, str] = field(default_factory=dict)
    client: ClientInvocation | None = None
    eval: EvalInvocation | None = None
    #: The profile round's profiler layer, from ``inference_suite.profile.inject.profiler_layer``.
    profiler: LaunchDelta | None = None
    #: The round's cards as the OS names them, in order, which the guard gives a server that reads no ROCr mask
    #: (``inference_suite.runtime.gpus.gpu_assignment``); ``None`` when the round starts no such server.
    gpu_assignment: str | None = None


@dataclass(frozen=True)
class Refusal:
    """Why no launch was composed, and whose layer caused it."""

    step: FailedStep
    source: LayerSource
    detail: str


@dataclass(frozen=True)
class _Touch:
    """The flags (canonical names) and environment names one layer sets or removes, and the golden keys it sets."""

    flags: frozenset[str]
    env: frozenset[str]
    golden: tuple[str, ...]


def _delta_touch(delta: LaunchDelta) -> _Touch:
    added = argv_flag_occurrences(delta.args_add)
    removed = {canonical_flag_name(flag) for flag, _ in parse_removal_specs(delta.args_remove)}
    golden = set(golden_owned_settings(added, delta.env_set))
    golden |= {f"--{name}" for name in removed if is_golden_owned_flag(name)}
    golden |= {name for name in delta.env_unset if name.startswith(GOLDEN_OWNED_ENV_PREFIXES)}
    return _Touch(
        flags=frozenset({name for name, _ in added} | removed),
        env=frozenset({*delta.env_set, *delta.env_unset}),
        golden=tuple(sorted(golden)),
    )


def _layer_refusal(source: LayerSource, touch: _Touch, owned: _Touch, golden_held: bool) -> Refusal | None:
    owned_hit = sorted(f"--{name}" for name in touch.flags & owned.flags) + sorted(touch.env & owned.env)
    if owned_hit:
        detail = f"the {source.value} layer sets runner-owned {', '.join(owned_hit)}"
        return Refusal(FailedStep.CONFIG_INVALID, source, detail)
    if golden_held and touch.golden:
        detail = f"the {source.value} layer sets golden-owned {', '.join(touch.golden)}"
        return Refusal(FailedStep.GOLDEN_OWNED_TOUCHED, source, detail)
    return None


def runner_owned(base: BaseLaunch) -> RunnerOwned:
    """What no user or candidate layer on ``base`` may set: the base's runner-owned keys, the guard's and the metrics
    flag. A launch a round composed spells them, so a layer replayed from it leaves them out."""
    spec = framework_facts(Framework(base.framework))
    flags = {*base.runner_owned.args, *spec.round_flags()}
    return RunnerOwned(args=tuple(sorted(flags)), env=tuple(sorted({*base.runner_owned.env, *_DEVICE_MASK_ENVS})))


def _owned(base: BaseLaunch) -> _Touch:
    owned = runner_owned(base)
    return _Touch(flags=owned.flags(), env=frozenset(owned.env), golden=())


def _first_refusal(server: ServerConfig, base: BaseLaunch, owned: _Touch) -> Refusal | None:
    base_touch = _Touch(frozenset(name for name, _ in argv_flag_occurrences(base.args)), frozenset(base.env), golden=())
    layers = (
        (LayerSource.BASE, base_touch),
        (LayerSource.USER, _delta_touch(server.user)),
        (LayerSource.CANDIDATE, _delta_touch(server.candidate)),
    )
    golden_held = base.golden_al is not None
    return next(
        (refusal for source, touch in layers if (refusal := _layer_refusal(source, touch, owned, golden_held))),
        None,
    )


def _groups(tokens: Iterable[str]) -> list[tuple[str, tuple[str, ...]]]:
    """:func:`~inference_suite.argv.flag_groups`, refusing args that start with a value as a :class:`LaunchError`."""
    try:
        return flag_groups(tokens)
    except ValueError as error:
        raise LaunchError(str(error)) from error


class _Composer:
    """The launch as the layers so far leave it."""

    def __init__(self, base: BaseLaunch) -> None:
        self.args = [LaunchArg(flag, values, LayerSource.BASE) for flag, values in _groups(base.args)]
        self.env = {name: LaunchEnv(name, value, LayerSource.BASE) for name, value in base.env.items()}
        self.removed: list[Removal] = []

    def remove_args(self, specs: tuple[str, ...], by: LayerSource) -> None:
        for flag, value in parse_removal_specs(list(specs)):
            name = canonical_flag_name(flag)
            scope = None if value is None else normalize_argv((value,))
            kept = [arg for arg in self.args if not (_named(arg, name) and scope in (None, arg.values))]
            if len(kept) < len(self.args):
                self.removed.append(Removal(flag, by))
            self.args = kept

    def add_args(self, tokens: tuple[str, ...], source: LayerSource) -> None:
        groups = _groups(tokens)
        names = {canonical_flag_name(flag) for flag, _ in groups}
        beaten = [arg for arg in self.args if canonical_flag_name(arg.flag) in names]
        self.args = [arg for arg in self.args if canonical_flag_name(arg.flag) not in names]
        for flag, values in groups:
            overrode = _beaten_sources(arg for arg in beaten if _named(arg, canonical_flag_name(flag)))
            self.args.append(LaunchArg(flag, values, source, overrode))

    def unset_env(self, names: tuple[str, ...], by: LayerSource) -> None:
        for name in names:
            if self.env.pop(name, None) is not None:
                self.removed.append(Removal(name, by))

    def set_env(self, env: Mapping[str, EnvValue], source: LayerSource) -> None:
        for name, value in env.items():
            previous = self.env.get(name)
            overrode = () if previous is None else _beaten_sources([previous])
            self.env[name] = LaunchEnv(name, value, source, overrode)

    def apply_delta(self, delta: LaunchDelta, source: LayerSource) -> None:
        self.remove_args(delta.args_remove, source)
        self.add_args(delta.args_add, source)
        self.unset_env(delta.env_unset, source)
        self.set_env(delta.env_set, source)

    def apply_runner(self, runner: RunnerLayer, metrics_flag: str | None) -> None:
        """Merge ``runner``, then ``metrics_flag`` when the round scrapes the server's ``/metrics``."""
        prepended: dict[str, EnvValue] = {}
        for name, value in runner.env_prepend.items():
            previous = self.env.get(name)
            if previous is not None and not isinstance(previous.value, str):
                raise LaunchError(f"the runner prepends to {name}, whose value the base redacts")
            prepended[name] = value if previous is None else f"{value}:{previous.value}"
        self.set_env({**prepended, **runner.env_set}, LayerSource.RUNNER)
        for flag, floor in runner.args_floor.items():
            current = next((arg for arg in reversed(self.args) if _named(arg, canonical_flag_name(flag))), None)
            if current is None or len(current.values) != 1 or float(current.values[0]) < floor:
                self.add_args((flag, _number_text(floor)), LayerSource.RUNNER)
        if metrics_flag is not None:
            self.add_args((metrics_flag,), LayerSource.RUNNER)


def _named(arg: LaunchArg, name: str) -> bool:
    return canonical_flag_name(arg.flag) == name


def _beaten_sources(entries: Iterable[LaunchArg | LaunchEnv]) -> tuple[LayerSource, ...]:
    sources: list[LayerSource] = []
    for entry in entries:
        for source in (*entry.overrode, entry.source):
            if source not in sources:
                sources.append(source)
    return tuple(sources)


def _pin_refusal(server: ServerConfig, composer: _Composer, options: tuple[tuple[str, ...], ...]) -> Refusal | None:
    """Why the composed launch breaks a pin of ``server``: a pinned group as
    :func:`~inference_suite.argv.decide_pin` decides it on the launch's groups, else a flag pinned unset that a group
    sets; ``options`` holds the server options the framework's flags name, each by every spelling of it."""
    groups = [(arg.flag, arg.values) for arg in composer.args]
    for flag, values in _groups(server.pinned_args):
        decision = decide_pin((flag, values), groups, options)
        if not decision.keeps:
            return _broken_pin_refusal((flag, *values), decision, composer)
    for flag in server.pinned_unset:
        index = unset_pin_setter(flag, groups, options)
        if index is not None:
            return _set_pin_refusal(f"{flag} is pinned unset", composer.args[index])
    return None


def _set_pin_refusal(pinned: str, served: LaunchArg) -> Refusal:
    """The refusal naming the layer whose group ``served`` breaks the pin ``pinned`` describes."""
    detail = f"{pinned}; the {served.source.value} layer sets {shlex.join((served.flag, *served.values))}"
    return Refusal(FailedStep.PINNED_ARG_CHANGED, served.source, detail)


def _broken_pin_refusal(pin: tuple[str, ...], decision: PinDecision, composer: _Composer) -> Refusal:
    """The refusal naming the layer that broke ``pin``: the one whose group decides it, else the last that removed it."""
    pinned = shlex.join(pin)
    if decision.index is not None:
        return _set_pin_refusal(f"{pinned} is pinned", composer.args[decision.index])
    # A removal names a flag or an environment variable, and max_model_len reads as --max-model-len once canonical.
    flag_removals = (r for r in reversed(composer.removed) if is_flag(r.name))
    removal = next((r for r in flag_removals if canonical_flag_name(r.name) in decision.removed_under), None)
    if removal is not None:
        detail = f"{pinned} is pinned; the {removal.by.value} layer removes {removal.name}"
        return Refusal(FailedStep.PINNED_ARG_CHANGED, removal.by, detail)
    return Refusal(FailedStep.PINNED_ARG_CHANGED, LayerSource.BASE, f"{pinned} is pinned; no layer sets {pin[0]}")


def _number_text(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else str(value)


def ready_timeout_sec(boot_budget_sec: float | None) -> int:
    """What the guard sets a framework's own ready timeout to for a round with the boot budget ``boot_budget_sec``.

    :data:`READY_TIMEOUT_SEC` without a budget; with one, the longer of that and the budget plus
    :data:`READY_MARGIN_SEC`, so the framework never gives up on a start the budget still allows. A budget is one value
    for every round of a test, so a server a later round reuses still runs the launch that round composes.
    """
    if boot_budget_sec is None:
        return READY_TIMEOUT_SEC
    return max(READY_TIMEOUT_SEC, math.ceil(boot_budget_sec) + READY_MARGIN_SEC)


def _guard_args(server: ServerConfig, server_flags: ServerFlags, model: str) -> tuple[str, ...]:
    args = [server_flags.model, model, *server_flags.address(server.host, server.port)]
    if server_flags.served_model_name is not None:
        args += [server_flags.served_model_name, server.served_model_name]
    return tuple(args)


def _guard_env(
    server: ServerConfig, spec: FrameworkFacts, boot_budget_sec: float | None, gpu_assignment: str | None
) -> dict[str, EnvValue]:
    env: dict[str, EnvValue] = {}
    pin_cards(env, server.gpus)
    if spec.gpu_assignment_env is not None and gpu_assignment is not None:
        env[spec.gpu_assignment_env] = gpu_assignment
    if spec.ready_timeout_env is not None:
        env[spec.ready_timeout_env] = str(ready_timeout_sec(boot_budget_sec))
    if spec.crash_dump_env is not None:
        # A round's processes write no core dump (``runtime.process``): the wait would only hold the round's cards.
        env[spec.crash_dump_env] = "0"
    return env


def _entrypoint_refusal(base: BaseLaunch, framework: Framework, command: ServerCommand) -> Refusal | None:
    """Why ``base`` is refused when its entrypoint is not ``framework``'s server ``command``; ``None`` when it is."""
    if base.entrypoint == command.entrypoint:
        return None
    runs = (
        "it from the launch PATH"
        if command.module is None
        else f"{shlex.join(command.module)} under server.framework_python"
    )
    detail = (
        f"the base runs {shlex.join(base.entrypoint)}, not {framework.value}'s {shlex.join(command.entrypoint)}; "
        f"the round runs {runs}, so name the install there"
    )
    return Refusal(FailedStep.CONFIG_INVALID, LayerSource.BASE, detail)


def compose(config: SuiteConfig, base: BaseLaunch, facts: RoundFacts) -> Launch | Refusal:
    """The launch ``config`` runs on ``base``, or why none can run.

    Raises:
        ConfigError: When ``base`` cannot serve the config's workload or golden use.
        LaunchError: When ``base`` is a scriptable framework's, which launches no server.
    """
    server = config.server
    if base.digest() != server.base.digest:
        detail = f"the config names {server.base.digest}, the base gives {base.digest()}"
        return Refusal(FailedStep.BASE_DIGEST_MISMATCH, LayerSource.BASE, detail)
    config.check_base(base)
    framework = Framework(base.framework)
    spec = framework_facts(framework)
    server_flags, command = spec.server_flags, spec.server_command
    if server_flags is None or command is None:
        raise LaunchError(f"{framework.value} runs no server, so it has no launch to compose")
    refusal = _entrypoint_refusal(base, framework, command) or _first_refusal(server, base, _owned(base))
    if refusal is not None:
        return refusal

    composer = _Composer(base)
    composer.apply_delta(server.user, LayerSource.USER)
    composer.apply_delta(server.candidate, LayerSource.CANDIDATE)
    if server.golden is GoldenUse.APPLY and base.golden_al is not None:
        composer.add_args(base.golden_al.args, LayerSource.GOLDEN)
        composer.set_env(base.golden_al.env, LayerSource.GOLDEN)
    try:
        model = spec.served_model(server.model_path)
    except ModelFileError as error:
        return Refusal(FailedStep.CONFIG_INVALID, LayerSource.GUARD, str(error))
    composer.add_args(_guard_args(server, server_flags, model), LayerSource.GUARD)
    composer.set_env(
        _guard_env(server, spec, config.deadlines.boot_budget_sec, facts.gpu_assignment), LayerSource.GUARD
    )
    composer.apply_runner(server.runner, spec.metrics_flag if config.telemetry.kv else None)
    if facts.profiler is not None:
        composer.apply_delta(facts.profiler, LayerSource.PROFILE)
    refusal = _pin_refusal(server, composer, spec.options())
    if refusal is not None:
        return refusal

    return Launch(
        base=base,
        config_sha256=facts.config_sha256,
        golden_use=server.golden,
        entrypoint=command.argv(server.framework_python),
        args=tuple(composer.args),
        env_sources=tuple(composer.env.values()),
        removed=tuple(composer.removed),
        framework=FrameworkCheck(
            name=framework,
            installed_version=facts.installed_version,
            python=server.framework_python,
            recipe_min_version=base.image.framework_version,
            version_check=facts.version_check,
        ),
        client=facts.client,
        eval=facts.eval,
        tools=ToolPins(config.paths.tool_manifest_sha256, facts.tool_pins),
        source_files=server.source_files,
    )


__all__ = [
    "GPU_MASK_ENV",
    "READY_MARGIN_SEC",
    "READY_TIMEOUT_SEC",
    "Refusal",
    "RoundFacts",
    "compose",
    "ready_timeout_sec",
    "runner_owned",
]
