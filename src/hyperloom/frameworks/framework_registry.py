# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Single source of truth for inference-framework capabilities.

The launch facts (kind, package, expert-parallel flag) are ``inference_suite.frameworks``'s; this registry derives
them and holds only Hyperloom's own facts.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from enum import Enum

from inference_suite.frameworks import Framework, FrameworkFacts, FrameworkKind, framework_facts


class ProfilerBackend(str, Enum):
    """Which profiler backend captures GPU traces for a framework."""

    TORCH = "torch"
    ROCPROF_V3 = "rocprofv3"
    NONE = "none"


@dataclass(frozen=True)
class FrameworkSpec:
    """Hyperloom's own facts about one inference framework."""

    name: str
    extra_args_env: str
    repo_url: str | None
    # The image's default checkout of the framework's source; ``None`` when it has none.
    source_root: str | None
    throughput_unit: str
    # The native component the session builds the server from out of the framework checkout; ``None`` when the server
    # is the image's.
    native_component: str | None = None
    # Whether the framework checkout is the model the server loads (a Loom package), so the source patches a session
    # keeps there are the optimized model and the checkout at the session's base is the baseline one.
    serves_framework_source: bool = False
    # The point variables, and the CLI options appended from ``extra_args_env``, that fix what a scriptable framework's
    # shipped script measures, which no test may change.
    workload_envs: tuple[str, ...] = ()
    workload_options: tuple[str, ...] = ()
    # The variable a scriptable framework's script reads the model's registry name from; ``None`` for none.
    model_name_env: str | None = None


SERVING = FrameworkKind.SERVING.value
SCRIPTABLE = FrameworkKind.SCRIPTABLE.value


# The single registry (one entry per ``inference_suite.frameworks.Framework``).
FRAMEWORKS: dict[str, FrameworkSpec] = {
    Framework.SGLANG.value: FrameworkSpec(
        name=Framework.SGLANG.value,
        extra_args_env="EXTRA_SGLANG_ARGS",
        repo_url="https://github.com/sgl-project/sglang.git",
        source_root="/sgl-workspace/sglang/",
        throughput_unit="tok/s",
    ),
    Framework.VLLM.value: FrameworkSpec(
        name=Framework.VLLM.value,
        extra_args_env="EXTRA_VLLM_ARGS",
        repo_url="https://github.com/ROCm/vllm.git",
        source_root="/sgl-workspace/vllm/",
        throughput_unit="tok/s",
    ),
    Framework.ATOM.value: FrameworkSpec(
        name=Framework.ATOM.value,
        extra_args_env="EXTRA_ATOM_ARGS",
        repo_url="https://github.com/ROCm/ATOM.git",
        source_root="/app/ATOM/atom/",
        throughput_unit="tok/s",
    ),
    Framework.XDIT.value: FrameworkSpec(
        name=Framework.XDIT.value,
        extra_args_env="EXTRA_XDIT_ARGS",
        repo_url="https://github.com/xdit-project/xDiT.git",
        source_root="/app/xDiT/",
        throughput_unit="img/s",
        model_name_env="XDIT_MODEL_NAME",
        workload_envs=(
            "XDIT_MODEL_NAME",
            "XDIT_MODEL_ARG",
            "XDIT_PROMPT",
            "XDIT_INPUT_IMAGE",
            "XDIT_SEED",
            "XDIT_HEIGHT",
            "XDIT_WIDTH",
            "XDIT_NUM_STEPS",
            "XDIT_GUIDANCE_SCALE",
            "XDIT_MAX_SEQ_LEN",
            "XDIT_WARMUP_CALLS",
            "XDIT_NUM_ITERATIONS",
        ),
        workload_options=(
            "--model",
            "--prompt",
            "--input_images",
            "--seed",
            "--height",
            "--width",
            "--num_inference_steps",
            "--guidance_scale",
            "--max_sequence_length",
            "--warmup_calls",
            "--num_iterations",
            "--output_directory",
        ),
    ),
    Framework.LLAMACPP.value: FrameworkSpec(
        name=Framework.LLAMACPP.value,
        extra_args_env="EXTRA_LLAMACPP_ARGS",
        repo_url="https://github.com/ggml-org/llama.cpp.git",
        source_root=None,
        throughput_unit="tok/s",
        native_component="llamacpp",
    ),
    # The server is the installed hrx-loom SDK's loom-serve; what a session changes lives in the model package, which
    # ``--framework-path`` names as the checkout to patch.
    Framework.LOOM.value: FrameworkSpec(
        name=Framework.LOOM.value,
        extra_args_env="EXTRA_LOOM_ARGS",
        repo_url="https://github.com/ROCm/hrx-system.git",
        source_root=None,
        throughput_unit="tok/s",
        serves_framework_source=True,
    ),
    Framework.CUSTOM.value: FrameworkSpec(
        name=Framework.CUSTOM.value,
        extra_args_env="EXTRA_CUSTOM_ARGS",
        repo_url=None,
        source_root=None,
        throughput_unit="unit/s",
    ),
}

DEFAULT_FRAMEWORK = Framework.SGLANG.value

#: The session's framework: the CLI settles it at start and resume and exports it to every process the session runs.
SESSION_FRAMEWORK_ENV = "FRAMEWORK"

# Server option that sets the engine's random seed. sglang draws a fresh one at
# every start when it is not given; ATOM takes none. Frameworks absent here have none.
SEED_FLAGS: dict[str, str] = {"sglang": "--random-seed", "vllm": "--seed"}


def names() -> tuple[str, ...]:
    """Return the canonical tuple of supported framework names."""
    return tuple(FRAMEWORKS)


def session_framework() -> str:
    """The framework this session serves, from :data:`SESSION_FRAMEWORK_ENV`.

    Raises:
        RuntimeError: The variable is unset or blank, so this process runs outside a session's settled environment.
    """
    framework = os.environ.get(SESSION_FRAMEWORK_ENV, "").strip().lower()
    if not framework:
        raise RuntimeError(
            f"{SESSION_FRAMEWORK_ENV} is not set: the session's framework is settled when the session starts and "
            f"exported to the processes it starts; set {SESSION_FRAMEWORK_ENV} to run this outside one"
        )
    return framework


def is_supported(framework: str | None) -> bool:
    """Return whether ``framework`` is a registered framework."""
    return str(framework or "").strip().lower() in FRAMEWORKS


def _spec_or_default(framework: str | None) -> FrameworkSpec:
    """Return the spec for ``framework`` or the default's spec when unknown."""
    key = str(framework or "").strip().lower()
    return FRAMEWORKS.get(key, FRAMEWORKS[DEFAULT_FRAMEWORK])


def is_scriptable(framework: str | None) -> bool:
    """Return whether ``framework`` is a server-less scriptable workload."""
    return _facts(_spec_or_default(framework)).kind is FrameworkKind.SCRIPTABLE


def tracelens_analysis_mode(framework: str | None) -> str:
    """Return the TraceLens analysis mode for ``framework``."""
    spec = _spec_or_default(framework)
    return "default" if spec.name == "custom" else "inference"


def _registered_spec(framework: str) -> FrameworkSpec:
    """Return the spec for ``framework``; raises ``KeyError`` when it is not registered."""
    return FRAMEWORKS[framework.strip().lower()]


def _facts(spec: FrameworkSpec) -> FrameworkFacts:
    return framework_facts(Framework(spec.name))


def python_package(framework: str) -> str | None:
    """Return the package ``framework`` imports as, or ``None`` when it ships none."""
    return _facts(_registered_spec(framework)).python_package


def source_root(framework: str) -> str | None:
    """Return the image's default checkout of ``framework``, or ``None`` when it has none."""
    return _registered_spec(framework).source_root


def loads_model_file(framework: str | None) -> bool:
    """Return whether ``framework`` loads a model file itself (llama.cpp's GGUF) rather than a checkpoint an HF loader
    reads."""
    return _facts(_spec_or_default(framework)).model_file is not None


def reads_hf_checkpoint(framework: str | None) -> bool:
    """Return whether ``framework``'s server reads its checkpoint through an HF loader, so the loader's flags (such as
    ``--trust-remote-code``) apply: not when it loads a model file itself (llama.cpp's GGUF) or a model card (a Loom
    package's ``model.json``)."""
    facts = _facts(_spec_or_default(framework))
    return facts.model_file is None and facts.model_card is None


def served_model(framework: str | None, model_path: str) -> str:
    """Return what ``framework``'s model flag names for the model at ``model_path``: the path, or the one model file
    in it for a framework that loads a file itself.

    Raises:
        ModelFileError: When the directory holds no such file, or more than one model.
    """
    return _facts(_spec_or_default(framework)).served_model(model_path)


def native_server(framework: str | None) -> FrameworkFacts | None:
    """Return the launch facts of ``framework`` when its server is a native program, ``None`` when it runs as a
    module of the serving interpreter, launches no server, or is not registered."""
    spec = FRAMEWORKS.get(str(framework or "").strip().lower())
    facts = None if spec is None else _facts(spec)
    command = None if facts is None else facts.server_command
    return facts if command is not None and command.native else None


def native_component(framework: str) -> str | None:
    """Return the native component a session of ``framework`` builds its server from, or ``None`` when it builds none."""
    spec = FRAMEWORKS.get(framework.strip().lower())
    return None if spec is None else spec.native_component


def serves_framework_source(framework: str | None) -> bool:
    """Return whether ``framework``'s server loads its framework checkout as the model."""
    spec = FRAMEWORKS.get(str(framework or "").strip().lower())
    return spec is not None and spec.serves_framework_source


def repo_url(framework: str) -> str:
    """Return ``framework``'s upstream repo URL, or ``""`` when it has none."""
    return _registered_spec(framework).repo_url or ""


def torch_profiled(framework: str | None) -> bool:
    """Return whether ``framework`` runs under the torch profiler (a native server does not)."""
    command = _facts(_spec_or_default(framework)).server_command
    return command is None or not command.native


def profiler_backend(framework: str | None) -> ProfilerBackend:
    """Derive the profiler backend for ``framework`` from ``inference_suite.frameworks``."""
    facts = _facts(_spec_or_default(framework))
    if facts.profiler is not None and facts.profiler.wrapper == "rocprofv3":
        return ProfilerBackend.ROCPROF_V3
    if facts.server_command is None or not facts.server_command.native:
        return ProfilerBackend.TORCH
    return ProfilerBackend.NONE


def is_profiled(framework: str | None) -> bool:
    """Return whether Hyperloom ships a profile configuration for ``framework`` (torch or rocprofv3)."""
    return profiler_backend(framework) is not ProfilerBackend.NONE


def shipped_config_name(kind: str, framework: str) -> str:
    """Return the shipped ``<kind>_<framework>.yaml`` asset name."""
    return f"{kind}_{_registered_spec(framework).name}.yaml"


def extra_args_env(framework: str | None) -> str:
    """Return the point env var used to append backend args."""
    return _spec_or_default(framework).extra_args_env


def server_args_env_name(framework: str | None) -> str:
    """Return the point env var used to append backend server args."""
    name = str(framework or "").strip().lower()
    if is_supported(name):
        return extra_args_env(name)
    for fw in names():
        if fw in name:
            return extra_args_env(fw)
    return extra_args_env(DEFAULT_FRAMEWORK)


def expert_parallel_flag(framework: str | None) -> tuple[str, tuple[str, ...], bool] | None:
    """Return ``(flag, aliases, takes_size)`` of the expert-parallel option of the server reading ``framework``'s args."""
    env_name = server_args_env_name(framework)
    spec = next(spec for spec in FRAMEWORKS.values() if spec.extra_args_env == env_name)
    flag = _facts(spec).expert_parallel
    return None if flag is None else (flag.flag, flag.aliases, flag.takes_size)


def model_name_env(framework: str) -> str | None:
    """Return the variable ``framework``'s shipped script reads the model's registry name from, ``None`` for none."""
    return _registered_spec(framework).model_name_env


def throughput_unit(framework: str | None) -> str:
    """Return the throughput unit string for ``framework``."""
    return _spec_or_default(framework).throughput_unit


def primary_metric_unit(framework: str | None) -> str:
    """Return the human-readable unit for a session's primary display metric."""
    return "ms" if is_scriptable(framework) else throughput_unit(framework)


def primary_metric_value(framework: str | None, tput: float | int | None) -> float | None:
    """Convert a session's stored throughput (the server aggregate, not per GPU) into the value shown."""
    tput = float(tput or 0.0)
    if is_scriptable(framework):
        return (1000.0 / tput) if tput > 0 else None
    return tput


def format_primary_metric(framework: str | None, tput: float | int | None, *, precision: int = 1) -> str:
    """Format a session's primary performance metric for human-readable display."""
    unit = primary_metric_unit(framework)
    value = primary_metric_value(framework, tput)
    if value is None:
        return f"n/a {unit}"
    return f"{value:.{precision}f} {unit}"
