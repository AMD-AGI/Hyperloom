# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Bind a native AgentX workload to one optimization session."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import yaml

from hyperloom.common.benchmark_config import (
    BENCHMARK_CONFIG_ENV,
    benchmark_config_path,
    configured_benchmark,
)
from hyperloom.common.agentx_workload import is_mlperf_backend
from hyperloom_common.env import env_bool
from hyperloom.frameworks import framework_registry
from hyperloom.launch.agentx_benchmark import AgentXWorkload, validate_agentx_benchmark, write_agentx_benchmark
from inference_suite.contracts.base_launch import AGENTX_FRAMEWORKS
from hyperloom.frameworks.framework_registry import session_framework


_SESSION_CONFIG = "benchmark.yaml"


def configure_benchmark(args: argparse.Namespace) -> None:
    """Validate the requested workload before resolving the ordinary CLI defaults."""
    from .bootstrap import parse_operator_extra_env

    pins = parse_operator_extra_env(args)
    if BENCHMARK_CONFIG_ENV in pins:
        raise ValueError("Use --benchmark-config to select the workload YAML")
    runtime = {**os.environ, **pins}
    mlperf = is_mlperf_backend(runtime)
    native = env_bool("HYPERLOOM_AGENTX", env=runtime) and not mlperf
    source = getattr(args, "benchmark_config", None) or benchmark_config_path()
    resume = getattr(args, "resume_from", None)
    if resume:
        archived = Path(resume) / _SESSION_CONFIG
        if archived.is_file():
            explicit = getattr(args, "benchmark_config", None)
            if explicit and yaml.safe_load(Path(explicit).read_text()) != yaml.safe_load(archived.read_text()):
                raise ValueError(
                    "A resumed session must use its recorded benchmark.yaml; start a new session to change it"
                )
            source = archived
        elif source or native:
            raise ValueError("Native AgentX resume requires the session's benchmark.yaml; start a new session")
    if source:
        os.environ[BENCHMARK_CONFIG_ENV] = str(Path(source).expanduser().resolve(strict=True))
        if mlperf:
            raise ValueError("--benchmark-config cannot be combined with the MLPerf backend")
        benchmark = configured_benchmark()
        validate_agentx_benchmark(benchmark)
        _bind_yaml_arguments(args, benchmark)
    elif not native:
        if getattr(args, "docker_image", None):
            raise ValueError("--docker-image requires native AgentX")
        if getattr(args, "no_agentx_accuracy", False):
            raise ValueError("--no-agentx-accuracy requires native AgentX; other workloads have no accuracy round")
        return
    _validate_agentx_options(args)


def _bind_yaml_arguments(args: argparse.Namespace, benchmark: dict) -> None:
    """Keep CLI flags and operator pins consistent with the archived workload."""
    from .bootstrap import parse_operator_extra_env

    envs = benchmark.get("envs", {})
    values = {
        "framework": benchmark["framework"],
        "model": envs.get("MODEL_PATH") or benchmark["model"],
        "precision": benchmark["precision"],
        "tp": int(envs["TP"]),
        "ep": int(envs.get("EP_SIZE", envs.get("EP", 1))),
        "conc": int(envs["CONC"]),
        "docker_image": benchmark.get("docker_image"),
    }
    pins = parse_operator_extra_env(args)
    for name, value in values.items():
        current = getattr(args, name, None)
        if current is not None and str(current) != str(value):
            raise ValueError(f"--{name.replace('_', '-')} conflicts with benchmark YAML; define the workload once")
        key = "MODEL_PATH" if name == "model" else name.upper()
        if key in pins and str(pins[key]) != str(value):
            raise ValueError(f"--extra-env {key} conflicts with benchmark YAML")
        setattr(args, name, value)


def _validate_agentx_options(args: argparse.Namespace) -> None:
    from .bootstrap import parse_operator_extra_env

    pins = parse_operator_extra_env(args)
    framework = (
        args.framework or pins.get("FRAMEWORK") or os.environ.get("FRAMEWORK") or framework_registry.DEFAULT_FRAMEWORK
    )
    if framework not in AGENTX_FRAMEWORKS:
        supported = sorted(AGENTX_FRAMEWORKS)
        raise ValueError(
            f"AgentX optimization supports {', '.join(supported[:-1])} or {supported[-1]}, not {framework}"
        )
    if any(getattr(args, key, None) is not None and int(getattr(args, key)) <= 0 for key in ("tp", "ep", "conc")):
        raise ValueError("AgentX TP, EP and CONC must be positive")
    conflicting = [
        name
        for name in ("isl", "osl", "profile_osl", "max_model_len", "quantize", "quantize_scheme")
        if getattr(args, name, None)
    ]
    if conflicting:
        raise ValueError("AgentX trace replay does not support these CLI overrides: " + ", ".join(conflicting))
    unsupported = [
        key
        for key in pins
        if key.startswith(("AIPERF_", "AGENTX_", "AGENTIC_"))
        or key in {"ISL", "OSL", "RANDOM_RANGE_RATIO", "MAX_MODEL_LEN", "EP_SIZE"}
    ]
    if unsupported:
        raise ValueError("Unsupported AgentX --extra-env controls (use --ep for EP_SIZE): " + ", ".join(unsupported))


def bind_benchmark(session_dir: Path, args: argparse.Namespace) -> None:
    """Archive the workload after CLI defaults resolve, before publishing the session."""
    source = benchmark_config_path()
    target = session_dir / _SESSION_CONFIG
    if source is not None:
        if source.resolve() != target.resolve():
            target.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    elif env_bool("HYPERLOOM_AGENTX") and not is_mlperf_backend():
        workload = AgentXWorkload(
            framework=session_framework(),
            model=str(args.model),
            precision=args.precision,
            tp=args.tp,
            ep=args.ep,
            conc=args.conc,
            model_path=os.environ.get("MODEL_PATH", ""),
            docker_image=args.docker_image,
        )
        write_agentx_benchmark(target, workload)
    else:
        return
    os.environ[BENCHMARK_CONFIG_ENV] = str(target.resolve())


def add_benchmark_argument(parser: argparse.ArgumentParser) -> None:
    """Register the native workload's optional YAML, image and accuracy-round inputs."""
    parser.add_argument(
        "--benchmark-config", type=Path, help="Optional AgentX workload YAML instead of Hyperloom workload flags."
    )
    parser.add_argument(
        "--docker-image", help="AgentX serving image identity (run Hyperloom inside it); required for custom models."
    )
    parser.add_argument(
        "--no-agentx-accuracy",
        action="store_true",
        help="Skip the AgentX GSM8K round (own server, golden acceptance removed) at the baseline and at each "
        "candidate past the KEEP threshold. Recorded with the session.",
    )
