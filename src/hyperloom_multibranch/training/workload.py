# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The workload a campaign optimizes, read from its recipe rather than restated beside it.

A Primus recipe trains a model config (``modules.pre_trainer.model``, under ``primus/configs/models/<framework>``)
that extends others, on its module's defaults (``modules.pre_trainer.config``, under
``primus/configs/modules/<framework>``), with its own overrides on top. :func:`recipe_settings` merges them in that
order, each file's own keys over those of the files it extends, and gives a value written ``${NAME:default}`` the
campaign's ``NAME`` or else its default. :func:`recipe_layout` reads the target's layout from the result: its parallel
sizes, its batch, its depth, an explicit pipeline layout and the model's per-layer MoE pattern, which a campaign that
restated them by hand got out of step with (Inkling's 16-stage split and its two dense layers).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from hyperloom_multibranch.training.proxy import Layout, moe_layers

_VARIABLE = re.compile(r"\$\{(\w+)(?::([^}]*))?\}")


def _text(path: Path, env: Mapping[str, str]) -> dict[str, Any]:
    text = _VARIABLE.sub(lambda m: env.get(m[1], m[2] if m[2] is not None else ""), path.read_text())
    return yaml.safe_load(text) or {}


def _find(name: str, beside: Path, directories: list[Path]) -> Path | None:
    for directory in [beside, *directories]:
        if (directory / name).is_file():
            return directory / name
    return None


def _chain(path: Path, directories: list[Path], env: Mapping[str, str]) -> list[Path]:
    """``path`` and, depth first, every file it extends that can be found."""

    files = [path]
    for name in _text(path, env).get("extends") or []:
        found = _find(name, path.parent, directories)
        if found is not None and found not in files:
            files += [f for f in _chain(found, directories, env) if f not in files]
    return files


def _merged(path: Path, directories: list[Path], env: Mapping[str, str]) -> dict[str, Any]:
    own = _text(path, env)
    merged: dict[str, Any] = {}
    for name in own.get("extends") or []:
        found = _find(name, path.parent, directories)
        if found is not None:
            merged.update(_merged(found, directories, env))
    merged.update({key: value for key, value in own.items() if key != "extends"})
    return merged


def _module(checkout: Path, recipe: str, env: Mapping[str, str]) -> tuple[dict[str, Any], list[Path], list[Path]]:
    """The recipe's trainer module, and its model config and module config with what each extends."""

    module = _text(checkout / recipe, env)["modules"]["pre_trainer"]
    framework = module.get("framework", "megatron")
    models = [checkout / "primus/configs/models" / framework]
    defaults = [checkout / "primus/configs/modules" / framework]
    model = _find(module["model"], models[0], [])
    config = _find(module.get("config", ""), defaults[0], []) if module.get("config") else None
    return (
        module,
        _chain(model, models, env) if model else [],
        _chain(config, defaults, env) if config else [],
    )


def config_files(checkout: Path, recipe: str, env: Mapping[str, str] | None = None) -> list[str]:
    """The recipe, its model's config and every file that extends, relative to ``checkout``."""

    _, model, _ = _module(checkout, recipe, env or {})
    root = checkout.resolve()
    return [recipe, *(str(path.resolve().relative_to(root)) for path in model)]


def recipe_settings(checkout: Path, recipe: str, env: Mapping[str, str]) -> dict[str, Any]:
    """The settings ``recipe`` trains with: its module's defaults, its model's config, then its own overrides."""

    module, model, config = _module(checkout, recipe, env)
    settings: dict[str, Any] = {}
    if config:
        settings.update(_merged(config[0], [config[0].parent], env))
    if model:
        settings.update(_merged(model[0], [model[0].parent], env))
    settings.update(module.get("overrides") or {})
    return settings


def recipe_layout(settings: Mapping[str, Any], nodes: int, gpus_per_node: int) -> Layout:
    """The layout ``settings`` train in on ``nodes``; raises ``ValueError`` for one that does not hold there, or
    whose per-layer MoE pattern cannot be cut to a proxy's depth."""

    pattern = settings.get("moe_layer_freq")
    pattern = pattern if isinstance(pattern, str) else ""
    num_layers = int(settings["num_layers"])
    if pattern:
        moe_layers(pattern, num_layers)
    layout = Layout(
        nodes,
        gpus_per_node,
        int(settings.get("tensor_model_parallel_size") or 1),
        int(settings.get("pipeline_model_parallel_size") or 1),
        int(settings.get("expert_model_parallel_size") or 1),
        int(settings.get("context_parallel_size") or 1),
        int(settings["micro_batch_size"]),
        int(settings["global_batch_size"]),
        num_layers,
        int(settings.get("virtual_pipeline_model_parallel_size") or 1),
        str(settings.get("pipeline_model_parallel_layout") or ""),
        pattern,
    )
    layout.check()
    return layout


__all__ = ["config_files", "recipe_layout", "recipe_settings"]
