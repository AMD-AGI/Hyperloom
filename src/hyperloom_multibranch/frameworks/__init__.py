# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The inference frameworks a session handles in a way of their own, one module each. Everything else reaches a
framework through :data:`FRAMEWORK_TRAITS`, by its :class:`~inference_suite.frameworks.Framework`; a framework with no
module here gets :class:`FrameworkTraits`' defaults.

A sandbox does not know its session's framework, so what it applies is every registered framework's."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import PurePath

from hyperloom_multibranch.frameworks.base import FrameworkTraits
from hyperloom_multibranch.frameworks.sglang import SGLang
from hyperloom_multibranch.frameworks.vllm import VLLM
from inference_suite.frameworks import Framework

FRAMEWORK_TRAITS: Mapping[Framework, FrameworkTraits] = {framework.name: framework for framework in (SGLang(), VLLM())}


def read_only_components() -> tuple[str, ...]:
    """The components whose installed package no sandbox command may write, of every framework."""
    return tuple(component for framework in FRAMEWORK_TRAITS.values() for component in framework.read_only_components)


def flag_conflicts() -> dict[str, tuple[str, ...]]:
    """The server flags a framework variable needs off, by the variable, of every framework: a keep carries no
    framework, and a variable of one framework's is never set for another's server."""
    return {
        variable: flags
        for framework in FRAMEWORK_TRAITS.values()
        for variable, flags in framework.flag_conflicts.items()
    }


def sandbox_env(local_dir: PurePath) -> dict[str, str]:
    """The variables a sandbox's commands run with for every framework, their caches below ``local_dir``, a directory
    on the sandbox's own disk."""
    return {
        name: value
        for framework in FRAMEWORK_TRAITS.values()
        for name, value in framework.sandbox_env(local_dir).items()
    }


def framework_component(framework: str) -> str:
    """The component, as ``COMPONENT_LAYOUTS`` names it, holding the source of ``framework``, a workload's framework:
    the one of its own name unless its module names another."""
    # A Framework is a str, so the workload's string finds its member; one no member has finds nothing.
    traits = FRAMEWORK_TRAITS.get(framework)
    return (traits and traits.component) or framework


__all__ = [
    "FRAMEWORK_TRAITS",
    "FrameworkTraits",
    "flag_conflicts",
    "framework_component",
    "read_only_components",
    "sandbox_env",
]
