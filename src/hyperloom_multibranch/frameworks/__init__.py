# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The inference frameworks a session handles in a way of their own, one module each. Everything else reaches a
framework through :func:`framework_traits` (or :data:`FRAMEWORK_TRAITS` for the registered ones), by its
:class:`~inference_suite.frameworks.Framework`; a framework with no module here gets :class:`FrameworkTraits`'
defaults.

A new framework's facts go where their owner keeps them: how a server of it is launched in
:mod:`inference_suite.frameworks`, the main flow's facts in :mod:`hyperloom.inference_optimizer.framework_registry`,
how its source is laid out and built (an image's package, or the checkout a session pins) in
``hyperloom.measure.compile.COMPONENT_LAYOUTS``, which a multi-branch session reads directly, and here only what a
multi-branch session does differently for it.

A sandbox does not know its session's framework, so what it applies is every registered framework's. A launch check
reads every launch as vLLM reads its words first, from :mod:`.vllm`."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import PurePath, PurePosixPath

from hyperloom_multibranch.frameworks.atom import ATOM
from hyperloom_multibranch.frameworks.base import FrameworkTraits
from hyperloom_multibranch.frameworks.sglang import SGLang
from hyperloom_multibranch.frameworks.vllm import VLLM
from hyperloom_multibranch.frameworks.xdit import XDiT
from inference_suite.frameworks import Framework

#: What a framework with no module here gets; it carries no name.
_UNREGISTERED = FrameworkTraits()
FRAMEWORK_TRAITS: Mapping[Framework, FrameworkTraits] = {
    framework.name: framework for framework in (SGLang(), VLLM(), ATOM(), XDiT())
}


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


def framework_traits(framework: str) -> FrameworkTraits:
    """The traits of ``framework`` as a workload or a reference names it: the defaults for a framework with no module
    here, or a name no framework has, which carry no :attr:`~FrameworkTraits.name`."""
    # A Framework is a str, so the name finds its member.
    return FRAMEWORK_TRAITS.get(framework, _UNREGISTERED)


def prefix_cache_counters() -> tuple[tuple[str, str], ...]:
    """Each framework's :attr:`~FrameworkTraits.prefix_cache_counters`, vLLM's first: a round recording two pairs is
    read by vLLM's."""
    first = FRAMEWORK_TRAITS[Framework.VLLM]
    ordered = (first, *(framework for framework in FRAMEWORK_TRAITS.values() if framework is not first))
    return tuple(framework.prefix_cache_counters for framework in ordered if framework.prefix_cache_counters)


def image_components() -> dict[str, FrameworkTraits]:
    """The framework each native component an image installs is built from, by the component."""
    return {
        framework.image_component: framework
        for framework in FRAMEWORK_TRAITS.values()
        if framework.image_component is not None
    }


def image_aiter_configs() -> tuple[PurePosixPath, ...]:
    """Where every framework's images keep aiter's default tables outside the installed aiter."""
    return tuple(
        framework.image_aiter_configs for framework in FRAMEWORK_TRAITS.values() if framework.image_aiter_configs
    )


def weight_precision_flags() -> dict[str, tuple[str, ...]]:
    """The server flags that set the served weights' precision, by the name a change of one is reported under, each
    with every framework's spellings of it."""
    flags: dict[str, tuple[str, ...]] = {}
    for framework in FRAMEWORK_TRAITS.values():
        for name, spellings in framework.weight_precision_flags.items():
            flags[name] = tuple(dict.fromkeys((*flags.get(name, ()), *spellings)))
    return flags


def config_override_flags() -> frozenset[str]:
    """The server flags, of every framework, whose JSON value overrides the model's config."""
    return frozenset(flag for framework in FRAMEWORK_TRAITS.values() for flag in framework.config_override_flags)


def own_options() -> frozenset[str]:
    """The server options, of every framework, that argparse reads as themselves though they begin a weight-precision
    spelling."""
    return frozenset(option for framework in FRAMEWORK_TRAITS.values() for option in framework.own_options)


__all__ = [
    "FRAMEWORK_TRAITS",
    "FrameworkTraits",
    "config_override_flags",
    "flag_conflicts",
    "framework_traits",
    "image_aiter_configs",
    "image_components",
    "own_options",
    "prefix_cache_counters",
    "read_only_components",
    "sandbox_env",
    "weight_precision_flags",
]
