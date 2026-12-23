# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a session asks of the inference framework its servers run, whichever that is. What is defined here is what a
framework gets unless it says otherwise: a framework that does subclasses :class:`FrameworkTraits` and overrides only
that."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path, PurePath, PurePosixPath
from types import MappingProxyType
from typing import ClassVar

from inference_suite.frameworks import Framework


class FrameworkTraits:
    """One inference framework as a session handles it."""

    #: The framework, as a session's workload names it; the defaults a framework with no module gets carry none.
    name: ClassVar[Framework]
    #: The components, as ``COMPONENT_LAYOUTS`` names them, whose installed package a sandbox's commands may not write.
    read_only_components: ClassVar[tuple[str, ...]] = ()
    #: The server flags a variable of the framework's needs off, by the variable: a server run with the variable set
    #: (to anything but off) runs without them.
    flag_conflicts: ClassVar[Mapping[str, tuple[str, ...]]] = MappingProxyType({})
    #: The counters of a round's ``kv_metrics.json`` that split the prompt tokens the server looked up in its prefix
    #: cache from those it found there, in that order; ``None`` when it records no such pair.
    prefix_cache_counters: ClassVar[tuple[str, str] | None] = None
    #: What InferenceX's single-node runners put after a launch script's base name when no script carries the
    #: framework's name.
    inferencex_script_infix: ClassVar[str] = ""
    #: The native component, as ``RECIPE_FACTORIES`` names it, built from the upstream whose commit the framework's
    #: package an image installs names (its recipe's commit source is ``CommitSource.IMAGE_DIST``); ``None`` for none.
    image_component: ClassVar[str | None] = None
    #: The distribution an image installs the framework's package as, whose record names :attr:`image_component`'s
    #: upstream commit; ``None`` for none.
    distribution: ClassVar[str | None] = None
    #: Where the framework's images keep aiter's default tables outside the installed aiter; ``None`` where they keep
    #: none.
    image_aiter_configs: ClassVar[PurePosixPath | None] = None
    #: Where the framework's images keep the checkout its package is installed from; ``None`` where they keep none.
    image_checkout: ClassVar[Path | None] = None
    #: The variable naming :attr:`image_component`'s upstream commit for an image that names none.
    commit_env: ClassVar[str | None] = None
    #: The server flags that set the served weights' precision, by the name a change of one is reported under, each
    #: with the framework's spellings of it.
    weight_precision_flags: ClassVar[Mapping[str, tuple[str, ...]]] = MappingProxyType({})
    #: The server flags, with other uses, whose JSON value overrides the model's config.
    config_override_flags: ClassVar[tuple[str, ...]] = ()
    #: The server options that are a strict prefix of a weight-precision spelling: argparse reads each as itself,
    #: never as a spelling it begins.
    own_options: ClassVar[tuple[str, ...]] = ()

    def ranks_not_cards(self, envs: Mapping[str, str]) -> str | None:
        """Why a point run with ``envs`` would start the framework on a number of ranks other than the cards its test
        holds; ``None`` when it would not, or when the framework's ranks follow its cards whatever it is given."""
        return None

    def sandbox_env(self, local_dir: PurePath) -> Mapping[str, str]:
        """The variables a sandbox's commands run with for this framework; its caches go below ``local_dir``, a
        directory on the sandbox's own disk, never on shared or network storage."""
        return {}


__all__ = ["FrameworkTraits"]
