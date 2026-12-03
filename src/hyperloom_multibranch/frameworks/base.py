# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a session asks of the inference framework its servers run, whichever that is. What is defined here is true of
a framework that needs nothing of its own: a framework that does subclasses :class:`FrameworkTraits` and overrides only
that."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import PurePath
from typing import ClassVar


class FrameworkTraits:
    """One inference framework as a session handles it."""

    #: The name the framework is selected by, as a session's workload names it.
    name: ClassVar[str]
    #: The components, as ``COMPONENT_LAYOUTS`` names them, whose installed package a sandbox's commands may not write.
    read_only_components: ClassVar[tuple[str, ...]] = ()

    def sandbox_env(self, cache_dir: PurePath) -> Mapping[str, str]:
        """The variables a sandbox's commands run with for this framework, its caches below ``cache_dir``."""
        return {}


__all__ = ["FrameworkTraits"]
