# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The finder the framework adapters share: it patches a module right after the module is imported."""

from __future__ import annotations

import importlib.abc
import importlib.util
from typing import Callable, Dict


class PostImport(importlib.abc.MetaPathFinder):
    """Patch a module right after it is imported, so that a process that never imports it is left alone.

    ``patches``: an adapter's patches by module name, read at each import, so the adapter may add to them
    after the finder is installed."""

    def __init__(self, patches: Dict[str, Callable]):
        self._patches = patches
        self._busy = False

    def find_spec(self, name, path, target=None):
        if name not in self._patches or self._busy:
            return None
        self._busy = True
        try:
            spec = importlib.util.find_spec(name)
        finally:
            self._busy = False
        if spec is None or spec.loader is None:
            return None
        loader = spec.loader
        orig_exec = loader.exec_module
        patch = self._patches[name]

        def exec_module(module):
            orig_exec(module)
            patch(module)

        loader.exec_module = exec_module
        return spec
