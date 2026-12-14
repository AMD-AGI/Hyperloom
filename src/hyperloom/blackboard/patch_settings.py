# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The tuning values a recipe's patches read from the environment, for a brief to list.

A source change that reads a tuning value from an environment variable leaves a setting on every commit that carries
its patch. The default is the value its author measured on the commit the patch was written on, and each gain that
stacks afterwards can move the best one; no inventory of the server's options lists such a variable, so a branch that
did not write the patch does not know it is there.

:func:`scan_patch` reads one patch for them: a line it adds to the Python the server runs that reads a variable with
a numeric default (``os.environ.get("NAME", "64")``, ``os.getenv("NAME", 64)``), or defines one in SGLang's
environment table (``NAME = EnvInt(64)``, ``NAME = EnvFloat(1.5)``, ``NAME = EnvInt(None)``). A read whose default is
0 or 1 is an on/off switch and is left out, and so is a constant: its name cannot tell a tuning value from a fact of
the hardware or the format.

:func:`setting_lines` reads a recipe's patch stacks in order, so a later patch that changes a default replaces the
earlier one and a patch that removes the read removes the setting.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import PurePosixPath

from hyperloom_common.unified_diff import strip_diff_path
from hyperloom.contracts.recipe import Recipe

_OLD_FILE = "--- "
_NEW_FILE = "+++ "
_NUMBER = r"-?\d+(?:\.\d+)?"
_NAME = r"(?P<name>[A-Z][A-Z0-9_]*)"
_READ = re.compile(
    rf"""os\.(?:environ\.get|getenv)\(\s*["']{_NAME}["']\s*,\s*["']?(?P<default>{_NUMBER})["']?\s*,?\s*\)"""
)
_TABLE = re.compile(rf"^\s*{_NAME}\s*(?::\s*\w+)?\s*=\s*Env(?:Int|Float)\(\s*(?P<default>{_NUMBER}|None)\s*\)", re.M)
#: The defaults of a read that turns a path on or off.
_SWITCH_DEFAULTS = frozenset({"0", "1"})
_NO_DEFAULT = "None"


@dataclass(frozen=True)
class PatchSetting:
    """A tuning value read from the environment variable ``name``; ``default`` is the value the code takes when it is
    unset, as the patch writes it."""

    name: str
    default: str


@dataclass(frozen=True)
class PatchScan:
    """What one patch does to the settings of its stack: those its added lines define, and the names of those its
    removed lines defined."""

    added: tuple[PatchSetting, ...] = ()
    removed: frozenset[str] = frozenset()


def _served(path: str) -> bool:
    """Whether ``path`` is Python the server runs, not a test."""

    return path.endswith(".py") and "/tests/" not in f"/{path}" and not PurePosixPath(path).name.startswith("test_")


def _settings(source: str) -> tuple[PatchSetting, ...]:
    reads = (found for found in _READ.finditer(source) if found["default"] not in _SWITCH_DEFAULTS)
    return tuple(PatchSetting(found["name"], found["default"]) for found in (*reads, *_TABLE.finditer(source)))


def scan_patch(text: str) -> PatchScan:
    """What the unified diff ``text`` does to the settings of its stack. The lines of a file are read together, so a
    read written over several lines counts."""

    added: list[str] = []
    removed: list[str] = []
    old = new = ""
    for line in text.splitlines():
        if line.startswith(_OLD_FILE):
            old = strip_diff_path(line[len(_OLD_FILE) :])
        elif line.startswith(_NEW_FILE):
            new = strip_diff_path(line[len(_NEW_FILE) :])
        elif line.startswith("+") and _served(new):
            added.append(line[1:])
        elif line.startswith("-") and _served(old):
            removed.append(line[1:])
    dropped = frozenset(setting.name for setting in _settings("\n".join(removed)))
    return PatchScan(_settings("\n".join(added)), dropped)


def setting_lines(recipe: Recipe, scans: Mapping[str, PatchScan]) -> tuple[str, ...]:
    """A line for each setting the patches of ``recipe`` leave, by name: its default, the component whose patch reads
    it, and the value the recipe's launch sets it to. ``scans`` holds the scan of each of its patches by sha256."""

    found: dict[str, str] = {}
    for component in recipe.components:
        for patch in component.patches:
            scan = scans[patch.sha256]
            for name in scan.removed:
                found.pop(name, None)
            for setting in scan.added:
                default = "no default" if setting.default == _NO_DEFAULT else f"default {setting.default}"
                found[setting.name] = f"{default} in a patch of {component.component}"
    envs = recipe.launch.envs
    return tuple(
        f"{name}: {read}; the recipe {f'sets {envs[name]}' if name in envs else 'does not set it'}"
        for name, read in sorted(found.items())
    )


__all__ = ["PatchScan", "PatchSetting", "scan_patch", "setting_lines"]
