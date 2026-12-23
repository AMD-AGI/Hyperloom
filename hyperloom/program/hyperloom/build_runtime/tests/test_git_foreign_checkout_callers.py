# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Callers that reach for git directly must survive a foreign-owned checkout."""

from __future__ import annotations


import pytest


# Verbs git refuses on a foreign-owned checkout, measured rather than assumed.
_BLOCKED_VERBS = ("rev-parse", "status", "tag", "show", "clean", "ls-files", "checkout", "reset")

_GUARDED_MODULES = ("build_runtime/targeted_build.py",)


@pytest.mark.parametrize("relpath", _GUARDED_MODULES)
def test_no_unguarded_git_call_for_a_blocked_verb(relpath):
    """These modules build git argv themselves, so a blocked verb has to pass through ``safe_directory_args``."""
    from pathlib import Path

    import hyperloom

    source = (Path(hyperloom.__file__).parent / relpath).read_text(encoding="utf-8")

    offenders = [
        line.strip()
        for line in source.splitlines()
        if '"git"' in line and "safe_directory_args" not in line and any(f'"{verb}"' in line for verb in _BLOCKED_VERBS)
    ]

    assert not offenders, f"{relpath} calls git unguarded: {offenders}"
