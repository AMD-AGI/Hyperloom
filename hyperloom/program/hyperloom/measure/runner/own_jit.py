# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A JIT directory of the test's own for an aiter that the compiled-code cache gives none.

aiter installs a module it builds into ``get_user_jit_dir()``: ``AITER_JIT_DIR`` when it is set, else the ``jit``
directory of the package it was imported from. A test whose server imports the image's aiter (no farm rebuilt it) and
gets no JIT directory from the cache (none is configured, or the aiter kinds are off) would install what it builds into
the image, where every later test on the node loads it. Such a server is told ``AITER_JIT_DIR`` of a directory of the
test's own, holding links to the image's prebuilt modules (as the cache's directory does), so it builds only what the
image lacks and what the test's tuned tables or build variables make stale, a module hyperloom's prewarm built under
other variables than the server's among them (:class:`~hyperloom.measure.runner.jit.ServerAiter`).

The directory only names a location: the cache's key leaves ``AITER_JIT_DIR`` out (``measure.jit.key``), so no key moves.
"""

from __future__ import annotations

from pathlib import Path

from hyperloom.measure.jit.session import link_prebuilt
from hyperloom.measure.jit_kinds import AITER_JIT
from hyperloom.measure.runner.jit import JitSetup

__all__ = ["OWN_AITER_JIT_DIR", "own_aiter_jit"]

#: The directory below the test's compile directory, beside the cache's private root, not below it: seeding empties that.
OWN_AITER_JIT_DIR = "aiter_jit"
#: The directory of the aiter package that holds its prebuilt modules (aiter's ``get_user_jit_dir()`` by default).
_JIT_DIR = "jit"


def own_aiter_jit(setup: JitSetup, directory: Path) -> dict[str, str]:
    """``{AITER_JIT_DIR: directory}`` with the image's prebuilt modules linked into ``directory``, the stale ones left
    out, for a server that would otherwise build into the image.

    Empty when the cache's session gives aiter its directory, a server's environment already sets the variable, or the
    server's interpreter has no aiter. Empty too when the farm rebuilds aiter: its ``jit`` is the test's own, and the
    links to the image's stale modules are taken out of it, so the server builds them from the farm's tables and under
    its own variables (aiter builds a module only when its ``.so`` is missing).
    """
    variable, aiter = AITER_JIT.env_var, setup.aiter
    if setup.session is not None and variable in setup.session.environment():
        return {}
    if aiter is None or any((server.get(variable) or "").strip() for server in aiter.servers):
        return {}
    stale = aiter.stale_prebuilt()
    if aiter.package != aiter.image:
        for name in stale:
            link = aiter.package / _JIT_DIR / f"{name}.so"
            if link.is_symlink():
                link.unlink()
        return {}
    directory.mkdir(parents=True, exist_ok=True)
    link_prebuilt(aiter.image / _JIT_DIR, directory, stale)
    return {variable: str(directory)}
