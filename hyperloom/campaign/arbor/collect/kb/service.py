# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Arbor's own Experience KB records: the config's ``kb`` key, and the ``end`` callback that collects a campaign into
the team's global KB.

``"kb"`` is ``true`` or ``false``. Absent, it is on, except under a host that gates the KEEPs (``component.host_gates``):
there only the host's config turns it on. On, a campaign's records are collected at its end into the global KB that
``HYPERLOOM_GLOBAL_KB_URL`` and ``HYPERLOOM_GLOBAL_KB_TOKEN`` name, when both are set; without them nothing runs, and
the session folder stays the campaign's record. No KB runs on this machine: the collector writes to the global KB
itself, and keeps a write it cannot deliver on disk for the next collection to send (Hyperloom-KB's spool,
``~/.cache/hyperloom/kb-spool``). ``false`` leaves a run as it was before the KB.

``end_callback`` is the command the bootstrap script used to add to a config's ``end`` callbacks, which a start now
adds to the campaign's own (``_callbacks``, in memory, arbor/triggers.py).
"""

from __future__ import annotations

import os
import shlex
import sys
from pathlib import Path

from arbor import component, triggers
from arbor.measure import commands

KEY = "kb"
#: Whether a config without ``kb`` collects. The suite turns it off (arbor/tests/conftest.py).
DEFAULT_ON = True
URL, TOKEN = "HYPERLOOM_KB_URL", "HYPERLOOM_KB_TOKEN"
GLOBAL = ("HYPERLOOM_GLOBAL_KB_URL", "HYPERLOOM_GLOBAL_KB_TOKEN")
ARBOR_ROOT = Path(__file__).resolve().parents[3]
#: Where the end callback's output goes, in the session.
LOG = "kb.log"


def _raw(config) -> dict:
    """The config as a mapping: a campaign's own (its ``config``), or the mapping itself."""

    return getattr(config, "config", config) or {}


def enabled(config) -> bool:
    """Whether the config collects its campaign; a value ``errors`` refuses reads as absent."""

    raw = _raw(config)
    said = raw.get(KEY)
    if isinstance(said, bool):
        return said
    return DEFAULT_ON and not component.host_gates(config)


def errors(config) -> list[str]:
    """Why the config's ``kb`` is refused; [] when it is absent or reads."""

    raw = _raw(config)
    if KEY not in raw or isinstance(raw[KEY], bool):
        return []
    return [f"config: {KEY} is true or false: {raw[KEY]!r}"]


def shared(environ=None) -> bool:
    """Whether the global KB's URL and token are both set, so a campaign's records have somewhere to go."""

    environ = os.environ if environ is None else environ
    return all(environ.get(name) for name in GLOBAL)


def end_callback(pack_root: Path | None = None) -> dict:
    """The ``end`` callback that collects the campaign into the global KB. It names the global KB's variables, never
    their values: the callback runs with Arbor's environment (arbor/triggers.py), and the collector reads the KB it
    writes to from ``HYPERLOOM_KB_URL`` and ``HYPERLOOM_KB_TOKEN``. It runs where the campaign does, Arbor found through
    ``PYTHONPATH``, so a relative session path (``ARBOR_SESSION``) still names the session; ``pack_root``, the folder
    of the campaign's pack, finds the pack for a session kept outside the checkout. ``arbor.collect kb`` exports at
    the campaign's end only, and exits 0 at any other command's end."""

    py = shlex.quote(sys.executable)
    pack = f" --pack-root {shlex.quote(str(pack_root))}" if pack_root else ""
    target = " ".join(f'{name}="${source}"' for name, source in zip((URL, TOKEN), GLOBAL))
    line = f"{target} PYTHONPATH={shlex.quote(str(ARBOR_ROOT))} {py} -m arbor.collect kb{pack}"
    return {commands.SHELL: f"({line}) >> {{session}}/{LOG} 2>&1"}


def collects_at_end(config) -> bool:
    """Whether an ``end`` callback of the config already runs ``arbor.collect kb``, as the bootstrap script's does."""

    raw = _raw(config)
    return any("arbor.collect kb" in " ".join(cmd.args()) for cmd in triggers.callbacks(raw, "end"))
