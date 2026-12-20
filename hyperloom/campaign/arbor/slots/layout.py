# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Slots: what every part of the slots names: the literals, the block's key and defaults, a slot, a refusal, a record's read.

A part of ``arbor.slots``, which gives every name here back; import from there.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


_KEY_CONFIG = "config"
_MINUTE_S = 60
_UTF8 = "utf-8"
_REV_PARSE = "rev-parse"
_GIT_ADD = "add"
_GIT_COMMIT = "commit"
_KEY_EDITABLE_PACKAGES = "editable_packages"
_GIT = "git"
_REPLACE = "replace"
_GIT_RESET = "reset"
_HARD = "--hard"
_BINARY = "--binary"
_VERB_BASE = "base"
_BASE_DIR = "base"
_VERB_PREPARE = "prepare"
_VERB_ADDITION = "addition"
_HEAD = "HEAD"
_BASE_FILE = "base.json"
_KEY_DEADLINE = "deadline"
_KEY_SLOT = "slot"
_KEY_ORDER = "order"
_KEY_ROUND = "round"
_TMP_SUFFIX = ".json.tmp"
_SESSION_DIR = "session"

KEY = "workers"
#: Where a container sees the parent of a session when the config does not say (arbor/master.py).
SESSION_MOUNT = "/workspace/sessions"
BASE_PREFIX = "arbor base:"
#: The key for editable packages: an explicit slot's own paths, and the list on a base and on an addition.
PACKAGES = "packages"
DEFAULTS = {"size": 2, "port_step": 10, "container": "{container}-w{k}"}
#: Where a reserve comes from: the config's ``workers.reserve_minutes``, or the default, one A/B a slot.
STATED, DEFAULT = "config", "default"
#: Where a round's floor takes a worker's iteration from: the workers' own iterations, or (``DEFAULT``) none yet.
MEASURED = "measured"


@dataclass(frozen=True)
class Slot:
    index: int
    container: str
    workspace: str
    gpu_ids: tuple[int, ...]
    port: int
    #: Where this slot's container holds an editable package, when not where the config says: ``(name, path)``
    #: pairs, from an explicit slot's ``packages`` (``{"<name>": "<path>"}``).
    packages: tuple[tuple[str, str], ...] = ()

    @property
    def name(self) -> str:
        return f"w{self.index}"


class Refused(Exception):
    """A verb that cannot do what it was asked: why, and the config key or flag at fault."""

    def __init__(self, error: str, key: str | None = None):
        super().__init__(error)
        self.error, self.key = error, key


def _read(path: Path) -> dict | None:
    try:
        doc = json.loads(Path(path).read_text(encoding=_UTF8))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None
