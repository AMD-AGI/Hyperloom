# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Arbor.

``~/.arbor/settings.env`` (or the file ``ARBOR_SETTINGS`` names): a site's own values for Arbor's ``ARBOR_*``
settings, one ``KEY=VALUE`` per line (``#`` comments, an ``export`` prefix and quotes allowed), read when Arbor is
imported, for each key the environment does not set already. The engine carries no site's values: the collectors' share
root, a site's own projects and the like live there, or in the environment. Keys other than ``ARBOR_*`` are ignored.

In component mode the user's own file (``~/.arbor/settings.env``) does not count: the host decides what Arbor runs on,
and a user's ``ARBOR_REVIEW_GATE``, ``ARBOR_OPT_OBJECTIVE`` or ``ARBOR_ROLL`` would otherwise override it. Arbor reads
it at import, before any config says the mode, so ``load_campaign`` undoes it once a component config is loaded
(:func:`forget_user_settings`). A file the host names in ``ARBOR_SETTINGS`` is its own choice, and stays.

``ARBOR_SITE``: a directory of packages Arbor itself imports (``claude-agent-sdk`` and what it needs), put on this
process's ``sys.path`` only. A host whose environment cannot install into
the interpreter's site-packages (a read-only venv in a sandbox) installs there with ``pip install --target`` and names
it here. It never goes on ``PYTHONPATH``: a server the agent starts inherits Arbor's environment, and the target's
pydantic, starlette, uvicorn and anyio would shadow the image's. A process that imports no Arbor module never reads it.
"""

import os as _os
import sys as _sys

#: What the user's own file (not one ARBOR_SETTINGS names) set in this process, key by value; and the ARBOR_SITE
#: directory put on sys.path from it. Component mode takes both back (:func:`forget_user_settings`).
_FROM_USER_FILE: dict[str, str] = {}
_USER_SITE: list[str] = []


def set_by_this_run(key: str, value: str) -> None:
    """Set ``key`` for this run and its processes (a flag's value, ``--opt-objective``'s): the run's own choice, so
    :func:`forget_user_settings` never takes it back, even when the user's file gave the same value."""
    import os

    os.environ[key] = value
    _FROM_USER_FILE.pop(key, None)


def forget_user_settings() -> list[str]:
    """Take back what the user's own ``~/.arbor/settings.env`` set in this process: each key it set that still holds
    its value, and an ``ARBOR_SITE`` directory it put on ``sys.path`` (a module already imported from there stays).
    The keys taken back, sorted; once only. Component mode calls it (``arbor.pack.loader.load_campaign``)."""
    import os
    import sys

    gone = sorted(key for key, value in _FROM_USER_FILE.items() if os.environ.get(key) == value)
    for key in gone:
        del os.environ[key]
    for path in _USER_SITE:
        if path in sys.path:
            sys.path.remove(path)
    _FROM_USER_FILE.clear()
    _USER_SITE.clear()
    return gone


def _read_settings() -> None:
    import os

    own = not os.environ.get("ARBOR_SETTINGS")
    path = os.environ.get("ARBOR_SETTINGS") or os.path.join(os.path.expanduser("~"), ".arbor", "settings.env")
    try:
        with open(path, encoding="utf-8") as f:
            lines = f.read().splitlines()
    except (OSError, UnicodeDecodeError):
        return
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        key = key[len("export ") :].strip() if key.startswith("export ") else key
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key.startswith("ARBOR_") and key not in os.environ:
            os.environ[key] = value
            if own:
                _FROM_USER_FILE[key] = value


_read_settings()

_site = _os.environ.get("ARBOR_SITE", "").strip()
if _site and _os.path.isdir(_site) and _site not in _sys.path:
    # After the script's directory or the working directory (sys.path[0]), so Arbor's own checkout stays first,
    # and before the interpreter's site-packages, which the target's packages were resolved against.
    _sys.path.insert(1, _site)
    if "ARBOR_SITE" in _FROM_USER_FILE:
        _USER_SITE.append(_site)
del _os, _sys, _site, _read_settings
