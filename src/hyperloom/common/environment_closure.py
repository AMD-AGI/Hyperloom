# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Read an interpreter's distribution closure: its version, its path and every distribution it sees.

The probe runs the interpreter itself under the environment its server was launched into, so a source build that
reaches its packages only through that environment is read as the server read it.
"""

from __future__ import annotations

import json
import logging
import subprocess  # nosec B404 - local interpreter probe, argv-only, no shell.
from typing import Any, Mapping

log = logging.getLogger(__name__)

_PROBE_TIMEOUT_SEC = 120

#: One invocation returns both the closure and the assertion set; the adapters'
#: own helper makes the same shape of call one package at a time.
_PROBE_SCRIPT = (
    "import json,sys\n"
    "import importlib.metadata as m\n"
    "d={}\n"
    "for dist in m.distributions():\n"
    "    name=(dist.metadata['Name'] if dist.metadata else '') or ''\n"
    "    if name:\n"
    "        d[name]=dist.version or ''\n"
    "print(json.dumps({'interpreter_tag': sys.version.split()[0], 'interpreter': sys.executable, "
    "'distributions': d}))\n"
)


def probe_environment_closure(
    interpreter: str,
    *,
    env: Mapping[str, str],
    packages: tuple[str, ...] = (),
) -> tuple[dict[str, Any], dict[str, str]]:
    """Observe the distribution closure of ``interpreter`` and the versions of ``packages`` in it.

    Args:
        interpreter: The interpreter the server ran.
        env: The environment the server was launched into, composed by
            the caller. It is what the probe runs under, because a ``PYTHONPATH``
            the launch saw and the probe does not yields a closure that is
            missing distributions the server actually depended on.
        packages: Names to lift into the assertion map.

    Returns:
        ``(closure, versions of packages)``; both empty when
        the probe cannot run or returns nothing.
    """
    if not interpreter:
        return {}, {}
    env = dict(env)
    try:
        completed = subprocess.run(  # nosec B603 - argv-only, no shell.
            [interpreter, "-c", _PROBE_SCRIPT],
            capture_output=True,
            text=True,
            env=env,
            timeout=_PROBE_TIMEOUT_SEC,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        log.debug("environment closure probe failed to spawn", exc_info=True)
        return {}, {}
    if completed.returncode != 0:
        return {}, {}
    try:
        payload = json.loads(completed.stdout or "{}")
    except ValueError:
        return {}, {}
    distributions = {str(k): str(v) for k, v in (payload.get("distributions") or {}).items()}
    if not distributions:
        return {}, {}
    closure = {
        "interpreter_tag": str(payload.get("interpreter_tag") or ""),
        "interpreter": str(payload.get("interpreter") or ""),
        "distributions": distributions,
    }
    lowered = {name.lower().replace("-", "_"): version for name, version in distributions.items()}
    assertions = {
        pkg: lowered[pkg.lower().replace("-", "_")] for pkg in packages if pkg.lower().replace("-", "_") in lowered
    }
    return closure, assertions


__all__ = ["probe_environment_closure"]
