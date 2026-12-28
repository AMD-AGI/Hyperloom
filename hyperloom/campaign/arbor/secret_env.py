# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A credential in ``server_env`` without its value: ``{"sha256": "<hex>"}``.

A host that must not write a credential into Arbor's config gives the variable's SHA-256 instead of its value, in the
redacted form of its own base launch record, and starts Arbor with the variable set. A string value is as before.

- **At the start** (``refusals``, arbor/component.py): the start is refused (exit 2) when Arbor's own environment
  lacks the variable, or holds a value with another SHA-256. The reason names the variable, never the value.
- **At every launch** the variable stays off the command line. ``env K=V ...`` carries the plain entries only
  (``plain``). A process Arbor starts inherits the variable from Arbor's environment, and a ``docker exec`` passes it
  by name (``docker_flags``: ``-e NAME``, whose value docker reads from Arbor's environment).
- **Everywhere else the redacted form stays:** the workspace's ``arbor/config.json``, ``host_launch.json``,
  checkpoints, and the arm check's record of the server's environment (``mask``).

The value lives in Arbor's process environment only, which its children inherit as they inherit any variable: the
server, the bench, the correctness script and the agents' shells.

**What a measurement does not inherit.** In a container the server, the bench and the correctness script get only
what is named: ``docker exec`` carries nothing else of Arbor's environment. A run with no container of its own
(``docker_container: "@host"``) starts them as its own children, and they would get all of it, the agents'
credential included: in the environment of code the agent changes, and of logs that are kept. So on the host they
are started without the variables whose name says they hold a credential (``host_drops``), but the ones the
config's ``server_env`` gives by name and a hub's token, which a server may load its model with.
"""

from __future__ import annotations

import hashlib
import os
import re

_HEX = re.compile(r"^[0-9a-f]{64}$")
#: A hub's token stays with a measurement wherever it is set: a server may load its model with it.
HUB_TOKENS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")


def digest(value) -> str | None:
    """The hex SHA-256 a redacted value gives (``{"sha256": hex}``; a ``sha256:`` prefix is allowed); None for a
    plain value."""
    if isinstance(value, dict) and isinstance(value.get("sha256"), str):
        return value["sha256"].strip().lower().removeprefix("sha256:")
    return None


def sha256(text: str) -> str:
    """The hex SHA-256 of ``text``'s UTF-8 bytes, as a base launch record redacts a value."""
    return hashlib.sha256(text.encode()).hexdigest()


def plain(env) -> dict[str, str]:
    """The entries a command line may carry: every one but the redacted ones, as strings."""
    return {str(k): str(v) for k, v in (env or {}).items() if digest(v) is None}


def names(env) -> list[str]:
    """The redacted variables of ``env``."""
    return sorted(str(k) for k, v in (env or {}).items() if digest(v) is not None)


def config_names(config) -> list[str]:
    """The redacted variables of a config's ``server_env``. The workspace's ``arbor/config.json`` is seeded from it."""
    config = getattr(config, "config", config) or {}
    env = config.get("server_env")
    return names(env if isinstance(env, dict) else {})


def docker_flags(variables) -> list[str]:
    """``-e NAME`` for each variable: docker takes its value from the calling process's environment."""
    out: list[str] = []
    for name in variables:
        out += ["-e", name]
    return out


def host_drops(keep=(), environ=None) -> list[str]:
    """On this host, the variables of Arbor's environment that a measurement's commands are started without: those
    whose name says they hold a credential (arbor/base_launch.py ``secret``), but ``keep`` (the ones a config's
    ``server_env`` gives by name) and a hub's token."""
    from arbor import base_launch

    environ = os.environ if environ is None else environ
    kept = {str(name) for name in keep} | set(HUB_TOKENS)
    return sorted(name for name in environ if base_launch.secret(name) and name not in kept)


def host_environ(keep=(), environ=None) -> dict[str, str]:
    """Arbor's environment for a measurement's command on this host: without ``host_drops``."""
    environ = os.environ if environ is None else environ
    drops = set(host_drops(keep, environ))
    return {name: value for name, value in environ.items() if name not in drops}


def unset_words(keep=(), environ=None) -> str:
    """``unset A B; `` for ``host_drops``, to go in front of a shell command a measurement is started with on this
    host; "" when Arbor's environment holds none of them."""
    drops = host_drops(keep, environ)
    return f"unset {' '.join(drops)}; " if drops else ""


def docker_words(config) -> str:
    """``docker_flags`` for a config, as the words of a command shown to an agent (with a trailing space), or ""."""
    flags = docker_flags(config_names(config))
    return " ".join(flags) + " " if flags else ""


def refusals(config, environ=None) -> list[str]:
    """Why the start is refused: a redacted variable Arbor's environment does not set, or sets to a value with another
    SHA-256, and a malformed redacted value. [] when every one holds."""
    environ = os.environ if environ is None else environ
    config = getattr(config, "config", config) or {}
    env = config.get("server_env") if isinstance(config.get("server_env"), dict) else {}
    out = []
    for name, value in sorted(env.items()):
        want = digest(value)
        if want is None:
            if isinstance(value, dict):
                out.append(
                    f'server_env {name} is an object without a "sha256" string: a value is a string, or '
                    '{"sha256": <hex>} for a variable Arbor takes from its own environment'
                )
            continue
        if not _HEX.match(want):
            out.append(f'server_env {name}: the "sha256" of a redacted value must be 64 hex digits')
        elif name not in environ:
            out.append(
                f"server_env {name} is redacted (sha256 {want[:12]}...), and Arbor's environment does not set "
                f"it: start Arbor with {name} set"
            )
        elif sha256(environ[name]) != want:
            out.append(
                f"server_env {name} is redacted (sha256 {want[:12]}...), and the value Arbor's environment "
                f"sets has another SHA-256 ({sha256(environ[name])[:12]}...)"
            )
    return out


def mask(env: dict, variables) -> dict:
    """A process's ``env`` with each of ``variables`` in its redacted form."""
    hidden = set(variables)
    return {k: ({"sha256": sha256(str(v))} if k in hidden else v) for k, v in env.items()}
