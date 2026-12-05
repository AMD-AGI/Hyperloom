# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Write one server launch as the shell launch script :mod:`~inference_suite.recipe.shell_launch` reads.

The script runs the base's entrypoint on the model with every flag and export a literal, so a shell starts the
server it states and the operator's launch file (``--reference-script``) lifts the same launch from its text. It
exports no name a session fixes itself, states the base's topology as flags, and names a credential without its
value. Whether the launch file reads the launch back as written is decided by reading the script, not by a second
copy of the reader's rules; a launch it does not read back is still written, with the reason at its head.
"""

from __future__ import annotations

import shlex
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from hyperloom_common.credential_names import is_credential_env_name
from inference_suite.argv import is_flag
from inference_suite.contracts.base_launch import BaseLaunch, EnvValue
from inference_suite.frameworks import Framework, framework_facts
from inference_suite.recipe.model import TopologySpelling
from inference_suite.recipe.shell_launch import ShellLaunchError, parse_shell_launch


class LaunchScriptError(ValueError):
    """A launch no script of its framework can state."""


@dataclass(frozen=True)
class LaunchScript:
    """A rendered script and ``unread``: why a launch file does not read back the launch it runs, ``""`` when it
    does."""

    text: str
    unread: str = ""


def render_launch_script(
    base: BaseLaunch, args: Sequence[str], env: Mapping[str, EnvValue], notes: Sequence[str] = ()
) -> LaunchScript:
    """The script that serves ``base``'s model through its entrypoint with ``args`` and ``env``, at ``base``'s
    topology, under ``notes``, one comment line each.

    Raises:
        LaunchScriptError: ``base`` runs no server, or its framework has no flags for its topology.
    """
    facts = framework_facts(Framework(base.framework))
    if base.scriptable or facts.server_flags is None:
        raise LaunchScriptError(f"a {base.framework} base runs a script, not a server")
    argv = (*args, *_topology_flags(base, args))
    exports = {
        name: value for name, value in env.items() if isinstance(value, str) and not is_credential_env_name(name)
    }
    command = _command(base.entrypoint, (facts.server_flags.model, base.model.path or base.model.id, *argv))
    body = [f"export {name}={shlex.quote(value)}" for name, value in sorted(exports.items())]
    withheld = [
        f"# export {name}=<a credential: set it in the environment>" for name in sorted(set(env) - set(exports))
    ]
    unread = _unread("\n".join([*body, command]), base.framework, argv, exports)
    head = [*notes, *([f"Not a --reference-script as written: {unread}."] if unread else [])]
    lines = ["#!/usr/bin/env bash", *(f"# {' '.join(note.split())}" for note in head), *withheld, *body, "", command]
    return LaunchScript("\n".join(lines) + "\n", unread)


def _topology_flags(base: BaseLaunch, args: Sequence[str]) -> tuple[str, ...]:
    """The flags ``args`` lack to run ``base``'s topology: a launch file reads the topology from the flags alone."""
    spelling = TopologySpelling.of(Framework(base.framework))
    if spelling is None or spelling.read(args) == base.topology:
        return ()
    flags = spelling.argv(base.topology)
    if isinstance(flags, str):
        raise LaunchScriptError(f"{base.framework} {flags}")
    return flags


def _command(entrypoint: Sequence[str], argv: Sequence[str]) -> str:
    """``entrypoint`` run with ``argv`` as one shell command, a line per flag."""
    lines = [shlex.join(entrypoint)]
    for word in argv:
        if is_flag(word):
            lines.append(shlex.quote(word))
        else:
            lines[-1] += f" {shlex.quote(word)}"
    return " \\\n  ".join(lines)


def _unread(script: str, framework: str, args: Sequence[str], exports: Mapping[str, str]) -> str:
    """Why a launch file does not read ``args`` and ``exports`` back from ``script``, ``""`` when it does."""
    try:
        read = parse_shell_launch(script, framework=framework)
    except ShellLaunchError as error:
        return str(error)
    if read.unresolved_flags:
        return f"a launch file takes the '$' in {', '.join(read.unresolved_flags)} for a shell variable"
    if read.args != tuple(args):
        kept = iter(read.args)
        following = next(kept, None)
        dropped = []
        for word in args:
            if word == following:
                following = next(kept, None)
            else:
                dropped.append(word)
        return (
            "a launch file reads one value after a flag and none of the runner's own flags, so it drops "
            + shlex.join(dropped)
        )
    if read.env != exports:
        changed = sorted(name for name in exports if read.env.get(name) != exports[name])
        return f"a launch file does not read the value of {', '.join(changed)} as written"
    return ""


__all__ = ["LaunchScript", "LaunchScriptError", "render_launch_script"]
