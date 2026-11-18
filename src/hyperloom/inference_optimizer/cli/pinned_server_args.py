# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``--pin-server-args``: the server flags every launch of a session must serve at the operator's own value.

A pin names a flag; its value is the one the operator gave it, read when a leg pins: that leg's ``--server-args``,
else the session's ``--reference-script`` base, else, for the context flag a round passes ``$MAX_MODEL_LEN`` to
(vLLM's and ATOM's ``--max-model-len``), an explicit ``--max-model-len`` / ``$MAX_MODEL_LEN``. ``max-model-len``
names the framework's context flag, so it pins sglang's ``--context-length``. A flag the operator did not set has no
value of theirs to hold and is refused. The pins leave as :data:`~hyperloom.common.session_files.PINNED_SERVER_ARGS_ENV`
and ``state.operator_pinned_args``; inference_suite refuses a round whose composed launch serves them otherwise
(``pinned_arg_changed``).
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import sys
from collections.abc import Sequence
from dataclasses import dataclass

from hyperloom.common.session_files import PINNED_SERVER_ARGS_ENV
from hyperloom.orchestrator.actions.executors import launcher_context_flag
from inference_suite.argv import canonical_flag_name, compact_json_server_args, is_flag, normalize_argv
from inference_suite.contracts import BaseLaunch, SourceKind
from inference_suite.frameworks import Framework, framework_facts

#: The pin that names the framework's context flag, whatever the framework spells it.
CONTEXT_PIN = "max-model-len"
_PIN_NAME = re.compile(r"[a-z0-9][a-z0-9.-]*")


class PinError(ValueError):
    """A pin the operator's launch gives no value to."""


def pin_names(text: str) -> tuple[str, ...]:
    """``--pin-server-args``: comma-separated flag names (``max-model-len,max-num-seqs``), as canonical names."""
    names: list[str] = []
    for item in (part.strip() for part in text.split(",")):
        name = canonical_flag_name(item)
        if not _PIN_NAME.fullmatch(name):
            raise argparse.ArgumentTypeError(f"name a server flag without its value, got {item!r}")
        if name in names:
            raise argparse.ArgumentTypeError(f"{item!r} is pinned twice")
        names.append(name)
    return tuple(names)


@dataclass(frozen=True)
class PinSources:
    """What the operator set on a leg, which a pin's value is read from.

    ``base`` is the session's base launch, read only when the operator's ``--reference-script`` gave it;
    ``max_model_len`` is an explicit ``--max-model-len`` / ``$MAX_MODEL_LEN``, ``None`` when the run derived it.
    """

    framework: str
    server_args: str
    base: BaseLaunch | None
    max_model_len: int | None


def resolve_pins(names: Sequence[str], sources: PinSources) -> str:
    """The pinned flags with the operator's values, as one argv string.

    Raises:
        PinError: When the framework launches no server, or the operator's launch does not set a pinned flag.
    """
    framework = Framework(sources.framework)
    return shlex.join(token for name in names for token in _pin(name, framework, sources))


def pin_conflicts(pins: str, sources: PinSources) -> list[str]:
    """The recorded ``pins`` this leg's launch sets to another value, one line each; empty when none."""
    framework = Framework(sources.framework)
    conflicts = []
    for group in _groups(shlex.split(pins)):
        try:
            current = _pin(canonical_flag_name(group[0]), framework, sources)
        except PinError:
            continue
        if current != group:
            conflicts.append(f"{shlex.join(group)} is pinned; this leg sets {shlex.join(current)}")
    return conflicts


def settle_pins(names: Sequence[str] | None, sources: PinSources, *, recorded: str = "") -> str:
    """This leg's pins, exported to the rounds it composes.

    A leg that passes ``--pin-server-args`` (``names``) pins anew against ``sources``; one that does not keeps the
    session's ``recorded`` pins, which its own launch may not set to another value. Either failure ends the run with
    exit code 2 before anything is measured.
    """
    try:
        pins = resolve_pins(names, sources) if names is not None else recorded
    except PinError as exc:
        sys.exit(f"ERROR: --pin-server-args: {exc}")
    conflicts = pin_conflicts(pins, sources) if names is None else []
    if conflicts:
        sys.exit(f"ERROR: {'; '.join(conflicts)}. Pass --pin-server-args again to pin this leg's values.")
    if pins:
        os.environ[PINNED_SERVER_ARGS_ENV] = pins
        print(f"  pinned server args : {pins}")
    else:
        os.environ.pop(PINNED_SERVER_ARGS_ENV, None)
    return pins


def _pin(name: str, framework: Framework, sources: PinSources) -> tuple[str, ...]:
    server_flags = framework_facts(framework).server_flags
    if server_flags is None:
        raise PinError(f"{framework.value} launches no server, so it has no server flag to pin")
    flag = server_flags.context_length.aliases[0] if name == CONTEXT_PIN else f"--{name}"
    set_by_max_model_len = flag == launcher_context_flag(framework)
    found = _operator_group(flag, sources)
    if found is not None:
        return found
    if set_by_max_model_len and sources.max_model_len:
        return (flag, str(sources.max_model_len))
    where = "--server-args or the --reference-script launch"
    if set_by_max_model_len:
        where += ", or an explicit --max-model-len / $MAX_MODEL_LEN"
    elif name == CONTEXT_PIN:
        where += f" ({framework.value}'s context is otherwise derived by the run, not set by --max-model-len)"
    raise PinError(f"cannot pin {flag}: the operator's launch does not set it; set it in {where}")


def _operator_group(flag: str, sources: PinSources) -> tuple[str, ...] | None:
    """``flag`` with the values the operator's server args give it, else their reference script's; ``None`` for
    neither."""
    script = sources.base.args if sources.base is not None and sources.base.source.kind is SourceKind.USER_FILE else ()
    for argv in (_server_argv(sources.server_args), script):
        found = _last_group(argv, canonical_flag_name(flag))
        if found is not None:
            return (flag, *found[1:])
    return None


def _server_argv(server_args: str) -> tuple[str, ...]:
    return normalize_argv(shlex.split(compact_json_server_args(server_args)))


def _groups(argv: Sequence[str]) -> list[tuple[str, ...]]:
    """``argv`` as flag groups, each a flag and the values after it."""
    groups: list[tuple[str, ...]] = []
    for token in normalize_argv(argv):
        if is_flag(token):
            groups.append((token,))
        elif groups:
            groups[-1] = (*groups[-1], token)
    return groups


def _last_group(argv: Sequence[str], name: str) -> tuple[str, ...] | None:
    """The last group of ``argv`` naming the flag ``name`` (canonical), which the engine applies."""
    return next((group for group in reversed(_groups(argv)) if canonical_flag_name(group[0]) == name), None)


__all__ = ["CONTEXT_PIN", "PinError", "PinSources", "pin_conflicts", "pin_names", "resolve_pins", "settle_pins"]
