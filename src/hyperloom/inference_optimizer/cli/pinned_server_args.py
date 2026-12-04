# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``--pin-server-args``: the server flags every launch of a session must serve at the operator's own value.

A pin names a flag; its value is the one the operator gave it, read when a leg pins: that leg's ``--server-args``,
else the session's ``--reference-script`` base, else, for the context flag a round passes ``$MAX_MODEL_LEN`` to
(vLLM's and ATOM's ``--max-model-len``), an explicit ``--max-model-len`` / ``$MAX_MODEL_LEN`` (on a resume, the
context length the leg launches with when the operator gave it). ``max-model-len``
names the framework's context flag, so it pins sglang's ``--context-length``; that flag, named either way, takes the
operator's value under any of its spellings and is pinned as the first (llama.cpp's ``-c`` as ``--ctx-size``). A flag
the operator did not set has no value of theirs to hold and is refused, and so is one their launch gives more than
once. The pins leave as
:data:`~hyperloom.common.session_files.PINNED_SERVER_ARGS_ENV` and ``state.operator_pinned_args``; inference_suite
refuses a round whose composed launch serves them otherwise (``pinned_arg_changed``), so a resume whose session kept a
step that breaks one of its pins is refused before anything is measured.
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from hyperloom.common.session_files import PINNED_SERVER_ARGS_ENV
from inference_suite.argv import canonical_flag_name, compact_json_server_args, flag_groups, normalize_argv, pin_key
from inference_suite.contracts import BaseLaunch, SourceKind
from inference_suite.frameworks import Framework, framework_facts

from ..framework_registry import launcher_context_flag
from ..pinned_change import LaunchChange, pin_break, pinned_context
from .base_launch import _refuse

#: The pin that names the framework's context flag, whatever the framework spells it.
CONTEXT_PIN = "max-model-len"
_PIN_NAME = re.compile(r"[a-z0-9][a-z0-9.-]*")


class PinError(ValueError):
    """A pin the operator's launch gives no value to."""


def pin_names(text: str) -> tuple[str, ...]:
    """``--pin-server-args``: comma-separated flag names (``max-model-len,max-num-seqs``), as canonical names.

    A canonical name loses a one-letter flag's case, which the servers read (llama-server's ``-c`` is the context size,
    ``-C`` a CPU mask), so a one-letter flag is pinned by its long name.
    """
    names: list[str] = []
    for item in (part.strip() for part in text.split(",")):
        name = canonical_flag_name(item)
        if len(name) == 1:
            raise argparse.ArgumentTypeError(f"pin a one-letter flag by its long name, got {item!r}")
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
    ``max_model_len`` is the context length the leg launches with when the operator gave it (``--max-model-len`` /
    ``$MAX_MODEL_LEN``), ``None`` when the run derived it.
    """

    framework: str
    server_args: str
    base: BaseLaunch | None
    max_model_len: int | None


def resolve_pins(names: Sequence[str], sources: PinSources) -> str:
    """The pinned flags with the operator's values, as one argv string.

    Raises:
        PinError: When the framework launches no server, or the operator's launch does not set a pinned flag.
        ValueError: When the operator's launch starts with a value, or sets a pinned flag more than once.
    """
    framework = Framework(sources.framework)
    return shlex.join(token for name in names for token in _pin(name, framework, sources))


def pin_conflicts(pins: str, sources: PinSources) -> list[str]:
    """The recorded ``pins`` this leg's launch sets to another value or no longer sets, one line each; empty when none.

    A pinned flag is set when the leg's server args or reference script set it, or, for the context flag a round
    passes ``$MAX_MODEL_LEN`` to, when the leg launches with an operator-given context length.

    Raises:
        ValueError: When the recorded pins or the operator's launch start with a value, or the launch sets a pinned
            flag more than once.
    """
    framework = Framework(sources.framework)
    conflicts = []
    for flag, values in flag_groups(normalize_argv(shlex.split(pins))):
        group = shlex.join((flag, *values))
        try:
            current = _pin(canonical_flag_name(flag), framework, sources)
        except PinError:
            conflicts.append(f"{group} is pinned; this leg's launch no longer sets {flag}")
            continue
        if current != (flag, *values):
            conflicts.append(f"{group} is pinned; this leg sets {shlex.join(current)}")
    return conflicts


def recorded_context_pin(pins: str, framework: str) -> int | None:
    """The context length ``pins`` (a session's recorded pins) hold the flag a round passes ``$MAX_MODEL_LEN`` to at;
    ``None`` when they pin no such flag or not at a single integer.

    Raises:
        ValueError: When ``pins`` start with a value.
    """
    pin = pinned_context(shlex.split(pins), Framework(framework))
    values = pin[1:] if pin is not None else ()
    return int(values[0]) if len(values) == 1 and values[0].isdigit() else None


def settle_pins(names: Sequence[str] | None, sources: PinSources, *, nodes: int, recorded: str = "") -> str:
    """This leg's pins, exported to the rounds it composes.

    A leg that passes ``--pin-server-args`` (``names``) pins anew against ``sources``; one that does not keeps the
    session's ``recorded`` pins, which its own launch may not set to another value. A session of ``nodes`` >= 2
    refuses any pin (:func:`refuse_multi_node_pins`). Every refusal ends the run with exit code 2 before anything is
    measured; the session directory, its lock file and ``base_launch.json`` already exist on disk.
    """
    refuse_multi_node_pins(nodes, names, recorded)
    try:
        pins = resolve_pins(names, sources) if names is not None else recorded
        conflicts = pin_conflicts(pins, sources) if names is None else []
    except ValueError as exc:  # a PinError, a pinned flag the launch sets twice, or a launch that starts with a value
        _refuse(f"--pin-server-args: {exc}")
    if conflicts:
        _refuse(f"{'; '.join(conflicts)}. Pass --pin-server-args again to pin this leg's values.")
    if pins:
        os.environ[PINNED_SERVER_ARGS_ENV] = pins
        print(f"  pinned server args : {pins}")
    else:
        os.environ.pop(PINNED_SERVER_ARGS_ENV, None)
    return pins


def refuse_pin_breaking_keeps(
    pins: str, framework: str, stack: Sequence[Mapping[str, Any]], context_length: int | None
) -> None:
    """End a resume with exit code 2 when a step the session kept breaks one of this leg's ``pins``.

    Rounds start from the kept launch, so such a step would have every round of the leg refused. The pins may be new
    on this leg, or recorded by a build that did not hold kept steps to them, so each step's own change is checked;
    ``context_length`` is the one the leg launches with, which a replaced launch naming no context flag gets.
    """
    refusal = _pin_breaking_step(shlex.split(pins), Framework(framework), stack, context_length)
    if refusal is not None:
        _refuse(refusal)


def refuse_multi_node_pins(nodes: int, names: Sequence[str] | None, recorded: str) -> None:
    """Exit 2 when a session of ``nodes`` >= 2 would pin: passed now (``names``) or recorded by the session.

    Its cluster's servers are started before the round, outside the composed launch that the pin check examines. The
    CLI asks this once with the passed node count before anything of the run is created, and :func:`settle_pins` again
    with the session's.
    """
    if nodes < 2 or (names is None and not recorded):
        return
    # A recorded pin is not this leg's to drop: no option clears it, so only a new session runs without it.
    held, way_out = (
        ("", "Drop --pin-server-args for this run.")
        if names is not None
        else (f" (this session recorded {recorded})", "Start a new session without --pin-server-args.")
    )
    _refuse(
        f"--pin-server-args: pinned server flags are not enforced on a multi-node session{held}: the cluster's "
        f"servers are started outside the launch a pin checks. {way_out}"
    )


def _pin_breaking_step(
    pinned: Sequence[str], framework: Framework, stack: Sequence[Mapping[str, Any]], context_length: int | None
) -> str | None:
    """Why the first kept step in ``stack`` that breaks a pin cannot stay under ``pinned``; ``None`` when none does."""
    for position, entry in enumerate(stack, start=1):
        step = f"kept step {position} of {len(stack)} ({entry.get('action')} {entry.get('variant_name')!r})"
        try:
            broken = pin_break(pinned, framework, LaunchChange.of_kept(entry), context_length)
        except ValueError as exc:  # the step's args start with a value, so they cannot be read as flags
            return f"--pin-server-args: {step}: {exc}"
        if broken is not None:
            return (
                f"{step} breaks a pinned server flag: {broken}. Every round starts from the kept launch, so every "
                "round would be refused. Re-pass --pin-server-args without that flag, or start a new session to pin it."
            )
    return None


def _pin(name: str, framework: Framework, sources: PinSources) -> tuple[str, ...]:
    server_flags = framework_facts(framework).server_flags
    if server_flags is None:
        raise PinError(f"{framework.value} launches no server, so it has no server flag to pin")
    context = server_flags.context_length
    is_context = name == CONTEXT_PIN or name in context.names
    flag = context.aliases[0] if is_context else f"--{name}"
    set_by_max_model_len = flag == launcher_context_flag(framework)
    values = _operator_values(flag, context.aliases if is_context else (flag,), sources)
    if values is not None:
        return (flag, *values)
    if set_by_max_model_len and sources.max_model_len:
        return (flag, str(sources.max_model_len))
    where = "--server-args or the --reference-script launch"
    if set_by_max_model_len:
        where += ", or an explicit --max-model-len / $MAX_MODEL_LEN"
    elif is_context:
        where += f" ({framework.value}'s context is otherwise derived by the run, not set by --max-model-len)"
    raise PinError(f"cannot pin {flag}: the operator's launch does not set it; set it in {where}")


def _operator_values(flag: str, spellings: Sequence[str], sources: PinSources) -> tuple[str, ...] | None:
    """The values of the pinned ``flag``, spelled by any of ``spellings``, in the operator's server args, else their
    reference script; ``None`` for neither.

    Raises:
        ValueError: When the launch the values are read from sets the flag more than once. A server may apply every
            copy of an option given more than once, and a candidate that restates one copy replaces them all.
    """
    script = sources.base.args if sources.base is not None and sources.base.source.kind is SourceKind.USER_FILE else ()
    for where, argv in (
        ("--server-args", _server_argv(sources.server_args)),
        ("the --reference-script launch", script),
    ):
        copies = _copies(argv, spellings)
        if len(copies) > 1:
            given = "; ".join(shlex.join(copy) for copy in copies)
            raise ValueError(
                f"cannot pin {flag}: {where} sets it {len(copies)} times ({given}), and a server may apply every copy "
                "of an option given more than once, which one pinned value cannot hold; give it once"
            )
        if copies:
            return copies[0][1:]
    return None


def _server_argv(server_args: str) -> tuple[str, ...]:
    """The operator's server args as a launch carries them: JSON compacted for the unquoted ``EXTRA_<FW>_ARGS``, then
    split on whitespace, as the launcher's unquoted expansion splits them, quotes kept."""
    return normalize_argv(compact_json_server_args(server_args).split())


def _copies(argv: Sequence[str], spellings: Sequence[str]) -> list[tuple[str, ...]]:
    """Every group of ``argv`` that sets the flag under any of ``spellings``, as ``(flag, *values)``, read by the pin
    rule's names (a one-letter flag by its case)."""
    keys = frozenset(map(pin_key, spellings))
    return [(flag, *values) for flag, values in flag_groups(normalize_argv(argv)) if pin_key(flag) in keys]


__all__ = [
    "CONTEXT_PIN",
    "PinError",
    "PinSources",
    "pin_conflicts",
    "pin_names",
    "recorded_context_pin",
    "refuse_multi_node_pins",
    "refuse_pin_breaking_keeps",
    "resolve_pins",
    "settle_pins",
]
