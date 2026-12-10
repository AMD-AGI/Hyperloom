# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``--pin-server-args``: the server flags every launch of a session must serve at the operator's own value, or leave
unset.

A pin names a flag; its value is the one the operator gave it, read when a leg pins: that leg's ``--server-args``,
else the session's ``--reference-script`` base, else, for the context flag a round passes ``$MAX_MODEL_LEN`` to
(vLLM's and ATOM's ``--max-model-len``), an explicit ``--max-model-len`` / ``$MAX_MODEL_LEN`` (on a resume, the
session's recorded context length when the operator gave it). ``max-model-len`` names the framework's context
flag, so it pins sglang's ``--context-length``; that flag, named either way, takes the operator's value under any of
its spellings and is pinned as the first (llama.cpp's ``-c`` as ``--ctx-size``), and two names of one flag are
refused. A flag their launch gives more than once is refused. A flag the operator did not set is pinned unset, so the server keeps
choosing it, unless no round could leave it unset: a flag every round launches with
(:func:`~hyperloom.inference_optimizer.grid_server_args.flags_every_round_sets`), a key of a flag's JSON object, a
flag the operator's launch sets under another name, and one the session's base sets under any name. A flag the run
adds only for some models or only to a profiled round is not checked here: each round it adds it to is refused. The
pins leave as :class:`~hyperloom.inference_optimizer.pinned_change.ServerPins`, recorded in
``state.operator_pinned_args`` and ``state.operator_pinned_unset``, which every round of the session reads them from;
inference_suite refuses a round whose composed
launch serves them otherwise (``pinned_arg_changed``), so a resume whose session kept a step, or measured its current
best with a launch, that breaks one of its pins is refused before anything is measured.
"""

from __future__ import annotations

import argparse
import re
import shlex
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from inference_suite.argv import (
    canonical_flag_name,
    compact_json_server_args,
    flag_groups,
    negation_names,
    normalize_argv,
    unset_pin_setter,
)
from inference_suite.contracts import BaseLaunch, SourceKind
from inference_suite.frameworks import Framework, framework_facts

from ..framework_registry import launcher_context_flag
from ..grid_server_args import flags_every_round_sets
from ..pinned_change import LaunchChange, ServerPins, pin_break, pinned_context
from .base_launch import _refuse

#: The pin that names the framework's context flag, whatever the framework spells it.
CONTEXT_PIN = "max-model-len"
_PIN_NAME = re.compile(r"[a-z0-9][a-z0-9.-]*")


class PinError(ValueError):
    """A pin no launch of the session could hold."""


def pin_names(text: str) -> tuple[str, ...]:
    """``--pin-server-args``: comma-separated flag names (``max-model-len,max-num-seqs``), as canonical names.

    A name stands for the long flag ``--<name>``, so a one-letter flag is pinned by its long name. The case stays, as
    the servers read it, so a name is spelled as the server spells the flag: ``Enforce-Eager`` names no vLLM flag.
    """
    names: list[str] = []
    for item in (part.strip() for part in text.split(",")):
        name = canonical_flag_name(item)
        if len(name) == 1:
            raise argparse.ArgumentTypeError(f"pin a one-letter flag by its long name, got {item!r}")
        if not _PIN_NAME.fullmatch(name):
            raise argparse.ArgumentTypeError(
                f"name a server flag as the server spells it, in lowercase and without its value, got {item!r}"
            )
        if name in names:
            raise argparse.ArgumentTypeError(f"{item!r} is pinned twice")
        names.append(name)
    return tuple(names)


@dataclass(frozen=True)
class PinSources:
    """What the operator set on a leg, which a pin is read from.

    ``base`` is the session's base launch: its args give a pin its value only when the operator's
    ``--reference-script`` gave it, and whatever gave it, a flag they set cannot be pinned unset. ``max_model_len`` is
    the context length the leg launches with when the operator gave it (``--max-model-len`` / ``$MAX_MODEL_LEN``),
    ``None`` when the run derived it.
    """

    framework: str
    server_args: str
    base: BaseLaunch | None
    max_model_len: int | None


def resolve_pins(names: Sequence[str], sources: PinSources) -> ServerPins:
    """The pins of the flags ``names``: each the operator's launch sets, at the operator's values, and each it does not
    set, unset.

    Raises:
        PinError: When the framework launches no server, two of ``names`` name one flag, or a flag the operator's
            launch does not set cannot be left unset by every round.
        ValueError: When the operator's launch or the session's base starts with a value, or the operator's launch
            sets a pinned flag more than once.
    """
    framework = Framework(sources.framework)
    named: dict[frozenset[str], str] = {}
    served: list[str] = []
    unset: list[str] = []
    for name in names:
        flag = _pinned_flag(name, framework)
        option = _option_names(flag, framework)
        if option in named:
            raise PinError(f"{named[option]} and {name} name one server option; pin it once")
        named[option] = name
        group = _operator_group(flag, framework, sources)
        if group is not None:
            served.extend(group)
            continue
        refusal = _unset_refusal(flag, framework, sources)
        if refusal is not None:
            raise PinError(f"cannot pin {flag} unset: {refusal}")
        unset.append(flag)
    return ServerPins(tuple(served), tuple(unset))


def pin_conflicts(pins: ServerPins, sources: PinSources) -> list[str]:
    """The recorded ``pins`` this leg's launch breaks, one line each; empty when none: a pinned flag it sets to another
    value or no longer sets, or a flag pinned unset that it sets.

    A pinned flag is set when the leg's server args or reference script set it, or, for the context flag a round
    passes ``$MAX_MODEL_LEN`` to, when the leg launches with an operator-given context length. A flag pinned unset is
    set when the leg's server args or the session's base name it.

    Raises:
        ValueError: When the recorded pins, the operator's launch or the session's base start with a value, or the
            launch sets a pinned flag more than once.
    """
    framework = Framework(sources.framework)
    conflicts = []
    for flag, values in flag_groups(normalize_argv(pins.served)):
        group = shlex.join((flag, *values))
        current = _operator_group(flag, framework, sources)
        if current is None:
            conflicts.append(f"{group} is pinned; this leg's launch no longer sets {flag}")
        elif current != (flag, *values):
            conflicts.append(f"{group} is pinned; this leg sets {shlex.join(current)}")
    for flag in pins.unset:
        refusal = _unset_refusal(flag, framework, sources)
        if refusal is not None:
            conflicts.append(f"{flag} is pinned unset; {refusal}")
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


def settle_pins(names: Sequence[str] | None, sources: PinSources, *, recorded: ServerPins = ServerPins()) -> ServerPins:
    """This leg's pins, which the caller records in the session's state for its rounds.

    A leg that passes ``--pin-server-args`` (``names``) pins anew against ``sources``; one that does not keeps the
    session's ``recorded`` pins, which its own launch may not break. Every refusal ends the run with exit code 2
    before anything is measured; the session directory, its lock file and ``base_launch.json`` already exist on disk.
    """
    try:
        pins = resolve_pins(names, sources) if names is not None else recorded
        conflicts = pin_conflicts(pins, sources) if names is None else []
    except ValueError as exc:  # a PinError, a pinned flag the launch sets twice, or a launch that starts with a value
        _refuse(f"--pin-server-args: {exc}")
    if conflicts:
        _refuse(f"{'; '.join(conflicts)}. Pass --pin-server-args again to pin this leg's values.")
    if pins.served:
        print(f"  pinned server args : {pins.served_text}")
    if pins.unset:
        print(f"  pinned unset       : {pins.unset_text}")
    return pins


def refuse_pin_breaking_keeps(
    pins: ServerPins,
    framework: str,
    stack: Sequence[Mapping[str, Any]],
    context_length: int | None,
    current_best: LaunchChange | None,
) -> None:
    """End a resume with exit code 2 when a step the session kept, or the launch its current best was measured with
    (``current_best``, ``None`` when the session recorded none), breaks one of this leg's ``pins``.

    Rounds start from the kept launch, so such a step would have every round of the leg refused. The pins may be new
    on this leg, or recorded by a build that did not hold kept steps to them, so each step's own change is checked;
    ``context_length`` is the one the leg launches with, which a replaced launch naming no context flag gets. The
    current best is what every round is compared to and what ``current_setting.sh`` replays, so a launch that breaks
    a pin re-pinned on this leg was never measured under it.
    """
    resolved = Framework(framework)
    refusal = _pin_breaking_step(pins, resolved, stack, context_length)
    if refusal is None and current_best is not None:
        refusal = _pin_breaking_measurement(pins, resolved, current_best, context_length)
    if refusal is not None:
        _refuse(refusal)


def _pin_breaking_step(
    pins: ServerPins, framework: Framework, stack: Sequence[Mapping[str, Any]], context_length: int | None
) -> str | None:
    """Why the first kept step in ``stack`` that breaks one of ``pins`` cannot stay; ``None`` when none does."""
    for position, entry in enumerate(stack, start=1):
        step = f"kept step {position} of {len(stack)} ({entry.get('action')} {entry.get('variant_name')!r})"
        try:
            broken = pin_break(pins, framework, LaunchChange.of_kept(entry), context_length)
        except ValueError as exc:  # the step's args start with a value, so they cannot be read as flags
            return f"--pin-server-args: {step}: {exc}"
        if broken is not None:
            return (
                f"{step} breaks a pinned server flag: {broken}. Every round starts from the kept launch, so every "
                "round would be refused. Re-pass --pin-server-args without that flag, or start a new session to pin it."
            )
    return None


def _pin_breaking_measurement(
    pins: ServerPins, framework: Framework, launch: LaunchChange, context_length: int | None
) -> str | None:
    """Why the current best's measured ``launch`` cannot stand under ``pins``; ``None`` when it keeps every pin."""
    what = (
        "the launch the session's current best was measured with, read as a change that replaces the session's launch"
    )
    try:
        broken = pin_break(pins, framework, launch, context_length)
    except ValueError as exc:  # the measured args start with a value, so they cannot be read as flags
        return f"--pin-server-args: {what}: {exc}"
    if broken is None:
        return None
    return (
        f"{what}, breaks a pinned server flag: {broken}. Every round is compared to it and current_setting.sh "
        "replays it, so it cannot stand under the pin. Re-pass --pin-server-args without that flag, or start a new "
        "session to pin it."
    )


def _pinned_flag(name: str, framework: Framework) -> str:
    """The flag the pin ``name`` holds: the framework's context flag, spelled as its first alias, for ``max-model-len``
    or any spelling of it, else ``--<name>``.

    Raises:
        PinError: When the framework launches no server.
    """
    server_flags = framework_facts(framework).server_flags
    if server_flags is None:
        raise PinError(f"{framework.value} launches no server, so it has no server flag to pin")
    context = server_flags.context_length
    return context.aliases[0] if name == CONTEXT_PIN or name in context.names else f"--{name}"


def _option_names(flag: str, framework: Framework) -> frozenset[str]:
    """The canonical names of every spelling of the server option ``flag`` spells."""
    key = canonical_flag_name(flag)
    spellings = (frozenset(map(canonical_flag_name, spelled)) for spelled in framework_facts(framework).options())
    return next((names for names in spellings if key in names), frozenset({key}))


def _operator_group(flag: str, framework: Framework, sources: PinSources) -> tuple[str, ...] | None:
    """``flag`` with the operator's values: those their launch sets it to under any of its spellings, else, for the
    context flag a round passes ``$MAX_MODEL_LEN`` to, the context length they gave; ``None`` when they gave none."""
    context = framework_facts(framework).server_flags.context_length
    values = _operator_values(flag, context.aliases if canonical_flag_name(flag) in context.names else (flag,), sources)
    if values is not None:
        return (flag, *values)
    if flag == launcher_context_flag(framework) and sources.max_model_len:
        return (flag, str(sources.max_model_len))
    return None


def _unset_refusal(flag: str, framework: Framework, sources: PinSources) -> str | None:
    """Why no round of the session could leave ``flag`` unset, and what the operator can pin instead; ``None`` when
    every round can.

    Every round launches with the flags :func:`flags_every_round_sets` names, and a key of a JSON object is set by the
    object it belongs to as much as by its own flag. A flag that the operator's server args or the session's base
    name, under any name inference_suite reads as able to set it, is set on every round.
    """
    facts = framework_facts(framework)
    if flag in facts.round_flags():
        return "the runner owns it and sets it itself"
    if flag in flags_every_round_sets(framework):
        return f"the run adds it to every round whose args do not set it; {_value_advice(flag, framework)}"
    if "." in flag:
        return "a key of a flag's JSON object is set by the object as much as by its own flag"
    base = sources.base.args if sources.base is not None else ()
    for where, argv in (("--server-args", _server_argv(sources.server_args)), ("the session's base launch", base)):
        groups = flag_groups(normalize_argv(argv))
        index = unset_pin_setter(flag, groups, facts.options())
        if index is not None:
            setter, values = groups[index]
            return f"{where} sets it with {shlex.join((setter, *values))}; {_setter_advice(flag, setter, framework)}"
    return None


def _setter_advice(flag: str, setter: str, framework: Framework) -> str:
    """What the operator pins to hold ``flag`` as the group named ``setter`` sets it: a negation by its own name, else
    the flag itself, set under its own name. A long ``setter`` that only starts the flag's name may be another option
    of the server, which the rule cannot tell from an abbreviation, so that limit is all there is to say."""
    name, setter_name = canonical_flag_name(flag), canonical_flag_name(setter)
    if setter_name in negation_names(name):
        return f"pin {setter_name} instead, which takes its value from {_where_set(f'--{setter_name}', framework)}"
    if setter.startswith("--") and setter_name != name and name.startswith(setter_name):
        return (
            "a long flag that starts its name is read as its abbreviation, so it cannot be pinned unset "
            f"beside {setter}"
        )
    return f"set it as {flag} in {_where_set(flag, framework)} to pin its value"


def _value_advice(flag: str, framework: Framework) -> str:
    return f"set it in {_where_set(flag, framework)} to pin its value"


def _where_set(flag: str, framework: Framework) -> str:
    """Where the operator sets ``flag`` to pin its value."""
    where = "--server-args or the --reference-script launch"
    if flag == launcher_context_flag(framework):
        where += ", or an explicit --max-model-len / $MAX_MODEL_LEN"
    return where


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
    """Every group of ``argv`` that sets the flag under any of ``spellings``, as ``(flag, *values)``, read by canonical
    name, case kept."""
    keys = frozenset(map(canonical_flag_name, spellings))
    return [(flag, *values) for flag, values in flag_groups(normalize_argv(argv)) if canonical_flag_name(flag) in keys]


__all__ = [
    "CONTEXT_PIN",
    "PinError",
    "PinSources",
    "pin_conflicts",
    "pin_names",
    "recorded_context_pin",
    "refuse_pin_breaking_keeps",
    "resolve_pins",
    "settle_pins",
]
