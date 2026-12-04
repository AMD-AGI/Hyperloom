# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The server flags the operator pinned (``--pin-server-args``), and whether a kept launch change breaks one.

inference_suite refuses every round whose composed launch serves a pin otherwise, or sets a flag pinned unset, and
rounds start from the session's kept launch, so a kept change that breaks a pin has every later round refused. The
lift asks this one rule of every change before it is kept, and a resume of every change its session kept and of the
launch its current best was measured with, unless an AgentX round measured it. A script exported from the session
replays that launch and serves the pins through :func:`with_pins_served`, also when the session recorded only the
optimizer's change; since a keep and a resume that would break a pin are refused, the launch it replays never sets a
flag pinned unset, so it has nothing to add for one.
"""

from __future__ import annotations

import os
import shlex
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from hyperloom_common.coerce import optional_positive_int, to_str_list
from hyperloom.common.outside_facts import ENV_MAX_MODEL_LEN
from hyperloom.common.session_files import PINNED_SERVER_ARGS_ENV, PINNED_UNSET_SERVER_ARGS_ENV
from inference_suite.argv import (
    PinBreak,
    canonical_flag_name,
    compact_json_server_args,
    decide_pin,
    flag_groups,
    normalize_argv,
    pin_touch,
    remove_server_args,
)
from inference_suite.frameworks import ContextLengthFlag, Framework, framework_facts

from .framework_registry import launcher_context_flag, server_args_env_name
from .grid_server_args import removals_absent_from_args

_REPLACE = "replace"


@dataclass(frozen=True)
class ServerPins:
    """The server flags a session pins: ``served`` is the pinned argv, each flag the operator's launch sets with the
    operator's values; ``unset`` holds the long flags it does not set, which no launch of the session may set.

    A session records them, and a run exports them to its rounds, as two texts: the pinned argv, and the unset flags
    separated by spaces.
    """

    served: tuple[str, ...] = ()
    unset: tuple[str, ...] = ()

    @classmethod
    def read(cls, served: str, unset: str) -> ServerPins:
        return cls(tuple(shlex.split(served)), tuple(unset.split()))

    @classmethod
    def exported(cls) -> ServerPins:
        """The pins this process's rounds hold, as :meth:`export` left them."""
        return cls.read(os.environ.get(PINNED_SERVER_ARGS_ENV, ""), os.environ.get(PINNED_UNSET_SERVER_ARGS_ENV, ""))

    @property
    def served_text(self) -> str:
        return shlex.join(self.served)

    @property
    def unset_text(self) -> str:
        return " ".join(self.unset)

    def export(self) -> None:
        """Hand the pins to every round this process composes, clearing what an earlier leg or the shell left."""
        for name, text in ((PINNED_SERVER_ARGS_ENV, self.served_text), (PINNED_UNSET_SERVER_ARGS_ENV, self.unset_text)):
            if text:
                os.environ[name] = text
            else:
                os.environ.pop(name, None)

    def __bool__(self) -> bool:
        return bool(self.served or self.unset)

    def __str__(self) -> str:
        unset = f"unset {self.unset_text}" if self.unset else ""
        return "; ".join(text for text in (self.served_text, unset) if text)


@dataclass(frozen=True)
class LaunchChange:
    """What one kept change does to the launch it is stacked on.

    ``added`` is the argv it adds and ``removed`` its removal specs, unless ``replaces``: then ``added`` is the whole
    argv the kept launch runs, which carries nothing it inherited, and ``removed`` the specs that delete nothing from
    it. ``set_envs`` maps the environment variables it sets to their values; ``unset_envs`` names those it unsets.
    """

    added: tuple[str, ...]
    removed: tuple[str, ...]
    replaces: bool
    set_envs: Mapping[str, str]
    unset_envs: frozenset[str]

    @classmethod
    def of_kept(cls, record: Mapping[str, Any]) -> LaunchChange:
        """The change a kept record made: an ``optimization_stack`` entry, or the winner the lift is about to stack.

        A record whose kept launch is a replace snapshot (top-level ``args_mode=replace``) launches its
        ``extra_server_args`` and none of the operator's args: explore, integrate_patch and GEAK each record that
        complete argv there, whether the snapshot is the variant's own replace or a delta persisted with the args it
        launched. A ``remove_args`` spec naming a flag those args set is one the variant restated, which the lift does
        not keep; the others still reach the args carrier. Otherwise ``candidate_extra_server_args`` is the record's
        own argv, split on whitespace as the launcher splits it. A record with a ``recipe_delta`` (explore,
        integrate_patch, warm replay, GEAK promoted on a rebench row that has one) holds its own removals and env
        changes there; one without (a kernel integrate, GEMM tuning) carries them at top level.
        """
        delta = record.get("recipe_delta")
        own = delta if isinstance(delta, Mapping) else record
        envs = {**dict(record.get("candidate_extra_envs") or {}), **dict(own.get("extra_envs") or {})}
        set_envs = {str(name): str(value) for name, value in envs.items()}
        unset_envs = frozenset(to_str_list(own.get("unset_envs")))
        if str(record.get("args_mode") or "").strip().lower() == _REPLACE:
            launched = compact_json_server_args(record.get("extra_server_args"))
            removed = removals_absent_from_args(launched, record.get("remove_args"))
            return cls(tuple(launched.split()), tuple(removed), True, set_envs, unset_envs)
        added = tuple(str(record.get("candidate_extra_server_args") or "").split())
        return cls(added, tuple(to_str_list(own.get("remove_args"))), False, set_envs, unset_envs)

    @classmethod
    def of_measured(cls, evidence: Mapping[str, Any]) -> LaunchChange | None:
        """The launch a measurement ran, from its ``launch_evidence``, as a change that replaces the launch: the args
        carrier's value, split as the launcher splits it, and the envs the round set; ``None`` when the evidence
        records no args, or records an AgentX round, whose launch its AgentX overrides carry instead."""
        launched = evidence.get("requested_server_args")
        if launched is None or evidence["agentx"]:
            return None
        envs = {str(name): str(value) for name, value in dict(evidence.get("requested_server_env") or {}).items()}
        return cls(tuple(compact_json_server_args(launched).split()), (), True, envs, frozenset())


def round_context_length() -> int | None:
    """The context length this leg's rounds launch with: ``$MAX_MODEL_LEN``, which the CLI exports for every leg;
    ``None`` when it is unset."""
    return optional_positive_int(os.environ.get(ENV_MAX_MODEL_LEN))


def pin_break(pins: ServerPins, framework: Framework, change: LaunchChange, context_length: int | None) -> str | None:
    """Why ``change`` breaks one of ``pins``; ``None`` when it keeps every pin.

    Any spelling of the framework's context flag is that flag. A launch the change replaces keeps only the pins its
    argv restates, but on a framework whose launcher passes the context flag, argv naming none get it at the context
    length the launch runs with: the change's ``MAX_MODEL_LEN``, else ``context_length``, the session's (``None`` when
    unknown, which keeps no context pin). The args carrier variable replaces the launch's argv with its value less the
    change's removals, which a round composed from a point applies after the variable, and ``MAX_MODEL_LEN`` at another
    value than the pinned context (or unset) reaches the context pin.

    Raises:
        ValueError: When the pinned argv or the change's argv starts with a value.
    """
    carrier = server_args_env_name(framework.value)
    context = _launched_context(change, context_length)
    if carrier in change.set_envs or carrier in change.unset_envs:
        args = remove_server_args(compact_json_server_args(change.set_envs.get(carrier, "")), change.removed).split()
        broken = _replaced_launch_break(pins, framework, args, context)
        return None if broken is None else f"{broken}, as the change sets {carrier}"
    context_env = _context_env_break(pins.served, framework, change)
    if context_env is not None:
        return context_env
    if change.replaces:
        broken = _replaced_launch_break(pins, framework, change.added, context)
    else:
        broken = pin_touch(pins.served, pins.unset, change.added, change.removed, _server_options(framework))
    return None if broken is None else str(broken)


def pinned_context(pinned: Sequence[str], framework: Framework) -> tuple[str, ...] | None:
    """The group of ``pinned`` (a pinned argv), as ``(flag, *values)``, that pins the context flag the framework's
    launcher passes ``$MAX_MODEL_LEN`` to, under any of its spellings; ``None`` when the launcher passes none or no
    group pins it.

    Raises:
        ValueError: When ``pinned`` starts with a value.
    """
    if launcher_context_flag(framework) is None:
        return None
    names = _context_flag(framework).names
    groups = flag_groups(normalize_argv(pinned))
    return next(((flag, *values) for flag, values in groups if canonical_flag_name(flag) in names), None)


def with_pins_served(argv: Sequence[str], pinned: Sequence[str], framework: Framework) -> tuple[str, ...]:
    """``argv``, normalized, followed by every group of ``pinned`` (a pinned argv) it does not serve as given, as
    :func:`~inference_suite.argv.decide_pin` reads it under every spelling of the framework's options. The engine
    applies the last copy of an option, so an appended pin wins, except over a group ``decide_pin`` still reads as
    breaking it after the append (vLLM's ``--<flag>.<key>``, merged after ``--<flag>``), which is dropped: the launch
    this returns serves every pin at the operator's value.

    Raises:
        ValueError: When ``argv`` or ``pinned`` starts with a value.
    """
    groups = flag_groups(normalize_argv(argv))
    options = _server_options(framework)
    for pin in flag_groups(normalize_argv(pinned)):
        if decide_pin(pin, groups, options).keeps:
            continue
        groups.append(pin)
        while not (decision := decide_pin(pin, groups, options)).keeps:
            assert decision.index is not None, f"{pin} appended to {groups} decides no pin"
            del groups[decision.index]
    return tuple(token for flag, values in groups for token in (flag, *values))


def _context_flag(framework: Framework) -> ContextLengthFlag:
    return framework_facts(framework).server_flags.context_length


def _server_options(framework: Framework) -> tuple[tuple[str, ...], ...]:
    return framework_facts(framework).options()


def _launched_context(change: LaunchChange, context_length: int | None) -> int | None:
    """The context length a launch carrying ``change`` runs with: its own ``MAX_MODEL_LEN``, else ``context_length``."""
    return optional_positive_int(change.set_envs.get(ENV_MAX_MODEL_LEN), context_length)


def _replaced_launch_break(
    pins: ServerPins, framework: Framework, args: Sequence[str], context: int | None
) -> PinBreak | None:
    """How a launch replaced by ``args`` breaks a pin: it removes every pinned flag its argv does not restate, and the
    launcher adds the context flag at ``context`` to argv naming none, as a round's user layer does."""
    added = tuple(args)
    launcher_flag = launcher_context_flag(framework)
    if launcher_flag is not None and context is not None and _context_flag(framework).value(added) is None:
        added = (launcher_flag, str(context), *added)
    removed = tuple(flag for flag, _values in flag_groups(normalize_argv(pins.served)))
    return pin_touch(pins.served, pins.unset, added, removed, _server_options(framework))


def _context_env_break(pinned: Sequence[str], framework: Framework, change: LaunchChange) -> str | None:
    """How the change's ``MAX_MODEL_LEN`` breaks the pinned context flag; ``None`` when it does not.

    On the frameworks whose launcher passes the context flag, ``MAX_MODEL_LEN`` becomes that flag on a launch whose
    argv name none, so a change that unsets it or sets it to another value than the pinned one breaks the pin. A launch
    the change replaces with argv naming the flag gets none of it, which :func:`_replaced_launch_break` reads.
    """
    context_pin = pinned_context(pinned, framework)
    if context_pin is None or (change.replaces and _context_flag(framework).value(change.added) is not None):
        return None
    value = change.set_envs.get(ENV_MAX_MODEL_LEN)
    if ENV_MAX_MODEL_LEN in change.unset_envs:
        return f"{shlex.join(context_pin)} is pinned; the change unsets {ENV_MAX_MODEL_LEN}"
    if value is not None and (value,) != context_pin[1:]:
        return f"{shlex.join(context_pin)} is pinned; the change sets {ENV_MAX_MODEL_LEN}={value}"
    return None


__all__ = ["LaunchChange", "ServerPins", "pin_break", "pinned_context", "round_context_length", "with_pins_served"]
