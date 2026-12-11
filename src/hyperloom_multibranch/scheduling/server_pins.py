# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The server flags a session holds at the value its base launch has them, or unset, for every test it runs.

``--pin-server-args`` names the flags. A flag the base launch sets is pinned at the value the base gives it; a flag the
base does not set is pinned unset, so the engine keeps choosing its own value. The session freezes the pins beside its
base launch (:func:`freeze_server_pins`), and every round composes its launch with them
(:mod:`hyperloom.rounds.suite.config`), which refuses a round whose layers change a pinned flag or set one pinned unset
before its server starts.
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Collection, Sequence
from pathlib import Path

from hyperloom.launch.server_pins import ServerPins, read_server_pins, write_server_pins
from hyperloom_multibranch.scheduling.peers import PeersUnavailable
from inference_suite.argv import canonical_flag_name, decide_pin, flag_groups, normalize_argv, unset_pin_setter
from inference_suite.contracts import BaseLaunch
from inference_suite.frameworks import Framework, framework_facts

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]+")
_SEPARATOR = ","


class PinRefused(ValueError):
    """The flags asked to be pinned cannot be held on the session's base launch."""


def pin_names(text: str) -> tuple[str, ...]:
    """The flag names of the ``--pin-server-args`` value ``text``, comma separated, each as a canonical name; raises
    :class:`argparse.ArgumentTypeError` for a name that is no whole long flag name or is named twice."""
    names = tuple(canonical_flag_name(item.strip()) for item in text.split(_SEPARATOR) if item.strip())
    if not names:
        raise argparse.ArgumentTypeError("name at least one flag")
    for name in names:
        if len(name) == 1:
            raise argparse.ArgumentTypeError(
                f"{name!r} is a one-letter flag, which names no one option; use the long one"
            )
        if not _NAME.fullmatch(name):
            raise argparse.ArgumentTypeError(f"{name!r} is not a flag name: letters, digits and dashes only")
    twice = sorted({name for name in names if names.count(name) > 1})
    if twice:
        raise argparse.ArgumentTypeError(f"{', '.join(twice)} named more than once")
    return names


def pins_from_base(names: Sequence[str], base: BaseLaunch) -> ServerPins:
    """The pins of ``names`` on ``base``: each flag at the value ``base``'s launch (its golden layer last) gives it, or
    unset when that launch sets it in no way.

    Raises:
        PinRefused: When two names are one option, a name abbreviates a flag ``base`` sets, ``base`` sets a flag in
            more than one way a pin could not hold as one value, or an unset pin names a flag the launcher passes on
            every round.
    """
    from hyperloom.launch.session_base import server_argv
    from hyperloom.rounds.suite.config import flags_every_round_sets

    framework = Framework(base.framework)
    options = framework_facts(framework).options()
    groups = flag_groups(normalize_argv(server_argv(base)))
    every_round = flags_every_round_sets(framework)
    pinned: list[str] = []
    unset: list[str] = []
    named: list[tuple[str, frozenset[str]]] = []
    for name in names:
        spellings = _spellings(name, options)
        twin = next((earlier for earlier, taken in named if taken & spellings), None)
        if twin is not None:
            raise PinRefused(f"--pin-server-args names {twin} and {name}, which are one option")
        named.append((name, spellings))
        flag = f"--{name}"
        index = unset_pin_setter(flag, groups, options)
        if index is None:
            _check_unset(name, spellings, options, groups, every_round)
            unset.append(flag)
            continue
        spelled, values = groups[index]
        pin = (_long_spelling(spelled, options), values)
        if not decide_pin(pin, groups, options).keeps:
            raise PinRefused(f"the base launch sets {name} in a way no single value holds; pin another flag")
        pinned.extend((pin[0], *values))
    return ServerPins(tuple(pinned), tuple(unset))


def _spellings(name: str, options: Collection[Collection[str]]) -> frozenset[str]:
    """The canonical names of every spelling of the option ``name`` names: ``name`` alone for one no option lists."""
    found = {name}
    for spelled in options:
        canonical = {canonical_flag_name(spelling) for spelling in spelled}
        if name in canonical:
            found |= canonical
    return frozenset(found)


def _long_spelling(spelled: str, options: Collection[Collection[str]]) -> str:
    """``spelled``, the way the base writes a flag, as the long spelling a pin must name."""
    if spelled.startswith("--"):
        return spelled
    key = canonical_flag_name(spelled)
    for group in options:
        if key in {canonical_flag_name(spelling) for spelling in group}:
            long = next((spelling for spelling in group if spelling.startswith("--")), None)
            if long is not None:
                return long
    raise PinRefused(f"the base launch sets {spelled}, which has no long spelling a pin can name")


def _check_unset(
    name: str,
    spellings: frozenset[str],
    options: Collection[Collection[str]],
    groups: Sequence[tuple[str, tuple[str, ...]]],
    every_round: frozenset[str],
) -> None:
    """Refuse an unset pin of ``name`` the launcher would break on every round, or a name no option of the framework
    lists that begins a flag the base sets, which is an abbreviation of that flag more likely than another flag."""
    if spellings & every_round:
        raise PinRefused(
            f"{name} is passed on every round, so it cannot be pinned unset; pin it at a value the base launch gives"
        )
    if any(name in {canonical_flag_name(spelling) for spelling in spelled} for spelled in options):
        return
    for flag, _ in groups:
        key = canonical_flag_name(flag)
        if key != name and key.startswith(name):
            raise PinRefused(f"{name} abbreviates --{key}, which the base launch sets; name the whole flag")


def freeze_server_pins(toolbox: Path, base: BaseLaunch, names: Sequence[str]) -> ServerPins:
    """Freeze the pins of ``names`` on ``base`` in ``toolbox`` unless it froze them: a resumed session keeps the pins it
    froze, and is refused for another set. Returns them; raises :class:`PeersUnavailable` when they cannot be held or
    differ from the frozen ones."""
    try:
        pins = pins_from_base(names, base)
        frozen = read_server_pins(toolbox)
    except (PinRefused, OSError, ValueError) as exc:
        raise PeersUnavailable(f"the session's server pins cannot be set: {exc}") from exc
    if frozen == pins:
        return pins
    if frozen:
        raise PeersUnavailable(
            f"the session froze the server pins {frozen.to_document()} and is asked for {pins.to_document()}"
        )
    write_server_pins(toolbox, pins)
    return pins


__all__ = ["PinRefused", "freeze_server_pins", "pin_names", "pins_from_base"]
