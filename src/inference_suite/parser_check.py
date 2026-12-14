# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Hold a composed launch to the installed framework's own argument parser (D7).

The parser runs in the serving interpreter with the launch environment, after every patch on that path has taken
effect, so a flag a patch adds is known. A flag the parser still does not have is refused, never dropped, and the
refusal names the layer that set it: a candidate's flag costs the candidate, a base or user flag stops the line.

The parser resolves an unambiguous prefix of an option to that option, and everything that reads a launch by its
flags knows an option by its whole name only. So a flag the parser takes by a prefix is refused as well, naming the
option it stands for, unless the framework publishes its launches with that prefix. A flag pinned unset is in no
launch, so it is held to the options of a parser that accepted the launch: one the server has no option for is refused
(``pinned_arg_changed``), since the pin holds nothing.

A native server has no parser this interpreter can run, so its launch is held to the flags its own ``--help`` lists
instead; a flag the help marks removed is refused with the help's word on what replaced it.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import cast

from inference_suite.contracts.launch import Launch, LaunchArg, LayerSource
from inference_suite.contracts.report import FailedStep
from inference_suite.framework_probe import native_help, run_probe
from inference_suite.frameworks import Framework, NativeCli, framework_facts

_DETAIL_CHARS = 600
#: A ``--help`` entry opens at column 0 with its spellings, comma-separated: ``-kvu,  --kv-unified, -no-kvu, ...``.
_HELP_SPELLING = re.compile(r"(-{1,2}[A-Za-z0-9][\w.+-]*)(,\s*)?")
#: How llama.cpp's ``--help`` describes a flag it lists only to say it is gone.
_REMOVED = "the argument has been removed"

# ``parse_args``, not ``parse_known_args``: vLLM's FlexibleArgumentParser expands
# ``--<group>-config.<field> <value>`` into the group's JSON inside ``parse_args`` only, so the
# ``parse_known_args`` entry point reports every dotted flag as unrecognised. The leftover tokens are recovered
# from the intercepted ``unrecognized arguments`` message instead. Required-ness is cleared first: the argv under
# test is the tail after the entrypoint, not a whole invocation.
_PARSE_PROGRAM = (
    "import json, re, sys\n"
    "\n"
    "\n"
    "def _emit(status, message='', unknown=(), options=()):\n"
    "    answer = {'status': status, 'message': str(message)[-4000:], 'unknown': list(unknown)}\n"
    "    print(json.dumps({**answer, 'options': sorted(options)}))\n"
    "    raise SystemExit(0)\n"
    "\n"
    "\n"
    "class _Rejected(Exception):\n"
    "    pass\n"
    "\n"
    "\n"
    "def _reject(message, *_a, **_k):\n"
    "    raise _Rejected(str(message))\n"
    "\n"
    "\n"
    "argv = json.loads(sys.argv[1])\n"
    "parser = _build_parser()\n"
    "for action in getattr(parser, '_actions', ()):\n"
    "    action.required = False\n"
    "for group in getattr(parser, '_mutually_exclusive_groups', ()):\n"
    "    group.required = False\n"
    "parser.error = _reject\n"
    "parser.exit = _reject\n"
    "try:\n"
    "    parser.parse_args(argv)\n"
    "except _Rejected as exc:\n"
    "    leftover = re.search(r'unrecognized arguments:\\s*(.*)', str(exc), re.S)\n"
    "    _emit('invalid', exc, leftover.group(1).split() if leftover else ())\n"
    "_emit('ok', options=parser._option_string_actions)\n"
)

#: How argparse names the argument whose value it rejected: ``argument --tp/--tensor-parallel-size: ...``.
_REJECTED_ARGUMENT = re.compile(r"argument (-[^\s:]+):")


class ParserCheckError(RuntimeError):
    """The parser check could not reach a verdict: no parser for the framework, or an answer it cannot read."""


class ParseStatus(str, Enum):
    ACCEPTED = "ok"
    REJECTED = "invalid"


@dataclass(frozen=True)
class ParserProbe:
    """The program and arguments that run a framework's parser over one argv in the serving interpreter."""

    program: str
    args: tuple[str, ...]


@dataclass(frozen=True)
class ParserAnswer:
    """What the installed parser said about one argv.

    ``unknown_flags`` are the flags it does not have; ``rejected_option`` is every spelling of the one argument
    whose value it refused, empty when it named none. ``options`` is every option spelling of a parser that accepted.
    """

    status: ParseStatus
    detail: str
    unknown_flags: tuple[str, ...] = ()
    rejected_option: tuple[str, ...] = ()
    options: frozenset[str] = frozenset()


@dataclass(frozen=True)
class RefusedFlag:
    flag: str
    source: LayerSource


@dataclass(frozen=True)
class FlagRefusal:
    """Why the installed parser refused the launch, and the layers whose flags it refused.

    ``flags`` is empty when the parser refused the argv without naming a flag the launch carries.
    """

    flags: tuple[RefusedFlag, ...]
    detail: str
    step: FailedStep = FailedStep.FLAG_UNKNOWN

    @property
    def source(self) -> LayerSource | None:
        """The earliest layer among the refused flags; ``None`` when the parser named none."""
        order = list(LayerSource)
        return min((flag.source for flag in self.flags), key=order.index, default=None)


def parser_probe(framework: Framework, argv: Sequence[str]) -> ParserProbe | None:
    """The probe that runs ``framework``'s parser over ``argv``; ``None`` when the framework has no parser."""
    source = framework_facts(framework).parser_source
    if source is None:
        return None
    return ParserProbe(program=source + "\n" + _PARSE_PROGRAM, args=(json.dumps(list(argv)),))


def _flag_names(tokens: Sequence[object]) -> tuple[str, ...]:
    names: list[str] = []
    for token in tokens:
        text = str(token).strip()
        name = text.split("=", 1)[0]
        if text.startswith("-") and name not in names:
            names.append(name)
    return tuple(names)


def read_answer(answer: Mapping[str, object]) -> ParserAnswer:
    """The parser's verdict from the object the parse program printed."""
    status = str(answer.get("status", ""))
    message = str(answer.get("message", ""))
    detail = message.strip()[-_DETAIL_CHARS:]
    if status not in {item.value for item in ParseStatus}:
        raise ParserCheckError(detail or f"parser probe reported {status!r}")
    unknown = answer.get("unknown")
    rejected = _REJECTED_ARGUMENT.search(message)
    return ParserAnswer(
        status=ParseStatus(status),
        detail=detail,
        unknown_flags=_flag_names(unknown if isinstance(unknown, list) else ()),
        rejected_option=tuple(rejected.group(1).split("/")) if rejected else (),
        options=frozenset(cast("list[str]", answer["options"])),
    )


def _carrier(launch: Launch, flag: str) -> LaunchArg:
    for arg in launch.args:
        if flag in _flag_names(arg.tokens()):
            return arg
    raise ParserCheckError(f"the parser refused {flag}, which the launch does not carry")


def _refused_flags(launch: Launch, answer: ParserAnswer) -> tuple[RefusedFlag, ...]:
    if answer.unknown_flags:
        return tuple(RefusedFlag(flag, _carrier(launch, flag).source) for flag in answer.unknown_flags)
    return tuple(RefusedFlag(arg.flag, arg.source) for arg in launch.args if arg.flag in answer.rejected_option)


def _abbreviation_refusal(launch: Launch, options: frozenset[str], published: Sequence[str]) -> FlagRefusal | None:
    """The refusal of every flag of ``launch`` an accepting parser took by a prefix of one of its ``options``, other
    than the ``published`` prefixes; ``None`` when it took each flag whole."""
    refused: list[RefusedFlag] = []
    reasons: list[str] = []
    for arg in launch.args:
        # vLLM reads ``--a_b`` as ``--a-b`` and ``--group.field`` as a field of ``--group``.
        name = arg.flag.partition(".")[0]
        spellings = (name, name.replace("_", "-"))
        if name in published or not options.isdisjoint(spellings):
            continue
        stands_for = sorted(option for option in options if option.startswith(spellings))
        if stands_for:
            refused.append(RefusedFlag(arg.flag, arg.source))
            reasons.append(f"{arg.flag} abbreviates {' or '.join(stands_for)}: spell the option in full")
    return FlagRefusal(flags=tuple(refused), detail="; ".join(reasons)) if refused else None


@dataclass(frozen=True)
class NativeFlags:
    """The flags a native server's ``--help`` lists: those it takes, and those it lists as removed with its note."""

    accepted: frozenset[str]
    removed: Mapping[str, str]


@dataclass(frozen=True)
class HelpOption:
    """One entry of a native server's ``--help``: every spelling it lists for the option, and what it says about it
    on one line (the value placeholder first, when the option takes one). ``removed`` entries are listed only to say
    the option is gone."""

    spellings: tuple[str, ...]
    help: str
    removed: bool


def help_options(text: str, *, prefix: str = "") -> tuple[HelpOption, ...]:
    """The entries of the ``--help`` ``text`` of a native server, in the order it prints them; ``prefix`` is what a
    line may carry ahead of the spellings of the option it opens."""
    entries: list[tuple[list[str], list[str]]] = []
    for line in text.splitlines():
        if line[:1].isspace() and entries:
            entries[-1][1].append(line)
            continue
        spellings: list[str] = []
        rest = line.removeprefix(prefix) if prefix else line
        while (found := _HELP_SPELLING.match(rest)) is not None:
            spellings.append(found[1])
            rest = rest[found.end() :]
            if found[2] is None:
                break
        if spellings:
            entries.append((spellings, [rest]))
    options: list[HelpOption] = []
    for spellings, lines in entries:
        described = " ".join(" ".join(lines).split())
        options.append(HelpOption(tuple(spellings), described, removed=_REMOVED in described))
    return tuple(options)


def _read_native_help(text: str, cli: NativeCli) -> NativeFlags:
    """The flags the help ``text`` of a native server lists, read as its ``cli`` prints them."""
    accepted: set[str] = set()
    removed: dict[str, str] = {}
    for option in help_options(text, prefix=cli.help_prefix):
        if option.removed:
            note = option.help[option.help.index(_REMOVED) :]
            removed.update((spelling, note) for spelling in option.spellings)
        else:
            accepted.update(option.spellings)
    return NativeFlags(frozenset(accepted), removed)


def _unknown_unset(unset: Sequence[str], options: frozenset[str], server: str) -> FlagRefusal | None:
    """The refusal of every flag of ``unset``, the flags pinned unset, that names none of the server's ``options``:
    such a pin holds nothing, and its name is most likely a misspelling of the option it was meant to hold."""
    unknown = [flag for flag in unset if not options.intersection((flag, "--" + flag[2:].replace("-", "_")))]
    if not unknown:
        return None
    return FlagRefusal(
        flags=tuple(RefusedFlag(flag, LayerSource.BASE) for flag in unknown),
        detail="; ".join(f"{flag} is pinned unset, but {server} takes no such option" for flag in unknown),
        step=FailedStep.PINNED_ARG_CHANGED,
    )


def _native_refusal(launch: Launch, flags: NativeFlags, program: str) -> FlagRefusal | None:
    refused = [arg for arg in launch.args if arg.flag not in flags.accepted]
    if not refused:
        return None
    reasons = [
        f"{arg.flag} was removed ({flags.removed[arg.flag]})"
        if arg.flag in flags.removed
        else f"{program} --help lists no {arg.flag}"
        for arg in refused
    ]
    return FlagRefusal(flags=tuple(RefusedFlag(arg.flag, arg.source) for arg in refused), detail="; ".join(reasons))


def check(
    launch: Launch, python: str, env: Mapping[str, str], *, cwd: Path, unset: Sequence[str] = ()
) -> FlagRefusal | None:
    """Run the installed parser over ``launch``'s server flags in ``python`` with ``env``, started in ``cwd``; ``None``
    when it takes each flag as a whole option and has an option of each flag of ``unset``, the long flags pinned
    unset, which the launch does not carry. A native server's flags are held to its ``--help`` instead, whatever
    ``python`` is.

    Raises:
        ParserCheckError: The framework has no parser, or the parser's answer cannot be read.
        FrameworkProbeError: The serving interpreter could not run the parser, or the native server is not on the
            launch ``PATH`` or cannot print its ``--help``.
    """
    framework = launch.framework.name
    facts = framework_facts(framework)
    command = facts.server_command
    if command is not None and command.cli is not None:
        program = command.entrypoint[0]
        flags = _read_native_help(native_help(program, env, cwd=cwd, option=command.cli.help_option), command.cli)
        return _native_refusal(launch, flags, program) or _unknown_unset(unset, flags.accepted, program)
    probe = parser_probe(framework, [token for arg in launch.args for token in arg.tokens()])
    if probe is None:
        raise ParserCheckError(f"{framework.value} has no server parser to hold the launch to")
    answer = read_answer(run_probe(python, probe.program, probe.args, env, cwd=cwd))
    if answer.status is ParseStatus.REJECTED:
        return FlagRefusal(flags=_refused_flags(launch, answer), detail=answer.detail)
    abbreviated = _abbreviation_refusal(launch, answer.options, facts.published_prefixes)
    return abbreviated or _unknown_unset(unset, answer.options, f"the installed {framework.value} server")


__all__ = [
    "FlagRefusal",
    "HelpOption",
    "NativeFlags",
    "ParseStatus",
    "ParserAnswer",
    "ParserCheckError",
    "ParserProbe",
    "RefusedFlag",
    "check",
    "help_options",
    "parser_probe",
    "read_answer",
]
