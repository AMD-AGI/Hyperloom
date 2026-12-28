# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What an autonomous branch submits for each change its agent keeps.

The agent edits a workspace of its own, a checkout of the session's source base at the root, and keeps the server
arguments and environment it runs with in a file the manifest names. A keep is read as a :class:`KeptChange`: the
workspace's patch against the root and the agent's whole config, both cumulative. :func:`import_delta` turns it into the
delta against the branch head, which holds only what MB committed. Its source goes in as one more patch on the head's
for each component it changes, the increment from the state the head's imports make to the keep's, so a commit carries
only its own change to a merge; a keep the gate rejected is not on the head and comes back inside the next increment. A
kernel table the agent loads from files of its own goes in as a kernel artifact, the text the files held at the keep: an
aiter variable's value may list the image's default tables before them, which the artifact's rows are read over at a
test as they were in the agent's run, so it carries only the agent's rows. Rows the agent added in place to the image's
aiter tables of a variable the launch it was served leaves unset go in the same way (:func:`with_image_tables`). Any
other variable naming a file of the agent's own is left out, as no recipe carries that file (:func:`with_own_files`).

An agent run as a component writes each keep whole instead, as a snapshot directory (:func:`read_snapshot`, the layout
of component mode): ``keep.json`` names the keep before it and the commits it was made on and made, its
``change.patch`` takes the one to the other, ``config.json`` is its whole launch, of which only what differs from the
launch it was started with goes in, and ``tables/<VAR>/`` the kernel table each variable loads, with the digest
``keep.json`` lists (a table too large to copy is listed with no file); for an aiter value that lists several files,
each of them, of which the image's default tables, MB's private copies of them included, carry no rows. Its source is
the chain of its patches from the root, so a snapshot made on a commit that no snapshot of the chain made, or on a
root other than the one MB gave, is refused; one made on the root after another, its ``notes`` saying the earlier commit
is gone, starts the chain again with ``served.patch``, its whole tree against the root. What the agent's tree links to
outside itself (``outside.json``) is not read: AITER builds a JIT module it lacks at its first call.

Some framework settings cannot run together, which an agent need not know: a keep that sets a variable of
:func:`~hyperloom.frameworks.traits.flag_conflicts` is read with each server flag the variable needs off
removed, each named in :attr:`KeptChange.disabled`, so the gate's server does not inherit it from the head's launch and
fail.

A flag of the launch the framework resolves (an AgentX recipe's, which the start commit's own arguments add to)
that a keep runs without, or that a variable of it needs off, is read into :attr:`KeptChange.removed`: the recipe's
own arguments cannot drop it, so the import removes it from the resolved launch (``LaunchConfig.remove_args``). A
variable of that launch a keep runs without is still served, since a recipe unsets none of it, as is a short flag,
which no recipe removes; each is named in :attr:`KeptChange.still_served`. A flag is matched by the option it names,
the framework's aliases read as one, and compared by its values however written.
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath

from hyperloom.common.outside_facts import TUNABLEOP_TABLE_ENV
from hyperloom.launch.server_args import server_arg_groups
from hyperloom.contracts.recipe import (
    ComponentChange,
    ConfigDelta,
    KernelArtifact,
    LaunchConfig,
    PatchRef,
    Recipe,
    RecipeDelta,
)
from hyperloom.measure.framework.rows import DEFAULT_TABLE_PLACEHOLDER
from hyperloom.measure.framework.table_modules import default_tables
from hyperloom.measure.framework.tables import AITER_VARIABLE_PREFIX, read_variables
from hyperloom.measure.surface import measurement_envs
from hyperloom.frameworks.traits import flag_conflicts, image_aiter_configs
from hyperloom.specialist.agent_manifest import ConfigSource, read_field
from hyperloom.specialist.component_agent import ResolvedLaunch, eval_envs
from hyperloom.specialist.worktree import BranchWorktree, Upstream
from hyperloom_common.credential_names import LENT_CREDENTIAL_ENV_NAMES
from inference_suite.argv import canonical_flag_name, is_flag
from inference_suite.frameworks import framework_facts, framework_named
from hyperloom.measure.framework.base import image_configs

#: Stores a component's patch text and returns its reference, as ``ExperimentRepo.store_patch`` does.
PatchStore = Callable[[str, str], Awaitable[PatchRef]]
#: Keeps the kernel table text a variable loads and returns its artifact, rows read over the image's default table when
#: the flag is set.
TableStore = Callable[[str, str, bool], Awaitable[KernelArtifact]]
#: The patch the given patches make, applied in order to the root.
Applied = Callable[[Sequence[str]], str]
#: The file of a component's outbox naming its newest snapshot, and the files of one snapshot.
LATEST_FILE = "LATEST"
KEEP_FILE = "keep.json"
CHANGE_FILE = "change.patch"
SERVED_FILE = "served.patch"
LAUNCH_FILE = "config.json"
TABLES_DIR = "tables"
_ENCODING = "utf-8"
#: The patch to the given component from the state the head's imported patches of it make, in order, to the state a
#: keep's cumulative patch makes, both over the root; empty when they are the same.
SourceIncrement = Callable[[str, tuple[PatchRef, ...], str], Awaitable[str]]
#: The component beside the framework whose changes an agent's keep carries too.
AITER = "aiter"
#: The values that leave a variable off.
OFF_VALUES = frozenset({"", "0", "false", "False", "FALSE", "off", "no"})


def _image_tables() -> tuple[PurePosixPath, ...]:
    """Where the image keeps aiter's default tables: the installed aiter's (a vLLM image's site-packages) and those a
    framework's images keep elsewhere, any of which a keep's aiter variable may name."""

    installed = PurePosixPath(image_configs().as_posix())
    return tuple(dict.fromkeys((installed, *image_aiter_configs())))


@dataclass(frozen=True)
class KeepStores:
    """Where an import keeps what a keep carries, its patches and its kernel tables, and how it reads the keep's
    source as an increment over the head's imports."""

    patch: PatchStore
    table: TableStore
    increment: SourceIncrement


class KeptChangeError(ValueError):
    """A keep whose config the manifest's config source cannot read."""


@dataclass(frozen=True)
class Retraction:
    """What a component agent's keep says it undoes (``retracts`` of its ``keep.json``): the change of its own
    ``iteration``, kept as its keep ``keep``, which its finding ``finding`` found invalid; ``made_on``, the keep it was
    made on (0 for none); ``beyond``, what it changes from that keep besides undoing keep ``keep``, empty when it
    changes nothing else."""

    iteration: int
    keep: int
    finding: str
    made_on: int = 0
    beyond: str = ""

    def __str__(self) -> str:
        return f"the agent's iteration {self.iteration} (its keep {self.keep}), found invalid by {self.finding}"


@dataclass(frozen=True)
class KeptChange:
    """The agent's state at its ``seq``-th keep: ``source_patch`` against the root and the whole ``server_args`` and
    ``envs`` it runs with; ``summary`` is the agent's own words for it; ``tables``, the text at the keep of the kernel
    table files of its own a variable of ``envs`` lists, one table by the variable's value; ``uncopied``, the variables
    whose table the agent did not copy into its snapshot, which then load what the variable names; ``dropped``, the
    variables the agent runs with that the measurement sets itself (workload, evaluation, request), left out of
    ``envs``; ``disabled``, each server flag removed from ``server_args`` because a variable of ``envs`` needs it off
    (:func:`flag_conflicts`), with that variable's setting; ``removed``, each flag of the launch the framework resolves
    that the agent runs without, or that ``disabled`` names, which ``server_args`` cannot drop; ``still_served``, each
    variable of that launch the agent runs without, which a recipe does not unset, and each short flag, which a recipe
    does not remove, with the value a test still serves it with; ``own_files``, each variable left out of ``envs``
    because it names a file of the agent's own directories that is no table of ``tables`` (:func:`with_own_files`),
    with its value; ``outside``, the files of its own change left out as outside the component (its scratch);
    ``retracts``, the earlier keep of the agent's this one undoes."""

    seq: int
    source_patch: str
    server_args: str
    envs: Mapping[str, str] = field(default_factory=dict)
    summary: str = ""
    tables: Mapping[str, str] = field(default_factory=dict)
    uncopied: tuple[str, ...] = ()
    dropped: Mapping[str, str] = field(default_factory=dict)
    disabled: Mapping[str, str] = field(default_factory=dict)
    removed: tuple[str, ...] = ()
    outside: tuple[str, ...] = ()
    retracts: Retraction | None = None
    still_served: Mapping[str, str] = field(default_factory=dict)
    own_files: Mapping[str, str] = field(default_factory=dict)

    @property
    def launch_warnings(self) -> tuple[str, ...]:
        """What of the launch the agent ran it with this keep is imported otherwise, each said as how it is imported:
        a flag of ``disabled`` without, a variable of ``still_served`` with and one of ``own_files`` without."""

        return (
            *(f"without {flag}, which was set: {setting} needs it off" for flag, setting in self.disabled.items()),
            *(
                f"with {name}{' ' if name.startswith('-') else '='}{value}, which the agent ran without: a recipe "
                "unsets no variable of the base launch, and removes no short flag"
                for name, value in self.still_served.items()
            ),
            *(
                f"without {name}={value}: it names a file in the agent's own directories, which a recipe does not carry"
                for name, value in self.own_files.items()
            ),
        )


def without_conflicts(kept: KeptChange, inherited: Collection[str] = ()) -> KeptChange:
    """``kept`` with each server flag a variable it sets needs off (:func:`flag_conflicts`) removed from its server
    arguments, flag and value, or added to ``removed`` when ``inherited``, the flags the launch the framework resolves
    gives it, has it; each named in ``disabled`` with the variable's setting. ``kept`` itself when it sets none against
    a flag it runs with."""

    groups = _flag_groups(kept.server_args)
    named = {name for name, _ in groups} | set(inherited)
    disabled = {
        flag: f"{variable}={kept.envs[variable]}"
        for variable, flags in flag_conflicts().items()
        if kept.envs.get(variable, "") not in OFF_VALUES
        for flag in flags
        if flag in named
    }
    if not disabled:
        return kept
    args = " ".join(word for name, words in groups if name not in disabled for word in words)
    removed = tuple(sorted({*kept.removed, *(flag for flag in disabled if flag in inherited)}))
    return replace(kept, server_args=args, removed=removed, disabled={**kept.disabled, **disabled})


def read_kept_change(
    started: KeptChange, state: object, source: ConfigSource, served: ResolvedLaunch, framework: str
) -> KeptChange:
    """``started``, a keep that runs the launch of its agent's start commit's recipe, running instead what the agent's
    config file, which ``source`` describes, parsed to ``state``, gives, as a recipe's launch, which the session's base
    is laid under.

    The agent was started with ``served``, that recipe's launch laid over the base (``AgentSpec.served_args`` and
    ``served_envs``), and what it runs as it was served goes in only as far as the recipe has it already: none of the
    base's arguments or environment is added to the recipe. A config of only what the agent accepted on top of
    ``served`` (``source.adds``) is laid over ``started``'s launch. A whole config is what it changes from ``served``
    laid over ``started``'s launch: a flag of ``served`` beyond the recipe's that the agent runs without, or that a
    variable of it needs off, is removed (:attr:`KeptChange.removed`), and a variable of the base it runs without stays,
    since a recipe unsets none of the base's. Of a ``state`` that does not match ``source.where`` only the variables
    that load a kernel table are read, laid over ``started``'s launch: the rest of it is no launch, but a table only
    adds rows. A variable ``source.unparsed`` lists the agent could not split runs as it was served."""

    tables_only = any(
        (state.get(key) if isinstance(state, Mapping) else None) != value for key, value in source.where.items()
    )
    try:
        args, envs = read_field(state, source.server_args), read_field(state, source.envs)
    except (KeyError, IndexError, ValueError, TypeError) as exc:
        raise KeptChangeError(f"{source.path} holds no {exc}") from exc
    if not isinstance(args, str) or not isinstance(envs, (Mapping, str)):
        raise KeptChangeError(
            f"{source.path}: {source.server_args} is not a string or {source.envs} not an environment"
        )
    named = (
        _assignments(envs, source) if isinstance(envs, str) else {str(name): str(value) for name, value in envs.items()}
    )
    if tables_only:
        tables = {name: value for name, value in named.items() if _loads_table(name)}
        args, named = "", {name: value for name, value in tables.items() if value != served.server_env.get(name)}
    elif source.unparsed:
        named = {**_unparsed(state, source.unparsed, served.server_env), **named}
    since = ("", {}) if source.adds or tables_only else (served.server_flags, served.server_env)
    over = _over((started.server_args, started.envs), since, args, named, _Options.of(framework))
    named, dropped = _without_measurement(over.envs)
    kept = replace(
        started,
        server_args=over.args,
        envs=named,
        dropped=dropped,
        removed=over.removed,
        still_served=over.still_served,
    )
    return without_conflicts(kept, over.inherited)


def _unparsed(state: object, path: str, served: Mapping[str, str]) -> dict[str, str]:
    """The ``served`` value of each variable the words at ``path`` of ``state`` name; none when it lists none."""

    try:
        words = read_field(state, path)
    except KeyError:
        return {}
    names = {piece.partition("=")[0].strip() for word in words for piece in str(word).split(";")}
    return {name: served[name] for name in names & served.keys()}


def _assignments(words: str, source: ConfigSource) -> dict[str, str]:
    try:
        split = [word.partition("=") for word in shlex.split(words)]
    except ValueError as exc:
        raise KeptChangeError(f"{source.path}: {source.envs} is not NAME=VALUE words: {exc}") from exc
    if any(not name or not equals for name, equals, _ in split):
        raise KeptChangeError(f"{source.path}: {source.envs} is not NAME=VALUE words: {words!r}")
    return {name: value for name, _, value in split}


#: Server arguments and environment as an agent's config holds them, before they are a :class:`LaunchConfig`.
_Launch = tuple[str, Mapping[str, str]]


@dataclass(frozen=True)
class _Over:
    """A recipe's launch with what an agent's config changes of the launch it was started with (:func:`_over`):
    ``args`` and ``envs``, its own; ``removed``, the flags of the started launch beyond the recipe's that the config
    runs without, and ``inherited``, those it runs with; ``still_served``, its variables beyond the recipe's the config
    runs without, and its short flags, which no recipe removes, with their values."""

    args: str
    envs: dict[str, str]
    removed: tuple[str, ...] = ()
    inherited: tuple[str, ...] = ()
    still_served: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class _Options:
    """How a framework names its server options: ``long``, the canonical name of each spelling of an option its facts
    spell several ways (the TP, DP and EP sizes, ``-tp`` and ``--tensor-parallel-size``), as that of its long one."""

    long: Mapping[str, str] = field(default_factory=dict)

    @classmethod
    def of(cls, framework: str) -> _Options:
        """How ``framework`` names its options (:class:`~inference_suite.frameworks.FrameworkFacts`); a framework
        this install does not know spells each option one way."""

        named = framework_named(framework)
        if named is None:
            return cls()
        facts = framework_facts(named)
        options = (facts.data_parallel, facts.expert_parallel)
        long: dict[str, str] = {}
        for spellings in (facts.tensor_parallel, *(option.aliases for option in options if option is not None)):
            first = next((spelling for spelling in spellings if spelling.startswith("--")), None)
            if first is not None:
                long.update({canonical_flag_name(spelling): canonical_flag_name(first) for spelling in spellings})
        return cls(long)

    def name(self, flag: str) -> str:
        """The option ``flag`` names, by the canonical name of its long spelling."""
        name = canonical_flag_name(flag.partition("=")[0])
        return self.long.get(name, name)

    def groups(self, args: str) -> dict[str, list[str]]:
        """Each option ``args`` set, by :meth:`name`, as its words (:func:`server_arg_groups`: the last occurrence,
        quotes and JSON spacing normalized)."""
        return {self.name(tokens[0]): tokens for tokens in server_arg_groups(args).values()}

    def settings(self, args: str) -> dict[str, tuple[str, ...]]:
        """Each option ``args`` sets, by :meth:`name`, as the values it sets it to, ``--name=value`` read as ``--name
        value``."""

        settings = {}
        for name, tokens in self.groups(args).items():
            _, equals, value = tokens[0].partition("=")
            settings[name] = (value, *tokens[1:]) if equals else tuple(tokens[1:])
        return settings


def _over(own: _Launch, since: _Launch, args: str, envs: Mapping[str, str], options: _Options) -> _Over:
    """``own``, a recipe's launch, with what ``args`` and ``envs`` change of ``since``, the launch the agent was started
    with, which holds ``own``: each flag set otherwise set as ``args`` sets it, each flag of ``since`` they no longer
    have dropped from ``own``, each variable set otherwise set and each of ``since`` they no longer have unset from
    ``own``. A flag is matched by the option it names (:class:`_Options`) and compared by its values however they are
    written (one ``--name=value`` word or two, a JSON value quoted or spaced), and goes in as :func:`server_arg_groups`
    normalizes it. A flag of ``since`` beyond ``own`` they no longer have is removed, as ``since`` spells it, or, a
    short spelling no recipe removes (``LaunchConfig.remove_args``), still served."""

    flags = _flags_over(own[0], since[0], args, options)
    unset = since[1].keys() - envs.keys()
    named = {name: value for name, value in own[1].items() if name not in unset}
    named.update({name: value for name, value in envs.items() if since[1].get(name) != value})
    still = {name: since[1][name] for name in sorted(unset - own[1].keys())}
    return replace(flags, envs=named, still_served={**still, **flags.still_served})


def _flags_over(own: str, since: str, args: str, options: _Options) -> _Over:
    """The arguments of :func:`_over`, its removed and inherited flags, and the short flags it still serves."""

    now, before = options.settings(args), options.settings(since)
    changed = {name for name, values in now.items() if before.get(name) != values}
    gone = changed | (before.keys() - now.keys())
    kept = [words for name, words in _flag_groups(own) if options.name(name) not in gone]
    added = [tokens for name, tokens in options.groups(args).items() if name in changed]
    mine = {options.name(name) for name, _ in _flag_groups(own)}
    beyond = {name: tokens for name, tokens in options.groups(since).items() if name not in mine}
    dropped = [tokens for name, tokens in beyond.items() if name not in now]
    return _Over(
        " ".join(word for words in [*kept, *added] for word in words),
        {},
        removed=tuple(sorted(_spelling(tokens) for tokens in dropped if tokens[0].startswith("--"))),
        inherited=tuple(sorted(_spelling(tokens) for name, tokens in beyond.items() if name in now)),
        still_served={_spelling(tokens): " ".join(tokens[1:]) for tokens in dropped if not tokens[0].startswith("--")},
    )


def _spelling(tokens: Sequence[str]) -> str:
    return tokens[0].partition("=")[0]


def _by_flag(args: str) -> dict[str, list[list[str]]]:
    groups: dict[str, list[list[str]]] = {}
    for name, words in _flag_groups(args):
        groups.setdefault(name, []).append(words)
    return groups


def _without_measurement(envs: Mapping[str, str]) -> tuple[dict[str, str], dict[str, str]]:
    """``envs`` without the variables the measurement sets itself, which a test refuses in its launch, and the
    evaluation settings of a component agent (:func:`~.component_agent.eval_envs`), which MB gives it; and those.

    A credential a launch lends (:data:`~hyperloom_common.credential_names.LENT_CREDENTIAL_ENV_NAMES`) is in neither:
    it is the host's, no keep carries it into a recipe, and nothing that is written down names its value."""

    owned = {*measurement_envs(envs), *(name for name in envs if name in eval_envs())} - LENT_CREDENTIAL_ENV_NAMES
    kept = {name: value for name, value in envs.items() if name not in owned and name not in LENT_CREDENTIAL_ENV_NAMES}
    return kept, {name: envs[name] for name in owned}


def _flag_groups(args: str) -> list[tuple[str, list[str]]]:
    """``args`` as each flag with the words up to the next, words before the first flag as one group of no name."""

    groups: list[tuple[str, list[str]]] = []
    for word in args.split():
        if is_flag(word):
            groups.append((word.split("=", 1)[0], [word]))
        elif groups:
            groups[-1][1].append(word)
        else:
            groups.append(("", [word]))
    return groups


def read_json(path: Path) -> object:
    """The JSON ``path`` holds; raise :class:`KeptChangeError` when it cannot be read."""
    try:
        return json.loads(path.read_text(encoding=_ENCODING))
    except (OSError, ValueError, RecursionError) as error:
        raise KeptChangeError(f"{path.name} cannot be read: {error}") from error


def latest_snapshot(outbox: Path) -> int | None:
    """The keep the ``LATEST`` file of ``outbox`` names, ``None`` before the first; raise ``OSError`` when it cannot be
    read and ``ValueError`` when it names no keep."""

    try:
        named = (outbox / LATEST_FILE).read_text(encoding=_ENCODING)
    except FileNotFoundError:
        return None
    return int(named.strip())


@dataclass(frozen=True)
class _Snapshot:
    """One snapshot's ``keep.json``; ``rebased`` when its change is against the root, though a keep came before it."""

    number: int
    previous: int | None
    parent: str
    commit: str
    summary: str
    tables: Mapping[str, object]
    rebased: bool
    retracts: object


@dataclass(frozen=True)
class ComponentStart:
    """What MB started a component agent with: ``launch``, the start commit's; ``config``, the config MB wrote, which
    also carries what the agent's own harness reads; ``copies``, MB's private copies of the image's default tables the
    agent's aiter variables list, which read as those tables; ``framework``, the one the agent serves."""

    launch: LaunchConfig
    config: Mapping[str, object]
    copies: Collection[str]
    framework: str


def read_snapshot(outbox: Path, number: int, root: str, applied: Applied, start: ComponentStart) -> KeptChange:
    """The keep ``number`` of the snapshots in ``outbox``: its source is what the patches of the chain of snapshots it
    was made on make of ``root`` (``applied``), its kernel tables its own, and its launch ``start.launch`` with what
    the snapshot's launch changes from the one ``start.config`` starts the agent with (from ``start.launch`` when that
    config names none).

    Raises :class:`KeptChangeError` for a snapshot that cannot be read, or whose chain does not reach ``root``.
    """

    chain = _chain(outbox, number, root)
    patches = [_patch(outbox / _directory(link.number), _patch_file(link)) for link in chain]
    directory = outbox / _directory(number)
    launch = _component_launch(read_json(directory / LAUNCH_FILE))
    if launch is None:
        raise KeptChangeError(f"{_directory(number)}/{LAUNCH_FILE} holds no server_flags string or server_env object")
    named, dropped = _without_measurement(launch[1])
    base = start.launch
    since_args, since_envs = _component_launch(start.config) or (base.server_args, base.envs)
    since = since_args, _without_measurement(since_envs)[0]
    over = _over((base.server_args, base.envs), since, launch[0], named, _Options.of(start.framework))
    tables, uncopied = _snapshot_tables(directory / TABLES_DIR, chain[-1].tables, over.envs, start.copies)
    newest = chain[-1]
    retraction = _retraction(newest, outbox, root, applied, start)
    kept = KeptChange(
        number, applied(patches), over.args, over.envs, newest.summary, tables, uncopied, dropped, retracts=retraction
    )
    return without_conflicts(replace(kept, removed=over.removed, still_served=over.still_served), over.inherited)


def _component_launch(config: object) -> _Launch | None:
    """The ``server_flags`` and ``server_env`` of a component agent's config, ``None`` when it holds no such pair."""

    args = config.get("server_flags") if isinstance(config, Mapping) else None
    envs = config.get("server_env") if isinstance(config, Mapping) else None
    if not isinstance(args, str) or not isinstance(envs, Mapping):
        return None
    return args, {str(name): str(value) for name, value in envs.items()}


def _chain(outbox: Path, number: int, root: str) -> list[_Snapshot]:
    """The snapshots from the first, or the last one made on ``root``, to ``number``, each made on the commit the one
    its ``previous`` names made."""

    chain = [_snapshot(outbox, number, root)]
    while (later := chain[-1]).previous is not None and not later.rebased:
        if later.previous >= later.number:
            raise KeptChangeError(f"{_refused(later)} it names {later.previous} as the keep before it")
        try:
            earlier = _snapshot(outbox, later.previous, root)
        except KeptChangeError as error:
            raise KeptChangeError(f"{_refused(later)} the snapshot it was made on is unread: {error}") from error
        if later.parent != earlier.commit:
            made = f"{_directory(earlier.number)}'s commit {earlier.commit}"
            raise KeptChangeError(f"{_refused(later)} it was made on {later.parent}, not on {made}")
        chain.append(earlier)
    if chain[-1].parent != root:
        raise KeptChangeError(f"{_refused(chain[-1])} it was made on {chain[-1].parent}, not on the root {root}")
    return chain[::-1]


def _snapshot(outbox: Path, number: int, root: str) -> _Snapshot:
    keep = read_json(outbox / _directory(number) / KEEP_FILE)
    if not isinstance(keep, Mapping):
        raise KeptChangeError(f"{_directory(number)}/{KEEP_FILE} is no object")
    previous, parent, commit, tables = keep.get("previous"), keep.get("parent"), keep.get("commit"), keep.get("tables")
    if keep.get("number") != number or not (previous is None or isinstance(previous, int)):
        raise KeptChangeError(f"{_directory(number)}/{KEEP_FILE} numbers it {keep.get('number')!r}, after {previous!r}")
    if not isinstance(parent, str) or not isinstance(commit, str):
        raise KeptChangeError(f"{_directory(number)}/{KEEP_FILE} names no parent and commit")
    if not isinstance(tables, Mapping):
        raise KeptChangeError(f"{_directory(number)}/{KEEP_FILE} lists no tables")
    # A keep is made on the root when the commit of the one before is gone from the agent's workspace; it says why.
    notes = keep.get("notes")
    rebased = previous is not None and parent == root and isinstance(notes, str) and bool(notes.strip())
    snapshot = _Snapshot(number, previous, parent, commit, _said(keep), tables, rebased, keep.get("retracts"))
    if keep.get("root") != root:
        raise KeptChangeError(f"{_refused(snapshot)} it was made against the root {keep.get('root')}, not {root}")
    return snapshot


def _retraction(
    newest: _Snapshot, outbox: Path, root: str, applied: Applied, start: ComponentStart
) -> Retraction | None:
    """What ``newest`` says it retracts; raise :class:`KeptChangeError` when it names no iteration, keep and finding."""

    retracts = newest.retracts
    if retracts is None:
        return None
    fields = retracts if isinstance(retracts, Mapping) else {}
    iteration, kept, finding = _number(fields.get("iteration")), _number(fields.get("keep")), fields.get("finding")
    if iteration is None or kept is None or not (isinstance(finding, str) and finding):
        directory = _directory(newest.number)
        raise KeptChangeError(f"{directory}/{KEEP_FILE} retracts {retracts!r}, not an iteration, keep and finding")
    try:
        beyond = _beyond(newest, kept, _Reader(outbox, root, applied, start))
    except KeptChangeError as error:
        beyond = f"the keeps it is checked against cannot be read: {error}"
    return Retraction(iteration, kept, finding, newest.previous or 0, beyond)


@dataclass(frozen=True)
class _Reader:
    """How a snapshot's whole state is read: its outbox, the root its chain reaches, how patches apply to the root and
    what the agent was started with, which is the state before its first keep."""

    outbox: Path
    root: str
    applied: Applied
    start: ComponentStart

    def state(self, number: int | None) -> _State:
        if number is None:
            args, envs = _component_launch(self.start.config) or (self.start.launch.server_args, self.start.launch.envs)
            return _State({}, _by_flag(args), dict(envs), {})
        chain = _chain(self.outbox, number, self.root)
        patches = [_patch(self.outbox / _directory(link.number), _patch_file(link)) for link in chain]
        launch = _component_launch(read_json(self.outbox / _directory(number) / LAUNCH_FILE))
        if launch is None:
            raise KeptChangeError(
                f"{_directory(number)}/{LAUNCH_FILE} holds no server_flags string or server_env object"
            )
        source = _file_sections(self.applied(patches))
        return _State(source, _by_flag(launch[0]), dict(launch[1]), dict(chain[-1].tables))


@dataclass(frozen=True)
class _State:
    """A snapshot's whole state, entry by entry: its source file by file (each file's diff from the root), its server
    flags flag by flag, its launch variables and the kernel tables it lists."""

    files: Mapping[str, object]
    flags: Mapping[str, object]
    envs: Mapping[str, object]
    tables: Mapping[str, object]


def _beyond(newest: _Snapshot, named: int, reader: _Reader) -> str:
    """Every entry (file, server flag, launch variable, kernel table) in which ``newest`` differs from the keep it was
    made on with keep ``named``'s changes undone: each entry keep ``named`` changed as it was before that keep, every
    other entry as the keep it was made on has it; and every entry keep ``named`` changed that a later keep changed
    again, whose undo would erase that later change too. Empty when ``newest`` undoes keep ``named`` and nothing else."""

    if newest.previous is None or newest.rebased or not 0 < named <= newest.previous:
        return f"it was not made on a keep after keep {named}"
    if named not in {link.number for link in _chain(reader.outbox, newest.previous, reader.root)}:
        return f"keep {named} is not among the keeps it was made on"
    before = reader.state(_snapshot(reader.outbox, named, reader.root).previous)
    retracted, made_on, after = reader.state(named), reader.state(newest.previous), reader.state(newest.number)
    differs: list[str] = []
    for kind in ("files", "flags", "envs", "tables"):
        old, new, made = getattr(before, kind), getattr(retracted, kind), getattr(made_on, kind)
        changed = {name for name in {*old, *new} if old.get(name) != new.get(name)}
        undone = {name: value for name, value in made.items() if name not in changed}
        undone.update({name: old[name] for name in changed if name in old})
        got = getattr(after, kind)
        changed_again = {name for name in changed if made.get(name) != new.get(name)}
        differs += sorted(changed_again | {name for name in {*got, *undone} if got.get(name) != undone.get(name)})
    return ", ".join(differs)


def _patch_file(snapshot: _Snapshot) -> str:
    return SERVED_FILE if snapshot.rebased else CHANGE_FILE


def _file_sections(patch: str) -> dict[str, str]:
    """``patch`` file by file, by the path it gives the file."""
    sections = patch.split("diff --git a/")[1:]
    return {section.split("\n", 1)[0].split(" b/", 1)[-1]: section for section in sections}


def _number(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _said(keep: Mapping[str, object]) -> str:
    """The agent's own words for a keep: its change, else its intent."""
    return next((said for said in (keep.get("change"), keep.get("intent")) if isinstance(said, str) and said), "")


def _patch(directory: Path, name: str) -> str:
    # No newline translation: a lone CR in an added file (a progress bar in a log) would otherwise split its line.
    try:
        with (directory / name).open(encoding=_ENCODING, newline="") as text:
            return text.read()
    except (OSError, UnicodeDecodeError) as error:
        raise KeptChangeError(f"{directory.name}/{name} cannot be read: {error}") from error


def _snapshot_tables(
    tables: Path, listed: Mapping[str, object], envs: Mapping[str, str], copies: Collection[str]
) -> tuple[dict[str, str], tuple[str, ...]]:
    """The kernel tables of ``envs`` (:func:`_kernel_tables`) the snapshot copied to ``tables``, each file checked
    against the digest ``listed`` gives it; and the variables listed with a file not copied. An entry lists one file,
    or under ``files`` each file of a value that lists several, the image's default tables and ``copies`` among them,
    which carry no rows."""

    def copied(name: str, value: str) -> list[str] | None:
        entry = listed.get(name)
        if not isinstance(entry, Mapping) or _uncopied(entry, name, value, copies):
            return None
        if "files" not in entry:
            return [_copied_text(tables / name, name, entry)]
        return _copied_parts(tables / name, name, value, entry["files"], copies)

    uncopied = tuple(
        name
        for name, value in envs.items()
        if _loads_table(name)
        and isinstance(entry := listed.get(name), Mapping)
        and _uncopied(entry, name, value, copies)
    )
    return _kernel_tables(envs, copied), uncopied


def _copied_parts(directory: Path, name: str, value: str, files: object, copies: Collection[str]) -> list[str]:
    """The texts of the copies ``files`` lists of the parts of ``value`` that carry rows, in its order; the image's
    tables are not read."""

    if not isinstance(files, list) or not all(
        isinstance(item, Mapping) and isinstance(item.get("path"), str) for item in files
    ):
        raise KeptChangeError(
            f"{KEEP_FILE} lists the files of the table {name} loads as no list of objects with a path"
        )
    by_path = {item.get("path"): item for item in files}
    texts = []
    for part in _own_parts(name, value, copies):
        if part not in by_path:
            raise KeptChangeError(f"{KEEP_FILE} lists no copy of {part}, which {name} loads")
        texts.append(_copied_text(directory, name, by_path[part]))
    return texts


def _uncopied(entry: Mapping[str, object], name: str, value: str, copies: Collection[str]) -> bool:
    """Whether the table entry of ``keep.json`` for ``name`` set to ``value`` lists a file that carries rows and was
    not copied."""

    files = entry.get("files")
    if not isinstance(files, list):
        return entry.get("file") is None
    return any(
        isinstance(item, Mapping) and item.get("file") is None and item.get("path") in _own_parts(name, value, copies)
        for item in files
    )


def _copied_text(directory: Path, name: str, entry: Mapping[str, object]) -> str:
    """The text of the copy under ``directory`` that ``entry`` names, checked against its sha256."""

    file, digest = entry.get("file"), entry.get("sha256")
    if not isinstance(file, str) or not isinstance(digest, str):
        raise KeptChangeError(f"{KEEP_FILE} lists the table {name} loads with no file name and sha256")
    try:
        data = (directory / PurePosixPath(file).name).read_bytes()
    except OSError as error:
        raise KeptChangeError(f"the table {name} loads cannot be read: {error}") from error
    if hashlib.sha256(data).hexdigest() != digest:
        raise KeptChangeError(f"the table {name} loads does not match its sha256 {digest}")
    try:
        return data.decode(_ENCODING)
    except UnicodeDecodeError as error:
        raise KeptChangeError(f"the table {name} loads is no text: {error}") from error


def _directory(number: int) -> str:
    return f"{number:04d}"


def _refused(snapshot: _Snapshot) -> str:
    return f"snapshot {_directory(snapshot.number)} is refused:"


def with_own_files(kept: KeptChange, owned: Sequence[Path]) -> KeptChange:
    """``kept`` as a recipe carries the agent's own files, those under ``owned``: with the text of the kernel tables
    each of its variables loads from them, read now, beside the tables it holds already, and without each other
    variable whose value names a path under them, which ``own_files`` names and an import leaves as the head has it.
    The agent may rewrite a file after the keep, and a test runs where none of them is: a table goes in as its text,
    and any other such variable would name a file that is not there. An aiter variable may list the image's default
    tables too, and several files of its own, which make one table.

    Raises :class:`KeptChangeError` for such a file that cannot be read, or files of one variable under other headers.
    """

    def read(name: str, value: str) -> list[str] | None:
        paths = _own_tables(name, value, owned)
        if paths is None:
            return None
        texts = []
        for path in paths:
            try:
                texts.append(path.read_text(encoding=_ENCODING))
            except (OSError, UnicodeDecodeError) as exc:
                raise KeptChangeError(f"the table {path} that {name} loads cannot be read: {exc}") from exc
        return texts

    tables = {**kept.tables, **_kernel_tables(kept.envs, read)}
    own = {
        name: value
        for name, value in kept.envs.items()
        if value not in tables and any(_under(Path(part), owned) for part in value.split(os.pathsep))
    }
    envs = {name: value for name, value in kept.envs.items() if name not in own}
    return replace(kept, envs=envs, tables=tables, own_files=own)


def with_image_tables(kept: KeptChange, configs: Path, worktree: BranchWorktree, served: Collection[str]) -> KeptChange:
    """``kept`` with each aiter variable that neither it nor the launch the agent was ``served`` sets loading, as a
    table of its own, the rows the agent added to the image's aiter tables at ``configs``: of the tables aiter reads for
    the variable then (its default and per-model tables), each that differs from the one ``worktree``'s source base
    laid out from the image gives the rows the laid-out one lacks. A variable either sets is left out, the base's and
    the start tables' included: the agent's servers read the table it names, never the image's. ``kept`` itself when
    the base laid out no aiter, as then nothing says what the image held. An agent whose servers import the image's
    aiter, as an SGLang image's do, tunes those tables in place, and its rows are nowhere else.

    Raises :class:`KeptChangeError` for such a table that cannot be read, or tables of one variable under other headers.
    """

    if not worktree.holds(AITER):
        return kept
    package = configs.parent
    unset = {
        name: {Path(path).relative_to(package).as_posix(): Path(path) for path in default_tables(package, variable)}
        for name, variable in read_variables(package / "jit" / "core.py").items()
        if name not in kept.envs and name not in served
    }
    before = worktree.laid_otherwise(AITER, package, [relative for files in unset.values() for relative in files])
    envs, tables = dict(kept.envs), dict(kept.tables)
    for name, files in unset.items():
        texts = [
            text for relative, path in files.items() if relative in before and (text := _added(path, before[relative]))
        ]
        if texts:
            value = str(next(iter(files.values())))
            envs[name], tables[value] = value, _joined(texts, name)
    return replace(kept, envs=envs, tables=tables)


def _added(path: Path, before: str) -> str:
    """The header and the rows of the table at ``path`` that its text ``before`` lacks; ``""`` when it has none."""

    try:
        lines = path.read_text(encoding=_ENCODING).splitlines()
    except (OSError, UnicodeDecodeError) as error:
        raise KeptChangeError(f"the image's aiter table {path} cannot be read: {error}") from error
    old = set(before.splitlines())
    rows = [line for line in lines[1:] if line.strip() and line not in old]
    return "".join(f"{line}\n" for line in (lines[0], *rows)) if rows else ""


def _kernel_tables(envs: Mapping[str, str], own_tables: Callable[[str, str], Sequence[str] | None]) -> dict[str, str]:
    """The kernel table of each variable of ``envs`` that loads one, by the variable's value: the rows of the texts of
    the agent's own tables ``own_tables`` gives for it, as one table. A variable it gives none for stays as the agent
    set it; the rest go in as artifacts (:func:`import_delta`), an aiter one as rows read over the image's default table
    in place of the default paths its value lists."""

    tables: dict[str, str] = {}
    for name, value in envs.items():
        texts = own_tables(name, value) if _loads_table(name) else None
        if texts:
            tables[value] = _joined(texts, name)
    return tables


def _own_tables(name: str, value: str, owned: Sequence[Path]) -> list[Path] | None:
    """The files under ``owned`` that ``value`` lists, ``None`` unless it lists one or more and, for an aiter variable,
    nothing else but the image's default tables."""

    paths = [Path(part) for part in _own_parts(name, value)]
    if not paths or not all(_owned(path, owned) for path in paths):
        return None
    return paths


def _own_parts(name: str, value: str, copies: Collection[str] = ()) -> list[str]:
    """The files ``value`` lists that carry rows of a table: for an aiter variable, which reads several as one table,
    those other than the image's default tables (:func:`_image_table`)."""

    if not _rows_only(name):
        return [value]
    return [part for part in value.split(os.pathsep) if part and not _image_table(part, copies)]


def _image_table(part: str, copies: Collection[str] = ()) -> bool:
    """Whether ``part`` of an aiter value is one of the image's default tables, ``copies`` being MB's private copies
    of them."""
    return (
        part in copies
        or part == DEFAULT_TABLE_PLACEHOLDER
        or any(PurePosixPath(os.path.normpath(part)).is_relative_to(root) for root in _image_tables())
    )


def _owned(path: Path, owned: Sequence[Path]) -> bool:
    return _under(path, owned) and path.is_file()


def _under(path: Path, owned: Sequence[Path]) -> bool:
    return path.is_absolute() and any(path.resolve().is_relative_to(root.resolve()) for root in owned)


def _joined(texts: Sequence[str], name: str) -> str:
    """One table of the rows of ``texts``, each row once; aiter refuses a shape two of the files set, as it would have
    in the agent's run."""

    header = {text.splitlines()[0] if text.strip() else "" for text in texts}
    if len(header) != 1:
        raise KeptChangeError(f"the tables {name} lists have other headers: {', '.join(sorted(header))}")
    rows = dict.fromkeys(line for text in texts for line in text.splitlines()[1:] if line.strip())
    return "".join(f"{line}\n" for line in (*header, *rows))


async def import_delta(
    kept: KeptChange, *, root: Recipe, head: Recipe, components: Sequence[str], stores: KeepStores
) -> RecipeDelta | None:
    """The delta that makes ``head`` the agent's state at ``kept`` on ``components``, each a change of its own;
    ``None`` when the head already is that state. Each table of :attr:`KeptChange.tables` goes in as the artifact ``stores`` keeps it
    as, which sets its variable, so the variable is not imported as well; an aiter variable's table is rows read over
    the image's default table."""

    artifacts = {
        name: await stores.table(name, kept.tables[value], _rows_only(name))
        for name, value in kept.envs.items()
        if value in kept.tables
    }
    changes = []
    for component in components:
        imported = tuple(ref for ref in _patches(head, component) if ref not in _patches(root, component))
        increment = await stores.increment(component, imported, kept.source_patch)
        change = await _source_change(increment, component, stores.patch)
        if change is not None:
            changes.append(change)
    envs = {name: value for name, value in kept.envs.items() if name not in artifacts}
    config = _config_change(head.launch, replace(kept, envs=envs))
    add, remove = _kernel_change(root.kernels, head.kernels, tuple(artifacts.values()))
    if not changes and config == ConfigDelta() and not add and not remove:
        return None
    return RecipeDelta(config=config, components=tuple(changes), add_kernels=add, remove_kernels=remove)


def added_at(delta: RecipeDelta, component: str, upstream: Upstream) -> RecipeDelta:
    """``delta`` with its change to ``component``, which the head does not have yet, added at ``upstream``, the
    repository and commit its installed package was built from, which the recipe needs before it takes a patch of it."""

    changes = tuple(
        replace(change, upstream_repo=upstream.repo, upstream_ref=upstream.commit)
        if change.component == component
        else change
        for change in delta.components
    )
    return replace(delta, components=changes)


def _patches(recipe: Recipe, component: str) -> tuple[PatchRef, ...]:
    return next((item.patches for item in recipe.components if item.component == component), ())


async def _source_change(increment: str, component: str, store: PatchStore) -> ComponentChange | None:
    if not increment:
        return None
    return ComponentChange(component, add_patches=(await store(component, increment),))


def _kernel_change(
    root: tuple[KernelArtifact, ...], head: tuple[KernelArtifact, ...], wanted: tuple[KernelArtifact, ...]
) -> tuple[tuple[KernelArtifact, ...], tuple[str, ...]]:
    imported = [artifact for artifact in head if artifact not in root]
    add = tuple(artifact for artifact in wanted if artifact not in head)
    return add, tuple(artifact.ref for artifact in imported if artifact not in wanted)


def _loads_table(name: str) -> bool:
    return _rows_only(name) or name == TUNABLEOP_TABLE_ENV


def _rows_only(name: str) -> bool:
    return name.startswith(AITER_VARIABLE_PREFIX)


def _config_change(launch: LaunchConfig, kept: KeptChange) -> ConfigDelta:
    """The change from the head's ``launch`` to ``kept``'s; each flag ``kept`` removes from the resolved launch that
    ``launch`` does not remove already is removed, which the head's launch then keeps (``LaunchConfig.remove_args``).
    A variable of ``kept.own_files`` is no change: the head keeps its value of it, if any."""

    replaced = kept.server_args != launch.server_args
    dropped = _flags(launch.server_args) - _flags(kept.server_args) if replaced else set()
    removed = set(kept.removed) - set(launch.remove_args)
    envs = {name: value for name, value in kept.envs.items() if launch.envs.get(name) != value}
    unset = tuple(sorted(name for name in launch.envs if name not in kept.envs and name not in kept.own_files))
    return ConfigDelta(
        server_args=kept.server_args if replaced else "",
        remove_args=tuple(sorted(dropped | removed)),
        envs=envs,
        unset_envs=unset,
    )


def _flags(args: str) -> set[str]:
    return {token.split("=", 1)[0] for token in args.split() if token.startswith("--")}


__all__ = [
    "AITER",
    "Applied",
    "CHANGE_FILE",
    "ComponentStart",
    "KEEP_FILE",
    "LATEST_FILE",
    "LAUNCH_FILE",
    "SERVED_FILE",
    "TABLES_DIR",
    "KeepStores",
    "KeptChange",
    "KeptChangeError",
    "PatchStore",
    "Retraction",
    "SourceIncrement",
    "TableStore",
    "added_at",
    "import_delta",
    "latest_snapshot",
    "read_json",
    "read_kept_change",
    "read_snapshot",
    "with_image_tables",
    "with_own_files",
    "without_conflicts",
]
