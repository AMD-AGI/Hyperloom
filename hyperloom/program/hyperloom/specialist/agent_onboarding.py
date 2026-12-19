# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Making an autonomous branch's agent ready to run: its preflight.

The agent's source is fetched once into the branch's directory. Each attempt then asks the onboarding model, which
reads that checkout, for the manifest (:mod:`agent_manifest`), writes the agent's config from it, runs its install
commands in the branch's sandbox and starts it. An attempt fails with one line that says which step failed and what
the step printed last, and the next attempt's prompt carries every earlier line, so the model corrects the manifest
instead of repeating it; it starts :data:`RETRY_SECONDS` after the failure. An attempt whose model call could not reach
the gateway or found it overloaded (:class:`GatewayDown`) is no attempt: the next one starts after a pause that doubles
up to :data:`GATEWAY_PAUSE_SECONDS`, for as long as :func:`gateway_wait` allows, and only a failure past that counts.
After :data:`ATTEMPTS` failures the preflight raises :class:`~hyperloom.specialist.runtime.PreflightFailed`
with every line, and at once after a model call refused for a reason the next attempt would meet again
(:class:`ModelRefused`).

An agent that writes a snapshot of each keep runs as a component of MB (:mod:`component_agent`): MB sets
that mode, its host, the absolute deadline and the commit its keeps are read against in its config itself
(:func:`component_config`), whatever the manifest says of them, and, when the session's root was profiled, the file in
its session that holds the root's op shares (:data:`PROFILE_FILE`). An agent an installed adapter recognises is not
onboarded by the model: its checkout says what it is, and the adapter writes its manifest and config from the spec,
which MB then sets as it sets any agent's in that mode. A config refused then, by the adapter's check or by the agent
as it starts, is the last attempt (:class:`ConfigRefused`): another would write the same config. A GEAK checkout is
onboarded by the model for its handoff and install only: how it is launched and how its keeps are read are MB's
(:mod:`geak_interface`).

The agent runs commands, not containers: a ``docker`` on its ``PATH`` (:data:`DOCKER_SHIM`) runs ``docker exec`` and
``docker cp`` in place, for an agent written to drive a container, and refuses everything else.

The agent's sandbox, this host and the next leg may be different accounts of one group, so what is made here for the
agent is the group's below shared storage: directories ``2775``, files ``664`` (``775`` when executable) and replaced
by rename, the shim among them, and git makes the checkout under umask ``002``; elsewhere the umask decides
(:func:`~hyperloom_common.shared_storage.child_umask`). Only the ``.git`` config, hooks and info of the checkout stay
this account's (:func:`~hyperloom.specialist.worktree.keep_git_files_own`). The checkout is then the
agent's to write, its ``.git`` included, so no git of this host obeys its config: no hook, fsmonitor, pager, external
diff or filter driver of it runs (:mod:`~hyperloom.repo.isolated_git`).
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import stat
import subprocess
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from time import monotonic
from typing import Protocol

from hyperloom.common.engine_location import EngineNotFound, agent_source
from hyperloom.sandbox.socket import SandboxError
from hyperloom_common.visible_devices import GPU_MASK_ENV_NAMES
from hyperloom_common.shared_storage import (
    child_umask,
    copy_shared_file,
    make_shared_dirs,
    parent_is_shared,
    shared_parent,
    write_shared_text,
)
from hyperloom.contracts.blackboard.records import OpShares
from hyperloom_common.git_safety import NO_LAZY_FETCH, NO_PROGRAMS
from hyperloom.repo.isolated_git import blank_driver_programs, leading_options, trusting
from hyperloom.specialist.agent_manifest import AgentManifest, ManifestError
from hyperloom.specialist.agent_spec import ROOT_PROFILE_SOURCE, AgentSpec
from hyperloom.specialist.component_agent import (
    BRANCH_RUN,
    EXIT_REFUSED,
    AgentCheckout,
    AgentRefused,
    ComponentRun,
    adapter_for,
    refused_reasons,
)
from hyperloom.specialist.geak_interface import geak_prompt, runs_geak_interface, with_geak_interface
from hyperloom.specialist.runtime import PreflightFailed
from hyperloom.specialist.worktree import keep_git_files_own

ATTEMPTS = 3
#: How long the next attempt waits after a failed one, and the first pause after one that met the gateway down.
RETRY_SECONDS = 60.0
#: The longest pause between attempts that met the gateway down.
GATEWAY_PAUSE_SECONDS = 600.0
#: The longest a preflight waits for the gateway: past an outage of an hour and a half.
GATEWAY_WAIT_SECONDS = 7200.0
#: How long a started agent has to write its keep file or stay up before its start counts as made.
START_SECONDS = 300.0
INSTALL_SECONDS = 1800.0
SOURCE_DIR = "src"
ENCODING = "utf-8"
GIT = "git"
GIT_DIR = ".git"
#: What a copied source tree leaves out, as a clone would.
_NOT_COPIED = frozenset({GIT_DIR, "__pycache__"})
#: How :func:`_copy_tree` opens the checkout it copies into: never through a link at its name.
_NO_LINK_DIRECTORY = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
QUIET = "--quiet"
REV_PARSE = "rev-parse"
SHIM_DIR = "bin"
#: The shim's mode: run by the sandbox's account, rewritten by none (a later attempt replaces it by rename).
_SHIM_MODE = 0o755
#: The lines of an output a failure keeps, the end of the output, where the cause usually is.
TAIL_LINES = 20
#: The file, in the session of an agent run as a component, that holds the op shares of the session's root profile.
PROFILE_FILE = "op_shares.json"

DOCKER_SHIM = """#!/usr/bin/env python3
# Runs `docker exec` and `docker cp` in place, for an agent written to drive a container; the sandbox has no daemon.
# A device mask the agent passes names cards of its own container, numbered from 0: it is read as indices into the
# sandbox's cards, which HIP_VISIBLE_DEVICES numbers from 0 under ROCR_VISIBLE_DEVICES, and set there alone, since a
# ROCR_VISIBLE_DEVICES set as given would reach other cards of the host.
import os, shutil, subprocess, sys

MASKS = %r


def own_cards(value):
    cards = os.environ.get("HIP_VISIBLE_DEVICES", "").split(",")
    if not value.strip():
        return ",".join(cards)
    try:
        return ",".join(cards[int(index)] for index in value.split(","))
    except (ValueError, IndexError):
        sys.exit(f"docker exec: a device mask of {value} names a card beyond the sandbox's {len(cards)}")

args = sys.argv[1:]
if args[:1] == ["exec"]:
    rest, env, cwd = args[1:], dict(os.environ), None
    while rest and rest[0].startswith("-"):
        flag = rest.pop(0)
        if flag in ("-e", "--env"):
            name, _, value = rest.pop(0).partition("=")
            if name in MASKS:
                env["HIP_VISIBLE_DEVICES"] = own_cards(value)
            else:
                env[name] = value
        elif flag in ("-w", "--workdir"):
            cwd = rest.pop(0)
    sys.exit(subprocess.call(rest[1:], cwd=cwd, env=env))
if args[:1] == ["cp"]:
    source, target = (path.split(":", 1)[-1] for path in args[1:3])
    copy = shutil.copytree if os.path.isdir(source) else shutil.copy2
    copy(source, target)
    sys.exit(0)
sys.exit(f"docker {' '.join(args[:1])}: this sandbox runs commands in place and has no docker daemon")
""" % (GPU_MASK_ENV_NAMES,)


@dataclass(frozen=True)
class CommandResult:
    returncode: int
    output: str


class AgentProcess(Protocol):
    """A command started in the sandbox."""

    @property
    def returncode(self) -> int | None: ...

    async def output(self) -> str: ...

    async def kill(self) -> None:
        """Kill it and everything it started."""


class AgentSandbox(Protocol):
    """The branch's sandbox: its own cards, the session's image, a shell; commands run with ``env`` added."""

    async def run(self, command: str, cwd: Path, env: Mapping[str, str], timeout: float) -> CommandResult: ...

    async def start(self, command: str, cwd: Path, env: Mapping[str, str]) -> AgentProcess: ...

    def watched(self) -> str:
        """Start the watch confining the sandbox's processes again when it ended; what to say of it, empty when it
        runs."""

    async def stop(self) -> None:
        """Kill every process of the sandbox and give back what it holds on its host besides its lease: a confined
        local sandbox's holder and private ``/tmp`` and ``/dev/shm``. Its user calls it once done with it."""


#: Asks the onboarding model ``prompt`` with the agent's checkout as its working directory; its answer.
Onboard = Callable[[Path, str], Awaitable[str]]


@dataclass(frozen=True)
class OnboardingSetup:
    """``run`` is the run the preflight starts when an adapter recognises the agent: a branch's, or the session's
    dossier pass."""

    sandbox: AgentSandbox
    onboard: Onboard
    run: ComponentRun = BRANCH_RUN
    start_seconds: float = START_SECONDS
    poll_seconds: float = 5.0
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep


@dataclass(frozen=True)
class ReadyAgent:
    """An agent preflight made ready: its manifest, its checkout and the process it runs in, what its branch should
    note of how it was started (an input its version lacks, :func:`fit_keys`, or a dossier that is gone,
    :func:`dossier_notes`), and ``source_unkept``, the spec's reason no change to the framework's source can be kept
    when the agent was told it (by its adapter, in its config), ``""`` when it was told none."""

    manifest: AgentManifest
    source_dir: Path
    process: AgentProcess
    notes: tuple[str, ...] = ()
    source_unkept: str = ""


class AttemptFailed(RuntimeError):
    """One onboarding attempt failed; the message says at which step and what the step printed last. ``in_sandbox``
    says the step was a command run in the branch's sandbox that failed there: the agent's install, or its launch
    when it exited without refusing its config. Nothing that failed before a command ran there says it."""

    def __init__(self, message: str, *, in_sandbox: bool = False) -> None:
        super().__init__(message)
        self.in_sandbox = in_sandbox


class ModelRefused(AttemptFailed):
    """The onboarding model's call was refused for a reason no later attempt escapes: a client error of the gateway,
    or a CLI too old for the model."""


class ConfigRefused(AttemptFailed):
    """An attempt whose config was refused when no model wrote it: another attempt would write the same, so it is the
    last."""


class GatewayDown(AttemptFailed):
    """The onboarding model's call could not reach the gateway or found it overloaded; the agent is not at fault, and
    a later attempt may pass."""


async def make_ready(source: str, spec: AgentSpec, agent_dir: Path, setup: OnboardingSetup) -> ReadyAgent:
    """Fetch ``source`` into ``agent_dir``, onboard it for ``spec`` and start it; raise
    :class:`~hyperloom.specialist.runtime.PreflightFailed` with one line per failed attempt, saying whether the
    attempt that ended it failed at a command in the branch's sandbox (:attr:`AttemptFailed.in_sandbox`). An attempt
    that met the gateway down is made again, not counted, until :func:`gateway_wait` of ``spec`` has passed."""

    failures: list[str] = []
    attempt, pause = 1, RETRY_SECONDS
    until = monotonic() + gateway_wait(spec)
    while True:
        try:
            return await _attempt(source, spec, agent_dir, setup, tuple(failures))
        except (ModelRefused, ConfigRefused) as error:
            said = [*failures, f"attempt {attempt}: {error}"]
            raise PreflightFailed(said, in_sandbox=error.in_sandbox) from error
        except GatewayDown as error:
            if monotonic() + pause <= until:
                await setup.sleep(pause)
                pause = min(pause * 2, GATEWAY_PAUSE_SECONDS)
                continue
            failed: Exception = error
        except (AttemptFailed, OSError, SandboxError) as error:
            failed = error
        failures.append(f"attempt {attempt}: {failed}")
        if attempt == ATTEMPTS:
            in_sandbox = isinstance(failed, AttemptFailed) and failed.in_sandbox
            raise PreflightFailed(failures, in_sandbox=in_sandbox)
        attempt += 1
        await setup.sleep(RETRY_SECONDS)


def gateway_wait(spec: AgentSpec) -> float:
    """How long the preflight for ``spec`` waits for a gateway that is down: :data:`GATEWAY_WAIT_SECONDS`, and no more
    than half of the agent's time, so that it still runs for the other half."""

    return min(GATEWAY_WAIT_SECONDS, spec.seconds / 2)


async def _attempt(
    source: str, spec: AgentSpec, agent_dir: Path, setup: OnboardingSetup, failures: tuple[str, ...]
) -> ReadyAgent:
    checkout = agent_dir / SOURCE_DIR
    commit = await fetch_source(source, checkout)
    agent, fetched = adapter_for(checkout), AgentCheckout(source, commit, checkout)
    adapted = agent is not None
    if agent is not None:
        try:
            manifest = await asyncio.to_thread(agent.manifest, spec, fetched, setup.run)
        except AgentRefused as error:
            raise ConfigRefused(f"{agent.name} would refuse the config written for it: {error}") from error
    else:
        geak = await asyncio.to_thread(runs_geak_interface, checkout)
        interface = geak_prompt(spec, checkout) if geak else ""
        answer = await setup.onboard(checkout, onboarding_prompt(spec, fetched, failures, interface))
        try:
            manifest = _answered(_json_object(answer))
        except (ManifestError, ValueError) as error:
            raise AttemptFailed(f"the manifest: {error}") from error
        if geak:
            manifest = with_geak_interface(manifest, spec, checkout)
    if manifest.snapshots is not None:
        profile = root_profile(spec.root_shares, checkout / manifest.snapshots.session, spec.root_shares_source)
        manifest = replace(manifest, config=component_config(manifest.config, spec, profile))
    notes: tuple[str, ...] = ()
    if agent is not None:
        config, notes = agent.fit_keys(manifest.config, checkout)
        manifest, notes = replace(manifest, config=config), (*notes, *agent.dossier_notes(checkout, spec.dossier))
    make_shared_dirs((checkout / manifest.config_file).parent)
    write_shared_text(checkout / manifest.config_file, json.dumps(manifest.config, indent=2))
    env = agent_env(agent_dir)
    await install(manifest, setup, checkout, env)
    process = await setup.sandbox.start(manifest.launch, checkout, env)
    started = False
    try:
        await _started(process, manifest, checkout, setup, final=adapted)
        started = True
    finally:
        if not started:
            await process.kill()
    return ReadyAgent(manifest, checkout, process, notes, spec.source_unkept if adapted else "")


async def install(manifest: AgentManifest, setup: OnboardingSetup, checkout: Path, env: Mapping[str, str]) -> None:
    """Run ``manifest``'s install commands in ``setup``'s sandbox, in ``checkout``; raise :class:`AttemptFailed` with
    the output of the first that fails, as a step that failed in the sandbox."""

    for command in manifest.install:
        done = await setup.sandbox.run(command, checkout, env, INSTALL_SECONDS)
        if done.returncode != 0:
            said = f"install `{command}` exited {done.returncode}: {tail(done.output)}"
            raise AttemptFailed(said, in_sandbox=True)


def component_config(config: Mapping[str, object], spec: AgentSpec, profile: Path | None = None) -> dict[str, object]:
    """``config`` in component mode, which runs on the host only, ending by ``spec``'s deadline, in whole unix
    seconds, making every patch against ``spec``'s root and reading the root's op shares from ``profile``, if any."""

    component = config.get("component")
    given = dict(component) if isinstance(component, Mapping) else {}
    profiled = {} if profile is None else {"profile": str(profile)}
    return {
        **config,
        "mode": "component",
        "docker_container": "@host",
        "component": {**given, "deadline": int(spec.deadline), "root": spec.root, **profiled},
    }


def root_profile(shares: OpShares | None, session: Path, source: str = ROOT_PROFILE_SOURCE) -> Path | None:
    """Write ``shares``, which came from ``source``, to :data:`PROFILE_FILE` in ``session``, the form the
    agent's ``component.profile`` reads; the file, ``None`` with no shares."""

    if shares is None:
        return None
    document = {
        "source": source,
        "commit": shares.commit_id,
        "job": shares.job_id,
        "unit": "percent",
        "shares": dict(shares.shares),
    }
    profile = session / PROFILE_FILE
    make_shared_dirs(profile.parent)
    write_shared_text(profile, json.dumps(document, indent=2))
    return profile


async def _started(
    process: AgentProcess, manifest: AgentManifest, checkout: Path, setup: OnboardingSetup, *, final: bool = False
) -> None:
    """Return once the agent wrote its keep file or stayed up :attr:`OnboardingSetup.start_seconds`, or, run as a
    component, ended of itself with its exit file written, as one started with too little time left does: its run
    finishes with the exit file's reason. Raise :class:`AttemptFailed` when it exited otherwise first, saying why from
    its refusal file when it ran as a component and refused its config, and :class:`ConfigRefused` then when the
    config is ``final``. An exit that is no refusal is a step that failed in the sandbox, where the agent was
    launched; a refused config is not, since the config is the same wherever it is launched."""

    until = monotonic() + setup.start_seconds
    keep = None if manifest.keep is None else checkout / manifest.keep.path
    while monotonic() < until and not (keep is not None and keep.exists()):
        if (
            process.returncode == 0
            and manifest.snapshots is not None
            and (checkout / manifest.snapshots_exit).is_file()
        ):
            return
        if process.returncode is not None:
            said = tail(await process.output())
            if process.returncode == EXIT_REFUSED and manifest.snapshots is not None:
                why = refused_reasons(checkout / manifest.snapshots_refused) or said
                raise (ConfigRefused if final else AttemptFailed)(f"`{manifest.launch}` refused its config: {why}")
            raise AttemptFailed(f"`{manifest.launch}` exited {process.returncode}: {said}", in_sandbox=True)
        await setup.sleep(setup.poll_seconds)


async def fetch_source(source: str, checkout: Path) -> str:
    """Fetch the agent ``source`` (:func:`split_source`'s form) into ``checkout`` unless it is there, and return the
    commit it is at; raise :class:`AttemptFailed` with git's words when it cannot. A local directory that is no
    repository (:func:`_is_repository_root`) is copied and committed as is (:func:`_commit_tree`); anything else is
    cloned. The word for the engine stands for the engine's checkout on this machine
    (:func:`~hyperloom.common.engine_location.agent_source`), read here and not earlier, so a session keeps the
    word."""

    try:
        source = agent_source(source)
    except EngineNotFound as exc:
        raise AttemptFailed(str(exc)) from None
    tree = Path(source)
    fetched = not (checkout / GIT_DIR).exists()
    if fetched and tree.is_dir() and not await _is_repository_root(tree):
        await _commit_tree(tree, checkout)
    if not (checkout / GIT_DIR).exists():
        url, ref = split_source(source)
        clone = [GIT, "clone", QUIET, url, str(checkout)]
        done = await _git(clone, checkout.parent)
        if done.returncode != 0:
            raise AttemptFailed(f"fetching {url}: {tail(done.output)}")
        if ref:
            checked = await _checkout_git([GIT, "checkout", QUIET, ref], checkout)
            if checked.returncode != 0:
                # Left in place, the clone would pass the next attempt on its default branch.
                shutil.rmtree(checkout)
                raise AttemptFailed(f"checking out {ref}: {tail(checked.output)}")
    if fetched:
        keep_git_files_own(checkout / GIT_DIR)
    head = await _checkout_git([GIT, REV_PARSE, "HEAD"], checkout)
    if head.returncode != 0:
        raise AttemptFailed(f"reading the commit of {checkout}: {tail(head.output)}")
    return head.output.strip()


async def _is_repository_root(tree: Path) -> bool:
    """Whether the directory ``tree`` is a bare repository or a work tree's top, the two that clone; ``.git`` alone
    does not tell, since a bare repository has none and a linked work tree has it as a file."""

    bare = await _git([GIT, REV_PARSE, "--is-bare-repository"], tree)
    if bare.returncode == 0 and bare.output.strip() == "true":
        return True
    top = await _git([GIT, REV_PARSE, "--show-toplevel"], tree)
    return top.returncode == 0 and Path(top.output.strip()).resolve() == tree.resolve()


async def _commit_tree(tree: Path, checkout: Path) -> None:
    """Copy ``tree`` into ``checkout`` (:func:`_copy_tree`) as one commit, which names the commit of the repository
    ``tree`` lies in, when it lies in one, since that is the version of what was copied."""

    _copy_tree(tree, checkout)
    enclosing = await _git([GIT, REV_PARSE, "HEAD"], tree)
    at = f" at {enclosing.output.strip()}" if enclosing.returncode == 0 else ""
    # Fixed identity and no signing: the host may have neither a git identity nor a signing key.
    commit = [GIT, "-c", "user.name=hyperloom", "-c", "user.email=hyperloom@localhost", "-c", "commit.gpgsign=false"]
    for argv in (
        [GIT, "init", QUIET],
        [GIT, "add", "--all"],
        [*commit, "commit", QUIET, "--no-verify", "--message", f"Copy of {tree}{at}"],
    ):
        done = await _checkout_git(argv, checkout)
        if done.returncode != 0:
            # Left in place, the partial repository would pass the next attempt as fetched.
            shutil.rmtree(checkout)
            raise AttemptFailed(f"committing a copy of {tree}: {tail(done.output)}")


def _copy_tree(tree: Path, checkout: Path) -> None:
    """Copy ``tree`` into ``checkout`` but its ``.git`` and ``__pycache__``.

    Below shared storage, judged before ``checkout`` is made, it is copied by the shared-storage writers: directories
    ``2775`` and files with their mode plus group write. The agent's sandbox, maybe another account of the group, writes
    the checkout and may have put a link anywhere in it, so none is followed on the way; a link in ``tree`` is copied as
    the link, as a clone gives it, so that nothing outside ``tree`` is copied to the group. Anywhere else only this
    account writes the checkout, and ``copytree`` copies it: a link as its target's content, every entry with its mode.

    Raises:
        OSError: for a link at ``checkout``'s name, ``ENOTDIR`` when it is this account's own (which
            :func:`make_shared_dirs` follows) and ``ELOOP`` when it is another account's, as for one further on the way.
    """

    shared = parent_is_shared(checkout)
    make_shared_dirs(checkout)
    with shared_parent(checkout) as (parent, name, _shared):
        os.close(os.open(name, _NO_LINK_DIRECTORY, dir_fd=parent))
    if not shared:
        shutil.copytree(tree, checkout, ignore=shutil.ignore_patterns(*_NOT_COPIED), dirs_exist_ok=True)
        return
    # Not following links, the walk lists a link to a directory among the directories, and does not go into it.
    for directory, subdirectories, files in os.walk(tree, onerror=_raise):
        subdirectories[:] = [name for name in subdirectories if name not in _NOT_COPIED]
        for name in (*subdirectories, *(name for name in files if name not in _NOT_COPIED)):
            _copy_entry(Path(directory) / name, checkout / Path(directory).relative_to(tree) / name)


def _copy_entry(source: Path, target: Path) -> None:
    """Copy the entry ``source`` of a source tree to ``target``, a directory as a new empty one."""

    mode = os.lstat(source).st_mode
    if stat.S_ISDIR(mode):
        make_shared_dirs(target)
    elif stat.S_ISLNK(mode):
        _copy_link(source, target)
    elif stat.S_ISREG(mode):
        copy_shared_file(source, target, mode=mode & 0o777 | stat.S_IWGRP)
    else:
        raise shutil.SpecialFileError(f"{source} is not a file, directory or link")


def _copy_link(source: Path, target: Path) -> None:
    """Make a link to what ``source`` links to at ``target``, replacing what an earlier attempt left there by rename."""

    with shared_parent(target) as (directory, name, _shared):
        made = f".{name}.{os.getpid()}.link"
        os.symlink(os.readlink(source), made, dir_fd=directory)
        os.replace(made, name, src_dir_fd=directory, dst_dir_fd=directory)


def _raise(error: OSError) -> None:
    raise error


async def _checkout_git(argv: list[str], checkout: Path) -> CommandResult:
    """:func:`_git` in the agent's checkout, used whoever owns it: an earlier attempt, or the run's earlier leg, may
    have been another account of the group."""

    return await _git([argv[0], *trusting(checkout), *argv[1:]], checkout)


async def _git(argv: list[str], cwd: Path) -> CommandResult:
    """``argv`` (``git <args>``) in ``cwd``, under umask ``002`` below shared storage; no program the config of the
    repository there names runs, its driver programs included (:mod:`~hyperloom.repo.isolated_git`), as the
    agent writes that config."""

    make_shared_dirs(cwd)
    env = {**os.environ, **NO_LAZY_FETCH}
    try:
        blanked = await asyncio.to_thread(blank_driver_programs, cwd, env, *leading_options(argv[1:]))
    except (OSError, subprocess.SubprocessError) as error:
        return CommandResult(1, f"git config in {cwd} cannot be read to blank its driver programs: {error}")
    process = await asyncio.create_subprocess_exec(
        argv[0],
        *NO_PROGRAMS,
        *blanked,
        *argv[1:],
        cwd=cwd,
        env=env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        umask=child_umask(cwd),
    )
    output, _ = await process.communicate()
    return CommandResult(process.returncode or 0, output.decode(errors="replace"))


def split_source(source: str) -> tuple[str, str]:
    """``source`` as the repository and the ref after its last ``@``; the ref is ``""`` when what comes before that
    ``@`` is no whole repository but a user, as in ``git@host:org/repo`` or ``ssh://git@host/org/repo``."""

    url, at, ref = source.rpartition("@")
    if not at or not ref or ":" in ref or not _is_repository(url):
        return source, ""
    return url, ref


def _is_repository(url: str) -> bool:
    """Whether ``url`` names a whole repository: a path, a URL with a path past its host, or ``host:path``."""

    _, scheme, rest = url.partition("://")
    if scheme:
        return "/" in rest
    return url.startswith(("/", ".", "~")) or ":" in url


def agent_env(agent_dir: Path) -> dict[str, str]:
    """What the agent of ``agent_dir`` runs with on top of its sandbox's environment: :data:`DOCKER_SHIM` first on its
    ``PATH``."""

    shim = agent_dir / SHIM_DIR / "docker"
    make_shared_dirs(shim.parent)
    write_shared_text(shim, DOCKER_SHIM, mode=_SHIM_MODE)
    return {"PATH": f"{shim.parent}{os.pathsep}{os.environ.get('PATH', '')}"}


def _answered(document: object) -> AgentManifest:
    """The manifest the onboarding model answered with, without what only MB sets: its config source's ``unparsed``."""

    manifest = AgentManifest.read(document)
    if manifest.config_source is None:
        return manifest
    return replace(manifest, config_source=replace(manifest.config_source, unparsed=""))


def _json_object(answer: str) -> object:
    """The JSON object the onboarding answer holds, inside a code fence or not."""

    match = re.search(r"\{.*\}", answer, re.DOTALL)
    if match is None:
        raise ValueError("the answer holds no JSON object")
    return json.loads(match.group(0))


def tail(output: str) -> str:
    """The last :data:`TAIL_LINES` lines of ``output``, on one line."""

    return " | ".join(line.strip() for line in output.strip().splitlines()[-TAIL_LINES:])


def onboarding_prompt(spec: AgentSpec, agent: AgentCheckout, failures: tuple[str, ...], interface: str) -> str:
    """What the onboarding model is asked: read ``agent``'s checkout and answer with its manifest for ``spec``, told
    ``interface`` of an agent MB runs through an interface it knows (``""`` for any other)."""

    earlier = "\n".join(f"- {line}" for line in failures) or "- none"
    document = json.dumps(spec.to_document(), indent=2)
    return ONBOARDING_PROMPT.format(
        source=agent.source,
        checkout=agent.path,
        commit=agent.commit,
        spec=document,
        interface=interface,
        failures=earlier,
    )


ONBOARDING_PROMPT = """\
You are onboarding a third-party LLM-serving optimization agent so it can run unattended in a sandbox. Your working
directory is the agent's checkout, {checkout}, fetched from {source}, at commit {commit}. Read its README, its docs and its entry
points before you answer. Every file the agent writes (its config, the packs or scripts the install adds, its session
and run directories) must be in that checkout or in "workspace", never in {source}: give absolute paths under them.

It will optimize this workload, and every value its config needs must come from here, not be invented. "served_args"
and "served_envs" are the whole server arguments and environment the gate serves the commit the branch starts on with:
make the agent start every server, its baseline's included, from exactly them, only its model, host and port on top, and
change only what it optimizes:
{spec}

The sandbox:
- has the session's image and framework and no docker daemon. It sees only the GPUs in "cards", numbered from 0
  (ROCR_VISIBLE_DEVICES holds them): a GPU id the agent's config gives is one of those, 0 the first; never set
  ROCR_VISIBLE_DEVICES, HIP_VISIBLE_DEVICES or CUDA_VISIBLE_DEVICES in a command of your own: a command whose
  ROCR_VISIBLE_DEVICES reaches other cards is killed. A `docker` on PATH runs `docker exec [-w DIR] [-e K=V]
  CONTAINER CMD...` as CMD in DIR and `docker cp C:SRC DST` as a copy, so an agent written to drive a container works
  when its config names any container;
- shares the host with other servers: `pkill`, `pgrep` and `killall` reach only the agent's own processes, but turn
  off any other sweep that kills what holds GPU memory, and give the agent's servers a port no one else uses;
- the agent edits the framework source in "workspace", in place, and launches its servers from it;
- "seconds" is how long the agent may run.

If the agent can run inside a host (a component mode its own documentation describes: an absolute deadline, the
commit its patches are made against, and a snapshot directory written for each kept change), run it in that mode: MB
sets its "mode", "docker_container", "component.deadline" ("deadline"), "component.root" ("root") and, when the
session's root was profiled, "component.profile" itself; set everything else that documentation asks of a host, give
its session a directory in the checkout, and answer "snapshots".
{interface}
MB judges every change the agent keeps by measuring it with "client", the gate's own benchmark client, against a
server on "port"; another client sends other prompts and ranks changes otherwise. Unless "client" is empty, make the
agent measure every A/B, its baseline included, with exactly that command, changing only the port it measures
(--base-url's, or server.port in an AgentX replay's --config file) and its result directory (--result-dir, or
--run-dir, a new empty one for each measurement): no other client, dataset, prompt count or warmup, even when the agent
ships a benchmark of its own. Read "metric" from the field "metric_field" of the file "metric_file" the command writes
in that result directory. "baseline" is what the gate measured of "metric" on the session's root with it,
which the agent's own measurement of that recipe should come close to. When "workload" names a "duration_s", give the
agent that trace window as the length of the workload it measures.

"knowledge" is a markdown file MB rewrites whenever the session's integration branch takes a change from another
branch: what its recipe changes of the base launch "served_args" and "served_envs" hold, its patches and the changes
merged into it. Make the agent read it at the start of every iteration, through its goal, notes or instructions, and
never redo a change it lists.

Answer with one JSON object and nothing else, with exactly these fields:
- "source": "{source}", "commit": "{commit}";
- "install": shell commands run once in the checkout, [] when none;
- "config_file": where the agent's config goes, relative to the checkout; "config": that config, as an object;
- "launch": the shell command that runs the agent end to end from the checkout; "resume": the one that continues a
  run after a crash, "" when launching again does;
- "keep": how a kept change shows, {{"path": file relative to the checkout, "field": dotted path of the counter (a
  number or a list) as the file has it once the first keep is in, or "" when every change of the file is a keep,
  "where": {{field: value}} that a list item must match}}, or null when the agent keeps nothing and only the state its
  workspace ends in counts;
- "config_source": where the agent keeps the server arguments and environment of what it kept, {{"path": a JSON file,
  "root": "workspace" when the path is relative to "workspace", "checkout" when relative to the checkout, "server_args":
  the dotted field of the arguments string, "envs": the dotted field of the environment, an object or one string of
  NAME=VALUE words, "adds": true when the two hold only what the agent accepted on top of the "served_args" and
  "served_envs" it was started with, false when they are its whole config}}. A tuned kernel table the agent deploys
  through an environment variable (an AITER_CONFIG_* path) is a change it keeps: when its result file reports the
  accepted environment (for example accepted_config.env beside accepted_config.flags), name that file here. null only
  when the agent keeps neither arguments nor environment of its own;
- "summary_field": dotted path in the keep file to the agent's own words for its latest keep (an integer step indexes
  a list, -1 its last item), "" when none;
- "needs": what it requires, from "anthropic", "openai", "network", "docker";
- "ledger": where the agent writes down what it found, {{"path": JSON-lines file relative to the checkout, "id": the
  field of an entry's id, "kind": the field of its kind, "text": the field of the finding, "kinds": {{each of the
  agent's kinds that states a measured fact or a dead end: "insight" or "pitfall"}}}}, or null when it writes none;
- "snapshots": for an agent run in that mode, {{"session": its session directory relative to the checkout, where it
  writes its snapshot outbox and its exit file}}, with "keep" and "config_source" null; null otherwise.

Earlier attempts that failed, to correct rather than repeat:
{failures}
"""


__all__ = [
    "ATTEMPTS",
    "GATEWAY_PAUSE_SECONDS",
    "GATEWAY_WAIT_SECONDS",
    "RETRY_SECONDS",
    "ENCODING",
    "SOURCE_DIR",
    "DOCKER_SHIM",
    "ONBOARDING_PROMPT",
    "PROFILE_FILE",
    "AgentProcess",
    "AgentSandbox",
    "AttemptFailed",
    "ConfigRefused",
    "CommandResult",
    "GatewayDown",
    "ModelRefused",
    "OnboardingSetup",
    "ReadyAgent",
    "agent_env",
    "component_config",
    "gateway_wait",
    "install",
    "make_ready",
    "onboarding_prompt",
    "root_profile",
    "split_source",
    "tail",
]
