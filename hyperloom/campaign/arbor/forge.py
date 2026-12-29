# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A forge: an external kernel optimizer that does S2 and S3 of a kernel lane's item (arbor/stages/).

In a kernel lane the agent writes the kernel. With a forge, a command does it: before the agent's turn of an
iteration whose next open item is an S2 or an S3, the loop runs the forge once, on one card, with a bound; the forge
writes a report in the plan's own terms; the report is pinned in the session; and the stage is judged from the
pinned report, not from what the agent then declares. S1, S4 and S5 are unchanged.

**This module runs the command and pins what it left. It books nothing:** no row, no map, no ``stages.json``. The
loop and the lane (arbor/policy/claude_loop/, arbor/stages/) call it and do the rest.

**Several rewrites at once.** ``run_wave`` forges several items together, one card each, as the ``kf_loop`` policy
forges its tasks: a lane whose rewrites have each passed their reference stage forges them in one wave, and each
rewrite's later turn finds its forge already pinned (``fresh``).

**The knob** is the policy's ``kernel_forge`` (``off``, ``auto``), in a pack's or a config's ``policy``. Off unless
a policy says ``auto``.

**The block** is the config's ``forge``:

- ``command``: what runs. A template with ``{task}`` (a directory holding what the reference stage left),
  ``{workspace}`` (the forge's own directory, kept between attempts of a rewrite), ``{item}`` (a JSON file: the
  lane's item, with its stage and its gate), ``{report}`` (where the command writes its report), ``{stage}``,
  ``{card}``, ``{minutes}`` and ``{adapter}``. The default runs the published KernelForge through the adapter in
  arbor/forge_adapters/kernelforge.py.
- ``minutes``: the forge's own bound (120). The loop gives ``run`` the lesser of it and what its phase leaves, and
  the command is told ten minutes less (``{minutes}``), which it keeps for ending and writing its report.

**The report** the command writes at ``{report}`` is Arbor's own, whichever tool wrote it::

    {"stage": "S3", "measured": {<the plan's gate's names>: <numbers>}, "artifacts": ["<path>", ...],
     "summary": "<a sentence>"}

**Where things are,** all in the session, so a next job finds them: ``<session>/forge/<rewrite>/`` holds ``task/``,
``workspace/`` and ``logs/``; ``<session>/forge/<item>/`` holds the pinned ``report.json`` and ``record.json``. In a
container the command sees them through the session's mount (``session_mount``).

**A forge is stopped with SIGTERM where it runs,** by the pid it wrote. It may hold a card, so it gets no harder
signal: one that stays is ``stuck``, and the caller ends the run.

**Credentials go by name** (``docker exec -e NAME``): a value on a command line is readable by every user of the node.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import logging
import math
import os
import re
import shlex
import shutil
import subprocess
import time
from collections.abc import Mapping
from pathlib import Path

from arbor import forge_adapters
from arbor.execute import workspace as ws

log = logging.getLogger(__name__)

#: minutes in an hour
_HOUR_MIN = 60
#: a forge's own tree, below its home: what the command works in
_WORKSPACE_DIR = "workspace"
#: seconds in a minute
_MINUTE_S = 60
_UTF8 = "utf-8"
_BASH = "bash"
#: the files a forge starts from, below its home
_TASK_DIR = "task"

KNOB, OFF, AUTO = "kernel_forge", "off", "auto"
MODES = (OFF, AUTO)
BLOCK = "forge"
BLOCK_KEYS = ("command", "minutes", "least_minutes")
DEFAULT_MINUTES = 120.0
#: The default adapter: the first of the lane's adapters whose file this tree holds (arbor/forge_adapters). Each
#: adapter states its own facts in its module, and everything here that is about "the default adapter" is read
#: from the one resolved.
ADAPTER = forge_adapters.HERE / f"{forge_adapters.default_name()}.py"
_FACTS = forge_adapters.facts()
#: The least the default adapter's command must be told for a forge to start (``least_minutes``): under it the
#: adapter's program runs no iteration, and the forge spends its stage's attempt. The adapter states the number.
ADAPTER_LEAST_MINUTES = float(_FACTS.LEAST_MINUTES)
DEFAULT_COMMAND = (
    "python3 {adapter} --task {task} --workspace {workspace} --item {item} --report {report} --minutes {minutes}"
)
#: What a forge's own agent may need from this process's environment, passed by name.
PASS_ENV = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_BASE_URL",
    "ANTHROPIC_MODEL",
    "ANTHROPIC_CUSTOM_HEADERS",
    "CLAUDE_CODE_OAUTH_TOKEN",
    "CLAUDE_MODEL",
    "FORGE_AGENT_BACKEND",
    "FORGE_AGENT_CLI",
    "FORGE_KERNEL_BACKEND",
    "GPU_TARGET",
    "KERNEL_AGENTS_PROVIDER",
    "KERNEL_AGENTS_MODEL",
)
POLL_S = 10.0
#: How long a forge has to end after its SIGTERM before its card is given up.
STOP_WAIT_S = 120.0
#: What the command is told to keep of its bound for ending and writing its report: ``{minutes}`` is the bound less
#: this. A command told the whole bound is cut while it reports, and every forge is then a timeout.
MARGIN_S = 600.0
DONE, FAILED, TIMEOUT, STUCK, DEFERRED = "done", "failed", "timeout", "stuck", "deferred"
DIR = "forge"
#: Where the default adapter marks a finished campaign in the rewrite's workspace, and the stages it was reported for
#: (the adapter's ``EXPERIMENTS`` and ``MARK``).
ADAPTER_MARK = (_FACTS.EXPERIMENTS, _FACTS.MARK)
#: What a forge's result repeats of its pinned record.
_CARRIED = ("seconds", "workspace", "report", "sha256", "measured", "artifacts")
_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")


# ── the knob and the block ───────────────────────────────────────────────────────────────────────────────────────────


def _said(source) -> str | None:
    value = source.get(KNOB) if isinstance(source, dict) else getattr(source, KNOB, None)
    return None if value is None else str(value).strip().lower()


def mode(campaign) -> str:
    """``off`` or ``auto``: the config's own ``policy.kernel_forge`` where it states one, else the pack's. A value
    that is neither reads as ``off`` here; ``refusals`` is what refuses it at a start."""
    own = _said((getattr(campaign, "config", None) or {}).get("policy") or {})
    said = own if own is not None else _said(getattr(getattr(campaign, "pack", None), "policy", None) or {})
    return said if said in MODES else OFF


def wanted(campaign, state=None) -> bool:
    """Whether a lane's S2 and S3 are the forge's in this campaign."""
    return mode(campaign) == AUTO


def settings(config: dict) -> dict:
    """The config's ``forge`` block with its defaults: ``{"command", "minutes"}``."""
    block = (config or {}).get(BLOCK)
    block = block if isinstance(block, dict) else {}
    try:
        minutes = float(block.get("minutes") or DEFAULT_MINUTES)
    except (TypeError, ValueError):
        minutes = DEFAULT_MINUTES
    return {
        "command": str(block.get("command") or DEFAULT_COMMAND),
        "minutes": minutes if minutes > 0 and math.isfinite(minutes) else DEFAULT_MINUTES,
    }


def profiled(config: dict) -> bool:
    """Whether the config asks the default adapter for a profiled forge (``--profiling`` after the default command)."""
    if not default_adapter(config):
        return False
    try:
        return "--profiling" in shlex.split(settings(config)["command"].strip()[len(DEFAULT_COMMAND) :])
    except ValueError:
        return False


def least_minutes(config: dict) -> float:
    """The least a forge's command must be told (its ``{minutes}``) for the forge to start; 0 for none.

    A forge runs inside what is left before a host's time bound, so it can be given much less than
    ``forge.minutes``. Under some length it does nothing: a KernelForge campaign told 28 minutes kept all of them
    to finalize, ran no iteration, and its stage lost an attempt. Such a forge waits for the next job instead.

    - ``forge.least_minutes`` in the config, when it is a number above 0;
    - else, for the default adapter: ``ADAPTER_LEAST_MINUTES``, and for a profiled call one minute over
      ``PROFILE_OVER_HOURS``, since KernelForge profiles only a call of more than that and a shorter one would be
      another forge than the one the campaign asked for;
    - else none: a command of the config's own is taken at its word."""
    block = (config or {}).get(BLOCK)
    said = block.get("least_minutes") if isinstance(block, dict) else None
    if isinstance(said, (int, float)) and not isinstance(said, bool) and math.isfinite(said) and said > 0:
        return float(said)
    if not default_adapter(config):
        return 0.0
    if profiled(config) and PROFILE_OVER_HOURS is not None:
        return float(int(PROFILE_OVER_HOURS * _HOUR_MIN) + 1)
    return ADAPTER_LEAST_MINUTES


def least_seconds(config: dict) -> float:
    """The shortest bound a forge may be given: the one whose command is told ``least_minutes``; 0 for none."""
    least = least_minutes(config)
    return least * 60.0 + MARGIN_S if least > 0 else 0.0


def default_adapter(config: dict) -> bool:
    """Whether the config's command is Arbor's adapter for the published KernelForge: the default command, alone or
    with the adapter's own flags after it (``--profiling`` and the like). What Arbor knows of that forge (its task,
    where it must import, its mark, a call that only reads) holds for both; any other command is taken at its word."""
    command = settings(config)["command"].strip()
    return command == DEFAULT_COMMAND or command.startswith(DEFAULT_COMMAND + " ")


def _policy_refusals(config: dict, pack_policy) -> list[str]:
    """A policy that says the knob as neither ``off`` nor ``auto``: the config's, then the pack's."""
    out: list[str] = []
    for where_said, source in (("the config's", (config or {}).get("policy") or {}), ("the pack's", pack_policy or {})):
        said = _said(source)
        if said is not None and said not in MODES:
            out.append(f"{where_said} policy `{KNOB}` is {said!r}, not one of {', '.join(MODES)}")
    return out


def _not_minutes(value) -> bool:
    """Whether a value the block says is something other than a number of minutes above 0."""
    return value is not None and (
        isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0
    )


def _block_refusals(block: dict) -> list[str]:
    """What the block says wrongly before its command is read: a key Arbor does not read, a time that is not one."""
    out = [
        f"`{BLOCK}.{key}` is not a key Arbor reads ({', '.join(BLOCK_KEYS)})"
        for key in sorted(set(block) - set(BLOCK_KEYS))
    ]
    for key in ("minutes", "least_minutes"):
        said = block.get(key)
        if _not_minutes(said):
            out.append(f"`{BLOCK}.{key}` must be a number of minutes above 0, not {said!r}")
    return out


def refusals(config: dict, pack_policy=None) -> list[str]:
    """Why a start is refused for what the config (and the pack's policy) says about the forge; none is []."""
    out = _policy_refusals(config, pack_policy)
    block = (config or {}).get(BLOCK)
    if block is None:
        return out or _cap_refusals(config, pack_policy)
    if not isinstance(block, dict):
        return out + [f"`{BLOCK}` must be a map with {', '.join(BLOCK_KEYS)}, not {type(block).__name__}"]
    out += _block_refusals(block)
    command = block.get("command")
    if command is not None and (not isinstance(command, str) or "{report}" not in command):
        out.append(
            f"`{BLOCK}.command` must be a command with `{{report}}` in it: the stage is judged from the "
            f"report the command writes there"
        )
    elif not out and default_adapter(config):
        out += _flag_refusals(config)
    if not out:
        out += _least_refusals(config) or _cap_refusals(config, pack_policy)
    return out


def _cap_refusals(config: dict, pack_policy=None) -> list[str]:
    """Under a host, with the forge on: an agent phase whose own cap can never give the forge's command its least.
    A forge runs inside that phase, and the cap is the same in every job, so no forge of the campaign could start:
    a profiled forge under a cap of 90 minutes was told 80 each time and ran static-only. [] standalone, without
    a cap, with the forge off, and for a forge with no least."""
    own = _said((config or {}).get("policy") or {})
    if (own if own is not None else _said(pack_policy or {})) != AUTO:
        return []
    try:
        from arbor import component

        cap = component.phase_cap_s(config, "agent")
        least = least_minutes(config)
    except Exception:  # a cap that cannot be read refuses nothing
        log.debug("the agent phase's cap or the forge's least was not read", exc_info=True)
        return []
    if cap is None or least <= 0 or command_minutes(cap) >= least:
        return []
    need = int(-(-least_seconds(config) // _MINUTE_S))
    return [
        f"the agent phase is capped at {cap / _MINUTE_S:g} min (`component.phase_minutes.agent`, or the host's own "
        f"default) and a forge runs inside it: its command would be told {command_minutes(cap)} min, under the "
        f"{least:g} a forge starts with, in every job, so no forge of this campaign could start. Give the agent "
        f"phase {need} min or more, or turn the forge off (`policy.{KNOB}: {OFF}`)"
    ]


def _least_refusals(config: dict) -> list[str]:
    """A ``forge.minutes`` that can never give the command its least: no forge of the campaign could start. Said at
    the start. A profiled call's own floor is said before this one, in the adapter's words (``_flag_refusals``)."""
    opts, least = settings(config), least_minutes(config)
    told = command_minutes(opts["minutes"] * _MINUTE_S)
    if least <= 0 or told >= least:
        return []
    need = int(-(-least_seconds(config) // _MINUTE_S))
    block = (config or {}).get(BLOCK)
    own = isinstance(block, dict) and block.get("least_minutes") is not None
    return [
        f"`{BLOCK}.minutes` is {opts['minutes']:g}: the command would be told {told} min, under the {least:g} a "
        f"forge starts with ({'`' + BLOCK + '.least_minutes`' if own else 'the least of the default command'}), "
        f"so no forge of this campaign could start. Give `{BLOCK}.minutes` {need} or more"
        + ("" if own else f", or say a lower `{BLOCK}.least_minutes`")
    ]


#: The flags the default adapter takes after the default command (its ``OPTIONAL``), and the hours a call must be
#: OVER for its program to profile (its ``PROFILE_OVER_HOURS``); None for a program with no such floor.
ADAPTER_FLAGS = tuple(forge_adapters.flag_of(option) for option in _FACTS.OPTIONAL)
PROFILE_OVER_HOURS = getattr(_FACTS, "PROFILE_OVER_HOURS", None)


def _flag_refusals(config: dict) -> list[str]:
    """What is wrong with the flags a config adds to the default command, said at the start and not when the first
    forge runs, hours in: a flag the adapter does not take, and ``--profiling`` with a ``forge.minutes`` at which
    KernelForge cannot profile. The adapter is told ten minutes less than ``forge.minutes``, and KernelForge
    profiles only a call of MORE than two hours: at 130 it gets exactly two, and runs static-only without a word."""
    opts = settings(config)
    try:
        tail = shlex.split(opts["command"].strip()[len(DEFAULT_COMMAND) :])
    except ValueError as exc:
        return [f"`{BLOCK}.command` does not parse after the default command: {exc}"]
    out = [
        f"`{BLOCK}.command` adds {flag!r} to the default command, which the adapter does not take (it takes "
        f"{', '.join(ADAPTER_FLAGS)})"
        for flag in tail
        if flag not in ADAPTER_FLAGS
    ]
    told = command_minutes(opts["minutes"] * _MINUTE_S)
    if PROFILE_OVER_HOURS is not None and "--profiling" in tail and told / _HOUR_MIN <= PROFILE_OVER_HOURS:
        least = int(PROFILE_OVER_HOURS * _HOUR_MIN + MARGIN_S / _MINUTE_S) + 1
        out.append(
            f"`{BLOCK}.command` asks for --profiling and `{BLOCK}.minutes` is {opts['minutes']:g}: the adapter "
            f"is told {told} min, and KernelForge profiles only a call of more than {PROFILE_OVER_HOURS:g} "
            f"hours. Give `{BLOCK}.minutes` {least} or more, or leave --profiling out"
        )
    return out


def usable(config: dict) -> str | None:
    """Why the forge cannot run where the campaign's work runs, or None. With the default command: the published
    KernelForge must import in the campaign's container. A command of the config's own is taken at its word."""
    if not default_adapter(config):
        return None
    container = (config or {}).get("docker_container") or ws.HOST
    program = _FACTS.PROGRAM
    if quiet(container, ["python3", "-c", f"import {program}"]) != 0:
        return (
            f"{_FACTS.PROGRAM_NAME} is not installed where the campaign's work runs "
            f"(`python3 -c 'import {program}'` fails)"
        )
    return None


def carried(session_dir, task: dict | None) -> str | None:
    """Why no forge starts from the rewrite's directory in this session, or None: a fork carried it from its parent.

    No checkpoint records a forge's workspace, so a fork holds the parent's as it was when the fork was made, less
    the files written after the checkpoint (arbor/checkpoints/ ``_mark_carried_forges``): another run's later
    campaigns in part, and a ``.git`` that is no repository. A forge started there exited at once, and a call that
    only reads would read the parent's later result. The fork marks the directory; with the mark no forge starts
    from it and the agent does the stage, and with the directory removed a forge starts from the reference stage's
    task, as for a rewrite never forged.

    The reason is read by the turn that does the stage (its prompt), by the row and by the log. It says nothing of
    how to forge afresh: that is for the person who made the fork, and the fork's own last lines say it
    (arbor/checkpoints/ ``fork_says``). Told "remove <the directory> and a forge starts", a turn removed it."""
    reference = (task or {}).get("reference")
    if not reference:
        return None
    from arbor import checkpoints

    home = where(session_dir) / _safe(str(reference))
    try:
        mark = json.loads((home / checkpoints.FORGE_CARRIED).read_text(encoding=_UTF8))
        lineage = json.loads((Path(session_dir) / checkpoints.FORK).read_text(encoding=_UTF8))
    except (OSError, ValueError):
        return None
    # Two witnesses: the fork's own mark in the directory, and the fork's lineage, which lists the directories it
    # carried. A file of that name with anything else in it, or in a session that is no fork, holds no forge back.
    if not isinstance(mark, dict) or mark.get("schema") != checkpoints.FORGE_CARRIED_SCHEMA:
        return None
    listed = ((lineage.get("carried") or {}).get(checkpoints.FORGE_DIR) if isinstance(lineage, dict) else None) or []
    if home.name not in listed:
        return None
    parent = Path(str(mark.get("parent") or "")).name or "its parent"
    return (
        f"the forge's directory {DIR}/{home.name} is another run's: this session is a fork, and it carried the "
        f"directory from {parent} as that session had it when the fork was made (after checkpoint "
        f"{mark.get('checkpoint')}), not as at the checkpoint. No forge starts from it in this session, and the "
        f"directory is not a turn's to change or remove: it stays as it is"
    )


# ── a command on one card, and its stop ──────────────────────────────────────────────────────────────────────────────


def quiet(container: str, argv: list[str], workdir: str | None = None) -> int:
    try:
        return ws.run_in(container, argv, workdir=workdir, capture_output=True, timeout=120).returncode
    except (OSError, subprocess.TimeoutExpired):
        return 1


MASKS = ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")  # what a host's lease is said in


def physical_card(card: int, environ=None, gpu_ids=None) -> int | None:
    """The node's own number of a card the campaign names, under the device masks a host set for this process; None
    when the masks do not say (``watch.physical_gpu_ids``, the mapping a server's cards go through).

    A host may give its lease as the process's device numbers: ROCR_VISIBLE_DEVICES=2,3 with gpu_ids 0,1 is cards 2
    and 3. A forge that took its card's number as the node's ran on card 0, which is another lease's.

    ``gpu_ids`` is the campaign's whole list, and the card is mapped as one of it: whether the numbers are the
    cards' own or the process's is a fact of the list, not of one card. Mapped alone, with ROCR_VISIBLE_DEVICES=1,2
    and gpu_ids 0,1 (the node's cards 1 and 2), card 0 is taken by position (card 1) and card 1 as its own number
    (card 1 again): two forges on one card. Without the list, the card is mapped alone.

    This answers with the DEVICE number the masks give, not the card number ``watch.campaign_cards``
    resolves. A forge that lands on the device of that number is where every forge has run; changing that is
    a change of placement, which wants its own reading on more than the one node this was found on. The
    readers that only look at a card -- the cap assertion, the power sampler, the lease's memory -- take the
    card number already, so a forge's number and the record's are not the same number on such a node.

    Only a run whose masks are a host's lease asks (``lease_of``)."""
    from arbor.execute import watch

    env = os.environ if environ is None else environ
    ids = watch.physical_gpu_ids(gpu_ids, {}) if gpu_ids is not None else None  # the list, parsed, no masks
    if ids and card in ids:
        real = watch.physical_gpu_ids(ids, env)
        got = [real[ids.index(card)]] if real else None
    else:
        got = watch.physical_gpu_ids([card], env)
    return got[0] if got else None


def lease_of(config, card: int):
    """The lease a forge's card is one of, where this process's device masks are a host's lease: the config's
    ``gpu_ids``, or the card alone without them. None everywhere else, and there a card's number is the node's own.

    The masks are a host's only where Arbor's server is its own process on the host
    (``component.server_on_host``): there ``gpu_ids`` may be the process's device numbers, and the server's cards
    go through the same mapping (``watch.physical_gpu_ids``). Standalone, or in a container a config names, the
    server is given ``gpu_ids`` as written (the framework's ``device_env``) and a shell's masks never reach a
    ``docker exec``: ``gpu_ids`` are the node's cards. A forge mapped there through whatever the launching shell had
    set would run beside a server that is not mapped, on a card that is not the campaign's."""
    from arbor import component

    if not component.server_on_host(config):
        return None
    raw = getattr(config, "config", config) or {}
    return raw.get("gpu_ids") or [card]


@dataclasses.dataclass(frozen=True)
class Launch:
    """What a launch says beside its command and its card: the environment the device masks are read from (None:
    this process's), where the command writes its pid (None: ``<workdir>.pid``), and a host's lease as
    ``lease_of`` gives it (None where no host owns the masks)."""

    environ: Mapping[str, str] | None = None
    pid_file: str | None = None
    lease: object = None


#: A launch that says none of the three: this process's environment, the default pid file, the card as written.
AS_WRITTEN = Launch()


def launch_argv(
    container: str, workdir: str, command: str, card: int, how: Launch = AS_WRITTEN
) -> tuple[list[str], str | None, dict]:
    """(argv, cwd, env) of one command: its pid written where it runs first (``how.pid_file``, by default
    ``<workdir>.pid``), one card, credentials by name.

    The card is the number as given, which is the node's own wherever ``gpu_ids`` are (standalone, a container).
    With ``how.lease`` (``lease_of``: a host's run under its own masks) it is the node's own number of that card
    (``physical_card``); where the masks cannot say, the number as given, which a caller that must not guess asks
    ``physical_card`` about first."""
    environ = os.environ if how.environ is None else how.environ
    real = physical_card(card, environ, how.lease) if how.lease is not None else None
    # ROCR_VISIBLE_DEVICES leaves the command one card, which HIP then numbers 0.
    cards = {"ROCR_VISIBLE_DEVICES": str(card if real is None else real), "HIP_VISIBLE_DEVICES": "0"}
    script = f"echo $$ > {shlex.quote(how.pid_file or workdir + '.pid')}; exec {command}"
    argv, cwd = ws.exec_argv(container, [_BASH, "-c", script], workdir=workdir)
    env = {**environ, **cards}
    if real is not None:
        # The host's inner mask numbered the host's list of cards. Beside the forge's one card it names none.
        env.pop("CUDA_VISIBLE_DEVICES", None)
    if container != ws.HOST:
        flags = [x for k, v in cards.items() for x in ("-e", f"{k}={v}")]
        flags += [x for k in PASS_ENV if environ.get(k) for x in ("-e", k)]
        argv = argv[:2] + flags + argv[2:]
    return argv, cwd, env


def pid_alive(container: str, pid_file: str) -> bool:
    return quiet(container, [_BASH, "-c", f'kill -0 "$(cat {shlex.quote(pid_file)})" 2>/dev/null']) == 0


def stop_task(container: str, pid_file: str, proc=None, wait_s: float | None = None) -> bool:
    """SIGTERM to the command where it runs, then a bounded wait; whether it ended. It may hold a card, so it gets no
    harder signal: one that stays is reported, and its card is left to it."""
    quiet(container, [_BASH, "-c", f'kill -TERM "$(cat {shlex.quote(pid_file)})" 2>/dev/null'])
    end = time.time() + (STOP_WAIT_S if wait_s is None else wait_s)
    while time.time() < end:
        # The client first: on this host it is the command itself, and one that ended still answers `kill -0` until
        # its exit is read.
        if (proc is None or proc.poll() is not None) and not pid_alive(container, pid_file):
            return True
        time.sleep(min(1.0, max(0.05, POLL_S)))
    return (proc is None or proc.poll() is not None) and not pid_alive(container, pid_file)


def card_answers(container: str, card: int) -> bool:
    """Whether the card's tool still reads it. A node without the tool says nothing against a card."""
    try:
        r = ws.run_in(container, ["rocm-smi", "-d", str(card)], capture_output=True, timeout=_MINUTE_S)
    except (OSError, subprocess.TimeoutExpired):
        return True
    return r.returncode in (0, 126, 127)


# ── one forge of one item ────────────────────────────────────────────────────────────────────────────────────────────


def where(session_dir) -> Path:
    return Path(session_dir) / DIR


def _safe(name: str) -> str:
    return _UNSAFE.sub("_", name).strip("._") or "item"


def seen(config: dict, session_dir, path) -> str:
    """``path`` (inside the session) as the command sees it: itself on this host, the session's mount in a container."""
    container = (config or {}).get("docker_container") or ws.HOST
    if container == ws.HOST:
        return str(path)
    session = Path(session_dir)
    mount = str(config.get("session_mount") or "/workspace/sessions").rstrip("/")
    return f"{mount}/{session.name}/{Path(path).relative_to(session).as_posix()}"


def _sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write(path: Path, doc: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2, default=str) + "\n", encoding=_UTF8)
    os.replace(tmp, path)


def _tail(path, n: int = 600, lines: int = 4) -> str:
    """The end of a forge's output for a row's ``why``: its last few lines that say something, each cut short. The
    last characters alone are often the end of one long line (the command a forge echoes), with the error after
    it cut off or lost in it."""
    try:
        text = Path(path).read_text(encoding=_UTF8, errors="replace")
    except OSError:
        return ""
    said = [" ".join(x.split()) for x in text.splitlines() if x.strip()][-lines:]
    return " | ".join(x if len(x) <= 200 else x[:90] + " ... " + x[-100:] for x in said)[-n:].strip()


def command_minutes(bound_s: float) -> int:
    """What ``{minutes}`` tells the command: the bound less the margin for ending and reporting, never under a
    minute, and never more than half of a bound shorter than two margins."""
    return max(1, int(max(bound_s - MARGIN_S, bound_s / 2) // _MINUTE_S))


def _task_sources(task: dict, session: Path) -> list[Path]:
    """Where each of ``forge_task``'s artifacts is: a path inside the session, inside the reference stage's own
    directory, or absolute."""
    base = Path(str(task.get("dir") or session))
    out = []
    for name in task.get("artifacts") or []:
        src = Path(str(name))
        out.append(
            src if src.is_absolute() else next((p for p in (session / src, base / src) if p.exists()), base / src)
        )
    return out


#: The default forge's task files (arbor/forge_adapters/kernelforge.py): its instrument, and the names that are not
#: the kernel.
TASK_DRIVER, TASK_NOT_KERNEL = "driver.py", ("driver.py", "graph_harness.py")


def startable(config: dict, session_dir, task: dict | None) -> str | None:
    """Why the forge cannot start from what the reference stage left (``forge_task``), or None.

    Nothing left is no start for any forge. With the default command the files must be KernelForge's task: a
    ``driver.py`` and one kernel file (``*_kernel.py``, or the one Python file that is neither the driver nor the
    graph harness), each cited as a file among the reference stage's artifacts. A command of the config's own is
    taken at its word. The lane asks this before it forges and when it judges a reference stage with the forge on:
    a task that cannot start fails every forge in seconds."""
    files = [p.name for p in _task_sources(task or {}, Path(session_dir)) if p.is_file()]
    if not files:
        return "the reference stage left no file for the forge to start from"
    if not default_adapter(config):
        return None
    said = "the reference stage's artifacts hold " + ", ".join(sorted(files)[:8])
    if TASK_DRIVER not in files:
        return (
            f"the forge's task has no `{TASK_DRIVER}`: {said}. KernelForge starts from a kernel file "
            f"(`<op>_kernel.py`), `{TASK_DRIVER}`, `graph_harness.py` and `program.md` "
            f"(the kernels skill's forge.md)"
        )
    named = sorted(f for f in files if f.endswith("_kernel.py"))
    kernels = named or sorted(f for f in files if f.endswith(".py") and f not in TASK_NOT_KERNEL)
    if len(kernels) != 1:
        return (
            f"the forge's task must hold one kernel file (`<op>_kernel.py`) beside `{TASK_DRIVER}`: found "
            f"{', '.join(kernels) or 'none'}"
        )
    return None


#: A line of a driver's bench output (KernelForge's drivers print one a case in bench mode): ``case_ms: <case> <ms>``.
CASE_LINE = re.compile(r"^\s*case_ms:\s*(\S+)\s+[-+0-9.eE]+\s*$", re.MULTILINE)
#: The largest cited file read for those lines: a bench's output is small, and a weight file is not one.
CASE_FILE_BYTES = 2_000_000


def task_cases(config: dict, session_dir, task: dict | None) -> int | None:
    """How many cases the forge's task times: the distinct names on the ``case_ms:`` lines of the driver's own bench
    output, in whichever file cited among the reference stage's artifacts has the most. None when no cited file has
    such a line, and for a command of the config's own, whose task Arbor does not know.

    A forge optimises exactly the cases its driver has: a task with one case buys a kernel for one shape, which may
    be slower at the others the server runs. The lane asks this when it judges a reference stage with the forge on."""
    if not default_adapter(config):
        return None
    most = None
    for path in _task_sources(task or {}, Path(session_dir)):
        try:
            if not path.is_file() or path.suffix == ".py" or path.stat().st_size > CASE_FILE_BYTES:
                continue
            names = set(CASE_LINE.findall(path.read_text(encoding=_UTF8, errors="replace")))
        except OSError:
            continue
        if names and (most is None or len(names) > most):
            most = len(names)
    return most


def _stage_task(task: dict, session: Path, into: Path) -> list[str]:
    """Copy what the reference stage left (``forge_task``'s artifacts, paths inside the session or absolute) into the
    forge's task directory; the names copied."""
    copied = []
    for src in _task_sources(task, session):
        if src.is_file():
            shutil.copyfile(src, into / src.name)
            copied.append(src.name)
        elif src.is_dir():
            shutil.copytree(src, into / src.name, dirs_exist_ok=True)
            copied.append(src.name + "/")
    return copied


def record(session_dir, item_id: str) -> dict | None:
    """What ``run`` pinned for an item: ``{"item", "stage", "iteration", "report", "sha256", "measured", "artifacts",
    "workspace", "summary", "seconds"}``; None for an item no forge finished for."""
    try:
        doc = json.loads((where(session_dir) / _safe(str(item_id)) / "record.json").read_text(encoding=_UTF8))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) and doc.get("status") == DONE else None


def verified(rec: dict | None) -> bool:
    """Whether the pinned report is still the one the forge left (its sha256)."""
    try:
        return bool(rec) and _sha256(rec["report"]) == rec["sha256"]
    except (OSError, KeyError, TypeError):
        return False


@dataclasses.dataclass(frozen=True)
class Pass:
    """The campaign's pass a forge is run in: its config, its session, and the iteration."""

    config: dict
    session_dir: str | Path
    iteration: int


class _Forge:
    """One forge of one item: started, polled, and closed by ``run`` (alone) or ``run_wave`` (several at once)."""

    def __init__(self, at: Pass, item: dict, card: int, deadline: float):
        self.config, self.session, self.iteration, self.item = at.config or {}, Path(at.session_dir), at.iteration, item
        self.card, self.deadline, self.t0 = card, deadline, time.time()
        self.container = self.config.get("docker_container") or ws.HOST
        self.task = item.get("forge_task") or {}
        # The rewrite's directory, kept between attempts and stages; and this item's, where its report is pinned.
        self.home = where(self.session) / _safe(str(self.task.get("reference") or item["id"]))
        self.mine = where(self.session) / _safe(str(item["id"]))
        self.pid_file = seen(self.config, self.session, self.home / "forge.pid")
        self.log = self.home / "logs" / f"{_safe(str(item['id']))}.iter{at.iteration}.log"
        self.report = self.mine / "out" / "report.json"
        self.proc, self.out, self.result = None, None, None

    def end(self, status: str, why: str, **more) -> dict:
        self.result = {
            "status": status,
            "why": why,
            "seconds": round(time.time() - self.t0, 1),
            "workspace": str(self.home / _WORKSPACE_DIR),
            "report": None,
            "sha256": None,
            "measured": {},
            "artifacts": [],
            **more,
        }
        if status != DONE:
            self.mine.mkdir(parents=True, exist_ok=True)
            _write(self.mine / "last.json", {**self.result, "item": self.item["id"], "iteration": self.iteration})
        return self.result

    def start(self) -> None:
        """Start the command, or settle at once: a forge of this iteration already pinned, or nothing to start from."""
        for d in (self.home / _TASK_DIR, self.home / _WORKSPACE_DIR, self.home / "logs", self.mine / "out"):
            d.mkdir(parents=True, exist_ok=True)
        if self._forged_earlier() or not self._staged():
            return
        command = self._command()
        if command is not None:
            self._launch(command)

    def _forged_earlier(self) -> bool:
        """A pass that died after its forge: this iteration's pinned record, still whole, is the result."""
        prior = record(self.session, self.item["id"])
        if not (prior and prior.get("iteration") == self.iteration and verified(prior)):
            return False
        self.result = {"status": DONE, "why": "forged earlier in this iteration", **{k: prior.get(k) for k in _CARRIED}}
        return True

    def _staged(self) -> bool:
        """The reference stage's files in the forge's task directory; a failed result where it left none."""
        if _stage_task(self.task, self.session, self.home / _TASK_DIR):
            return True
        self.end(FAILED, "the reference stage left no file for the forge to start from")
        return False

    def _command(self) -> str | None:
        """The config's command filled in for this item, with the adapter it names copied beside the rewrite; None
        once the forge has failed for it."""
        opts = settings(self.config)
        _write(self.mine / "item.json", {k: v for k, v in self.item.items() if k != "forge_task"})
        adapter = self.home / "adapter.py"
        if "{adapter}" in opts["command"]:
            try:
                shutil.copyfile(ADAPTER, adapter)
            except OSError as exc:
                self.end(FAILED, f"the forge's adapter is not in this Arbor ({ADAPTER.name}): {exc}")
                return None
        self.report.unlink(missing_ok=True)
        there = lambda p: shlex.quote(seen(self.config, self.session, p))  # noqa: E731
        left = max(60.0, self.deadline - time.time())
        try:
            return opts["command"].format(
                task=there(self.home / _TASK_DIR),
                workspace=there(self.home / _WORKSPACE_DIR),
                item=there(self.mine / "item.json"),
                report=there(self.report),
                adapter=there(adapter),
                stage=shlex.quote(str(self.item.get("stage") or "")),
                card=self.card,
                minutes=command_minutes(min(opts["minutes"] * _MINUTE_S, left)),
            )
        except (KeyError, IndexError, ValueError) as exc:
            self.end(FAILED, f"`{BLOCK}.command` does not fill in: {exc}")
            return None

    def _launch(self, command: str) -> None:
        """The command on its card, in a session of its own; a failed result where the card cannot be told under
        the run's masks, or the command cannot start."""
        lease = lease_of(self.config, self.card)  # None where no host owns the masks: the card as written
        if lease is not None and physical_card(self.card, gpu_ids=lease) is None:
            masks = ", ".join(f"{name}={os.environ.get(name)!r}" for name in MASKS)
            self.end(
                FAILED,
                f"card {self.card} of the lease {lease} cannot be told under this run's device masks "
                f"({masks}): a forge there could take another lease's card",
            )
            return
        quiet(self.container, ["rm", "-f", self.pid_file])
        argv, cwd, env = launch_argv(
            self.container,
            seen(self.config, self.session, self.home / _WORKSPACE_DIR),
            command,
            self.card,
            Launch(pid_file=self.pid_file, lease=lease),
        )
        self.out = open(self.log, "w")
        try:
            self.proc = subprocess.Popen(
                argv, cwd=cwd, env=env, stdout=self.out, stderr=subprocess.STDOUT, start_new_session=True
            )
        except OSError as exc:
            self.out.close()
            self.end(FAILED, f"the forge could not start: {exc}")

    def signal(self) -> None:
        """SIGTERM to the command where it runs, without waiting."""
        if self.proc is not None:
            quiet(self.container, [_BASH, "-c", f'kill -TERM "$(cat {shlex.quote(self.pid_file)})" 2>/dev/null'])

    def stop(self) -> bool:
        return self.proc is None or stop_task(self.container, self.pid_file, self.proc)

    def poll(self) -> dict | None:
        """The result once the forge has ended, or been stopped at its bound; None while it runs."""
        if self.result is not None:
            return self.result
        if self.proc.poll() is None:
            if time.time() < self.deadline:
                return None
            minutes = (time.time() - self.t0) / _MINUTE_S
            stopped = self.stop()
            self.out.close()
            if not stopped:
                return self.end(
                    STUCK,
                    f"the forge ran past its {minutes:.0f} min and did not stop on SIGTERM: card "
                    f"{self.card} is left to it",
                )
            return self.end(TIMEOUT, f"the forge ran past its {minutes:.0f} min and was stopped")
        self.out.close()
        if self.proc.returncode != 0:
            return self.end(FAILED, f"the forge exited {self.proc.returncode}: {_tail(self.log)}"[:800])
        try:
            doc = json.loads(self.report.read_text(encoding=_UTF8))
            measured = doc["measured"]
            if not isinstance(measured, dict):
                raise ValueError("`measured` is not a map")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return self.end(FAILED, f"the forge left no report Arbor reads at {self.report}: {exc}")
        pinned = self.mine / "report.json"
        shutil.copyfile(self.report, pinned)
        rec = {
            "status": DONE,
            "item": self.item["id"],
            "stage": doc.get("stage") or self.item.get("stage"),
            "iteration": self.iteration,
            "report": str(pinned),
            "sha256": _sha256(pinned),
            "measured": measured,
            "artifacts": [str(a) for a in doc.get("artifacts") or []],
            "workspace": str(self.home / _WORKSPACE_DIR),
            "summary": str(doc.get("summary") or ""),
            "seconds": round(time.time() - self.t0, 1),
            "card": self.card,
            "log": str(self.log),
        }
        if isinstance(doc.get("cost"), dict) and doc["cost"]:
            rec["cost"] = doc["cost"]  # what the forge says it used of its model (the default adapter's)
        if doc.get("read") is True:
            rec["read"] = True  # the command says it forged nothing: it read an earlier result
        _write(self.mine / "record.json", rec)
        (self.mine / "last.json").unlink(missing_ok=True)
        self.result = {
            "status": DONE,
            "why": rec["summary"],
            **{k: rec[k] for k in _CARRIED},
            **({"cost": rec["cost"]} if rec.get("cost") else {}),
            **({"read": True} if rec.get("read") else {}),
        }
        return self.result


def run(at: Pass, item: dict, *, card: int, bound_s: float) -> dict:
    """Run the forge once, in the pass ``at``, for the lane's ``item`` (its ``id``, ``stage`` and gate, and
    ``forge_task``: what the reference stage left), on ``card``, for at most ``bound_s`` seconds.

    Returns ``{"status": "done" | "failed" | "timeout" | "stuck", "why", "seconds", "workspace", "report", "sha256",
    "measured", "artifacts"}``. ``done``: the command exited 0 and left a report Arbor reads, now pinned. ``failed``:
    it did not. ``timeout``: it ran past the bound and was stopped. ``stuck``: it ran past the bound and did not
    stop on SIGTERM, so it may still hold the card. (A wave also answers ``deferred``, for an item it did not
    start.)"""
    return run_wave(at, [item], cards=[card], bound_s=bound_s)[str(item["id"])]


def run_wave(at: Pass, items: list[dict], *, cards: list[int], bound_s: float) -> dict[str, dict]:
    """Forge several items at once, one card each: ``{item id: run's result}``.

    A wave is one forge long: one forge a card, all started together, under ``bound_s``. With more items than
    cards, the first ``len(cards)`` are forged and the rest are ``deferred`` to the next wave: a second batch inside
    the same bound would make the wave two forges long. Two items of one rewrite (its S2 and its S3) share the
    rewrite's directory, so the wave forges the first and defers the second: its turn comes when the first is
    judged. A forge that ended, well or not, stands when the wave is cut: the next wave forges only what is left."""
    deadline = time.time() + max(1.0, float(bound_s))
    out: dict[str, dict] = {}
    queue, taken = [], set()
    for item in items:
        home = _safe(str((item.get("forge_task") or {}).get("reference") or item["id"]))
        if home in taken:
            out[str(item["id"])] = _deferred(
                "another stage of the same rewrite is in this wave: its forge runs when that one is judged"
            )
        elif len(queue) >= len(cards):
            out[str(item["id"])] = _deferred(
                f"the wave has {len(cards)} card(s) and one forge a card: it is forged in the next wave"
            )
        else:
            taken.add(home)
            queue.append(item)
    free, active = list(cards), {}
    try:
        while queue or active:
            while queue and free:
                item, card = queue.pop(0), free.pop(0)
                forge = _Forge(at, item, card, deadline)
                forge.start()
                active[card] = forge
            for card, forge in list(active.items()):
                result = forge.poll()
                if result is None:
                    continue
                out[str(forge.item["id"])] = result
                del active[card]
                if result["status"] != STUCK:
                    free.append(card)
            if active:
                time.sleep(min(POLL_S, max(0.05, deadline - time.time())))
    except BaseException:
        # A stop from outside (SIGTERM raises through the wait) or the caller's own error: no forge may outlive the
        # run that started it, holding its card. Every forge is signalled before any is waited for, so a second stop
        # request during a wait leaves none of them unsignalled.
        for forge in active.values():
            forge.signal()
        for forge in active.values():
            try:
                forge.stop()
            except BaseException:  # the first stop is what goes on up
                # A further stop that lands while the record is written is dropped like one that lands in the stop
                # itself: the forges after this one are still waited for. So is an error of a log handler the host
                # set: out of here it would reach the forge step as a forge that could not be run, and the stop
                # that is going on up would be lost. What a handler raises cannot be listed, hence the mark.
                with contextlib.suppress(BaseException):  # broad-suppress: a second stop, or the host's log handler
                    log.debug("a forge's stop was cut short by a second stop", exc_info=True)
        raise
    return out


def _deferred(why: str) -> dict:
    return {
        "status": DEFERRED,
        "why": why,
        "seconds": 0.0,
        "workspace": None,
        "report": None,
        "sha256": None,
        "measured": {},
        "artifacts": [],
    }


def reads(config: dict, session_dir, item: dict) -> bool:
    """Whether a call of ``run`` for this item would only read a result that is already there, in minutes: with the
    default command, the rewrite's workspace holds a finished campaign not yet reported for the item's stage (a
    rewrite's S3 after its S2). False for a command of the config's own, and when it cannot be told."""
    if not default_adapter(config):
        return False
    try:
        mark = json.loads(_home(session_dir, item).joinpath(_WORKSPACE_DIR, *ADAPTER_MARK).read_text(encoding=_UTF8))
    except (OSError, ValueError):
        return False
    return isinstance(mark, dict) and str(item.get("stage") or "") not in (mark.get("reported") or [])


def _home(session_dir, item: dict) -> Path:
    """The rewrite's forge directory for an item, as ``run`` would use it. With the item's ``forge_task`` it is named
    for the reference stage's item. A caller that asks before it has built the task (the estimate, the lane's rule
    for a forge that waits) gives the map's item alone: the directory is then the one a forge of an item this one
    comes after (its ``after``) worked in, as its record says. A rewrite's S3 comes after its S2."""
    reference = (item.get("forge_task") or {}).get("reference")
    if reference:
        return where(session_dir) / _safe(str(reference))
    for dep in item.get("after") or []:
        rec = record(session_dir, str(dep))
        name = Path(str((rec or {}).get("workspace") or "")).parent.name
        if name:
            return where(session_dir) / name  # by name: the record's path is the host's that forged it
    return where(session_dir) / _safe(str(item.get("id") or ""))


def fresh(session_dir, item_id: str, since: int) -> dict | None:
    """The item's pinned forge when it is from iteration ``since`` or later and still the one the forge left: a
    wave that forged the item ahead of its turn. None otherwise."""
    rec = record(session_dir, item_id)
    return rec if rec and int(rec.get("iteration") or -1) >= since and verified(rec) else None


def prompt_block(rec: dict) -> str:
    """What the agent's turn is told the forge left for its item."""
    measured = ", ".join(f"{k} = {v}" for k, v in (rec.get("measured") or {}).items()) or "nothing"
    lines = [
        f"## The forge's result for {rec.get('item')} ({rec.get('stage')})",
        "",
        "A forge ran before this turn and did this stage's work. Do not write the kernel again.",
        f"- **What it measured:** {measured}.",
        f"- **Its report,** pinned: `{rec.get('report')}` (sha256 `{str(rec.get('sha256'))[:16]}`). The stage is "
        f"judged from this file, not from the numbers you declare, but for a gate measure no report holds: "
        f"that one is yours, measured on the served tree.",
        f"- **Its directory:** `{rec.get('workspace')}`, kept for this rewrite's later stages.",
    ]
    if rec.get("artifacts"):
        lines.append("- **What it left:** " + ", ".join(f"`{a}`" for a in rec["artifacts"]) + ".")
    if rec.get("summary"):
        lines.append(f"- **In its words:** {rec['summary']}")
    lines += [
        "",
        (
            "Declare the stage on its `STAGE:` line from the report, with the report among its artifacts. "
            "Read the kernel it left before you declare: a later stage wires it into the served tree."
        ),
    ]
    return "\n".join(lines)
