# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Claude_loop: one agent turn through the SDK: its set-up, its stream, its starts while the model is out of reach.

A part of ``arbor.policy.claude_loop``, which gives every name here back but three; import from there. The three are
``_TURN_MODELS``, ``_WAIT_NOTES`` and ``_unreachable``, which a function here binds again (``global``): a
copy in the entry would stay what it was at the import, so they are read and set here.
"""

from __future__ import annotations

import asyncio
import contextvars
import inspect
import logging
import os
import sys
import time
import traceback
from pathlib import Path
from arbor import checkpoints, component
from arbor import outcome as oc
from arbor.records import decisions as _decisions
from arbor.records import turn_metrics as _turn_metrics

from arbor.policy.claude_loop.values import (
    _AGENT,
    _DATACLASS_FIELDS,
    _LINE_JOIN,
    _MINUTE_WHOLE_S,
    _TMP_DIR,
    _TWO_MINUTES_S,
)
from arbor.policy.claude_loop.shapes import _ASKS_NOTHING, _Asks, _Reads, _SetUp, _Stream
from arbor.policy.claude_loop.owed import _owed_hooks

# The entry's logger, by its name: the same one as before the module was a package.
_logger = logging.getLogger("arbor.policy.claude_loop")


# ── SDK wrappers ────────────────────────────────────────────────────────────


def _log_block(prefix: str, block) -> None:
    if hasattr(block, "text") and block.text:
        print(f"[{prefix}] {block.text[:600]}", file=sys.stderr, flush=True)
    elif hasattr(block, "name"):
        inp = getattr(block, "input", {})
        detail = inp.get("command") or inp.get("path") or str(inp)[:120]
        print(f"[{prefix}] TOOL: {block.name} — {detail[:200]}", file=sys.stderr, flush=True)
    elif hasattr(block, "content") and block.content:
        # Tool result
        content = block.content if isinstance(block.content, str) else str(block.content)
        print(f"[{prefix}] RESULT: {content[:400]}", file=sys.stderr, flush=True)


#: The variables the agent CLI reads for the folder it makes its own in, in its order: its own, then the three its
#: runtime reads. With none of them set it takes ``/tmp``.
_AGENT_TMP_ENV = ("CLAUDE_CODE_TMPDIR", "TMPDIR", "TMP", "TEMP")


def _agent_tmp_dir() -> Path:
    """The folder the agent CLI makes ``claude-<uid>`` in: the first of ``_AGENT_TMP_ENV`` the environment sets,
    else ``/tmp``.

    Not ``tempfile.gettempdir()``. Python settles that folder once a process, by trying its candidates in turn
    (``/tmp``, ``/var/tmp``, ``/usr/tmp``, the working folder), so a process that starts when ``/tmp`` cannot be
    written is given another folder for good, and a probe made there says OK of a ``/tmp`` it never looked at.
    The CLI does not move: it takes the folder the environment names, and fails there. It is started with this
    process's environment and the turn's tag, so what is read here is what it will read."""
    for name in _AGENT_TMP_ENV:
        if os.environ.get(name):
            return Path(os.environ[name])
    return Path(_TMP_DIR)


def _report_agent_tmp_health() -> str | None:
    """Log the state of the directory the agent CLI needs, BEFORE it runs; what is wrong with it when it cannot be
    written (the error, as logged), else None.

    The CLI creates ``claude-<uid>`` in its temporary folder (``_agent_tmp_dir``: ``/tmp`` unless the environment
    names another) at startup and dies instantly if it
    cannot. Without a record, the evidence has to be reconstructed after the
    fact from a node that may already be released. One cheap line per
    iteration turns that into a record.

    WHAT THE ERRNO MEANS HERE, because it is the diagnosis. Where Slurm runs
    ``JobContainerType=job_container/tmpfs``, /tmp is a bind mount from a
    PER-JOB path (``/slurm/<jobid>/.<jobid>/_tmp``, as findmnt on a job
    shows). If that bind SOURCE is removed while the mount
    stays, every lookup under /tmp returns ENOENT rather than ENOSPC or
    EACCES. So: ENOENT here points at the mount, a full filesystem would say
    ENOSPC, and permissions would say EACCES. Record which one it actually is.

    This never raises. A health probe that can break the loop it is protecting
    is worse than no probe.
    """
    try:
        folder = _agent_tmp_dir()
        probe = folder / f"claude-{os.getuid()}"
        # The marker first, with its parents: a folder the environment names and nobody has made yet is made here.
        marker = folder / f".arbor-tmp-probe-{os.getpid()}"
        marker.mkdir(parents=True, exist_ok=True)
        marker.rmdir()
        listable = os.path.isdir(folder) and bool(os.listdir(folder) is not None)
        st = os.statvfs(folder)
        free_inodes = st.f_favail
        free_gb = st.f_bavail * st.f_frsize / 1e9
        print(
            f"[arbor] /tmp OK (listable={listable} free={free_gb:.0f}GB "
            f"inodes={free_inodes} agent-dir-exists={probe.exists()} folder={folder})",
            file=sys.stderr,
            flush=True,
        )
        return None
    except OSError as e:
        print(
            f"[arbor] /tmp UNHEALTHY: {e.__class__.__name__} errno="
            f"{getattr(e, 'errno', '?')} {e} — the agent will almost "
            f"certainly fail to start. ENOENT here means the per-job bind "
            f"mount lost its source, not that the disk is full.",
            file=sys.stderr,
            flush=True,
        )
        return f"{e.__class__.__name__} errno={getattr(e, 'errno', '?')}: {e}"
    except Exception as e:  # never break the loop from a health probe
        _logger.debug("the probe of the agent's temporary folder did not run", exc_info=True)
        print(f"[arbor] /tmp probe failed to run: {e}", file=sys.stderr, flush=True)
        return None


class AgentLaunchError(RuntimeError):
    """The agent process failed, carrying whatever it actually said on stderr.

    WHY THIS EXISTS. When the CLI dies at startup the SDK raises an exception
    whose whole text is

        Command failed with exit code 1 (exit code: 1)
        Error output: Check stderr output for details

    -- a message that names a stream nobody was reading. The diagnosis then
    has to be reconstructed from whatever line leaks into the driver's own
    stdout, while the real cause (one `mkdir` errno, for example) is thrown away.

    A failure that is going to abort the campaign should at minimum say what it
    was. The stderr callback below captures it; this exception carries it.
    """


KNOWLEDGE_SKILL = "knowledge:search"


def _knowledge_denials(skills: list[str] | None) -> list[str]:
    """Read deny rules for the knowledge cache and the pages behind search (``arbor.knowledge.cache.denials``:
    the curated KernelForge pages, knowledge/kernelforge/) when the turn loads ``knowledge:search``, so the agent
    asks the search instead of reading raw pages; [] otherwise. A failure to work them out is logged and never
    stops the turn."""
    if not skills or KNOWLEDGE_SKILL not in skills:
        return []
    try:
        from arbor.knowledge import cache, search

        ctx = search.Context.from_env()
        return cache.denials(ctx.sources, ctx.config)
    except Exception as e:  # noqa: BLE001 - a deny rule is a guard, not a precondition
        _logger.debug("the knowledge cache's deny rules were not read: %s", checkpoints.redact(traceback.format_exc()))
        print(
            f"[arbor] knowledge: no Read deny rules for this turn ({type(e).__name__}: {str(e)[:200]})",
            file=sys.stderr,
            flush=True,
        )
        return []


def _skill_options(
    options_cls, skills: list[str] | None, allowed_tools: list[str], plugins: list[str] | None = None
) -> tuple[dict, list[str]]:
    """SDK options for a turn's skills (arbor.lifecycle.turn_skills), and the tools to allow.

    None leaves the options as they were before packs listed skills. A list
    loads the project's settings, so `.claude/skills/` and with it
    `.claude/settings.json` (its trajectory hooks run in the agent too), and
    lets the agent invoke only the listed skills. An SDK without the `skills`
    option gets the Skill tool instead, which cannot narrow the list; one
    without `setting_sources` cannot load skills at all. Both are logged.
    ``plugins`` are the directories of the skill families the pack loads,
    whose skills are named family:skill; an SDK without `plugins` cannot
    load them, which is logged.
    """
    if skills is None:
        return {}, allowed_tools
    params = inspect.signature(options_cls).parameters
    if "setting_sources" not in params:
        print(
            f"[arbor] this claude_agent_sdk cannot load project skills; the pack's skills {skills} are unavailable",
            file=sys.stderr,
            flush=True,
        )
        return {}, allowed_tools
    opts = {"setting_sources": ["project"]}
    if "skills" in params:
        opts["skills"] = list(skills)  # the SDK allows the Skill tool itself
    elif skills:
        print(
            f"[arbor] this claude_agent_sdk has no `skills` option; allowing the "
            f"Skill tool, so every project skill is invocable, not only {skills}",
            file=sys.stderr,
            flush=True,
        )
        allowed_tools = [*allowed_tools, "Skill"]
    if plugins and "plugins" in params:
        opts["plugins"] = [{"type": "local", "path": path} for path in plugins]
    elif plugins:
        print(
            f"[arbor] this claude_agent_sdk has no `plugins` option; the skill families {plugins} are unavailable",
            file=sys.stderr,
            flush=True,
        )
    return opts, allowed_tools


# An agent that cannot reach its model has done nothing, so it is started again before the
# iteration is booked not measured: under a host, a gateway outage of a few minutes made
# three starts in a row fail with ERR_PROXY_TUNNEL, and the not-measured streak ended a long
# run. Connection-level and server-side (5xx, overloaded) errors, and a rate limit (429), which
# heals by waiting as they do. Any other 4xx (a model the CLI does not support) does not, and is not
# retried; a 401 or 403 has a rule of its own, below.
CONNECT_ERRORS = (
    "couldn't connect",
    "could not connect",
    "err_proxy",
    "econnrefused",
    "econnreset",
    "etimedout",
    "enotfound",
    "eai_again",
    "socket hang up",
    "connection error",
    "connect timeout",
    "network error",
    "fetch failed",
    "api error: 429",
    "api error: 500",
    "api error: 502",
    "api error: 503",
    "api error: 504",
    "api error: 529",
    "overloaded",
)
CONNECT_WAIT_ENV = "ARBOR_AGENT_CONNECT_WAIT_S"
CONNECT_WAIT_S = 900.0  # in all, per turn; a component phase's cap still bounds it
CONNECT_BACKOFF_S = (30.0, 60.0, 120.0, 240.0, 300.0)
# A model that answers and refuses the agent before the turn's first word: a 401 or a 403. A wrong key
# does not heal by waiting, and a gateway's network rule does, but over hours (three starts refused
# minutes apart once ended a run as the harness's own failure, and the gateway answered again hours
# later). So the wait is short, a bound of its own, and what serves the case is the end: the iteration
# is not measured because the model was out of reach, and three of them end the run `unreachable`, which
# the same command continues once the model answers.
REFUSED_ERRORS = ("api error: 401", "api error: 403")
REFUSED_WAIT_ENV = "ARBOR_AGENT_REFUSED_WAIT_S"
REFUSED_WAIT_S = _TWO_MINUTES_S  # in all, per turn: 30, 60, 30
CONNECT, REFUSED = "connect", "refused"
# The model name on the assistant message the CLI writes for a failed API call.
SYNTHETIC_MODEL = "<synthetic>"

#: The models this iteration's turns ran on, as the CLI reported them (each assistant message names its model):
#: the iteration's lesson row carries the list as ``agent_models``. A new list per iteration (``_new_turn_models``).
_TURN_MODELS: list[str] = []


def _new_turn_models() -> list[str]:
    global _TURN_MODELS
    _TURN_MODELS = []
    return _TURN_MODELS


def _note_model(model: str) -> None:
    if model not in _TURN_MODELS:
        _TURN_MODELS.append(model)


# The last agent start's connection failure, or None once a turn has reached its model. When the
# not-measured streak ends the run, it says whether the model could be reached (_write_aborted).
_unreachable: str | None = None


def _connect_failure(error: BaseException) -> bool:
    """True when ``error`` says the agent could not reach its model, before it did anything."""
    if getattr(error, "arbor_started", False):
        return False
    text = str(error).lower()
    return any(m in text for m in CONNECT_ERRORS)


def _own_words(error: BaseException) -> str:
    """The error's own text and the CLI's error results, lowercased, without the CLI's stderr trail
    (``_run_claude_once`` joins the three with `` :: stderr: `` and `` :: sdk: ``). The trail holds notices a
    healthy turn prints too (an untrusted workspace's ignored settings, a model's alias): they say nothing of how
    the model answered."""
    head, _, rest = str(error).partition(" :: stderr: ")
    return f"{head} {rest.partition(' :: sdk: ')[2]}".lower()


def _refusal(error: BaseException) -> bool:
    """True when ``error`` says the model answered and refused the agent (a 401, a 403), before it did anything."""
    if getattr(error, "arbor_started", False):
        return False
    said = _own_words(error)
    return any(m in said for m in REFUSED_ERRORS)


def _reach_failure(error: BaseException) -> str | None:
    """Why a turn's start did not get to its model: ``CONNECT`` (no answer, a 5xx, a rate limit), ``REFUSED`` (a
    401 or 403), or None for any other failure, which no wait is spent on."""
    if _connect_failure(error):
        return CONNECT
    return REFUSED if _refusal(error) else None


def _connect_wait_budget() -> float:
    try:
        return max(0.0, float(os.environ.get(CONNECT_WAIT_ENV, CONNECT_WAIT_S)))
    except ValueError:
        return CONNECT_WAIT_S


def _refused_wait_budget() -> float:
    try:
        return max(0.0, float(os.environ.get(REFUSED_WAIT_ENV, REFUSED_WAIT_S)))
    except ValueError:
        return REFUSED_WAIT_S


#: The notes of the iteration whose turns are running (``_waits_into``): where the time a turn waited for its model
#: is added up, as the row's ``model_wait_s``. None outside an iteration: a map's or a round end's turn notes none.
_WAIT_NOTES: dict | None = None
MODEL_WAIT = "model_wait_s"


def _waits_into(notes: dict | None) -> None:
    """Name the notes this iteration's turns add their waits to (the iteration's own, from its start)."""
    global _WAIT_NOTES
    _WAIT_NOTES = notes


def _model_waited(seconds: float) -> None:
    """Add ``seconds`` a turn waited before starting again, for a model out of reach or refusing, to the
    iteration's row. A row with no wait has no such key."""
    if _WAIT_NOTES is not None and seconds > 0:
        _WAIT_NOTES[MODEL_WAIT] = round(float(_WAIT_NOTES.get(MODEL_WAIT) or 0.0) + seconds, 1)


class _Reach:
    """Whether one turn has reached its model yet, for the bound on a proposing turn (``_turns_within``).

    A turn that goes through ``_run_claude_starts`` says ``waits()`` as it starts: from then on it has not reached
    its model, until ``reached()`` at the first message a model wrote (``_run_claude_once``). ``at``: when that was
    (time.monotonic). A turn that says neither (a stand-in for ``_run_claude``) is taken to run from its start."""

    def __init__(self):
        self.waiting, self.at = False, None
        self.contact = asyncio.get_running_loop().create_future()

    def waits(self) -> None:
        self.waiting = self.at is None

    def reached(self) -> None:
        if self.at is None:
            self.waiting, self.at = False, time.monotonic()
            if not self.contact.done():
                self.contact.set_result(None)


#: The ``_Reach`` of the proposing turn that runs under the config's ``agent_turn_minutes``; None for any other turn,
#: and in a run without the key. A turn's task takes it from the context it was started in.
_REACH: contextvars.ContextVar = contextvars.ContextVar("arbor_turn_reach", default=None)


def _turn_dirs(session_dir, workspace: str) -> list[str]:
    """The directories an iteration's turn writes in: its session, and the workspace it edits (a host's worktree is
    outside the Arbor checkout)."""
    return [str(session_dir)] + ([str(workspace)] if workspace else [])


async def _run_claude(
    prompt: str, cwd: str, allowed_tools: list[str], label: str = _AGENT, asks: _Asks = _ASKS_NOTHING
) -> str:
    """One agent turn (``_run_claude_starts``), metered: what it spent over all its starts is written to the
    session's metrics when it ends, however it ends (arbor/records/turn_metrics.py). The meter reads the turn's messages
    and changes nothing of the turn. ``asks``: what the turn asks beside its prompt (``_Asks``); a keyword that is
    not a parameter of this function is refused, as Python refuses one."""
    meter, token = _turn_metrics.begin(label)
    # What this prompt asks the agent to state, on the turn's line; and, where it asks for no pick, the loop's
    # reason. The loop's reason wins: it gave the prompt no lines for a pick, so a form the prompt quotes all the
    # same (a host's note, an earlier turn's echo) asks for none, and the turn owes none.
    not_asked = asks.not_asked
    meter.said.asked = [kind for kind in _decisions.asked_in(prompt) if not (not_asked and kind == _decisions.PICK)]
    meter.said.not_asked = not_asked
    try:
        return await _run_claude_starts(prompt, cwd, allowed_tools, label, asks)
    finally:
        _turn_metrics.end(meter, token)


async def _run_claude_starts(
    prompt: str, cwd: str, allowed_tools: list[str], label: str = _AGENT, asks: _Asks = _ASKS_NOTHING
) -> str:
    """One agent turn. A start that cannot reach the model is retried with backoff, up to
    ``ARBOR_AGENT_CONNECT_WAIT_S`` (900 s) in all, before the error reaches the caller; one the model refuses (a
    401, a 403) up to ``ARBOR_AGENT_REFUSED_WAIT_S`` (120 s). Each has its own bound within the turn, and what was
    waited is on the iteration's row (``model_wait_s``).

    ``asks.owed``: what the turn owes (``_Owes``), which the turn fills: its Skill and Read calls, and how often its
    end was held. The turn's output stays a string, as every caller and stub of this function expects.

    ``asks.uses``: the iteration's record of the skills its own turns used (arbor/records/usage.py ``Turns``), which the turn
    adds to from the main agent's tool calls as they are read.

    ``asks.dirs``: directories the turn may write in beside ``cwd`` (the SDK's ``add_dirs``): the session's, and for
    an iteration's turns the workspace's (``_turn_dirs``), when they are not under the Arbor checkout. ``acceptEdits``
    accepts edits inside the working directories only, and a turn has no one to ask: a standalone session outside the
    checkout had the worker-summary skill's Write refused, and under a host every Write of a new
    file into the workspace was."""
    global _unreachable
    # The search's log names the turn a call was made from (arbor/knowledge/search.py): the turn's shell reads this.
    os.environ["ARBOR_KNOWLEDGE_TURN"] = label
    reach = _REACH.get()
    if reach is not None:  # the turn's own bound does not count until the turn has reached its model
        reach.waits()
    budgets = {CONNECT: _connect_wait_budget(), REFUSED: _refused_wait_budget()}
    waited, tries, attempt = {CONNECT: 0.0, REFUSED: 0.0}, {CONNECT: 0, REFUSED: 0}, 0
    while True:
        attempt += 1
        try:
            out = await _run_claude_once(prompt, cwd, allowed_tools, label, asks)
            _unreachable = None
            return out
        except Exception as e:
            # Set before the wait: a component phase's cap can cancel the wait itself.
            kind = _reach_failure(e)
            _unreachable = str(e)[:200] if kind else None
            if not kind or waited[kind] >= budgets[kind]:
                raise
            tries[kind] += 1
            budget = budgets[kind]
            wait = min(CONNECT_BACKOFF_S[min(tries[kind], len(CONNECT_BACKOFF_S)) - 1], budget - waited[kind])
            what = "its model refused the agent" if kind == REFUSED else "the agent could not reach its model"
            print(
                f"[arbor] {label}: {what} ({str(e)[:200]}); "
                f"starting it again in {wait:.0f} s (attempt {attempt + 1}, "
                f"{waited[kind] / _MINUTE_WHOLE_S:.1f} of {budget / _MINUTE_WHOLE_S:.0f} min waited)",
                file=sys.stderr,
                flush=True,
            )
            began, slept = time.monotonic(), False
            try:
                await asyncio.sleep(wait)
                slept = True
            finally:
                # A phase's cap can cancel the wait: the row then says what was waited, not what was planned.
                _model_waited(wait if slept else time.monotonic() - began)
            waited[kind] += wait


async def _set_up_turn(options_cls, cwd: str, allowed_tools: list[str], label: str, asks: _Asks) -> _SetUp:
    """The set-up of one start of a turn through the agent SDK (``_SetUp``): the options made of the SDK's
    ``options_cls`` (its ``ClaudeAgentOptions``) for what the turn asks, the turn's tag, the container's processes
    as they are before the turn, and the pinned model."""
    skills, plugins, dirs, owed = asks.skills, asks.plugins, asks.dirs, asks.owed
    # Bounded on purpose: this is a crash trail, not a log. A CLI that fails at
    # startup emits a handful of lines; one that is merely chatty must not be
    # able to grow the driver's memory across a 24 h campaign.
    stderr_lines: list[str] = []

    def _capture_stderr(line: str) -> None:
        line = (line or "").rstrip()
        if not line:
            return
        if len(stderr_lines) < 200:
            stderr_lines.append(line)

    skill_opts, allowed_tools = _skill_options(options_cls, skills, allowed_tools, plugins)
    deny = _knowledge_denials(skills)
    # Every process the turn starts carries the turn's tag, so what it leaves running is stopped when it ends
    # (arbor/execute/turns.py). An SDK without `env` runs the turn untagged, as before.
    from arbor.execute import turns

    tag = turns.new_tag(label)
    tagged = "env" in getattr(options_cls, _DATACLASS_FIELDS, {})
    # Standalone, what the turn starts inside the container through `docker exec` carries no tag: the container's
    # processes are listed now, and what is new when the turn ends is stopped there.
    box = turns.CONTAINER if label not in turns.KEPT else None
    before = await asyncio.to_thread(turns.container_procs, box) if box else None
    # The agents' model, when the config pins one (`agent_model`, arbor/policy/prompts.py); else the CLI's default.
    from arbor.policy import prompts as _prompts

    pinned = _prompts.agent_model()
    pin = pinned if pinned and "model" in getattr(options_cls, _DATACLASS_FIELDS, {}) else None
    # A turn that owes skills (arbor/lifecycle/owed.py): its Skill and Read calls are recorded, and its end is held while one
    # is unused.
    hooks = _owed_hooks(owed, options_cls)
    options = options_cls(
        cwd=cwd,
        allowed_tools=allowed_tools,
        permission_mode="acceptEdits",
        stderr=_capture_stderr,
        **skill_opts,
        **({"add_dirs": [str(d) for d in dirs]} if dirs else {}),
        **({"disallowed_tools": deny} if deny else {}),
        **({"env": {turns.TURN_ENV: tag}} if tagged else {}),
        **({"model": pin} if pin else {}),
        **({"hooks": hooks} if hooks else {}),
    )
    return _SetUp(options, tag, tagged, box, before, pinned, stderr_lines)


def _note_message_model(message, reads: _Reads, stream: _Stream) -> None:
    """Tell the turn's meter of a message of its stream and, where a model wrote the message, the turn's reach;
    note that model's name for the iteration's row, and say once a name when it is not the pinned model."""
    from arbor.policy import prompts as _prompts

    label, pinned, meter, reach, warned = reads.label, reads.pinned, reads.meter, reads.reach, stream.warned
    if meter is not None:
        meter.saw(message)
    used = getattr(message, "model", None)
    if (
        reach is not None and used is not None and used != SYNTHETIC_MODEL and not getattr(message, "is_error", False)
    ):  # the CLI's error result is not a model's word
        reach.reached()  # a model wrote this message: from here the turn's own bound counts
    if isinstance(used, str) and used and used != SYNTHETIC_MODEL:
        _note_model(used)
        if not _prompts.model_matches(pinned, used) and used not in warned:
            warned.add(used)
            print(
                f"[arbor] WARNING: the {label} turn ran on {used}, not the pinned agent_model {pinned}",
                file=sys.stderr,
                flush=True,
            )


def _note_loaded_skills(message, reads: _Reads) -> None:
    """At the ``init`` message of a turn's stream: say which of the turn's skills the CLI loaded, and add to what
    the turn's dues miss (``_Owes.missing``) each owed skill the turn cannot use."""
    label, skills, owed = reads.label, reads.asks.skills, reads.asks.owed
    if skills and getattr(message, "subtype", None) == "init":
        # The SDK's own account of what loaded, checked once per run.
        # Its list is every skill the CLI discovered (the project's
        # and the CLI's bundled ones); the `skills` option hides the
        # rest from the model and the Skill tool refuses them, so the
        # agent can use only the listed ones that were found.
        loaded = (getattr(message, "data", None) or {}).get("skills") or []
        names = {s if isinstance(s, str) else (s.get("name") if isinstance(s, dict) else None) for s in loaded} - {None}
        enabled = [s for s in skills if s in names]
        missing = [s for s in skills if s not in names]
        print(
            f"[arbor] {label} skills: {enabled} (of {len(names)} discovered)"
            + (f"; MISSING {missing}" if missing else ""),
            file=sys.stderr,
            flush=True,
        )
        if owed is not None:
            # A skill the turn did not load cannot be used, so the turn is not held for it: one the CLI did
            # not find, and one owed that is not among the turn's skills at all.
            owed.missing.update(missing)
            owed.missing.update(e["skill"] for e in owed.entries if e["skill"] not in enabled)
    elif owed is not None and not skills and getattr(message, "subtype", None) == "init":
        owed.missing.update(e["skill"] for e in owed.entries)  # a turn with no skills can use none


def _note_cli_error(message, stream: _Stream) -> None:
    """Keep and say the CLI's own error result, when a message of a turn's stream is one."""
    if getattr(message, "is_error", False):
        err_msg = getattr(message, "result", str(message))
        stream.sdk_errors.append(str(err_msg)[:300])
        print(f"[arbor] SDK error: {err_msg}", file=sys.stderr, flush=True)


def _read_content_blocks(message, reads: _Reads, stream: _Stream) -> None:
    """A message's content blocks, each logged: an assistant's text is the turn's output, the synthetic model's is
    an error of the CLI's, any other text is counted as not the agent's, and a tool call of the turn's own is told
    to the turn's record of uses."""
    label, uses = reads.label, reads.asks.uses
    if hasattr(message, "content"):
        # The CLI reports a failed API call as an assistant message of its own, from
        # the model "<synthetic>" ("API Error: Couldn't connect through your proxy"):
        # not the agent's words, so neither its output nor a sign that the turn started.
        # Counted as text, it made every gateway outage look like a turn that did work,
        # which is never retried.
        model = getattr(message, "model", None)
        synthetic = model == SYNTHETIC_MODEL
        # Only an assistant's message is the agent's, and it is the one kind that carries a model (a user's
        # has no such field). The CLI puts words of its own into the stream as a user's message with a
        # text block: after a response cut off mid-stream, the line that asks the model to resume; a
        # sub-agent's prompt; a skill's text. Those are not the turn's output: the loop parses that output
        # for the agent's tokens, and a turn that produced only such a line did no work. A model named
        # with an empty string (a gateway that sends no name) is still an assistant's.
        agents = model is not None and not synthetic
        # A message inside a sub-agent names the call that started it: its tool calls are not the turn's own.
        own = uses is not None and not getattr(message, "parent_tool_use_id", None)
        for block in message.content:
            if hasattr(block, "text"):
                if synthetic:
                    stream.sdk_errors.append(block.text[:300])
                elif agents:
                    stream.text_parts.append(block.text)
                elif block.text:
                    stream.not_agents += 1
            elif own and hasattr(block, "name"):
                uses.saw(block.name, getattr(block, "input", None))
            _log_block(label, block)


def _read_message(message, reads: _Reads, stream: _Stream) -> None:
    """What is done with one message of a turn's stream, in this order: its model, the skills the turn loaded, the
    CLI's error, its content blocks. What the stream leaves is kept in ``stream``."""
    _note_message_model(message, reads, stream)
    _note_loaded_skills(message, reads)
    _note_cli_error(message, stream)
    _read_content_blocks(message, reads, stream)


def _stream_error(e: Exception, stderr_lines: list[str], stream: _Stream) -> Exception:
    """The error to raise for ``e``, which ended a turn's stream: ``e`` itself where the CLI left no line on its
    stderr and no error result, else an ``AgentLaunchError`` of ``e``'s words with the stderr's last lines, each
    printed, and the CLI's last error results. Either says in ``arbor_started`` whether the turn produced text."""
    text_parts, sdk_errors = stream.text_parts, stream.sdk_errors
    started = bool(text_parts)
    if not stderr_lines and not sdk_errors:
        e.arbor_started = started
        return e
    trail = _LINE_JOIN.join(stderr_lines[-12:])
    for line in stderr_lines[-12:]:
        print(f"[arbor] agent stderr: {line}", file=sys.stderr, flush=True)
    sdk = f" :: sdk: {_LINE_JOIN.join(sdk_errors[-3:])}" if sdk_errors else ""
    err = AgentLaunchError(f"{e} :: stderr: {trail}{sdk}")
    err.arbor_started = started
    return err


async def _stop_what_turn_left(setup: _SetUp, label: str) -> None:
    """Stop what a turn started and left running, as it ends: on this host by the turn's tag, and in the container
    what is new since the turn's start. Each says what it stopped."""
    from arbor.execute import turns

    tag, tagged, box, before = setup.tag, setup.tagged, setup.box, setup.before
    if tagged:
        stopped, running = await asyncio.to_thread(turns.end_turn, tag, label)
        if stopped:
            print(
                f"[arbor] {label}: stopped {len(stopped)} process(es) the turn left running: {stopped[:8]}"
                + (f"; still running after SIGTERM: {running[:8]}" if running else ""),
                file=sys.stderr,
                flush=True,
            )
    if before is not None:
        stopped, running = await asyncio.to_thread(turns.end_container_turn, before, box, label)
        if stopped:
            print(
                f"[arbor] {label}: stopped {len(stopped)} process(es) the turn left running in {box}: "
                f"{stopped[:8]}" + (f"; still running after SIGTERM: {running[:8]}" if running else ""),
                file=sys.stderr,
                flush=True,
            )


def _turn_output(stream: _Stream, label: str) -> str:
    """A turn's output once its stream has ended: the agent's text blocks, joined. A stream that left an error of
    the CLI's and no word of the agent's raises ``AgentLaunchError``, and one whose only text came in messages
    that are not an assistant's says so."""
    text_parts, sdk_errors, not_agents = stream.text_parts, stream.sdk_errors, stream.not_agents
    if not text_parts and sdk_errors:
        # A turn with no word of the agent's that ended on the CLI's error alone is a start
        # that failed, whether or not the CLI then exited non-zero.
        err = AgentLaunchError(f"the agent's turn ended in an error :: sdk: {_LINE_JOIN.join(sdk_errors[-3:])}")
        err.arbor_started = False
        raise err
    if not text_parts and not_agents:
        # An empty output is read as a turn that said nothing. If text was in the stream and none of it was
        # counted, say so: a client that sent the agent's words in another kind of message would look the same.
        print(
            f"[arbor] {label}: the turn's output is empty: {not_agents} text block(s) came in messages that "
            f"carry no model (a user's, which the CLI writes), and none in an assistant's",
            file=sys.stderr,
            flush=True,
        )

    # NEWLINE, not "". Separate text blocks are separate chunks and a block does
    # not reliably end in one. Gluing them runs the last line of one block into
    # the first line of the next, so a `CLASS: PROBE` that starts its own block
    # lands MID-LINE -- invisible to the anchored parsers below, which then read
    # the default B, miss the read-only probe path, and record "REVERT: no changes".
    return "\n".join(text_parts)


async def _run_claude_once(prompt: str, cwd: str, allowed_tools: list[str], label: str, asks: _Asks) -> str:
    owed = asks.owed
    meter = _turn_metrics.current()  # the turn's account (arbor/records/turn_metrics.py); None for a bare start
    reach = _REACH.get()  # the proposing turn's, under the config's bound on one turn; else None
    if meter is not None:
        meter.start()
    if component.other_agent_backend():
        if owed is not None:
            owed.unchecked_why = "this agent backend has no Skill tool and no hooks"
        from arbor.policy.openai_backend import run

        return await asyncio.to_thread(run, prompt, cwd, allowed_tools, label)

    from claude_agent_sdk import ClaudeAgentOptions, query

    setup = await _set_up_turn(ClaudeAgentOptions, cwd, allowed_tools, label, asks)
    reads, stream = _Reads(label, asks, setup.pinned, meter, reach), _Stream()
    try:
        async for message in query(prompt=prompt, options=setup.options):
            _read_message(message, reads, stream)
    except Exception as e:
        # Re-raise with the stderr attached rather than swallowing it. The
        # caller records this string in session.json and in ABORTED.md, so
        # whatever lands here is what a human reads days later. `arbor_started`
        # says the turn produced text: _run_claude never starts such a turn again.
        err = _stream_error(e, setup.stderr_lines, stream)
        if err is e:
            raise
        raise err from e
    finally:
        await _stop_what_turn_left(setup, label)
    return _turn_output(stream, label)


#: ABORTED.md's heading, by whose doing the run stopped (the last row's ``by``); the harness's for any other.
HARNESS_HEAD = "# Harness failure"
_ABORTED_HEADS = {oc.AGENT: "# The agent's turns", oc.ENVIRONMENT: "# The node"}


def _write_aborted(
    session_dir_p: Path, msg: str, cause: str | None = None, by: str | None = None, node: str | None = None
) -> None:
    """ABORTED.md, which ends the run: a broken harness, or, when the last agent start could
    not reach its model, component.UNREACHABLE_HEAD, on which a component run exits 3 so the
    host resumes it once the model answers again (a gateway outage, for one). ``cause`` and
    ``by``: what ended it and whose fault, as the classifier names them (arbor/outcome.py), on a
    line of their own that the exit record reads (``component.aborted_cause``). ``node``: the node it stopped on,
    so that a start elsewhere knows it is elsewhere (``component.clear_other_node``). The heading names whose it
    is too (``_ABORTED_HEADS``): a reader starts there."""
    said = f"{component.cause_line(cause, by, node)}\n\n" if cause and by else ""
    if _unreachable:
        refused = any(m in _unreachable.lower() for m in REFUSED_ERRORS)
        text = (
            f"{component.UNREACHABLE_HEAD}\n\n{said}"
            f"{'The model refused the agent' if refused else 'The model could not be reached'}: "
            f"{_unreachable}\n{msg}\n"
        )
    else:
        text = f"{_ABORTED_HEADS.get(by, HARNESS_HEAD)}\n\n{said}{msg}\n"
    (session_dir_p / "ABORTED.md").write_text(text)


def _agent_symptom() -> str:
    """Why an agent's turn raised: its model was out of reach (the last start could not connect, or the model
    refused the agent), or anything else."""
    return oc.AGENT_UNREACHABLE if _unreachable else oc.AGENT_FAILED
