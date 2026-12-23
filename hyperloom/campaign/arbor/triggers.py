# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Arbor fires its lifecycle's events (arbor/lifecycle/__init__.py ``EVENTS``): each is journaled, the pack's ``trigger`` skills
for it run, and a host's callbacks for it are called. None of them holds the session up, unless a skill says
``blocking: true``.

- **The journal:** ``<session>/lifecycle.jsonl`` gets ``{at, kind: "event", name, iteration, ...}``, the feed a host
  follows (docs/hosts.md).
- **Trigger skills:** the pack's ``triggers:`` lists them by event.
  - **How each runs:** in an agent turn of its own, in a process of its own (``python3 -m arbor.triggers run ...``),
    dispatched as ``/<skill> <brief>``. Its log is under ``<session>/runs/``, and its end goes to the journal (kind
    ``trigger``): ``done``, or ``no_output`` when a file it declares (``metadata.arbor.produces``) is not there, with
    the files and its reply's last line (a skill that declined says why there).
  - **A blocking skill** (``metadata.arbor.blocking: true``) runs to its end before the session goes on: for at most
    ``BLOCKING_TIMEOUT_S``, and no longer than the time the session has left (``budget_s``: a host's deadline, a
    time budget). With under ``BLOCKING_MIN_S`` left it is skipped, and the journal says so.
  - **On ``end``:** a skill runs at the campaign's end only (arbor/interface.py ``campaign_ended``). ``end`` fires at
    every command's end since ``arbor.host`` 2.3, and one that hands over, pauses or can be resumed skips its skills,
    which the journal says.
- **Callbacks:** commands the config names for an event, ``"callbacks": {"<event>": [<command>, ...]}``.
  - **Where:** a top-level ``callbacks`` block, read in any mode (a standalone campaign's own commands, such as
    ``python3 -m arbor.collect kb`` at ``end``), and a host's component block, read in component mode. Under a host
    both apply, the component block's commands first. Each block is checked when the config loads.
  - **A command** is one of arbor/measure/commands.py's forms: a string (split as a shell would, never run by one), a list of
    arguments, or ``{"shell": "<line>"}``, a line bash runs. ``{event}``, ``{session}`` and ``{seq}`` in it are filled
    (arbor.host 2.11); any other text, other braces included, is kept.
  - **How it runs:** started without waiting for it, with ``ARBOR_EVENT``, ``ARBOR_SESSION`` and ``ARBOR_EVENT_JSON``
    (the journal entry) in its environment. On ``end`` it runs at every command's end: the entry's ``outcome`` says
    whether the campaign ended, which the KB export checks (``python3 -m arbor.collect kb``).
  - **Each call** goes to the journal (kind ``callback``): its form and program, never its arguments.
  - **A callback on a retired event** (``lifecycle.RETIRED_EVENTS``, which never fired) is a warning at the start, for
    one release, and then refused as any unknown event is.

**Every event fires** (``FIRED``): ``review_decided`` when the review gate's decision is read, ``map_exhausted`` when a
map round closes every direction, and ``deadline_near`` before the last iteration that fits a host's deadline, from
arbor.host 2.11, beside the rest.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import subprocess
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path

from arbor import checkpoints, lifecycle, rawline
from arbor.lifecycle import conflicts
from arbor.measure import commands

#: Named so because a function here has a ``log`` of its own (a skill's log file).
_logger = logging.getLogger(__name__)

#: The journal's kinds this module writes (arbor/lifecycle/__init__.py ``KINDS``).
_EVENT, _TRIGGER = lifecycle.KIND_EVENT, lifecycle.KIND_TRIGGER
#: Events the driver fires: every one of ``lifecycle.EVENT_NAMES`` (since arbor.host 2.11).
FIRED = (
    "session_start",
    "review_decided",
    "map_set",
    "map_exhausted",
    "iteration_start",
    "keep",
    "revert",
    "probe",
    "invalid",
    "agent_failed",
    "round_end",
    "deadline_near",
    "stretch_end",
    "message",
    "repin",
    "end",
)
#: How long a blocking trigger skill may take before the session goes on without it.
BLOCKING_TIMEOUT_S = 1800
#: The least time left in which a blocking trigger skill still starts: one agent turn's worth.
BLOCKING_MIN_S = 60
#: What a callback finds in its environment: the event's name, the session directory, the journal entry as JSON
#: (``arbor.event/1``). The host contract lists them (arbor/interface.py).
CALLBACK_ENV = ("ARBOR_EVENT", "ARBOR_SESSION", "ARBOR_EVENT_JSON")
#: How a process is started without waiting for it, and run to its end: read when an event fires, so a test can
#: replace them here.
SPAWN = subprocess.Popen
RUN = subprocess.run


def callback_errors(callbacks: object, where: str = "component.callbacks") -> list[str]:
    """What is wrong with a ``callbacks`` block; ``where`` names the block in each message."""

    if not isinstance(callbacks, dict):
        return [f"{where} must map events to commands: {callbacks!r}"]
    errors = []
    for event, listed in callbacks.items():
        if event not in lifecycle.EVENT_NAMES and event not in lifecycle.RETIRED_EVENTS:
            errors.append(f"{where}: unknown event {event!r} (events: {', '.join(lifecycle.EVENT_NAMES)})")
        elif not isinstance(listed, list) or not listed or not all(commands.parse(c) for c in listed):
            errors.append(
                f'{where}.{event} must be a list of commands (strings, argument lists or {{"shell": "<line>"}})'
            )
    return errors


def callback_warnings(config: dict) -> list[str]:
    """What a start says of a config's callbacks, and goes on: one on a retired event, which never fires."""

    return [
        f"{where}: {event} is a retired event, {lifecycle.RETIRED_EVENTS[event]}: its commands never run (a "
        f"warning for this release; an unknown event after it)"
        for where, block in _blocks(config or {})
        for event in block
        if event in lifecycle.RETIRED_EVENTS
    ]


def _blocks(config: dict) -> list[tuple[str, dict]]:
    """The callbacks blocks that apply, by where they are: the component block's (component mode only), the
    top-level block's (any mode), then Arbor's own, which a start sets in the loaded config (``_callbacks``: the local
    KB's collector, arbor/collect/kb/service.py)."""

    found = [("callbacks", config.get("callbacks") or {}), ("_callbacks", config.get("_callbacks") or {})]
    if str(config.get("mode") or "").strip().lower() == "component":
        found.insert(0, ("component.callbacks", (config.get("component") or {}).get("callbacks") or {}))
    return [(where, block) for where, block in found if isinstance(block, dict)]


def callbacks(config: dict, event: str) -> list[commands.Command]:
    """The commands for ``event`` (arbor/measure/commands.py), from each block ``_blocks`` names, in its order."""

    return [
        cmd
        for _where, block in _blocks(config or {})
        for cmd in (commands.parse(c) for c in block.get(event) or [])
        if cmd is not None
    ]


def fire(
    scene: lifecycle.Scene, event: str, iteration: int | None = None, budget_s: float | None = None, **detail
) -> dict:
    """Fire ``event`` where the campaign runs (``scene``): journal it, start its trigger skills and the host's
    callbacks; the journal entry. Nothing raised here reaches the session: an event is a notice, never a reason to
    stop. ``budget_s``: the seconds the session has left, which bound a blocking skill (None: no bound but
    ``BLOCKING_TIMEOUT_S``). The processes are started with ``SPAWN`` and ``RUN``."""

    campaign, session_dir = scene.campaign, scene.session_dir
    entry = lifecycle.record(session_dir, _EVENT, event, iteration=iteration, **detail)
    try:
        _start_skills(scene, event, iteration, budget_s, entry)
        _call_back(campaign, session_dir, event, entry)
    except Exception as exc:  # noqa: BLE001 - see the docstring
        # `end` is fired on a run's last step, which a stop signal reaches too: one unbuffered line on standard
        # error and no logger (arbor/rawline.py). The journal has the error's words, as before.
        rawline.write(f"WARNING: event {event}: its skills and call-backs were not all started", exc_info=exc, err=True)
        lifecycle.record(session_dir, "event_error", event, iteration=iteration, error=str(exc)[:300])
    # The campaign's plugins that listen at this event (arbor/plugins.py): told in this process, after the skills
    # and the callbacks were started. A listener that raises is journaled there and the next is told.
    try:
        from arbor import plugins

        plugins.tell(getattr(campaign, "config", None), event, entry, session_dir)
    except (Exception, SystemExit) as exc:  # noqa: BLE001 - see the docstring; an exit is no reason to stop either
        rawline.write(f"WARNING: event {event}: the plugins that listen were not all told", exc_info=exc, err=True)
        lifecycle.record(session_dir, "event_error", event, iteration=iteration, error=str(exc)[:300])
    return entry


def _blocking(arbor_root, skill: str) -> bool:
    from arbor import skillcheck

    found = skillcheck.find(Path(arbor_root)).get(skill)
    return bool(found and found.arbor.get("blocking") is True)


def _start_skills(
    scene: lifecycle.Scene, event, iteration, budget_s: float | None = None, entry: dict | None = None
) -> None:
    from arbor import interface

    session_dir = scene.session_dir
    plan = lifecycle.declared(scene.campaign)
    for skill in plan.triggered(event) if plan is not None else ():
        if event == "end" and not interface.campaign_ended(entry or {}):
            lifecycle.record(
                session_dir,
                _TRIGGER,
                skill,
                event=event,
                iteration=iteration,
                status="skipped",
                reason=f"this command's end is {(entry or {}).get('outcome')}, not the campaign's: "
                f"a skill on end runs at the campaign's end",
            )
            continue
        blocking = _blocking(scene.arbor_root, skill)
        if blocking and budget_s is not None and budget_s < BLOCKING_MIN_S:
            lifecycle.record(
                session_dir,
                _TRIGGER,
                skill,
                event=event,
                iteration=iteration,
                status="skipped",
                reason=f"{max(0.0, budget_s):.0f} s left before the session must stop",
            )
            continue
        status = _started(scene, Fired(skill, event, iteration), blocking, budget_s)
        lifecycle.record(session_dir, _TRIGGER, skill, event=event, iteration=iteration, status=status)


def _started(scene: lifecycle.Scene, fired: Fired, blocking: bool, budget_s: float | None) -> str:
    """Start the skill's own command for what fired, its output in the skill's log: ``started`` for one that is not
    waited for; for a blocking one, ``ran``, or ``timed_out`` when it runs past the time it is given."""
    skill, event, iteration = fired.skill, fired.event, fired.iteration
    session_dir = scene.session_dir
    argv = [
        sys.executable,
        "-m",
        "arbor.triggers",
        "run",
        "--config",
        str(scene.config_path),
        "--arbor-root",
        str(scene.arbor_root),
        "--session",
        str(session_dir),
        "--skill",
        skill,
        "--event",
        event,
        "--iteration",
        str(iteration if iteration is not None else -1),
    ]
    log = Path(session_dir) / "runs" / f"trigger-{skill.replace(':', '__')}-{event}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as out:
        if not blocking:
            SPAWN(argv, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
            return "started"
        timeout = BLOCKING_TIMEOUT_S if budget_s is None else min(BLOCKING_TIMEOUT_S, budget_s)
        try:
            RUN(argv, stdout=out, stderr=subprocess.STDOUT, timeout=timeout, check=False)
            return "ran"
        except subprocess.TimeoutExpired:
            return "timed_out"


def _call_back(campaign, session_dir, event, entry) -> None:
    spawn = SPAWN
    values = {"event": event, "session": str(session_dir), "seq": entry.get("seq", "")}
    for cmd in callbacks(getattr(campaign, "config", None) or {}, event):
        cmd = commands.fill(cmd, values)
        env = {**os.environ, **dict(zip(CALLBACK_ENV, (event, str(session_dir), json.dumps(entry))))}
        spawn(
            cmd.args(),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        lifecycle.record(session_dir, "callback", event, form=cmd.form, program=cmd.program)


@dataclass(frozen=True)
class Fired:
    """What a trigger skill is run for: the skill, the event that fired, and the event's iteration."""

    skill: str
    event: str
    iteration: int


def _write_brief(scene: lifecycle.Scene, fired: Fired, entry: str) -> Path:
    """The brief a trigger skill's turn is given, written beside the skill's log; its path. ``entry``: the
    event's entry in the journal, as the JSON text its caller made of it."""
    campaign, session_dir, config_path = scene.campaign, scene.session_dir, scene.config_path
    skill, event, iteration = fired.skill, fired.event, fired.iteration
    dirs = list(getattr(getattr(campaign, "pack", None), "dirs", None) or [])
    brief = Path(session_dir) / "runs" / f"trigger-{skill.replace(':', '__')}-{event}.brief.md"
    brief.parent.mkdir(parents=True, exist_ok=True)
    brief.write_text(
        "\n".join(
            [
                f"# Brief: {skill}, on {event}, iteration {iteration}",
                "",
                "Arbor runs this skill because an event it is registered for fired. Do its work, without changing the served",
                "tree: the session goes on beside you.",
                "",
                f"- **event:** `{event}`; the journal's entries are in `{Path(session_dir) / lifecycle.JOURNAL}`",
                f"- **session:** `{session_dir}`",
                f"- **config:** `{config_path}`",
                *(
                    ["- **pack:** " + ", ".join(f"`{d}`" for d in dirs) + " (its own directory first, then its base's)"]
                    if dirs
                    else []
                ),
                f"- **campaign:** {getattr(campaign, 'identity', '')}: {getattr(campaign, 'goal', '')}",
                "",
                "The event's entry in the journal:",
                "",
                "```json",
                entry,
                "```",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return brief


def _journal_end(scene: lifecycle.Scene, fired: Fired, text: str, plan) -> None:
    """A trigger skill's turn is over: its end goes to the journal, ``done``, or ``no_output`` when a file it
    declares is not there."""
    campaign, session_dir, arbor_root = scene.campaign, scene.session_dir, scene.arbor_root
    skill, event, iteration = fired.skill, fired.event, fired.iteration
    try:
        missing = [str(p) for p in _outputs(campaign, session_dir, arbor_root, skill, event) if not p.exists()]
        unchecked = {}
    except Exception as exc:  # the turn's end is journaled whether or not its files can be checked
        _logger.debug("a trigger skill's outputs were not checked", exc_info=True)
        missing, unchecked = [], {"output_check": f"could not run: {str(exc)[:200]}"}
    said = next((line.strip() for line in reversed((text or "").splitlines()) if line.strip()), "")
    lifecycle.record(
        session_dir,
        _TRIGGER,
        skill,
        event=event,
        iteration=iteration,
        status="no_output" if missing else "done",
        uses=list(plan.uses(lifecycle.ITERATE)) if plan else [],
        chars=len(text or ""),
        **({"missing": missing, "said": said[:300]} if missing else {}),
        **unchecked,
    )


def run_skill(config_path, arbor_root, session_dir, fired: Fired, run_agent=None) -> int:
    """Run the trigger skill for its event (``fired``): a brief, then one agent turn; its end goes to the journal."""

    from arbor.pack import load_campaign

    campaign = load_campaign(config_path, arbor_root)
    scene = lifecycle.Scene(campaign, session_dir, arbor_root, config_path)
    skill, event, iteration = fired.skill, fired.event, fired.iteration
    # Two walks of what an event or an agent's client gives stay in this frame, where they always ran: the dump
    # of the event's entry, and the agent's turn. A call further down takes a value one level less deep.
    entry = json.dumps(lifecycle.last(session_dir, _EVENT, event) or {}, indent=1, default=str)
    brief = _write_brief(scene, fired, entry)
    plan = lifecycle.declared(campaign)
    invoke = conflicts.dispatch(session_dir, skill)  # a merged flat skill is the session's merged:<name>
    try:
        if run_agent is None:
            from arbor.records import turn_metrics
            from arbor.policy.claude_loop import _Asks, _run_claude

            # The trigger's turn is not the iteration's own: its metrics name the session and the event's iteration.
            with turn_metrics.metered(session_dir, iteration):
                text = asyncio.run(
                    _run_claude(
                        f"/{invoke} {brief}",
                        str(arbor_root),
                        allowed_tools=["Bash", "Read", "Edit"],
                        label=f"trigger:{skill}",
                        asks=_Asks(
                            dirs=[str(session_dir)],
                            skills=[],
                            plugins=lifecycle.plugin_paths(campaign, arbor_root, session_dir),
                        ),
                    )
                )
        else:
            text = run_agent(f"/{invoke} {brief}")
    except Exception as exc:  # noqa: BLE001 - recorded, and the session never waits on it
        # The turn runs the agent's client, which is given the gateway's key: its traceback is recorded only through
        # the engine's own redaction (which a linter does not read as recorded: the mark stays).
        _logger.debug("a trigger skill's turn failed: %s", checkpoints.redact(traceback.format_exc()))
        lifecycle.record(
            session_dir, _TRIGGER, skill, event=event, iteration=iteration, status="failed", error=str(exc)[:300]
        )
        return 1
    _journal_end(scene, fired, text, plan)
    return 0


def _outputs(campaign, session_dir, arbor_root, skill: str, event: str) -> list[Path]:
    """The files ``skill`` declares (``metadata.arbor.produces``), filled as a chapter's are (arbor/chapters.py), with
    ``<round>`` the event's ``map_round``. A pattern left with a placeholder is not checked."""

    from arbor import chapters, skillcheck

    found = skillcheck.find(Path(arbor_root))
    plan = lifecycle.declared(campaign)
    if plan is not None:
        _names, found = conflicts.applied(session_dir, list(plan.load), found)
    meta = found[skill].arbor if skill in found else {}
    values = chapters.places(campaign, session_dir, arbor_root)
    entry = lifecycle.last(session_dir, _EVENT, event) or {}
    out = []
    for pattern in meta.get("produces") or ():
        if entry.get("map_round") is not None:
            pattern = pattern.replace("<round>", str(entry["map_round"]))
        path = chapters.resolve(pattern, values)
        if not re.search(r"\{\w+\}|<\w+>", str(path)):
            out.append(path)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m arbor.triggers")
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("run", help="Run one trigger skill for an event (Arbor starts this itself).")
    for name in ("--config", "--arbor-root", "--session", "--skill", "--event"):
        one.add_argument(name, required=True)
    one.add_argument("--iteration", type=int, default=-1)
    args = parser.parse_args(argv)
    return run_skill(args.config, args.arbor_root, args.session, Fired(args.skill, args.event, args.iteration))


if __name__ == "__main__":
    sys.exit(main())
