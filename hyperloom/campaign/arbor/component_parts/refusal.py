# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Component mode: what a config is refused for at a start, and the refusal's record.

A part of ``arbor.component`` (``arbor/component.py``), which gives every name here back; import from there.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from arbor.interface import REFUSED_SCHEMA
from arbor.version import provenance

from arbor.component_parts.names import (
    AGENT_TURN_MIN_MINUTES,
    COMPONENT,
    CRITIC,
    DEADLINE,
    END_RECORDS,
    EXIT_FILE,
    EXIT_RECORD,
    EXIT_REFUSED,
    HOST,
    KEEPS,
    LAUNCHER_HOST,
    NO_DEADLINE,
    REFUSED_FILE,
    REFUSED_RECORD,
    REVIEW_BY,
    SERVER_BOOT_MAX_S,
    STATE_FILE,
    STOP_AT,
    _CONFIG_ATTR,
    _NO_END,
    _SESSION_FILE,
    _SHA,
    _TWO_MINUTES_S,
)
from arbor.component_parts.config import _read_json, _write_json, iso, may_change_hands, mode_of, no_deadline
from arbor.component_parts.deadline import _handoff, _positive, _seconds, parse_deadline
from arbor.component_parts.plan import plan_entries


def _top_errors(config: dict) -> list[str]:
    """What is wrong with the keys every mode reads: the top-level callbacks, ``server_boot_s``,
    ``agent_turn_minutes`` and ``kb``."""
    top = []
    if config.get("callbacks") is not None:
        from arbor import triggers

        top = list(triggers.callback_errors(config["callbacks"], "callbacks"))
    boot = config.get("server_boot_s")
    if boot is not None and (isinstance(boot, bool) or not isinstance(boot, int) or not 0 < boot <= SERVER_BOOT_MAX_S):
        top.append(f"server_boot_s is {boot!r}: a whole number of seconds above 0, at most {SERVER_BOOT_MAX_S}")
    turn = config.get("agent_turn_minutes")
    if turn is not None and (
        isinstance(turn, bool) or not isinstance(turn, (int, float)) or not AGENT_TURN_MIN_MINUTES <= turn < _NO_END
    ):  # nor is a NaN, nor no end
        top.append(f"agent_turn_minutes is {turn!r}: a number of minutes, at least {AGENT_TURN_MIN_MINUTES}")
    from arbor.collect.kb import service as kb_service

    top += kb_service.errors(config)
    return top


def _choice_errors(raw: dict) -> list[str]:
    """A component block's choices among fixed words (``stop_at``, ``review``, ``critic``, ``keeps``) and its
    ``root``."""
    errors = []
    if raw.get("stop_at") is not None:
        if raw["stop_at"] not in STOP_AT:
            errors.append(f"component.stop_at is {raw['stop_at']!r}, not one of {', '.join(STOP_AT)}")
        elif raw.get("plan") is not None:
            errors.append(
                'component.stop_at "map" writes the map a component.plan would give: a dossier pass takes no plan'
            )
    if raw.get("review") is not None and raw["review"] not in REVIEW_BY:
        errors.append(f"component.review is {raw['review']!r}, not one of {', '.join(REVIEW_BY)}")
    if raw.get("critic") is not None and raw["critic"] not in CRITIC:
        errors.append(f"component.critic is {raw['critic']!r}, not one of {', '.join(CRITIC)}")
    if raw.get("keeps") is not None and raw["keeps"] not in KEEPS:
        errors.append(f"component.keeps is {raw['keeps']!r}, not one of {', '.join(KEEPS)}")
    if "root" in raw and not (isinstance(raw["root"], str) and _SHA.match(raw["root"])):
        errors.append(f"component.root must be a commit sha (7 to 40 hex digits), not {raw['root']!r}")
    return errors


def _given_errors(config: dict, raw: dict) -> list[str]:
    """What a host gives in a component block as a structure of its own: the plan, the callbacks, the base
    launch and the entrypoint."""
    errors = []
    if raw.get("plan") is not None:
        errors += plan_entries(config)[1]
    if raw.get("callbacks") is not None:
        from arbor import triggers

        errors += triggers.callback_errors(raw["callbacks"])
    if raw.get("base_launch") is not None or raw.get("entrypoint") is not None:
        from arbor import base_launch

        if raw.get("base_launch") is not None:
            errors += base_launch.errors(raw["base_launch"])
        if raw.get("entrypoint") is not None:
            errors += base_launch.entrypoint_errors(raw["entrypoint"])
    return errors


def _time_errors(config: dict, raw: dict) -> list[str]:
    """A component block's times: the deadline, the hand-off time and the seconds."""
    errors = []
    if no_deadline(config):
        if _seconds(raw) is not None:
            errors.append(f'component.deadline is "{NO_DEADLINE}" and component.seconds gives one: state one of them')
    elif raw.get("deadline") is not None:
        try:
            parse_deadline(raw["deadline"])
        except ValueError as exc:
            errors.append(f"component.deadline: {exc}")
    if raw.get("handoff") is not None:
        try:
            parse_deadline(raw["handoff"])
        except ValueError as exc:
            errors.append("component.handoff: " + str(exc).replace(DEADLINE, "hand-off time", 1))
    if _seconds(raw) is not None and not _positive(raw["seconds"]):
        errors.append(f"component.seconds must be a positive number (0 for none), not {raw['seconds']!r}")
    return errors


# Run by the interpreter the server runs under: exit 3 when the framework's package is not
# found at all (the launch says so itself), 1 with the error when its extension does not import.
_NATIVE_CHECK = r"""
import importlib, importlib.util, sys
top, mod = sys.argv[1], sys.argv[2]
if importlib.util.find_spec(top) is None:
    sys.exit(3)
try:
    importlib.import_module(mod)
except Exception as e:
    print(f"{type(e).__name__}: {e}"[:400])
    sys.exit(1)
"""


def _native_import_error(config, env) -> str | None:
    """A refusal when the framework's package is there but its compiled extension does not
    import, as a source-only worktree's vLLM lacks ``vllm._C``: every server start would
    fail. Checked with the driver's environment, the
    server_env's PYTHONPATH over it, by the ``python3`` on its PATH. A package that is not
    found at all, or a check that cannot run, refuses nothing."""
    from arbor import frameworks

    module = frameworks.get(config).native_module
    python = shutil.which("python3", path=(env or {}).get("PATH"))
    if not module or not python:
        return None
    run_env = dict(env or {})
    server_env = config.get("server_env") if isinstance(config.get("server_env"), dict) else {}
    if server_env.get("PYTHONPATH"):
        run_env["PYTHONPATH"] = str(server_env["PYTHONPATH"])
    try:
        r = subprocess.run(
            [python, "-c", _NATIVE_CHECK, module.split(".")[0], module],
            env=run_env,
            capture_output=True,
            text=True,
            timeout=300,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if r.returncode != 1:
        return None
    return (
        f"the framework's compiled extension {module} does not import ({r.stdout.strip()}): a "
        "workspace without it cannot serve; link or install the image's extension modules "
        "into it, or point workspace_root at an installed tree"
    )


def _needs_refusals(config: dict, b: dict, env) -> list[str]:
    """What component mode needs and a config lacks: a session root, a deadline, a container (and no host's
    bench command beside a named one), and no rolling chunk."""
    out = []
    if not config.get("session_root"):
        out.append(
            "component mode needs a session_root: the host reads the KEEP snapshots, "
            "the heartbeat and the exit record there"
        )
    if b.get("deadline") is None and _seconds(b) is None:
        out.append(
            "component mode needs a deadline: component.deadline (absolute) or "
            "component.seconds (from the first launch; 0 is none)"
        )
    container = config.get("docker_container")
    if not isinstance(container, str) or not container.strip():
        out.append(
            f'component mode needs a docker_container (it is {container!r}): "{HOST}", where '
            "Arbor serves as its own process on this host and never calls docker, or the name of "
            "the container the workspace and the server live in"
        )
    elif container != HOST and isinstance(b.get("bench_command"), str) and b["bench_command"].strip():
        out.append(
            f"component.bench_command is refused with a named container (docker_container is "
            f"{container!r}): the host's command runs on this host, and the pack's bench runs in "
            f'the container. Serve on "{HOST}", or leave the command out'
        )
    if env.get("ARBOR_ROLL") == "1":
        out.append(
            "ARBOR_ROLL=1 is refused in component mode: the host owns the clock, and "
            "a rolling chunk would hand the session to a job the host never started (a host "
            "that rolls gives each job its hand-off time: component.handoff)"
        )
    return out


def _handoff_refusals(b: dict) -> list[str]:
    """A hand-off time that is already past."""
    out = []
    at = _handoff(b)
    if at is not None and at <= time.time():
        out.append(
            f"component.handoff {iso(at)} is already past: a job whose hand-off time has gone would "
            "hand off without running anything. Give this job's own hand-off time, or leave the key out"
        )
    return out


def _root_refusals(config: dict, b: dict) -> list[str]:
    """A ``component.root`` that is no commit of a workspace on this host."""
    out = []
    ws = config.get("workspace_root")
    root = b.get("root")
    if (
        isinstance(root, str)
        and _SHA.match(root)
        and ws
        and config.get("docker_container") == HOST
        and Path(ws).is_dir()
    ):
        try:
            r = subprocess.run(
                ["git", "rev-parse", "--verify", "--quiet", f"{root}^{{commit}}"],
                cwd=ws,
                capture_output=True,
                text=True,
                timeout=_TWO_MINUTES_S,
            )
        except subprocess.TimeoutExpired:
            r = subprocess.CompletedProcess([], 1, "", "git did not answer in 120 s")
        if r.returncode != 0 or not r.stdout.strip():
            out.append(
                f"component.root {root} is not a commit of the workspace {ws}: every "
                "patch and snapshot is measured against it"
            )
    return out


def _launch_refusals(config: dict, env) -> list[str]:
    """What the host's launch must be: server flags, and a framework whose extension imports."""
    out = []
    # A server with no flags is not the host's launch: one MB onboarding wrote an empty
    # server_flags, and the base server then failed its CUDA-graph capture.
    if not str(config.get("server_flags") or "").strip():
        out.append(
            "component mode needs server_flags: the launch the host measures (its "
            "start commit's server args); an empty one serves defaults that are not it"
        )
    if config.get("docker_container") == HOST:
        broken = _native_import_error(config, env)
        if broken:
            out.append(broken)
    return out


def _mode_refusals(config: dict, session_dir, mode: str) -> list[str]:
    """A session that was started in another mode and may not change hands."""
    out = []
    raw = _read_json(Path(session_dir) / _SESSION_FILE) or {}
    recorded = raw.get("mode")
    if (
        isinstance(recorded, str)
        and recorded
        and recorded != mode
        and not may_change_hands(config, session_dir, recorded)
    ):
        by_launcher = (
            recorded == COMPONENT and (_read_json(Path(session_dir) / STATE_FILE) or {}).get("host") == LAUNCHER_HOST
        )
        if by_launcher:
            # The person's own config is standalone by design: the launcher derives the one Arbor runs.
            out.append(
                f"{Path(session_dir) / _SESSION_FILE} is a session Arbor's launcher runs, and this "
                "command is not the launcher: a session keeps its mode. Continue it with "
                "`python3 -m arbor launch --config <this config>`, and check it with the same "
                "command and `--check`; the config the launcher runs Arbor on is "
                f"{Path(session_dir) / 'launcher' / 'config.json'} (or start a new session_root to "
                "run without the launcher)"
            )
        else:
            out.append(
                f"{Path(session_dir) / _SESSION_FILE} was started in {recorded} mode and "
                f"this config is {mode}: a session keeps its mode (start a new session_root, "
                f'or set "mode": "{recorded}")'
            )
    return out


def refuse(reasons: list[str], config=None, session_dir=None) -> int:
    """Exit 2: each reason on stderr and, when the config names its session, in that session's
    ``refused.json`` (under a host ``component_refused.json`` too, the same record), the one record
    a refusal writes. It clears the exit record of the run before it, so a launcher never reads
    that end as this start's. The host shows it and never restarts a refused run; the next start
    that is not refused removes it.
    """
    for r in reasons:
        print(f"[arbor] refusing to start: {r}", file=sys.stderr, flush=True)
    config = getattr(config, _CONFIG_ATTR, config)
    # Only into a session the config names: an empty session_root loads as ".".
    if session_dir and isinstance(config, dict) and config.get("session_root"):
        session = Path(session_dir)
        clear_ends(session, (EXIT_RECORD, EXIT_FILE))
        rec = {"schema": REFUSED_SCHEMA, "reasons": list(reasons), "ts": iso(time.time()), "arbor": provenance()}
        for name in (REFUSED_RECORD, *((REFUSED_FILE,) if mode_of(config) == COMPONENT else ())):
            try:
                _write_json(session / name, rec)
            except OSError as exc:
                print(f"[arbor] could not write {name}: {exc}", file=sys.stderr, flush=True)
    return EXIT_REFUSED


def clear_ends(session_dir, names=END_RECORDS) -> None:
    """The end records ``names`` of an earlier run removed: a start writes its own, and a refused start
    leaves no end that is not its own."""
    for name in names:
        try:
            (Path(session_dir) / name).unlink(missing_ok=True)
        except OSError as exc:
            print(f"[arbor] could not remove an earlier run's {name}: {exc}", file=sys.stderr, flush=True)


# A config that does not load is refused, not crashed: starting it again cannot help. A
# read error that might pass (an NFS hiccup) is not in this list, and stays a crash.
UNLOADABLE = (
    FileNotFoundError,
    NotADirectoryError,
    IsADirectoryError,
    PermissionError,
    ValueError,
    KeyError,
    TypeError,
)


def refuse_unloadable(config_path, exc: BaseException) -> int:
    """Exit 2 for a config ``load_campaign`` could not load: JSON that does not parse, no
    ``pack``, a pack whose pack.yaml is missing or broken. The record goes to the session
    the JSON names, when it parses that far.
    """
    raw = _read_json(Path(config_path))
    session = raw.get("session_root") if raw else None
    if isinstance(session, str) and session:
        session = os.path.expandvars(os.path.expanduser(session))
    else:
        session = None
    return refuse([unloadable_reason(config_path, exc)], raw, session)


def unloadable_reason(config_path, exc: BaseException) -> str:
    """Why a config that ``load_campaign`` could not load is refused, in one line (a YAML error spans several)."""
    why = " ".join(str(exc).split())
    return f"the config {config_path} does not load: {type(exc).__name__}: {why}"
