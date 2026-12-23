# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Component mode: Arbor run by a host that owns the node, the GPUs and the clock.

Standalone Arbor owns a node, its container and its clock. In component mode a
host owns them: Hyperloom's multibranch (MB) today, which runs Arbor as an
"autonomous branch" on a lease of GPUs and under its own deadline, gates and
merges what Arbor keeps, and polls session.json's KEEP lessons as the keep
signal (docs/component-mode.md, the design and its decisions).

MB runs Arbor in a sandbox, against what standalone Arbor would do wrong inside
it: stop the host's servers with a pattern `pkill`, run on cards outside its
lease, iterate past the session's end, hang, and load kernel tables from paths
outside the workspace.
This module is the part of the fix that is not the serving path:

- **the switch**: ``"mode": "standalone" | "component"`` and the ``"component"``
  block, validated here; a standalone config is not touched by any of it;
- **the refusals** (decision 3): no deadline, no ``docker_container``, the host's bench
  command with a named container, ``ARBOR_ROLL=1``, a config that does not load or a campaign that does
  not validate exit 2 before anything else touches the session. Exit 2 means refused
  and nothing else does, so a host never restarts it; the reasons go to stderr and to
  ``<session>/refused.json`` (``component_refused.json`` too, under a host), which clears the
  exit record of the run before it;
- **the deadline**: absolute, or ``seconds`` from the FIRST launch, kept in
  ``<session>/component.json`` so a relaunch never restarts the clock;
- **the iteration gate**: an iteration starts only if the estimate of its
  length (``estimate``, below) fits before the deadline;
- **the exit record** (decision 1): every exit writes ``<session>/exit.json`` with
  its reason, its exit code, its outcome and whether starting it again can help
  (arbor/interface.py's exit table), so a host reads why Arbor ended instead of
  guessing from an exit code. Under a host it is ``component_exit.json`` too, the
  name hosts read before ``arbor.host`` 2.3; a standalone run writes it since 2.3;
- **phase timeouts**: no agent turn outlives its cap or the deadline;
- **SIGTERM**: the host's stop (MB: SIGTERM, 30 s grace, then SIGKILL) stops
  Arbor's own server, records the iteration as not measured and exits 0;
- **the heartbeat**: ``<session>/heartbeat.json`` every 5 minutes and at every
  phase boundary, so a host's stall check sees a live run; each phase with its
  deadline, past which the phase watchdog ends a stuck run (exit 70). In both
  modes since ``arbor.host`` 2.4;
- **the KEEP snapshot** (design §4, as agreed with MB):
  ``<session>/keeps/NNNN/`` per KEEP, written before session.json's KEEP count
  moves, with ``keeps/LATEST`` naming the newest;
- **the host's notes and bench command**: what the host has merged, in the
  agent's prompt at every iteration, and the host's own benchmark client for
  every measurement.

The serving path on "@host" is in arbor/frameworks/base.py (the launch, in its own
process group, without GPU masks, its PID and log in ``<session>/server/``),
arbor/execute/preflight.py (stopping that group by its PID file, and nothing
else) and arbor/policy/claude_loop/ (no docker, no VRAM kills).
"""

from __future__ import annotations

import json
import logging
import os
import signal
import threading
import time
from pathlib import Path
from arbor import outcome as _outcome
from arbor.version import provenance

# The library names the module bound that the entry's own code does not use, bound as before:
# every name the module had, it still has, and a test reaches a library through it.
import codecs as codecs
import hashlib as hashlib
import itertools as itertools
import math as math
import re as re
import shutil as shutil
import subprocess as subprocess
import sys as sys
from dataclasses import dataclass as dataclass
from datetime import datetime as datetime
from datetime import timezone as timezone
from arbor import rawline as rawline
from arbor.interface import EXIT_SCHEMA as EXIT_SCHEMA
from arbor.interface import HEARTBEAT_SCHEMA as HEARTBEAT_SCHEMA
from arbor.interface import KEEP_SCHEMA as KEEP_SCHEMA
from arbor.interface import REFUSED_SCHEMA as REFUSED_SCHEMA

# Every name of every part, given back by an import: `arbor.component_parts.<name>` is the part's own object.
from arbor.component_parts.names import (
    _DEADLINE_REASON as _DEADLINE_REASON,
    _HOST as _HOST,
    _HOUR_MIN as _HOUR_MIN,
    _MINUTE_S as _MINUTE_S,
    _QUARTER_HOUR_MIN as _QUARTER_HOUR_MIN,
    _HALF_HOUR_MIN as _HALF_HOUR_MIN,
    _HALF_MINUTE_S as _HALF_MINUTE_S,
    _ITERATION as _ITERATION,
    _KIB as _KIB,
    _MIB as _MIB,
    _SIGTERM as _SIGTERM,
    _ABORTED as _ABORTED,
    _CONFIG_ATTR as _CONFIG_ATTR,
    _SESSION_FILE as _SESSION_FILE,
    _ABORTED_FILE as _ABORTED_FILE,
    _REPLACE as _REPLACE,
    _MINUTE_S_FLOAT as _MINUTE_S_FLOAT,
    _AGENT_PHASE as _AGENT_PHASE,
    _OUTSIDE_FILE as _OUTSIDE_FILE,
    _TWO_MINUTES_S as _TWO_MINUTES_S,
    _NO_END as _NO_END,
    STANDALONE as STANDALONE,
    COMPONENT as COMPONENT,
    MODES as MODES,
    HOST as HOST,
    EXIT_REFUSED as EXIT_REFUSED,
    EXIT_UNREACHABLE as EXIT_UNREACHABLE,
    UNREACHABLE_HEAD as UNREACHABLE_HEAD,
    EXIT_STUCK as EXIT_STUCK,
    EXIT_LEASE_HELD as EXIT_LEASE_HELD,
    EXIT_HANDOFF as EXIT_HANDOFF,
    EXIT_ROLL_CONFIG as EXIT_ROLL_CONFIG,
    CLOCK_FILE as CLOCK_FILE,
    BUDGET_SAID as BUDGET_SAID,
    STATE_FILE as STATE_FILE,
    EXIT_RECORD as EXIT_RECORD,
    EXIT_FILE as EXIT_FILE,
    REFUSED_RECORD as REFUSED_RECORD,
    REFUSED_FILE as REFUSED_FILE,
    END_RECORDS as END_RECORDS,
    HEARTBEAT_FILE as HEARTBEAT_FILE,
    CLAIM_FILE as CLAIM_FILE,
    SERVER_DIR as SERVER_DIR,
    PID_NAME as PID_NAME,
    LOG_NAME as LOG_NAME,
    OUTBOX as OUTBOX,
    LATEST as LATEST,
    KEEP_FILE as KEEP_FILE,
    TABLE_MAX_BYTES as TABLE_MAX_BYTES,
    NOTES_MAX_BYTES as NOTES_MAX_BYTES,
    NOTES_RULE as NOTES_RULE,
    REASONS as REASONS,
    HANDED_OFF as HANDED_OFF,
    HANDOFF as HANDOFF,
    DEADLINE as DEADLINE,
    NO_DEADLINE as NO_DEADLINE,
    MASK_KEYS as MASK_KEYS,
    REVIEW_BY as REVIEW_BY,
    CRITIC as CRITIC,
    KEEPS_HOST as KEEPS_HOST,
    KEEPS_CAMPAIGN as KEEPS_CAMPAIGN,
    LAUNCHER_HOST as LAUNCHER_HOST,
    KEEPS as KEEPS,
    KEEPS_SITES as KEEPS_SITES,
    KEEP_CHECKS_KEY as KEEP_CHECKS_KEY,
    KEEP_CHECKS as KEEP_CHECKS,
    STOP_AT as STOP_AT,
    _SHA as _SHA,
    PHASE_MINUTES as PHASE_MINUTES,
    STANDALONE_TURN_MINUTES as STANDALONE_TURN_MINUTES,
    DECLARED_MARGIN_MIN as DECLARED_MARGIN_MIN,
    SERVER_BOOT_S as SERVER_BOOT_S,
    SERVER_BOOT_MAX_S as SERVER_BOOT_MAX_S,
    AGENT_TURN_MIN_MINUTES as AGENT_TURN_MIN_MINUTES,
    DEADLINE_MARGIN_S as DEADLINE_MARGIN_S,
    HEARTBEAT_S as HEARTBEAT_S,
    PHASE_GRACE_S as PHASE_GRACE_S,
    WATCH_S as WATCH_S,
    STUCK_EXIT_S as STUCK_EXIT_S,
    STUCK_FILE as STUCK_FILE,
    SIGTERM_EXIT_S as SIGTERM_EXIT_S,
    SIGTERM_SERVER_WAIT_S as SIGTERM_SERVER_WAIT_S,
)
from arbor.component_parts.config import (
    log as log,
    _raw_log as _raw_log,
    iso as iso,
    _tmp_ids as _tmp_ids,
    _write_json as _write_json,
    _read_json as _read_json,
    mode_of as mode_of,
    is_component as is_component,
    server_on_host as server_on_host,
    block as block,
    critic_required as critic_required,
    keeps_by as keeps_by,
    host_gates as host_gates,
    no_deadline as no_deadline,
    keep_checks as keep_checks,
    keep_checks_errors as keep_checks_errors,
    may_change_hands as may_change_hands,
    changing_from as changing_from,
    spent_s as spent_s,
    session_root as session_root,
)
from arbor.component_parts.deadline import (
    parse_deadline as parse_deadline,
    _positive as _positive,
    _seconds as _seconds,
    _handoff as _handoff,
    _first_start as _first_start,
    _config_deadline as _config_deadline,
    _moved_by_message as _moved_by_message,
    resolve_deadline as resolve_deadline,
    move_deadline as move_deadline,
    deadline_of as deadline_of,
    handoff_of as handoff_of,
    earlier as earlier,
    bound_of as bound_of,
)
from arbor.component_parts.plan import (
    plan_entries as plan_entries,
    seed_plan as seed_plan,
    deal_plan as deal_plan,
)
from arbor.component_parts.refusal import (
    _top_errors as _top_errors,
    _choice_errors as _choice_errors,
    _given_errors as _given_errors,
    _time_errors as _time_errors,
    _NATIVE_CHECK as _NATIVE_CHECK,
    _native_import_error as _native_import_error,
    _needs_refusals as _needs_refusals,
    _handoff_refusals as _handoff_refusals,
    _root_refusals as _root_refusals,
    _launch_refusals as _launch_refusals,
    _mode_refusals as _mode_refusals,
    refuse as refuse,
    clear_ends as clear_ends,
    UNLOADABLE as UNLOADABLE,
    refuse_unloadable as refuse_unloadable,
    unloadable_reason as unloadable_reason,
)
from arbor.component_parts.aborted import (
    unreachable as unreachable,
    _CAUSE_LINE as _CAUSE_LINE,
    _NODE_LINE as _NODE_LINE,
    cause_line as cause_line,
    aborted_node as aborted_node,
    another_node_may_serve as another_node_may_serve,
    clearable as clearable,
    clear_other_node as clear_other_node,
    aborted_cause as aborted_cause,
    clear_unreachable as clear_unreachable,
)
from arbor.component_parts.estimator import (
    ESTIMATOR as ESTIMATOR,
    nearest_rank as nearest_rank,
    _estimator as _estimator,
    CHAPTER_KIND as CHAPTER_KIND,
    ITERATION_KIND as ITERATION_KIND,
    FORGE_KIND as FORGE_KIND,
    FORGE_FIRST_MIN as FORGE_FIRST_MIN,
    FORGE_SAMPLE_S as FORGE_SAMPLE_S,
    FORGE_BASIS as FORGE_BASIS,
    chapter_row as chapter_row,
    forge_row as forge_row,
    kind_of as kind_of,
    iteration_walls as iteration_walls,
    forge_first_s as forge_first_s,
    estimate as estimate,
    forge_least_s as forge_least_s,
    next_kind as next_kind,
    map_counts as map_counts,
    NextStart as NextStart,
    gate as gate,
    last_that_fits as last_that_fits,
)
from arbor.component_parts.exits import (
    _say as _say,
    _book_decisions as _book_decisions,
    Ended as Ended,
    _exit_fields as _exit_fields,
    _aborted_fields as _aborted_fields,
    _waiting_fields as _waiting_fields,
    _UNLOGGED as _UNLOGGED,
    read_exit as read_exit,
)
from arbor.component_parts.phases import (
    PhaseTimeout as PhaseTimeout,
    _capped_minutes as _capped_minutes,
    server_boot_s as server_boot_s,
    default_minutes as default_minutes,
    uncapped_phases as uncapped_phases,
    phase_cap_s as phase_cap_s,
    OTHER_AGENT_BACKENDS as OTHER_AGENT_BACKENDS,
    other_agent_backend as other_agent_backend,
    _agent_turn_minutes as _agent_turn_minutes,
    agent_turn_seconds as agent_turn_seconds,
    bench_wait_seconds as bench_wait_seconds,
)
from arbor.component_parts.blocks import (
    server_paths as server_paths,
    strip_masks as strip_masks,
    seed_env as seed_env,
    gpu_list as gpu_list,
    notes_block as notes_block,
    _read_head as _read_head,
    PROFILE_RULE as PROFILE_RULE,
    host_reviews as host_reviews,
    stops_at_map as stops_at_map,
    profile_block as profile_block,
    dossier_pass_block as dossier_pass_block,
    map_ready as map_ready,
    bench_command as bench_command,
    _bench_file_wrong as _bench_file_wrong,
    _bench_keys_wrong as _bench_keys_wrong,
    _bench_require_wrong as _bench_require_wrong,
    fill_bench as fill_bench,
)
from arbor.component_parts.keeps import (
    _ENV_NAME as _ENV_NAME,
    keep_count as keep_count,
    outbox as outbox,
    keep_name as keep_name,
    _snapshots as _snapshots,
    _write_latest as _write_latest,
    _CopyTo as _CopyTo,
    _copy_tables as _copy_tables,
    _copy_list as _copy_list,
    _within as _within,
    _size_there as _size_there,
    _copy_table as _copy_table,
    _ITER_SUBJECT as _ITER_SUBJECT,
    _Cut as _Cut,
    carried_changes as carried_changes,
    Keep as Keep,
    _recorded_before as _recorded_before,
    _parent_of as _parent_of,
    _links_of as _links_of,
    _checks_of as _checks_of,
    _write_patches as _write_patches,
    _keep_doc as _keep_doc,
    _say_snapshot as _say_snapshot,
    snapshot_keep as snapshot_keep,
)
from arbor.component_parts.heartbeat import Heartbeat as Heartbeat

# The module's logger, made here by its name: the same one each part that logs makes.
_logger = logging.getLogger(__name__)


# The keys of the component block. Every one is written out as a string, here, at this file's top level, on purpose:
# a host reads this tuple from the file's text, without importing Arbor, to learn which keys this Arbor takes before
# it starts a run, and it reads string literals alone. A key written as a name is a key that host does not see, and
# it then refuses to start (arbor/tests/test_host_reads_text.py holds it).
BLOCK_KEYS = (
    "host",
    "deadline",
    "seconds",
    "notes",
    "bench_command",
    "outbox",
    "phase_minutes",
    "root",
    "plan",
    "stop_at",
    "profile",
    "review",
    "callbacks",
    "base_launch",
    "entrypoint",
    "bench_read",
    "interface",
    "critic",
    "handoff",
    "keeps",
)


def _key_errors(raw: dict) -> list[str]:
    """A component block's keys that are not its own, and its strings that are not strings."""
    errors = []
    for k in sorted(set(raw) - set(BLOCK_KEYS)):
        errors.append(f"component.{k} is not a component-mode key ({', '.join(BLOCK_KEYS)})")
    for k in (_HOST, "notes", "bench_command", "outbox", "profile"):
        if k in raw and not isinstance(raw[k], str):
            errors.append(f"component.{k} must be a string")
    return errors


def _measure_errors(raw: dict) -> list[str]:
    """A component block's bench reading and its phases' minutes."""
    errors = []
    if raw.get("bench_read") is not None:
        errors += bench_read_errors(raw["bench_read"], raw.get("bench_command"))
    pm = raw.get("phase_minutes")
    if pm is not None:
        if not isinstance(pm, dict):
            errors.append("component.phase_minutes must be an object")
        else:
            for k, v in pm.items():
                if k not in PHASE_MINUTES:
                    errors.append(f"component.phase_minutes.{k} is not a phase ({', '.join(PHASE_MINUTES)})")
                elif not (_positive(v) or (v == -1 and not isinstance(v, bool))):
                    errors.append(f"component.phase_minutes.{k} must be a positive number of minutes, or -1 for no cap")
    return errors


def config_errors(config) -> list[str]:
    """What is wrong with a config's mode, its top-level callbacks, its ``server_boot_s``, its
    ``agent_turn_minutes``, its ``kb`` and its component block; [] when nothing is.

    A standalone config is checked for its mode, its top-level callbacks, its ``server_boot_s`` and its
    ``agent_turn_minutes`` and ``kb``: a "component" block beside it is ignored, as any key standalone does not read is.
    """
    config = getattr(config, _CONFIG_ATTR, config) or {}
    mode = mode_of(config)
    if mode not in MODES:
        return [f"unknown mode {config.get('mode')!r} (one of {', '.join(MODES)})"]
    top = _top_errors(config)
    if mode != COMPONENT:
        return top
    raw = config.get("component", {})
    if not isinstance(raw, dict):
        return top + [f'"component" must be an object, not {type(raw).__name__}']
    # Each family's lines, in the order a host has always read them.
    return [
        *top,
        *_key_errors(raw),
        *_choice_errors(raw),
        *_given_errors(config, raw),
        *_time_errors(config, raw),
        *_measure_errors(raw),
    ]


def refusals(config, env=None, session_dir=None) -> list[str]:
    """Why the driver must not start (decision 3), checked before it touches the session.

    Any mode: an unknown mode, a config whose mode is not the one the session
    recorded and may not change hands (``may_change_hands``), and a redacted ``server_env`` value that Arbor's
    environment does not hold (arbor/secret_env.py). Component mode: a bad component block, no
    ``deadline`` or ``seconds``, no ``docker_container`` ("@host", or a container's name), the host's bench
    command with a named container, and ``ARBOR_ROLL=1``. Reads session.json; writes nothing.
    """
    config = getattr(config, _CONFIG_ATTR, config) or {}
    env = os.environ if env is None else env
    out = config_errors(config)
    # A redacted server_env value ({"sha256": ...}): Arbor's environment must hold the value (arbor/secret_env.py).
    from arbor import secret_env

    out += [r for r in secret_env.refusals(config, env) if r not in out]
    mode = mode_of(config)
    if mode == COMPONENT and isinstance(config.get("component", {}), dict):
        b = block(config)
        out += _needs_refusals(config, b, env)
        out += _handoff_refusals(b)
        out += _root_refusals(config, b)
        out += _launch_refusals(config, env)
        # The host's base launch: Arbor starts from the launch the host's gate measures, or not
        # at all. A malformed block is config_errors'. Read in this frame, as it always was: the record is the
        # host's own file, and a read of something a host hands over stays no deeper than it ran.
        if b.get("base_launch") is not None:
            from arbor import base_launch

            if not base_launch.errors(b["base_launch"]):
                out += base_launch.check(config)[1]
    if session_dir and mode in MODES:
        out += _mode_refusals(config, session_dir, mode)
    return out


def exit_record(session_dir, reason: str, ended: Ended | None = None) -> dict:
    """The exit record (decision 1; ``arbor.host`` 2.3): ``exit.json``, and under a host (``ended.hosted``)
    the same record as ``component_exit.json``; written, logged as one line, and on the heartbeat.
    A run that ABORTED.md ended (``aborted``, ``unreachable``) says its ``cause`` and ``by`` (2.14), and
    ``another_node`` when it stopped because of its node (2.16): the same command goes on when started elsewhere.
    ``revisit``: the changes the session still holds unmeasured, or measured once close under the bar.

    Its ``code``, ``outcome`` and ``resumable`` are the exit table's for ``reason``
    (arbor/interface.py): ``code`` is what the process exits with, a standalone run's where it
    differs. A standalone run also ends ``handed_off`` (a rolling chunk's hand-off)."""
    from arbor import interface

    ended = Ended() if ended is None else ended
    hosted = ended.hosted
    if reason not in REASONS and (hosted or reason not in interface.STANDALONE_REASONS):
        raise ValueError(f"exit reason {reason!r} is not one of {REASONS}")
    say = ended.say or (log if hosted else _say)
    session = Path(session_dir)
    # The map is read in this frame, as it always was: under a host it can be the host's own file, and a read of
    # something a host hands over stays no deeper than it ran.
    rec = _exit_fields(session, reason, ended, map_counts(session))
    rec.update(_aborted_fields(session, reason))
    rec.update(_waiting_fields(session))
    rec["arbor"] = provenance()
    # The catch-all for the session's metrics (arbor/records/row_metrics.py): a row booked by a path that did not write it
    # itself is written here, at the command's end. It never raises.
    from arbor.records import row_metrics

    row_metrics.emit_rows(session)
    for name in (EXIT_RECORD, *((EXIT_FILE,) if hosted else ())):
        try:
            _write_json(session / name, rec)
        except OSError as exc:
            say(f"could not write {name}: {exc}")
    # After the record: a run that is being stopped has little time, and its exit record is what a host waits for.
    # Not in a signal's handler (``book`` false): that runs before the server is signalled and before the
    # watchdog is armed, and the booking takes a lock the interrupted pass may hold. The record written once the
    # pass has unwound (``Stoppable.terminated``) books, the cut pass's row included.
    if ended.book:
        _book_decisions(session)
    # The log line a host or a person greps stays as it was: the record without its schema id, the exit table's
    # columns and its provenance.
    say("exit " + json.dumps({k: v for k, v in rec.items() if k not in _UNLOGGED}))
    if _heartbeat is not None:
        _heartbeat.mark("exit", reason=reason)  # no deadline: SIGTERM's own watchdog bounds the way out
    return rec


# The running heartbeat, which the loop's phases mark; None before a run starts one (``start_heartbeat``,
# ``Run.start``) and after it ends. One per process.
_heartbeat: Heartbeat | None = None
#: How the watchdog ends the process, looked up when it fires: the tests replace it.
EXIT = os._exit


def phase(name: str, cap_s: float | None = None, **fields) -> None:
    """Mark a phase boundary on the heartbeat: the loop enters ``name``, which its own cut-off ends within ``cap_s``
    seconds (None: no cap), so the heartbeat says when the phase would be stuck. A no-op when none runs."""
    if _heartbeat is not None:
        _heartbeat.mark(name, cap_s, **fields)


def stuck(session_dir, was: dict) -> None:
    """The phase watchdog's end: the phase ``was`` describes ran past its deadline, so the run ends as a
    crash ends, with EXIT_STUCK: no exit record and no ``end``, and a host starts it again, a bounded number of times.

    Our own server's group gets SIGTERM, and ``iter_N/stuck.json`` says what was stuck, which the next start cites when
    it books the iteration NOT MEASURED (arbor/master/ ``_book_unfinished``). It runs on the heartbeat's thread while
    the loop is stuck: nothing here waits on the loop, and the process is gone within STUCK_EXIT_S whatever blocks."""
    end = EXIT  # bound now: the hard exit below ends the process this call was asked to end
    hard = threading.Timer(STUCK_EXIT_S, end, args=(EXIT_STUCK,))
    hard.daemon = True
    hard.start()
    name, n = was.get("phase"), was.get("iteration")
    why = (
        f"the {name} phase ran past its deadline: it started {iso(was.get('phase_started'))}, and its cap plus "
        f"{PHASE_GRACE_S // _MINUTE_S} min ended {iso(was.get('phase_deadline'))}"
    )
    numbered = isinstance(n, int) and not isinstance(n, bool)
    _raw_log(
        f"stuck: {why}. Ending the run (exit {EXIT_STUCK}), as a crash: start the same command again"
        + (f"; that start books iteration {n} NOT MEASURED" if numbered else ""),
        prefix="",
    )
    if numbered:
        try:
            _write_json(
                Path(session_dir) / f"iter_{n}" / STUCK_FILE,
                {
                    "phase": name,
                    "phase_started": was.get("phase_started"),
                    "phase_deadline": was.get("phase_deadline"),
                    "ts": iso(time.time()),
                    "why": why,
                },
            )
        except OSError:  # the exit comes all the same, without the record of what was stuck
            pass
    try:
        from arbor.execute import preflight

        preflight.signal_own_server(server_paths(session_dir)[0])
    except Exception as exc:  # noqa: BLE001 - the exit comes all the same; no logger in a watchdog's last step
        _raw_log(f"could not signal our server: {exc}", prefix="", exc_info=exc)
    end(EXIT_STUCK)


def guard_of(held: dict) -> "Stoppable | None":
    """The run's guard in ``held``: a host's ``Run``, else a ``Standalone`` (``arbor/master/`` ``prepare``)."""
    return held.get("comp") or held.get("standalone")


def phase_seconds(
    config, phase_name: str, session_dir=None, now: float | None = None, floor_minutes: float | None = None
) -> float | None:
    """The phase's timeout: min(its cap, seconds left before the deadline less the margin).

    None in standalone, where phases have no timeout. Zero or less: no time is left. A cap of -1 (the host's, or a
    pack's declared length, ``floor_minutes``) is none: the deadline alone bounds the phase.
    """
    if not is_component(config):
        return None
    cap, left = _phase_bounds(config, phase_name, session_dir, now, floor_minutes)
    if left is None:
        return None if cap == _NO_END else cap
    return min(cap, left)


def _phase_bounds(
    config, phase_name: str, session_dir, now: float | None, floor_minutes: float | None
) -> tuple[float, float | None]:
    """A component phase's two bounds, in seconds: its own cap (infinite for none), and the time left before the
    host's binding time bound, the earlier of the deadline and the hand-off time (``bound_of``), less the margin
    (None without either)."""
    given = block(config).get("phase_minutes") or {}
    minutes = _capped_minutes(
        given if isinstance(given, dict) else {}, phase_name, default_minutes(config, phase_name), floor_minutes
    )
    cap = _NO_END if minutes is None else minutes * _MINUTE_S
    dl, _name = bound_of(session_dir if session_dir is not None else session_root(config))
    if dl is None:
        return cap, None
    now = time.time() if now is None else now
    return cap, dl - DEADLINE_MARGIN_S - now


def deadline_bound(
    config, phase_name: str, session_dir=None, now: float | None = None, floor_minutes: float | None = None
) -> bool:
    """True when the deadline, not the phase's own cap, is what bounds the phase now (``phase_seconds``). A phase the
    deadline cut says nothing about the change or about the harness: it is booked as a deliberate stop is, and holds
    the not-measured streak. Never standalone, where no deadline bounds a phase."""
    if not is_component(config):
        return False
    cap, left = _phase_bounds(config, phase_name, session_dir, now, floor_minutes)
    return left is not None and left < cap


def bound_name(
    config, phase_name: str, session_dir=None, now: float | None = None, floor_minutes: float | None = None
) -> str | None:
    """Which of a host's time bounds, not the phase's own cap, bounds the phase now: ``deadline`` or ``handoff``.
    None when the phase's own cap does, and standalone. ``deadline_bound`` is true for either."""
    if not deadline_bound(config, phase_name, session_dir, now, floor_minutes):
        return None
    return bound_of(session_dir if session_dir is not None else session_root(config))[1]


def turn_seconds(
    config, phase_name: str, session_dir=None, now: float | None = None, floor_minutes: float | None = None
) -> float | None:
    """An agent turn's timeout: component mode's ``phase_seconds``; standalone, ``STANDALONE_TURN_MINUTES`` or the
    config's ``phase_minutes``, never under a pack's declared length (``floor_minutes``). None for no cap: -1 (or 0
    standalone)."""
    if is_component(config):
        return phase_seconds(config, phase_name, session_dir, now, floor_minutes)
    raw = (config or {}).get("phase_minutes")
    given = raw if isinstance(raw, dict) else {}
    try:
        minutes = _capped_minutes(given, phase_name, STANDALONE_TURN_MINUTES.get(phase_name), floor_minutes)
    except (TypeError, ValueError):
        minutes = STANDALONE_TURN_MINUTES.get(phase_name)
    if not minutes or minutes <= 0:
        return None
    if phase_name == "bench":
        bt = (config or {}).get("bench_timeout")
        if isinstance(bt, (int, float)) and not isinstance(bt, bool) and bt > 0:
            minutes = max(minutes, bt / _MINUTE_S + _HALF_HOUR_MIN)
    return minutes * _MINUTE_S


def agent_turn_warnings(config, env=None) -> list[str]:
    """What a start says of a config's ``agent_turn_minutes`` that will end no turn; [] without the key, and when
    it will. On the other agent backend the key bounds nothing; a bound at or above the agent phase's own cap is
    never reached, since the cap cuts the iteration first."""
    minutes = _agent_turn_minutes(config)
    if minutes is None:
        return []
    backend = other_agent_backend(env)
    if backend:
        return [
            f"agent_turn_minutes is {minutes:g}, and ARBOR_AGENT_BACKEND is {backend}: the key bounds the "
            f"default agent backend's turns only. No turn of this run is ended at it, the agent's prompt says "
            f"nothing of it, and a note waits for the iteration's end, as without the key"
        ]
    config = getattr(config, _CONFIG_ATTR, config) or {}
    try:
        cap = phase_cap_s(config, _AGENT_PHASE) if is_component(config) else turn_seconds(config, _AGENT_PHASE)
    except (TypeError, ValueError, AttributeError):  # a block ``config_errors`` refuses: that is said there
        return []
    if cap is not None and minutes * _MINUTE_S >= cap:
        return [
            f"agent_turn_minutes is {minutes:g}, at or above the agent phase's cap of {cap / _MINUTE_S:g} min "
            f"(`{'component.' if is_component(config) else ''}phase_minutes.agent`, or its default): the cap "
            f"cuts the iteration first, so no turn is ended at the key's bound and a note waits as without it"
        ]
    return []


# ── the agent's time ───────────────────────────────────────────────────────────


def turn_block(config, session_dir=None, now: float | None = None) -> str:
    """The main agent's time this turn: its phase cap and what is left before the deadline.

    Under a host, an agent started an AITER fused-MoE tuning sweep inside a 30-minute
    turn, hit the cap before measuring, and lost half of Arbor's time: nothing had
    told it how long its turn was. Empty in standalone, where turns have no cap.
    """
    if not is_component(config):
        return ""
    now = time.time() if now is None else now
    session = session_dir if session_dir is not None else session_root(config)
    cap = phase_seconds(config, _AGENT_PHASE, session, now)
    if cap is None:
        return ""
    dl = deadline_of(session)
    left = f"; the run's deadline is in {max(0.0, (dl - now) / _MINUTE_S):.0f} min" if dl is not None else ""
    return (
        f"## THIS TURN'S TIME\n"
        f"You have at most {max(0.0, cap) / _MINUTE_S:.0f} min for this turn{left}. A turn cut off by "
        f"its cap is booked not measured, and its uncommitted edits are discarded. Do not start "
        f"work that cannot finish and be left in the workspace inside it (a kernel-tuning sweep, "
        f"a long build or profile): run a bounded part, keep its results in the workspace, and "
        f"continue in the next iteration.\n"
    )


def bench_read_errors(raw, command) -> list[str]:
    """What is wrong with ``component.bench_read``: it needs a bench_command, a file under ``{out}`` and a map of
    metric keys to dotted paths. ``require``, optional, maps dotted paths to the scalar each must equal (a round the
    client did not complete keeps its numbers: ``{"run_status": "completed", "agentx.stopped_by_threshold": false}``)."""
    if not isinstance(raw, dict):
        return ['component.bench_read must be an object: {"file": ..., "keys": {metric: path}}']
    errors = []
    if not isinstance(command, str) or not command.strip():
        errors.append("component.bench_read needs component.bench_command: it reads that command's report")
    f = raw.get("file")
    if _bench_file_wrong(f):
        errors.append(f"component.bench_read.file must be a path under the command's {{out}}, not {f!r}")
    if _bench_keys_wrong(raw.get("keys")):
        errors.append("component.bench_read.keys must map each metric key to a dotted path in the file")
    if _bench_require_wrong(raw.get("require", {})):
        errors.append(
            "component.bench_read.require must map dotted paths to the value each must equal "
            "(a string, a number, true, false or null)"
        )
    unknown = set(raw) - {"file", "keys", "require"}
    if unknown:
        errors.append(f"component.bench_read has unknown key(s) {sorted(unknown)}")
    return errors


def bench_read(config) -> dict | None:
    """``component.bench_read`` when it is set and well formed; None: the bench agent reads the metrics."""
    raw = block(config).get("bench_read")
    if not is_component(config) or raw is None or bench_read_errors(raw, block(config).get("bench_command")):
        return None
    return {"file": raw["file"].strip(), "keys": dict(raw["keys"]), "require": dict(raw.get("require") or {})}


# ── the driver's side ──────────────────────────────────────────────────────────


class Terminated(BaseException):
    """The host sent SIGTERM. A BaseException, so no `except Exception` on the way out
    (an agent call, the gate's bookkeeping) turns the stop into a verdict."""


class Stoppable:
    """What a run does when SIGTERM stops it, in both modes (``arbor.host`` 2.8), and how it ends.

    ``Run`` is a host's run, ``Standalone`` one with no host. On SIGTERM:

    - **at once, in the handler:** the exit record (``sigterm``), our own server's group signalled, a watchdog that ends
      the process within ``exit_after`` seconds whatever the interrupted code does, and ``Terminated`` raised, which
      unwinds the driver;
    - **then** (``terminated``): the iteration in flight booked NOT MEASURED with the intent and change it declared at
      its commit (``CLAIM_FILE``). A stop is deliberate: it says nothing about whether the harness measures, so the
      unmeasured streak holds. Then a brief wait for our server, and the record again, saying how the server
      ended.

    After ``finish`` wrote its record, the run has ended: that record stands, and a SIGTERM only ends it sooner."""

    #: The exit record under a host's name too, and a host's exit code (``exit_record``).
    hosted = True
    #: Who stops it, in the log and the booking.
    stopper = "the host"

    def __init__(self, session_dir):
        self.session = Path(session_dir)
        self.deadline: float | None = None
        self.heartbeat: Heartbeat | None = None
        self.iteration: int | None = None  # the iteration in flight
        self.iteration_started: float | None = None
        self.record: dict | None = None  # the exit record, once written: ``finish`` or ``terminated``
        # After SIGTERM the process ends this soon whatever happens (None: never; tests).
        self.exit_after: float | None = SIGTERM_EXIT_S
        self._terminating = False
        self._signalled: int | None = None  # our server's group, once SIGTERM reached it
        self._prev_handler = None
        self._watchdog: threading.Timer | None = None

    def begin(self, iteration: int, started: float) -> None:
        self.iteration, self.iteration_started = iteration, started
        phase("iteration", iteration=iteration)

    def end(self) -> None:
        self.iteration = self.iteration_started = None
        phase("between")

    def _start_heartbeat(self, interval: float = HEARTBEAT_S) -> None:
        """The heartbeat and its phase watchdog, one per process, and SIGTERM's handler."""
        global _heartbeat
        provenance()  # read now: the exit record a SIGTERM handler writes must not wait on git
        from arbor import interface

        interface.end_of(_SIGTERM)  # and the exit table, with what it imports
        if _heartbeat is not None:
            _heartbeat.stop()  # one per process: the other mode's, before a review changed it
        session = self.session
        self.heartbeat = Heartbeat(session, interval, on_stuck=lambda was: stuck(session, was)).start()
        _heartbeat = self.heartbeat
        if threading.current_thread() is threading.main_thread():
            self._prev_handler = signal.signal(signal.SIGTERM, self._on_sigterm)

    def _record(self, reason: str, iteration=None, detail: str = "", say=None, book: bool = True) -> dict:
        return exit_record(
            self.session,
            reason,
            Ended(iteration=iteration, deadline=self.deadline, detail=detail, say=say, hosted=self.hosted, book=book),
        )

    def _stop_server(self, timeout: float) -> dict:
        """Our own server; ``{"status": ...}``. On "@host", by the process group in its PID file. In a named
        container (a standalone run's, or a host's since ``arbor.host`` 2.33) there is no PID file: the container's
        servers get SIGTERM, with no wait for their memory, and the next start's launch clears what is left."""
        from arbor.execute import preflight

        container = str((getattr(self, _CONFIG_ATTR, None) or {}).get("docker_container") or "")
        if container and container != HOST:
            try:
                preflight.stop_server(container, None, graceful_wait=0)
                return {"status": "signalled"}
            except Exception as exc:  # the exit record still has to be written
                _logger.debug("the servers in the container could not be signalled", exc_info=True)
                log(f"could not signal the servers in {container}: {exc}")
                return {"status": "error", "error": str(exc)}
        try:
            return preflight.stop_own_server(server_paths(self.session)[0], timeout=timeout)
        except Exception as exc:  # the exit record still has to be written
            _logger.debug("our own server could not be stopped", exc_info=True)
            log(f"could not stop our server: {exc}")
            return {"status": "error", "error": str(exc)}

    def _stop_at_end(self) -> None:
        """What ``finish`` stops before its record: nothing here."""

    def finish(self, reason: str, detail: str = "", then=None) -> int:
        """A normal exit: the exit record written, then ``then(record)`` (the ``end`` event) while the heartbeat still
        beats and SIGTERM is still handled; the record's code (``interface.end_of``)."""
        self._stop_at_end()
        self.record = self._record(reason, detail=detail)
        try:
            if then is not None:
                then(self.record)
        finally:
            self.close()
        return self.record["code"]

    def close(self) -> None:
        """The heartbeat stopped and the SIGTERM handler put back. After a SIGTERM the
        watchdog stays armed (a daemon): if the exit itself hangs, it still ends us."""
        global _heartbeat
        if self.heartbeat:
            self.heartbeat.stop()
        if _heartbeat is self.heartbeat:
            _heartbeat = None
        if self._prev_handler is not None and threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGTERM, self._prev_handler)
            self._prev_handler = None

    def _on_sigterm(self, signum, frame) -> None:
        """Record the exit, signal our server's group, and unwind the driver.

        The record comes first and the server gets SIGTERM before anything waits, so
        both have happened even if the unwinding hangs; a watchdog ends the process
        before a host's SIGKILL whatever the interrupted code does.

        After ``finish`` wrote its record, the run has ended: that record stands, and the
        watchdog only ends the process sooner, with the record's code.
        """
        if self._terminating:
            return
        self._terminating = True
        if self.record is not None:
            _raw_log(
                f"SIGTERM from {self.stopper} after the run's end ({self.record['reason']}): its record stands; "
                f"exiting {self.record['code']}"
            )
            self._arm(self.record["code"])
            return
        _raw_log(
            f"SIGTERM from {self.stopper}: stopping our own server, recording the iteration as not measured, exiting 0"
        )
        try:
            self._record(_SIGTERM, iteration=self.iteration, say=_raw_log, book=False)  # a handler books nothing
        except Exception as exc:  # noqa: BLE001 - the stop goes on; no logger in a signal handler
            _raw_log(f"could not write the exit record: {exc}", exc_info=exc)
        try:
            from arbor.execute import preflight

            self._signalled = preflight.signal_own_server(server_paths(self.session)[0])
        except Exception as exc:  # noqa: BLE001 - the stop goes on; no logger in a signal handler
            _raw_log(f"could not signal our server: {exc}", exc_info=exc)
        self._arm(0)
        raise Terminated

    def _arm(self, code: int) -> None:
        """The watchdog: the process ends ``exit_after`` seconds from now with ``code``, whatever it is doing. ``EXIT``
        (``os._exit``) is bound now, as the phase watchdog binds it: the tests replace it."""
        if self.exit_after is not None:
            self._watchdog = threading.Timer(self.exit_after, EXIT, args=(code,))
            self._watchdog.daemon = True
            self._watchdog.start()

    def _book_stopped(self) -> None:
        """The iteration in flight, NOT MEASURED, once, with what it declared at its commit; the streak held."""
        if self.iteration is None:
            return
        state_path = self.session / _SESSION_FILE
        try:
            from arbor.state import CampaignState, Recorded

            state = CampaignState.load(state_path)
            if state.iteration >= self.iteration:
                return
            claim = _read_json(self.session / f"iter_{self.iteration}" / CLAIM_FILE) or {}
            state.iteration_started = self.iteration_started or 0.0
            held = state.invalid_streak
            # A deliberate stop (arbor/outcome.py): nothing about the change, and its claim says a candidate was
            # committed.
            out = _outcome.classify(
                _outcome.Obs("measure" if claim else "propose", _outcome.STOPPED, candidate=bool(claim))
            )
            state.iteration_notes.update(cause=out.cause, by=out.by)
            state.record_invalid(
                Recorded(
                    iteration=self.iteration,
                    change=str(claim.get("change") or f"iteration {self.iteration} (stopped by {self.stopper})"),
                    tier=state.tier,
                    reason=f"SIGTERM from {self.stopper}: the iteration did not finish",
                    claim_class=str(claim.get("claim_class") or "B"),
                    findings=[],
                    no_candidate=out.verdict == _outcome.NO_CANDIDATE,
                )
            )
            if out.streak == _outcome.HOLD:
                state.invalid_streak = held  # a deliberate stop holds the unmeasured streak
            state.save(state_path)
        except Exception as exc:  # the stop goes on: the next start books what this one could not
            _logger.debug("an iteration cut by a stop could not be recorded as not measured", exc_info=True)
            log(f"could not record iteration {self.iteration} as not measured: {exc}")

    def _server_after_sigterm(self) -> str:
        """How our server ended after SIGTERM: the group the handler signalled, waited for briefly."""
        if self._signalled is not None:
            from arbor.execute import preflight

            gone = preflight.wait_group_gone(self._signalled, SIGTERM_SERVER_WAIT_S)
            if gone:
                server_paths(self.session)[0].unlink(missing_ok=True)
            return "stopped" if gone else "running"
        return str(self._stop_server(timeout=SIGTERM_SERVER_WAIT_S).get("status"))

    def terminated(self) -> int:
        """After SIGTERM has unwound the driver: book the iteration in flight as NOT
        MEASURED (once), wait briefly for our server, and exit 0.

        It is booked with the intent and change it declared at its commit (``CLAIM_FILE``), so the revisit measures a
        committed change again, as it does any NOT MEASURED one. Booked as a PROBE before, it was never revisited."""
        self._book_stopped()
        status = self._server_after_sigterm()
        self.record = self._record(_SIGTERM, iteration=self.iteration, detail=f"our server: {status}")
        self.close()
        return self.record["code"]


class Run(Stoppable):
    """One component-mode launch: the deadline, the gate, the heartbeat, SIGTERM, the exit."""

    def __init__(self, config, session_dir, clock=time.time, heartbeat_s: float = HEARTBEAT_S):
        super().__init__(session_dir)
        self.config = getattr(config, _CONFIG_ATTR, config)
        self.clock = clock
        self.heartbeat_s = heartbeat_s
        self.reason: str | None = None  # the gate's exit reason

    def start(self, time_budget=None) -> None:
        self.session.mkdir(parents=True, exist_ok=True)
        clear_ends(self.session)  # a previous run's: this run writes its own exit record
        rec = resolve_deadline(self.config, self.session, self.clock())
        self.deadline = rec["deadline_epoch"]
        seeded = seed_plan(self.config, self.session)
        if seeded:
            log(seeded)
        if self.deadline is None:
            log(
                f"run by host {rec['host'] or '(unnamed)'}; no deadline (the host says so): nothing bounds this "
                "run but a STOP, a pause, the iteration limit and a job's hand-off time; first start "
                f"{rec['first_start_iso']}"
            )
        else:
            left = self.deadline - self.clock()
            log(
                f"run by host {rec['host'] or '(unnamed)'}; deadline {rec['deadline']} ({rec['source']}; "
                f"{left / _MINUTE_S:.0f} min left; first start {rec['first_start_iso']})"
            )
        if rec.get("handoff") is not None:
            log(
                f"hand-off time {rec['handoff']} (this job's): no iteration starts that would end after it, and "
                "the run then ends handed_off; the deadline is the campaign's"
            )
        if time_budget is not None:
            log(
                f"time_budget_minutes={time_budget} is ignored: "
                + (
                    "a host's run reads the host's deadline, and this one has none"
                    if self.deadline is None
                    else "the deadline is the clock"
                )
            )
        uncapped = uncapped_phases(self.config) if self.deadline is None else []
        if uncapped:
            log(
                f"WARNING: no cap on the {', '.join(uncapped)} phase (component.phase_minutes -1) and no "
                "deadline: nothing ends such a turn if it hangs, as in a standalone run with phase_minutes 0"
            )
        if host_gates(self.config):
            log("the target, round ends and the round-end A/B are off: the host gates and merges")
        else:
            log(
                "the campaign owns its KEEPs (component.keeps): its target and its round ends are read, as in "
                "a standalone run, within the host's time"
            )
        self._start_heartbeat(self.heartbeat_s)

    def may_start(self, state, kind: str | None = None) -> bool:
        ok, reason, line = gate(
            self.session,
            getattr(state, "lessons", []),
            self.deadline,
            self.clock(),
            start=NextStart(
                handoff=handoff_of(self.session),
                kind=kind,
                guess_starts=not host_gates(self.config),
                config=self.config,
            ),
        )
        log(line + (" -- starting it" if ok else f" -- exiting ({reason})"))
        self.reason = reason
        return ok

    def _stop_at_end(self) -> None:
        """Our own server: the last iteration's stays up until the next one starts, so the run's end stops it."""
        self._stop_server(timeout=_TWO_MINUTES_S)

    def finish(self, reason: str, detail: str = "", then=None) -> int:
        """A normal exit: our own server stopped (the last iteration's stays up until the
        next one starts), the exit record written, then ``then(record)`` (the ``end`` event)
        while the heartbeat still beats and SIGTERM is still handled; the record's code: 0,
        EXIT_UNREACHABLE for `unreachable`, so the host resumes the run once its model answers
        again, and 76 for `paused`."""
        return super().finish(reason, detail, then)

    def abort(self) -> None:
        """A crash (any other exception): our server gets SIGTERM, and no exit record,
        since a crash is the host's to resume (MB resumes non-zero exits). The handler
        goes first, so a SIGTERM during the wait ends the process as it would have."""
        self.close()
        self._stop_server(timeout=_HALF_MINUTE_S)


class Standalone(Stoppable):
    """A run with no host (``arbor.host`` 2.8): its heartbeat and phase watchdog (2.4), and SIGTERM handled as a host's
    run handles it, where it once killed the run outright. A scheduler's cancel, a job's end or a person's ``kill`` now
    books the iteration in flight, writes ``exit.json`` (``sigterm``) and fires ``end``. Its server: the group in
    ``<session>/server/`` on ``@host``; in a container, the servers get SIGTERM (no wait for their memory), and the
    next start's launch clears what is left."""

    hosted = False
    stopper = "outside"

    def __init__(self, config, session_dir):
        super().__init__(session_dir)
        self.config = getattr(config, _CONFIG_ATTR, config) or {}

    def start(self) -> "Standalone":
        self.session.mkdir(parents=True, exist_ok=True)
        self._start_heartbeat()
        return self

    def abort(self) -> None:
        """A crash: no exit record, as under a host; the heartbeat and the handler let go."""
        self.close()
