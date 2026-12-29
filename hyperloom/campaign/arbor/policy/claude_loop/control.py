# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Claude_loop: the control after a serving failure: the kept tree served again, a server lost under load, a busy node.

A part of ``arbor.policy.claude_loop``, which gives every name here back; import from there.
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from arbor import component
from arbor import outcome as oc
from arbor.state import Recorded

from arbor.policy.claude_loop.values import (
    _AT_SERVE,
    _CONTROL,
    _CONTROL_FAIL,
    _CONTROL_PASS,
    _CONTROL_UNAVAILABLE,
    _CORRECTNESS,
    _DEFAULT_PORT,
    _HALF_MINUTE_S,
    _LOST_MARGIN_S,
    _MINUTE_WHOLE_S,
    _REVERT,
    _SERVER,
    _SESSION_FILE,
    _STATUS_SKIPPED,
    _STUCK,
    _TEN_S,
    _THREE,
)
from arbor.policy.claude_loop.shapes import _Pass, _Proposed, _Results, _Said, _Seen, _Symptom
from arbor.policy.claude_loop.bounds import _bound_says
from arbor.policy.claude_loop.server import (
    _curl,
    _lease_held_after_stop,
    _server_alive,
    _server_log_tail,
    _start_server,
    _starting,
    _stop_server,
    _stuck,
    _wait_healthy,
)
from arbor.policy.claude_loop.booking import _control_restored, _control_says, _outcome, _safe_revert, _settle

# The entry's logger, by its name: the same one as before the module was a package.
_logger = logging.getLogger("arbor.policy.claude_loop")


def _serving_evidence(at: _Pass, failure: _Symptom, proposed: _Proposed, seen: _Seen | None = None) -> dict:
    """What the classifier reads beside a serving failure's symptom (arbor/outcome.py): whether this node has served
    cleanly and the failures since, and, when those cannot say whose fault it is (a second failure in a row, or a
    node's first serve), the control: the kept tree served again (``_control``). The control's result, what it saw
    and whether it put the kept tree back go on the row (``control``).

    Before either: a kept tree whose own serves show the failure the candidate's log shows (``seen.lost``'s signal
    lines; arbor/measure/stability.py ``base_failure``) is an unstable base, whatever the node last did, and no
    control is spent on it. The row's ``base_unstable`` names the evidence. Without ``seen``: not under load, no lost
    server's evidence, no measurement block."""
    from arbor.measure import stability as _stability

    state, session_dir_p, iteration = at.state, at.session_dir_p, at.iteration
    phase, symptom, liveness = failure.phase, failure.symptom, failure.liveness
    load, lost, measurement = (seen.load, seen.lost, seen.measurement) if seen is not None else (False, None, None)
    evidence = state.node_evidence()
    same = _stability.base_failure(session_dir_p, state.lessons, iteration, measurement, (lost or {}).get("signals"))
    if same:
        state.iteration_notes["base_unstable"] = same
        return {**evidence, "base_unstable": True}
    if oc.classify(oc.Obs(phase, symptom, liveness=liveness, **evidence)) != oc.NEEDS_CONTROL:
        return evidence
    result, detail, seconds = _control(at, proposed, load)
    stuck = result == _STUCK  # no control ran, and none can: the caller ends the run (``_control_stuck``)
    # The row's result is one of the classifier's (arbor/outcome.py ``CONTROLS``): a stuck server made it unavailable.
    state.iteration_notes["control"] = {
        "result": _CONTROL_UNAVAILABLE if stuck else result,
        "detail": detail,
        "seconds": seconds,
        "restored": result in (_CONTROL_PASS, _CONTROL_FAIL),
        **({"stuck": True} if stuck else {}),
    }
    if result == _CONTROL_PASS:
        state.node_note(clean=True)  # the node serves: what failed before it is not suspect, nor is the node
    if stuck:
        return evidence
    return {**evidence, "control": result}


def _control_stuck(state) -> bool:
    """Whether this iteration's control found a server of Arbor's that did not stop: the run ends for a person."""
    return bool((state.iteration_notes.get("control") or {}).get("stuck"))


def _serving_outcome(at: _Pass, failure: _Symptom, proposed: _Proposed, seen: _Seen | None = None) -> "oc.Outcome":
    """A serving failure's outcome, the node asked when only it can say whose fault it is (``_serving_evidence``),
    and the alarm raised when the node is what failed (``_alarm``)."""
    state, config, container, session_dir_p, iteration = (
        at.state,
        at.config,
        at.container,
        at.session_dir_p,
        at.iteration,
    )
    phase, symptom, liveness = failure.phase, failure.symptom, failure.liveness
    evidence = _serving_evidence(at, failure, proposed, seen)
    if _control_stuck(state):
        return _outcome(state, phase, oc.SERVER_STUCK)
    out = _outcome(state, phase, symptom, liveness=liveness, **evidence)
    if out.alarm:
        _alarm(state, config, container, session_dir_p, iteration)
    return out


def _control_done(result: str, detail: str, t0: float) -> tuple[str, str, float]:
    """The control's result as ``_control`` returns it, said on stderr when it is known: the result, what was seen,
    and the seconds since ``t0``, the control's start."""
    print(f"[arbor] Control: {result} — {detail}", file=sys.stderr, flush=True)
    return result, detail, round(time.monotonic() - t0, 1)


def _control_wait(at: _Pass) -> str | int:
    """Whether a control can be run. A string says why not: the policy's ``control`` is off, the session has no kept
    tree, or no time is left before the deadline. Else the seconds the kept tree's server is given to come up."""
    from arbor.execute import kept

    state, config, container, session_dir_p = at.state, at.config, at.container, at.session_dir_p
    if getattr(state.policy, _CONTROL, "auto") != "auto":
        return "the policy's `control` is off"
    if not container or not config.get("workspace_root") or not kept.load(session_dir_p):
        return "the session has no kept tree to serve"
    wait = component.phase_seconds(config, _SERVER)
    if wait is not None and wait <= 0:
        return f"no time is left before {_bound_says(component.bound_name(config, _SERVER))}"
    return int(wait if wait is not None else component.server_boot_s(config))


@dataclass(frozen=True)
class _ControlRun:
    """What the parts of a control share (``_control``): the config and the container; the iteration's directory,
    where the control keeps its logs; ``wait``, the seconds the kept tree's server is given to come up; the cards
    the config names; and ``t0``, when the control started."""

    config: dict
    container: str
    iter_dir: Path
    wait: int
    gpu_ids: Any
    t0: float


def _control_takes_node(run: _ControlRun) -> tuple[str, str | None]:
    """Take the node over for the control: say so, keep the candidate's server log, stop its server. ``(held,
    stuck)``: what still holds the cards after the stop ("" for nothing), and the stop's message when a server of
    Arbor's is what holds them (``_stuck``), else None."""
    config, container, iter_dir, wait, gpu_ids = run.config, run.container, run.iter_dir, run.wait, run.gpu_ids
    print(
        f"[arbor] Control: this node has not just served cleanly, so the kept tree is served again to say whether "
        f"the change or the node failed (up to {wait // _MINUTE_WHOLE_S} min)",
        file=sys.stderr,
        flush=True,
    )
    component.phase(_SERVER, wait)  # the heartbeat's: a server start, with its bound
    try:  # the candidate's log, before the control's server writes over it
        (iter_dir / _CONTROL).mkdir(parents=True, exist_ok=True)
        (iter_dir / _CONTROL / "candidate_server.log").write_text(_server_log_tail(config, container, 50_000))
    except Exception:  # evidence, never a verdict
        _logger.debug("the candidate's server log was not kept before the control", exc_info=True)
    _stop_server(config, container, gpu_ids)
    held = _lease_held_after_stop(config, container, gpu_ids)
    stuck = _stuck(config, container, held) if held else None
    return held, stuck


def _control_under_load(run: _ControlRun) -> tuple[str, str, float] | None:
    """The control under load: the pack's correctness check run on the kept tree's server as load, and the server
    asked for one token again after it. The control's result (``_control_done``); None where no time is left for
    the check, and nothing ran."""
    from arbor.execute.bench import correctness_seconds, run_correctness

    config, iter_dir, t0 = run.config, run.iter_dir, run.t0
    cap = component.phase_seconds(config, _CORRECTNESS)
    if cap is None or cap > 0:
        component.phase(_CORRECTNESS, correctness_seconds(config, cap))
        try:
            run_correctness(config, str(iter_dir / _CONTROL), cap=cap)
        except Exception as exc:  # the load, not a check: only what the server does after counts
            _logger.debug("the control's correctness check raised", exc_info=True)
            print(f"[arbor] Control: the correctness check raised ({exc})", file=sys.stderr, flush=True)
        codes = _asked(config)
        if codes:
            return _control_done(
                _CONTROL_FAIL,
                f"the kept tree's server stopped answering under the correctness check: one-token requests got {codes}",
                t0,
            )
        return _control_done(
            _CONTROL_PASS, "the kept tree's server came up, and answered before and after the correctness check", t0
        )
    return None


def _control_serves(run: _ControlRun, held: str, load: bool) -> tuple[str, str, float]:
    """Serve the kept tree for the control and ask it for one token, under load too when ``load`` says so
    (``_control_under_load``): the control's result (``_control_done``). ``held``: the cards are another process's,
    and nothing is started. The server's log is kept and the server stopped at the end, whatever the result."""
    config, container, iter_dir, wait, gpu_ids = run.config, run.container, run.iter_dir, run.wait, run.gpu_ids
    t0 = run.t0
    try:
        if held:
            return _control_done(_CONTROL_FAIL, f"its cards are held by another process: {held}", t0)
        _starting(_CONTROL)
        _start_server(config)
        if not _wait_healthy(config, timeout=wait):
            return _control_done(_CONTROL_FAIL, f"the kept tree's server did not come up in {wait} s", t0)
        codes = _asked(config)
        if codes:
            return _control_done(
                _CONTROL_FAIL, f"the kept tree's server came up and one-token requests got {codes}", t0
            )
        if load:
            loaded = _control_under_load(run)
            if loaded:
                return loaded
        return _control_done(_CONTROL_PASS, "the kept tree's server came up and answered a one-token request", t0)
    finally:
        try:
            (iter_dir / _CONTROL / "server.log").write_text(_server_log_tail(config, container, 50_000))
        except Exception:  # evidence, never a verdict
            _logger.debug("the control's server log was not kept", exc_info=True)
        _stop_server(config, container, gpu_ids)


def _control(at: _Pass, proposed: _Proposed, load: bool) -> tuple[str, str, float]:
    """The control: serve the kept tree again on this node and ask it for one token, to tell a change that broke
    serving from a node that no longer serves. ``("pass" | "fail" | "unavailable", what it saw, seconds)``.

    - **unavailable**, and the tree not touched: the policy's ``control`` is off, the session has no kept tree, or
      no time is left before the deadline.
    - **stuck**, and the tree not touched: the candidate's own server did not stop and still holds the cards. No
      control can be run, and the run ends for a person (``_stuck``).
    - Otherwise the candidate's server is stopped, its change noted for the revisit (its commits, while they are
      still the tree's head; a REVERT takes the note out again) and the kept tree restored, which the pass would do
      anyway. Then the kept tree is started and asked for one token, as a lost server is. ``load``: the failure came
      under load, so the pack's correctness check is run too, the cheapest load the harness runs itself, and the
      server is asked again after it.
    - **fail**: the cards are held by another process, the server does not come up, or it does not answer.
      **pass**: it answers.

    The server it started is stopped at the end; the kept tree stays."""
    from arbor.execute import kept

    config, container, session_dir_p, iteration = at.config, at.container, at.session_dir_p, at.iteration
    t0 = time.monotonic()
    iter_dir = session_dir_p / f"iter_{iteration}"
    wait = _control_wait(at)
    if isinstance(wait, str):
        return _control_done(_CONTROL_UNAVAILABLE, wait, t0)
    run = _ControlRun(config, container, iter_dir, wait, config.get("gpu_ids"), t0)
    held, stuck = _control_takes_node(run)
    if stuck:
        # Arbor stops a server with SIGTERM, never SIGKILL. One that does not act on it (hung in the engine, or
        # stopped) keeps its cards: the kept tree cannot be served, and that says nothing about the node.
        return _control_done(_STUCK, stuck, t0)
    kept.note_invalid(
        container,
        config,
        session_dir_p,
        kept.Invalid(
            iteration,
            {
                "change": proposed.change,
                "claim_class": proposed.claim_class,
                "reason": "its server failed; a control was run",
            },
        ),
    )
    kept.restore(container, config, session_dir_p, iteration, "the control serves the kept tree")
    return _control_serves(run, held, load)


def _busy(at: _Pass, held: str, proposed: _Proposed, reason: str) -> dict:
    """Book an iteration that cannot start a server because its cards are held after Arbor's own stop: by another
    process (NOT MEASURED, ``node_busy``, with ``reason``), or by a server of Arbor's that did not stop, which ends
    the run for a person (``server_stuck``)."""
    state, config, container = at.state, at.config, at.container
    change, claim_class = proposed.change, proposed.claim_class
    stuck = _stuck(config, container, held)
    if stuck:
        return _settle(_outcome(state, _AT_SERVE, oc.SERVER_STUCK), at, _Said(change, stuck, claim_class))
    return _settle(_outcome(state, _AT_SERVE, oc.NODE_BUSY), at, _Said(change, reason, claim_class))


def _asked(config: dict) -> list[int]:
    """One-token requests as a lost server gets them (``_server_lost``): [] as soon as one is answered, else the
    codes of LOST_TRIES that were not."""
    codes: list[int] = []
    for k in range(LOST_TRIES):
        code = _one_token(config)
        if code not in LOST_CODES:
            return []
        codes.append(code)
        if k + 1 < LOST_TRIES:
            time.sleep(LOST_GAP_S)
    return codes


def _alarm(state, config: dict, container: str, session_dir_p: Path, iteration: int) -> list[int]:
    """The kept tree failed its control on this node: the changes reverted there as serving failures since the node
    last served cleanly may have been the node's, and go back to the revisit queue. The iterations noted."""
    from arbor.execute import kept

    noted = []
    for row in state.node_suspects():
        if row.get("iteration") == iteration:
            continue
        why = (
            f"reverted as the change's serving failure ({str(row.get('reason') or '')[:200]}); the kept tree then "
            f"failed on the same node (iteration {iteration}'s control), so the node may have been what failed"
        )
        try:
            if kept.note_reverted(container, config, session_dir_p, row, why):
                noted.append(row["iteration"])
        except Exception as exc:  # bookkeeping: the verdict stands
            _logger.debug("a reverted iteration was not noted for the revisit", exc_info=True)
            print(
                f"[arbor] WARNING: iteration {row.get('iteration')} was not noted for the revisit: {exc}",
                file=sys.stderr,
                flush=True,
            )
    if noted:
        state.iteration_notes["alarm"] = noted
        print(
            f"[arbor] The node failed with the kept tree: iteration {', '.join(map(str, noted))}, reverted as "
            f"serving failures on it, noted for the revisit",
            file=sys.stderr,
            flush=True,
        )
    return noted


#: The test for a server that stopped answering (_server_lost): a one-token completion, LOST_TRIES times, each with
#: LOST_TIMEOUT_S, LOST_GAP_S apart. Not a health check: a hung engine's HTTP front end can still pass `/health`.
LOST_TRIES, LOST_TIMEOUT_S, LOST_GAP_S = _THREE, _HALF_MINUTE_S, _TEN_S
#: The answers that mean no server: none at all (0), or a server error.
LOST_CODES = (0, 500, 502, 503, 504)


def _one_token(config: dict) -> int:
    """The HTTP status of a one-token completion on the served model; 0 when nothing answers in LOST_TIMEOUT_S."""
    body = json.dumps(
        {"model": config.get("model_name") or config.get("model_path") or "", "prompt": "Hello", "max_tokens": 1}
    )
    try:
        r = _curl(
            config,
            [
                "-s",
                "-o",
                "/dev/null",
                "-w",
                "%{http_code}",
                "-m",
                str(LOST_TIMEOUT_S),
                "-H",
                "Content-Type: application/json",
                "-d",
                body,
                f"http://localhost:{config.get('port', _DEFAULT_PORT)}/v1/completions",
            ],
            LOST_TIMEOUT_S + _LOST_MARGIN_S,
            capture_output=True,
            text=True,
        )
        return int((r.stdout or "").strip() or 0)
    except (subprocess.TimeoutExpired, OSError, ValueError):
        return 0


def _server_lost(
    config: dict, container: str, results: _Results, measurement: dict | None = None, timed_out: bool = False
) -> dict | None:
    """Whether the server the harness saw healthy this iteration hung or died under the change (a switch that hangs
    the server is otherwise booked NOT MEASURED, as the harness's failure, every time it is tried).

    Asked only after a failure a lost server explains: a correctness check that could not reach the model, a bench
    that did not run or had no traffic, a bench turn past its cap (``timed_out``). Every path here comes after the
    harness's own health check passed. Then a one-token completion, LOST_TRIES times: any answer but LOST_CODES (a
    404 for another served name included) means the server answers, and the iteration stays NOT MEASURED. None, or
    the evidence: ``probe`` (the codes), ``alive`` (component mode: its PID; else None), ``signals`` (the stability
    check's failure lines in its log)."""
    from arbor.measure import stability as _stability

    bench_output, correctness, metric_key = results.bench_output, results.correctness, results.metric_key
    if not _lost_explains(bench_output, correctness, metric_key, timed_out):
        return None
    codes: list[int] = []
    for k in range(LOST_TRIES):
        code = _one_token(config)
        codes.append(code)
        if code not in LOST_CODES:
            return None
        if k + 1 < LOST_TRIES:
            time.sleep(LOST_GAP_S)
    try:
        log = _server_log_tail(config, container, 2000)
    except Exception:  # evidence, never a verdict
        _logger.debug("the server's log was not read after it stopped answering", exc_info=True)
        log = ""
    lost = {
        "probe": codes,
        "alive": _server_alive(config),
        "signals": _stability.found(log, _stability.signals(measurement)),
    }
    print(
        f"[arbor] The server stopped answering under this change: one-token requests got {codes}"
        + (f"; its log: {lost['signals'][0]}" if lost["signals"] else ""),
        file=sys.stderr,
        flush=True,
    )
    return lost


def _lost_explains(bench_output: dict, correctness: dict | None, metric_key: str, timed_out: bool = False) -> bool:
    """Whether this is a failure a lost server would explain, so the server is asked for one token (``_server_lost``):
    a correctness check that could not reach the model, a bench that did not run or had no traffic, a bench turn past
    its cap. Not a read-only probe, which served nothing."""
    from arbor.measure import gate as _gate

    if bench_output.get("status") == _STATUS_SKIPPED:
        return False
    value = bench_output.get(metric_key)
    no_traffic = isinstance(value, (int, float)) and not isinstance(value, bool) and value <= 0
    unreachable = (
        correctness is not None
        and not correctness.get("passed")
        and _gate._correctness_is_infrastructure(str(correctness.get("error") or ""))
    )
    return bool(timed_out or unreachable or bench_output.get("status") != "ok" or no_traffic)


def _lost_revert(at: _Pass, change: str, workspace: str, reason: str, lost: dict) -> dict:
    """Book a REVERT for a server that hung or died under the change before the gate could run (a bench turn past
    its cap), as a server that never came up is booked: the server stopped, the tree reverted (``workspace``, in
    the pass's container, with its config)."""
    state, config, container, session_dir_p, iteration = (
        at.state,
        at.config,
        at.container,
        at.session_dir_p,
        at.iteration,
    )
    reason = _control_says(reason, state)
    print(f"[arbor] REVERT — {reason}", file=sys.stderr, flush=True)
    _stop_server(config, container, config.get("gpu_ids"))
    state.iteration_notes["server_lost"] = lost
    restored = _control_restored(state)  # its control put the kept tree back: nothing is left to undo
    state.record_revert(Recorded(iteration=iteration, metric=0.0, change=change, tier=state.tier, reason=reason))
    state.save(session_dir_p / _SESSION_FILE)
    if not restored:
        _safe_revert(container, workspace, config)
    return {"iteration": iteration, "decision": _REVERT, "metric": 0.0, "change": change, "reason": reason}
