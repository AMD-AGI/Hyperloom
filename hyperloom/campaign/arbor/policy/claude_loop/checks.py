# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Claude_loop: the iteration's stages after the bench: what it left, read and checked, and the correctness check.

A part of ``arbor.policy.claude_loop``, which gives every name here back; import from there.
"""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import replace
from pathlib import Path
from arbor import component
from arbor import outcome as oc

from arbor.policy.claude_loop.values import (
    _AT_MEASURE,
    _BENCH_OUTPUT_FILE,
    _CORRECTNESS,
    _KV_TRACE_FILE,
    _SHORT_PROMPTS,
    _STATUS_FAILED,
)
from arbor.policy.claude_loop.shapes import (
    _BenchRun,
    _Benched,
    _Edited,
    _Iter,
    _Measured,
    _Proposed,
    _Said,
    _Served,
    _Work,
)
from arbor.policy.claude_loop.replies import _bench_failure
from arbor.policy.claude_loop.bounds import _bound_says, _cut_by
from arbor.policy.claude_loop.server import _arm_check, _collect_kv_trace
from arbor.policy.claude_loop.booking import _outcome, _settle
from arbor.policy.claude_loop.restarts import _after_bench
from arbor.policy.claude_loop.evidence import _per_gpu_mismatch
from arbor.policy.claude_loop.judge import _finalize_iteration

# The entry's logger, by its name: the same one as before the module was a package.
_logger = logging.getLogger("arbor.policy.claude_loop")


#: Said once a process: the bench reports no tensor-parallel size, so its divisor is not checked.
_UNSIZED_SAID: list[bool] = []


def _iter_bench_output(it: _Iter, bench: _BenchRun, bench_agent_output: str) -> dict:
    """The bench's output as the harness reads it, said: the file the bench wrote; without a file, a failure the
    turn said; else the number the turn reported, booked for the host's own client and for a pack whose bench
    writes no file; else a failed bench whose error says what is missing."""
    campaign, config, iter_dir = it.campaign, it.config, it.iter_dir
    setup, host_bench = bench.setup, bench.host_bench
    comp, session_mount = setup.comp, setup.session_mount
    bench_output_path, metric_key = setup.bench_output_path, setup.metric_key
    # Extract reported metric
    reported_metric = None
    for line in bench_agent_output.strip().splitlines():
        line = line.strip()
        if line.upper().startswith("METRIC:"):
            try:
                reported_metric = float(line.split(":", 1)[1].strip())
            except ValueError:  # a METRIC line with no number reports none
                pass

    # Read bench_output.json from disk (bench script writes it)
    from arbor.execute.bench import read_result

    bench_output_file = iter_dir / _BENCH_OUTPUT_FILE
    if bench_output_file.exists():
        try:
            bench_output = read_result(json.loads(bench_output_file.read_text()))
        except Exception:  # a record that does not read is a failed bench
            _logger.debug("bench_output.json did not read", exc_info=True)
            bench_output = {"status": _STATUS_FAILED, "error": "invalid JSON in bench_output.json"}
    elif _bench_failure(bench_agent_output) is not None:  # a verdict line, after any METRIC
        bench_output = {"status": _STATUS_FAILED, "error": _bench_failure(bench_agent_output)}
    elif reported_metric is not None and (host_bench or config.get("bench_metric_from_agent")):
        # The host's bench command, whose record the agent writes anyway, or a pack whose bench
        # writes no file (`bench_metric_from_agent`): the agent's number, marked as such.
        bench_output = {"status": "ok", metric_key: reported_metric, "source": "agent_reported"}
    elif reported_metric is not None:
        # The pack's bench script writes the file; without it, the agent's number would skip every
        # check the file carries (the pack's own failure guard, duration_seconds, the secondary
        # metric), so it is not booked. The usual cause is a session_mount that is not the
        # container's path of the session's parent directory.
        mount = (
            ""
            if comp
            else (
                f" (session_mount {session_mount!r} must be the container's path of "
                f"{Path(campaign.session_root).parent})"
            )
        )
        bench_output = {
            "status": _STATUS_FAILED,
            "error": (
                f"no bench_output.json at {bench_output_file}; the bench was told to write "
                f"{bench_output_path}{mount}. The agent reported METRIC {reported_metric}, which is not "
                f"booked without the file"
            ),
        }
    else:
        bench_output = {"status": _STATUS_FAILED, "error": "bench_output.json not found and no metric reported"}

    print(
        f"[arbor] Bench result: {json.dumps({k: v for k, v in bench_output.items() if k not in ('agg_json_path',)})[:300]}",
        file=sys.stderr,
        flush=True,
    )
    return bench_output


def _iter_divisor(it: _Iter, edited: _Edited, benched: _Benched) -> _Benched | dict:
    """Step 5d, the bench divided by the GPUs the server ran on. What the bench left, its scope with the size the
    server ran at where the bench ended well and both are known. The iteration's result where the bench reports
    another size than the launch serves: not measured."""
    from arbor.measure import scope as _scope

    config, iter_dir = it.config, it.iter_dir
    at, change, claim_class = edited.prompted.context.at, edited.change, edited.claim_class
    state = at.state
    bench_output, arm, scope = benched.bench_output, benched.arm, benched.scope
    # A bench's per-GPU figures use a GPU count the bench takes from its own settings, which a change to the launch
    # does not reach (arbor/measure/scope.py): a launch moved from TP4 to TP8 under a bench still dividing by 4 was
    # booked at twice its throughput per GPU. The server's own size is read from the live process when the arm check
    # read it, else from the launch's flags; a bench that reports another is not booked, before any check is spent
    # on it. The scope takes the served size too: the one captured at the iteration's start is the kept tree's.
    if bench_output.get("status") == "ok":
        served, where = _scope.served_tp(config, (arm or {}).get("effective"))
        if served is not None and scope is not None:
            scope = {**scope, "tp": served}
            state.iteration_notes["scope"] = scope
        off = _scope.divisor(served, bench_output)
        if served is not None and not off and not _scope.reports_size(bench_output) and not _UNSIZED_SAID:
            _UNSIZED_SAID.append(True)
            print(
                f"[arbor] the bench reports no tensor-parallel size, so its per-GPU figures are not checked "
                f"against the launch's TP {served}: a change of the launch's size is not followed by this bench "
                f"(said once)",
                file=sys.stderr,
                flush=True,
            )
        if off:
            state.iteration_notes["divisor"] = {**off, "from": where}
            _scope.write(scope, iter_dir)
            return _settle(
                _outcome(state, _AT_MEASURE, oc.BENCH_DIVISOR),
                at,
                _Said(change, _scope.divisor_said(off, where), claim_class),
            )
    return replace(benched, scope=scope)


def _iter_bench_checks(
    it: _Iter, edited: _Edited, bench: _BenchRun, served: _Served, bench_agent_output: str
) -> _Benched | dict:
    """Step 5 after the bench's turn, and Steps 5a to 5d: the bench's output read (``_iter_bench_output``), a
    per-GPU metric booked as the server's total, the KV trace collected, the server the bench measured read for the
    checks after it, and the bench's divisor held to the size the server ran at (``_iter_divisor``). What the bench
    left (``_Benched``). The iteration's result where the reading is not booked: a per-GPU figure booked as a
    total, a server that is another arm or gone after the bench, and another divisor."""
    campaign, arbor_root, config, container = it.campaign, it.arbor_root, it.config, it.container
    iter_dir, scope = it.iter_dir, it.scope
    at, change, claim_class = edited.prompted.context.at, edited.change, edited.claim_class
    state, arm, metric_key = at.state, served.arm, bench.setup.metric_key
    bench_output = _iter_bench_output(it, bench, bench_agent_output)

    # ── Step 5a: a per-GPU metric booked as the server's total ──────────────
    # The client's own report names its GPU count and its per-GPU figures: a booked value that is the count times one
    # of them is the server's total, read off the wrong field. Not measured, naming both numbers.
    if bench_output.get("status") == "ok":
        mismatch = _per_gpu_mismatch(campaign.pack.objective, metric_key, bench_output, iter_dir)
        if mismatch:
            print(f"[arbor] {mismatch}", file=sys.stderr, flush=True)
            return _settle(
                _outcome(state, _AT_MEASURE, oc.BENCH_FAILED, liveness=oc.UNASKED),
                at,
                _Said(change, mismatch, claim_class),
            )

    # ── Step 5b: Collect KV trace if present ────────────────────────────────
    if component.server_on_host(config):
        _collect_kv_trace(
            container,
            iter_dir,
            arbor_root,
            local=component.server_paths(component.session_root(config))[0].parent / _KV_TRACE_FILE,
        )
    else:
        _collect_kv_trace(container, iter_dir, arbor_root)

    # ── Step 5c: the server the bench measured, for the checks after it ─────
    relaunched = False
    if bench_output.get("status") == "ok":
        arm, relaunched, why = _after_bench(state, config, container, iter_dir, arm)
        if why:
            # Restarted as another arm, or gone and not back after the harness's own relaunch (not asked for a token).
            out = (
                _outcome(state, _AT_MEASURE, oc.SERVER_LOST, liveness=oc.UNASKED)
                if relaunched
                else _outcome(state, _AT_MEASURE, oc.ARM_CHANGED)
            )
            return _settle(out, at, _Said(change, why, claim_class))

    # ── Step 5d: the bench divided by the GPUs the server ran on ────────────
    return _iter_divisor(it, edited, _Benched(bench_output, arm, relaunched, scope))


def _iter_short_prompts(it: _Iter, correctness: dict) -> None:
    """The short-prompt probe on this iteration's server (arbor/measure/short_prompts.py), recorded only, and said:
    where the correctness check passed, a KEEP is checked on short prompts, and the probe's phase has time left."""
    config, session_dir_p, iter_dir = it.config, it.session_dir_p, it.iter_dir
    # Component mode: the short-prompt probe on this server, recorded only; a KEEP
    # compares it with a second process of the tree (arbor/measure/short_prompts.py).
    sp_cap = (
        component.phase_seconds(config, _SHORT_PROMPTS) if component.keep_checks(config)["short_prompts"] else None
    )  # no check at a KEEP: no probe
    if correctness.get("passed") and sp_cap is not None and sp_cap > 0:
        from arbor.measure import short_prompts as _sp

        component.phase(_SHORT_PROMPTS, sp_cap)
        doc = _sp.probe_iteration(config, session_dir_p, iter_dir, sp_cap)
        print(
            f"[arbor] Short prompts: {doc.get('answered', 0)} of {doc.get('prompts', 64)} answered"
            + (f" ({doc['error']})" if doc.get("error") else ""),
            file=sys.stderr,
            flush=True,
        )


def _iter_correctness(it: _Iter, edited: _Edited, benched: _Benched) -> dict:
    """Step 6, the harness runs the correctness check, bounded like every other phase; in component mode the
    short-prompt probe on this server (``_iter_short_prompts``); the arm read once more where the harness did not
    start the server again for the checks after the bench; then the judge (``_finalize_iteration``), whose result
    is the iteration's. Without the judge, the iteration's result where no time is left for the check or the check
    was cut: not measured."""
    from arbor.execute.bench import run_correctness

    config, workspace, iter_dir, iter_start_ts = it.config, it.workspace, it.iter_dir, it.iter_start_ts
    context, agent_output = edited.prompted.context, edited.agent_output
    change, claim_class = edited.change, edited.claim_class
    at = context.at
    state = at.state
    bench_output, arm = benched.bench_output, benched.arm
    relaunched, scope = benched.relaunched, benched.scope
    # Component mode bounds it like every other phase: the pack's bench_timeout alone
    # could let it run past the host's deadline. Cut off, it books nothing.
    cap = component.phase_seconds(config, _CORRECTNESS)
    cut = component.bound_name(config, _CORRECTNESS)  # which bound a cap that cuts it is: a host's, or none
    if cap is not None and cap <= 0:
        return _settle(
            _outcome(state, _AT_MEASURE, _cut_by(cut)),
            at,
            _Said(change, f"correctness phase not started: no time is left before {_bound_says(cut)}", claim_class),
        )
    from arbor.execute.bench import correctness_seconds

    component.phase(_CORRECTNESS, correctness_seconds(config, cap))  # the heartbeat's
    correctness = run_correctness(config, str(iter_dir), cap=cap)
    if correctness.get("capped"):
        out = (
            _outcome(state, _AT_MEASURE, _cut_by(cut))
            if cut
            else _outcome(state, _AT_MEASURE, oc.EVAL_TIMEOUT, liveness=oc.UNASKED)
        )
        return _settle(
            out,
            at,
            _Said(
                change,
                f"correctness phase timed out after {correctness['capped']} s "
                f"({_bound_says(cut) if cut else 'its cap'})",
                claim_class,
            ),
        )
    print(f"[arbor] Correctness: {correctness.get('passed', False)}", file=sys.stderr, flush=True)
    _iter_short_prompts(it, correctness)
    if not relaunched:
        # A server the harness relaunched for the checks is not what the bench measured: the read after the bench
        # (Step 5c) stands for it.
        arm = _arm_check(state, config, iter_dir, prior=arm)

    return _finalize_iteration(
        turn=context,
        proposed=_Proposed(change, claim_class),
        work=_Work(workspace, iter_dir, agent_output, iter_start_ts),
        measured=_Measured(
            bench_output=bench_output, correctness=correctness, arm=arm, scope=scope, served_healthy=True
        ),
    )
