# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Claude_loop: the iteration's measuring stages: the bench's prompt and the bench turn.

A part of ``arbor.policy.claude_loop``, which gives every name here back; import from there.
"""

from __future__ import annotations

import logging
import shlex
import sys
import traceback
from pathlib import Path
from arbor import checkpoints, component, secret_env
from arbor import outcome as oc
from arbor.records import decisions as _decisions
from arbor.policy import waits as _turn_waits

from arbor.policy.claude_loop.values import (
    _AT_MEASURE,
    _BASH,
    _BENCH,
    _BENCH_OUTPUT_FILE,
    _BENCH_PID_FILE,
    _DEFAULT_METRIC,
    _STATUS_FAILED,
    _TOOL_BASH,
    _TOOL_EDIT,
    _TOOL_READ,
)
from arbor.policy.claude_loop.shapes import (
    _Asks,
    _BenchMetric,
    _BenchParts,
    _BenchPlace,
    _BenchRun,
    _BenchSetUp,
    _Edited,
    _HostRun,
    _Iter,
    _Proposed,
    _Results,
    _Said,
    _Seen,
    _Served,
    _Symptom,
    _Watch,
)
from arbor.policy.claude_loop.prompts import (
    BENCH_ALONE_RULE,
    BENCH_WAIT_WORDS,
    PINNED_VALIDATOR_RULE,
    _component_kill,
    _component_rules,
    _dq,
    _wait_bound,
)
from arbor.policy.claude_loop.turn import _run_claude, _turn_dirs
from arbor.policy.claude_loop.bench import (
    _bench_env,
    _detach_bench,
    _detaches_host_bench,
    _host_bench_steps,
    _mean_script,
    _stop_detached_bench,
)
from arbor.policy.claude_loop.bounds import _cut_by, _run_phase
from arbor.policy.claude_loop.server import _server_launch_cmd
from arbor.policy.claude_loop.booking import _outcome, _settle
from arbor.policy.claude_loop.control import _lost_revert, _server_lost, _serving_outcome

# The entry's logger, by its name: the same one as before the module was a package.
_logger = logging.getLogger("arbor.policy.claude_loop")


def _iter_bench_block(it: _Iter, setup: _BenchSetUp, bench_env: dict[str, str]) -> tuple[str, int, dict]:
    """Step 1 of the bench's prompt for the pack's bench script: the bench's line with every key of its environment,
    one a line, in the container or on this host, and with several replays the loop that runs them and the fixed
    block that books their mean. The step, the number of replays, and the pack's measurement block that number was
    read from (``(run_block, bench_repeats, _meas)``)."""
    campaign, config, container = it.campaign, it.config, it.container
    bench_script, comp = setup.bench_script, setup.comp
    bench_output_path, metric_key = setup.bench_output_path, setup.metric_key
    # Every key, one -e per line. A cut list (`list(bench_env.items())[:8]`, say)
    # silently drops everything after its last entry -- and since server_env is
    # merged in AFTER the 7 base keys, a bench setting such as DURATION never
    # reaches the bench script, which then runs on its own default and is
    # measured under different conditions than the baseline. A truncated env
    # is never the right answer --
    # if a command is too long, wrap it, do not silently shorten what it says.
    bench_env_flags = " \\\n     ".join(
        [f"-e {k}={_dq(v)}" for k, v in bench_env.items()] + [f"-e {k}" for k in secret_env.config_names(config)]
    )
    # The bench's runner and where it runs: `docker exec -e K="v" ... <container> bash`,
    # or in component mode `env K=v ... bash` on this host (no docker there).
    runner, target, out_flag = "docker exec", f"{container} bash", f'-e BENCH_OUTPUT="{bench_output_path}"'
    if comp:
        bench_env_flags = " \\\n     ".join(f"{k}={shlex.quote(v)}" for k, v in bench_env.items())
        runner, target, out_flag = "env", _BASH, f"BENCH_OUTPUT={shlex.quote(bench_output_path)}"

    # REPEATED MEASUREMENT. `bench_repeats` > 1 runs the replay N times and books the MEAN, because a single replay is
    # not a reliable estimate of this workload: re-measuring a byte-identical tree on its own node, same code path, same
    # DURATION, can differ by a few percent. Arbor books best_metric as a running MAX, so with noise that large the bar
    # lands on the luckiest draw and nothing afterwards can clear it.

    # The aggregation is done by a fixed python block, NOT by the sub-agent: asking a model to average numbers it just
    # read is an avoidable way to get a wrong bar. Individual runs are preserved under `runs` so the spread is auditable
    # and a noise audit can widen or tighten the bands from real data.
    # Read from the pack's measurement block FIRST, because that block is reloaded every iteration (driver.py) while
    # `config` is loaded once. So a campaign can start at 2 replays while the noise floor is still being established and
    # drop to 1 once a noise audit has characterised the spread -- without restarting the job, which would cost the
    # allocation. The config key stays supported as the static fallback.
    _meas = campaign.pack.objective.get("measurement", {})
    from arbor.pack import schema as pack_schema

    bench_repeats = pack_schema.bench_repeats(_meas, config)
    if bench_repeats > 1:
        run_env_flags = bench_env_flags.replace(out_flag, out_flag.split("BENCH_OUTPUT=")[0] + 'BENCH_OUTPUT="${OUT}"')
        run_block = (
            f"1. Run the bench {bench_repeats} times and aggregate. Run this EXACTLY:\n"
            f"   ```bash\n"
            f"   for i in $(seq 1 {bench_repeats}); do\n"
            f"     OUT={bench_output_path}.run$i\n"
            f'     echo "[bench] replay $i/{bench_repeats} -> $OUT"\n'
            f"     {runner} \\\n     " + run_env_flags + f" \\\n     {target} {bench_script}\n"
            f"   done\n" + _mean_script(bench_output_path, metric_key) + "   ```\n"
            "   REPORT THE MEAN that block wrote, not any individual replay.\n"
            "   If one replay fails but others succeed, the block aggregates the\n"
            "   successful ones and says how many -- state that in your summary.\n\n"
        )
    else:
        run_block = (
            f"1. Run the bench:\n"
            f"   ```bash\n"
            f"   {runner} \\\n     " + bench_env_flags + f" \\\n     {target} {bench_script}\n"
            f"   ```\n"
            f"   The bench writes results to `{bench_output_path}` on the host.\n\n"
        )
    return run_block, bench_repeats, _meas


def _iter_bench_server_lines(it: _Iter, comp: bool) -> tuple[str, str, str]:
    """What the bench's prompt says of the server: where its log is read, the command that shows it, and how the
    server is started again and waited for with the harness's script (``(head, watch, restart)``). In the
    container; or in component mode on this host, by the server's PID file, with the component's rules up front."""
    config, container, iter_dir = it.config, it.container, it.iter_dir
    # Where the server's log is read and how it is restarted: in the container, or in
    # component mode on this host, by its PID file, with the component rules up front.
    head = f"Container: `{container}`\nServer log: `docker exec {container} tail -5 /tmp/server.log`\n"
    watch = f"docker exec {container} tail -5 /tmp/server.log"
    # A server the bench turn starts again is waited for with the harness's script too (the server turn's, of this
    # iteration): a loop of the turn's own, in the container, is what a turn left running there.
    again_wait = iter_dir / _turn_waits.SERVER
    restart = ""
    if comp:
        pid_file, server_log = component.server_paths(component.session_root(config))
        head = f"{_component_rules(config)}\nServer log: `{server_log}`\n"
        watch = f"tail -5 {shlex.quote(str(server_log))}"
        again_wait = pid_file.parent / _turn_waits.SERVER
        restart = (
            f"   - Restart the server: stop it with `{_component_kill(pid_file)}`, wait until its\n"
            f"     group is gone, and start it again with this launch:\n"
            f"     `{_server_launch_cmd(config)}`\n"
        )
    again = (
        f"with one background Bash call of the harness's wait, as for the bench:\n"
        f"     `bash {shlex.quote(str(again_wait))}` (`HEALTHY`, `EXITED` or `TIMEOUT`, then `DONE`), never a "
        f"loop of your own\n"
    )
    restart = (
        restart + f"     Then wait for it {again}"
        if comp
        else f"   - Restart the server: kill old process, start fresh, then wait for it {again}"
    )
    return head, watch, restart


def _iter_bench_detach(
    it: _Iter, setup: _BenchSetUp, block: tuple[str, int, dict], lines: tuple[str, str, str]
) -> _BenchParts:
    """How the bench is started and waited for, once its shape is known: the host's own bench command in place of
    the pack's script where the host gives one, step 1 detached into a script the turn starts where it is all fixed
    commands, and the harness's wait written for the turn. ``block``: the pack's step 1, the number of replays and
    the pack's measurement block (``_iter_bench_block``); ``lines``: what the prompt says of the server
    (``_iter_bench_server_lines``). The parts the prompt is put together from (``_BenchParts``)."""
    campaign, config, port, iter_dir = it.campaign, it.config, it.port, it.iter_dir
    bench_script, comp = setup.bench_script, setup.comp
    bench_output_path, metric_key = setup.bench_output_path, setup.metric_key
    run_block, bench_repeats, _meas = block
    head, watch, restart = lines
    # Component mode with the host's bench command (component.bench_command): every
    # measurement uses the host's own client, so Arbor ranks a candidate the way the
    # host's gate does (MB: another client sends other prompts, which route the MoE's
    # tokens otherwise). Without one, the pack's bench, as standalone runs it.
    bench_line = f"Bench script: `{bench_script}`\n"
    host_bench = component.bench_command(config) if comp else None
    host_read = component.bench_read(config) if host_bench else None
    # Without bench_read the agent reads the host's result itself, so only the host's command is detached
    # (DETACH_HOST_BENCH_ENV), and the agent's wait ends when it has ended.
    reads_after = bool(host_bench) and not host_read and _detaches_host_bench()
    if host_bench:
        bench_line = "Bench: the host's own command (step 1), not the pack's bench script\n"
        run_block = _host_bench_steps(
            host_bench,
            _BenchPlace(port, iter_dir, bench_output_path),
            _BenchMetric(
                metric_key, bench_repeats, campaign.pack.objective.get("measurement", {}).get("secondary_metric")
            ),
            _HostRun(
                read=host_read, detached=reads_after, unset=secret_env.unset_words(secret_env.config_names(config))
            ),
        )
    # Both modes: the bench would run as a child of the agent's shell (standalone, the `docker exec` client), so a
    # command the CLI ends takes it along (a long replay dies with it, or is left running in the container with no
    # one to read it). Where step 1 is all fixed commands (the pack's bench, or the host's with
    # bench_read), they go into a script the agent starts detached; the agent then only waits. The host's command
    # without bench_read is detached alone (reads_after), and the agent reads its result once the script has ended.
    detached = not host_bench or bool(host_read)
    waits_for = "the bench has written its output"
    # The wait the bench turn runs is the harness's (arbor/policy/waits.py), written once the bench's shape is known:
    # for the output file; with a detached bench, also for its process to be gone.
    wait_output, wait_pid = iter_dir / _BENCH_OUTPUT_FILE, None
    if detached:
        # On this host the bench is the agent's child: it is started without what holds a credential.
        run_block = _detach_bench(
            iter_dir, run_block, secret_env.unset_words(secret_env.config_names(config)) if comp else ""
        )
    if detached or reads_after:
        watch = f"tail -5 {shlex.quote(str(iter_dir / 'bench.log'))}"
        wait_pid = iter_dir / _BENCH_PID_FILE
        if not detached:
            wait_output = None  # the host's command alone is detached: the turn reads its result itself
    if reads_after:
        waits_for = "the bench's script has ended (then read and record its result, as step 1 says)"
    bench_wait = _turn_waits.write(
        iter_dir,
        _turn_waits.BENCH,
        _turn_waits.bench_script(
            wait_output, wait_pid, bound_s=_wait_bound(config, _BENCH, _meas.get("bench_minutes"))
        ),
    )
    return _BenchParts(
        head=head,
        bench_line=bench_line,
        run_block=run_block,
        bench_wait=bench_wait,
        waits_for=waits_for,
        watch=watch,
        restart=restart,
        bench_repeats=bench_repeats,
        detached=detached,
        reads_after=reads_after,
        host_bench=host_bench,
    )


def _iter_bench_words(it: _Iter, edited: _Edited, setup: _BenchSetUp, parts: _BenchParts) -> str:
    """The bench turn's prompt, put together from its parts (``_BenchParts``): what to run, how to wait for it with
    the harness's script, what to do where the server crashes, and how to report the metric."""
    port, iter_dir = it.port, it.iter_dir
    state = edited.prompted.context.at.state
    bench_output_path, metric_key = setup.bench_output_path, setup.metric_key
    head, bench_line, run_block, bench_wait = parts.head, parts.bench_line, parts.run_block, parts.bench_wait
    waits_for, watch, restart, bench_repeats = parts.waits_for, parts.watch, parts.restart, parts.bench_repeats
    detached, reads_after = parts.detached, parts.reads_after
    return (
        f"Run the bench and report the metric. The server is healthy on port {port}.\n\n"
        + head
        + bench_line
        + f"Output file: `{bench_output_path}`\n"
        f"Metric to report: `{metric_key}`\n"
        + (f"Replays this iteration: {bench_repeats} (book the MEAN)\n" if bench_repeats > 1 else "")
        + (PINNED_VALIDATOR_RULE if state.validator_digests else "")
        + "\n## What to do\n\n"
        + run_block
        + f"2. {_turn_waits.says(bench_wait, BENCH_WAIT_WORDS, 'the bench')}\n"
        f"   It ends when {waits_for}. Meanwhile you can\n"
        f"   read progress with `{watch}` when you need it. **The harness ends this turn itself** shortly\n"
        f"   after `{iter_dir / _BENCH_OUTPUT_FILE}` is written: report `METRIC:` as soon as it is there.\n"
        + (
            "   If your wait ends before the bench does, start the wait again or end your turn: the bench keeps\n"
            "   running, and the harness waits for its output and reads it itself. Do not start the bench again\n"
            "   while it runs.\n"
            if detached
            else ""
        )
        + f"   To check that a process still runs, use its PID (`kill -0 <pid>`) or a bracketed pattern\n"
        f"   (`pgrep -f '[b]ench.sh'`): a plain `pgrep -f <pattern>` also matches the shell that runs it,\n"
        f"   so it never comes back empty.\n"
        f"   {BENCH_ALONE_RULE}\n\n"
        f"3. If the server crashes during the bench (ServerDisconnectedError, SIGQUIT, OOM in log):\n"
        f"   - Fix the root cause (reduce a memory-heavy flag, adjust config)\n"
        + restart
        + ("   - Re-run the bench: step 1's line again\n\n" if detached or reads_after else "   - Re-run the bench\n\n")
        + f"4. When done, read the output and report the metric:\n"
        f"   ```bash\n"
        f"   cat {bench_output_path}\n"
        f"   ```\n"
        f"   Then say:\n"
        f"   ```\n"
        f"   METRIC: <value>  (e.g. METRIC: 245.3)\n"
        f"   ```\n"
        f"   If the bench failed after all retries, say:\n"
        f"   ```\n"
        f"   BENCH_FAILED: <reason>\n"
        f"   ```\n"
    )


def _iter_bench_prompt(it: _Iter, edited: _Edited, served: _Served) -> _BenchRun | dict:
    """Step 5, before the bench's turn: where the bench writes, the layout it divides by held to the one the served
    launch makes, and the turn's prompt, built in order from the pack's step 1 (``_iter_bench_block``), what it
    says of the server (``_iter_bench_server_lines``), the bench's start and wait (``_iter_bench_detach``) and its
    words (``_iter_bench_words``). How the bench is run and read (``_BenchRun``). The iteration's result where the
    bench would divide by a layout the served launch does not make: not measured."""
    from arbor.measure import scope as _scope

    campaign, config, port, iter_dir = it.campaign, it.config, it.port, it.iter_dir
    at, change, claim_class = edited.prompted.context.at, edited.change, edited.claim_class
    state, arm = at.state, served.arm
    bench_script = config.get("bench_script", "")
    # BENCH_OUTPUT is consumed INSIDE the container, so it must be a CONTAINER path. `iter_dir` is a host path under
    # session_root, and session_root is bind-mounted at `session_mount` (default /workspace/sessions) -- handing the
    # host path to `docker exec` makes the container silently create that directory in its own writable layer and write
    # there. The host sees nothing, the driver falls back to parsing the agent's METRIC: line, and everything except the
    # primary metric is lost: no agg json (so duration_seconds cannot be checked, which is an integrity rule) and no
    # secondary metric (so the two-axis gate is inert).
    comp = component.server_on_host(config)
    session_mount = config.get("session_mount", "/workspace/sessions")
    if comp:
        # Component mode: the bench runs on this host, where the host path is the path.
        bench_output_path = str(iter_dir / _BENCH_OUTPUT_FILE)
    else:
        try:
            rel = Path(iter_dir).relative_to(Path(campaign.session_root).parent)
            bench_output_path = f"{session_mount}/{rel}/bench_output.json"
        except ValueError:
            # iter_dir is not under the mounted tree; fall back to the host path and
            # say so, rather than silently writing into the container's own layer.
            bench_output_path = str(iter_dir / _BENCH_OUTPUT_FILE)
            print(
                f"[arbor] WARNING: {iter_dir} is not under {campaign.session_root} — "
                f"BENCH_OUTPUT falls back to a host path the container may not share",
                file=sys.stderr,
            )
    metric_key = campaign.pack.objective.get("metric", _DEFAULT_METRIC)

    bench_env = _bench_env(config, port, bench_output_path)
    # The layout the bench divides by comes from the live config, which the agent edits: a card count lower than the
    # launch serves would raise the per-GPU figure with nothing served differently. One the served launch (the live
    # process, else its flags) does not make is not run, and the iteration is not measured, as bench_divisor does.
    # The host's own bench command is told none of these (the pack's bench is): nothing of it is held.
    # A campaign whose OWN config is off is refused at its start (arbor/master/). Where one runs all the same,
    # none of its iterations is measured, whatever the live config says by then: its bar was set on the config's
    # scale, and a count the agent corrected in the live config would be read on another, a gain of that factor
    # with nothing served differently. The reason asks the person who wrote the config, not the agent.
    own_off = None if component.bench_command(config) else _scope.own_config_off(config)
    layout_off = own_off or (
        None
        if component.bench_command(config)
        else _scope.layout_mismatch(bench_env, _scope.served_layout(config, (arm or {}).get("effective")))
    )
    if layout_off:
        state.iteration_notes["layout"] = layout_off
        return _settle(
            _outcome(state, _AT_MEASURE, oc.BENCH_DIVISOR),
            at,
            _Said(change, _scope.layout_said(layout_off, own=bool(own_off)), claim_class),
        )
    setup = _BenchSetUp(bench_script, comp, session_mount, bench_output_path, metric_key)
    run_block, bench_repeats, _meas = _iter_bench_block(it, setup, bench_env)
    lines = _iter_bench_server_lines(it, comp)
    parts = _iter_bench_detach(it, setup, (run_block, bench_repeats, _meas), lines)
    bench_prompt = _iter_bench_words(it, edited, setup, parts)
    return _BenchRun(bench_prompt, setup, _meas, parts.detached, parts.host_bench)


def _iter_bench_alone(it: _Iter, edited: _Edited) -> tuple[dict, dict | None]:
    """The bench runs alone (arbor/measure/company.py): what the campaign's own turns left in the container beside
    the server is stopped, and what was stopped and what is left is said. What the check found, and the iteration's
    result where a process of the campaign's will not stop and a card outside the lease is in use, else None
    (``(alone, ended)``): no bench starts there. Another tenant on the node's other cards goes on the row."""
    from arbor.execute import turns as _turns
    from arbor.measure import company as _company

    config, session_dir_p = it.config, it.session_dir_p
    at, change, claim_class = edited.prompted.context.at, edited.change, edited.claim_class
    state = at.state
    # The bench runs alone (arbor/measure/company.py): what the campaign's own turns left in the container, beside
    # the server, is stopped now. One that will not stop, with a card outside the lease in use, means no bench: the
    # reading would not be the tree's, and an hour is not spent to find that out.
    alone = _company.before(config, session_dir_p, _turns.CONTAINER)
    if alone.get("stopped"):
        print(
            f"[arbor] before the bench: stopped the campaign's own {'; '.join(alone['stopped'][:6])}",
            file=sys.stderr,
            flush=True,
        )
    if alone.get("shared"):
        print(f"[arbor] {alone['shared']}", file=sys.stderr, flush=True)
        return alone, _settle(
            _outcome(state, _AT_MEASURE, oc.BENCH_SHARED), at, _Said(change, alone["shared"], claim_class)
        )
    if alone.get("left"):
        print(
            f"[arbor] before the bench: still running, with no card outside the lease in use: "
            f"{'; '.join(alone['left'][:6])}",
            file=sys.stderr,
            flush=True,
        )
    if alone.get("note"):
        # Another tenant on the node's other cards: not the campaign's doing, and not to be stopped. The reading is
        # booked, and the row says what shared the node.
        state.iteration_notes["company"] = alone["note"]
        print(
            f"[arbor] before the bench: the node's other cards are in use by another tenant "
            f"({alone['note']['cards']}); the reading is booked with that on its row",
            file=sys.stderr,
            flush=True,
        )
    return alone, None


def _iter_bench_ask(it: _Iter, bench: _BenchRun, company_now) -> str:
    """The bench's turn, asked of the agent under the bench's watch: the output file at whose writing the harness
    ends the turn, the length the pack declares for its bench, and for a detached bench its directory and
    ``company_now``, which is asked while the harness waits for a bench that outlives its turn. What the turn
    said."""
    arbor_root, config, workspace = it.arbor_root, it.config, it.workspace
    session_dir_p, iter_dir = it.session_dir_p, it.iter_dir
    bench_prompt, _meas, detached = bench.prompt, bench.measurement, bench.detached
    return _run_phase(
        _run_claude(
            bench_prompt + _decisions.asks(_BENCH),
            arbor_root,
            allowed_tools=[_TOOL_BASH, _TOOL_READ, _TOOL_EDIT],
            label=_BENCH,
            asks=_Asks(dirs=_turn_dirs(session_dir_p, workspace)),
        ),
        _BENCH,
        config,
        watch=_Watch(
            done=iter_dir / _BENCH_OUTPUT_FILE,
            floor_minutes=_meas.get("bench_minutes"),
            bench_dir=iter_dir if detached else None,
            company=company_now if detached else None,
        ),
    )


def _iter_bench_after(it: _Iter, edited: _Edited, shared_bench: dict) -> dict | None:
    """What is asked once the bench's turn has ended, before its output is read. The iteration's result where the
    campaign's own work shared the node while the harness waited for the bench (``shared_bench``, what was seen
    then): what the bench read is not booked. And where the change edits a library's sources that nothing built
    (arbor/execute/builds.py) and the package's config names them: not booked either, and the package is built at
    the change's revisit. Else None; what is told by suffix alone goes on the row, and is said."""
    config, container, session_dir_p = it.config, it.container, it.session_dir_p
    iter_dir, iteration = it.iter_dir, it.iteration
    at, change, claim_class = edited.prompted.context.at, edited.change, edited.claim_class
    state = at.state
    if shared_bench:
        # Seen while the harness waited for the bench: it is stopped (above), and what it read is not booked.
        print(f"[arbor] {shared_bench['shared']}", file=sys.stderr, flush=True)
        return _settle(
            _outcome(state, _AT_MEASURE, oc.BENCH_SHARED), at, _Said(change, shared_bench["shared"], claim_class)
        )

    # A change to a library's sources that built nothing (arbor/execute/builds.py): the server loaded the kept
    # point's binaries, and the bench that just ran read the kept tree. Asked after the bench and not before it: a
    # package may build a library at its first use, and only now has everything the change's code reaches been used.
    # Where the package's config names its sources, the reading is not booked. Told by suffix alone, it goes on the
    # row and the reading is judged.
    from arbor.execute import builds as _builds
    from arbor.execute import kept as _kept_point
    from arbor.execute import trees as _edit_trees

    never_built = _builds.unbuilt(
        container,
        config,
        session_dir_p,
        (_kept_point.load(session_dir_p) or {}).get("trees") or {},
        _edit_trees.committed(iter_dir),
    )
    if never_built:
        said = "; ".join(
            f"{u['tree']}: {', '.join(u['files'][:4])}{', ...' if len(u['files']) > 4 else ''}" for u in never_built
        )
        if any(u["named"] for u in never_built):
            reason = (
                f"the change edits a library's sources and none of that package's libraries differs from the "
                f"kept point's after the bench ({said}): it was not built, so the server ran the kept "
                f"binaries and the bench read the kept tree. Build it in the turn that changes it (the "
                f"package's own build, or remove all of the package's built libraries so that it builds them "
                f"again), and say what was built. At its revisit the package's libraries are removed first, "
                f"so it is built and measured there"
            )
            print(f"[arbor] {reason}", file=sys.stderr, flush=True)
            _builds.build_at_revisit(
                container,
                session_dir_p,
                iteration,
                [u.get("libraries") or u["tree"] for u in never_built if u["named"]],
            )
            return _settle(_outcome(state, _AT_MEASURE, oc.CHANGE_UNBUILT), at, _Said(change, reason, claim_class))
        state.iteration_notes["unbuilt"] = [{"tree": u["tree"], "files": u["files"]} for u in never_built]
        print(
            f"[arbor] WARNING: the change edits what look like a library's sources and no library of the package "
            f"differs from the kept point's ({said}): the bench may have read the kept binaries. Name the "
            f"package's sources in the config (`sources` beside its `path`) to have this checked",
            file=sys.stderr,
            flush=True,
        )
    return None


def _iter_bench_turn(it: _Iter, edited: _Edited, bench: _BenchRun) -> str | dict:
    """Step 5, the bench's turn: the node made the bench's alone (``_iter_bench_alone``), then the turn
    (``_iter_bench_ask``) in its `try`: the harness stops a detached bench whatever the turn's end. What the turn
    said, "" for a turn that failed: what the bench wrote is judged after it. The iteration's result where it ends
    here: the campaign's own work sharing the node, before the bench or while the harness waited for it; a turn cut
    by its cap or by a host's bound, not measured, or, over a server that stopped answering, the change's or the
    node's (``_serving_outcome``); and a change that was never built (``_iter_bench_after``)."""
    from arbor.execute import turns as _turns
    from arbor.measure import company as _company

    config, container, workspace = it.config, it.container, it.workspace
    session_dir_p, iter_dir = it.session_dir_p, it.iter_dir
    at, change, claim_class = edited.prompted.context.at, edited.change, edited.claim_class
    state = at.state
    metric_key, _meas, detached = bench.setup.metric_key, bench.measurement, bench.detached
    alone, ended = _iter_bench_alone(it, edited)
    if ended is not None:
        return ended
    shared_bench: dict = {}

    def _company_now() -> bool:
        seen = _company.during(config, session_dir_p, _turns.CONTAINER, alone.get("note"))
        if seen.get("shared"):
            shared_bench.update(seen)
            return True
        if seen.get("note"):
            note = dict(state.iteration_notes.get("company") or seen["note"])
            note["cards"] = {**(note.get("cards") or {}), **seen["note"]["cards"]}
            note["when"] = "during" if "company" not in state.iteration_notes else "before and during"
            state.iteration_notes["company"] = note
        return False

    print("[arbor] Agent running bench...", file=sys.stderr, flush=True)
    # The bench turn's sweeps leave the detached bench to the harness (turns.SPARES_SERVER), which waits for one that
    # outlives its turn (_until_done) and then stops it.
    _turns.BENCH_PID_FILE = iter_dir / _BENCH_PID_FILE if detached else None
    try:
        try:
            bench_agent_output = _iter_bench_ask(it, bench, _company_now)
        finally:
            # The one stop of a detached bench: after the harness has waited for it as long as it may, and before
            # anything asks the server. One still running would answer for the server, and load the next one.
            _stop_detached_bench(iter_dir)
            _turns.BENCH_PID_FILE = None
    except component.PhaseTimeout as e:
        # A bench cut off by its cap or the deadline measured nothing that can be booked,
        # even if a replay finished. Unless the server stopped answering under the change:
        # a hung bench runs to its cap, and that is the change's failure. Cut by the
        # deadline over a server that answers, it says nothing about the harness either.
        lost = _server_lost(
            config,
            container,
            _Results({"status": _STATUS_FAILED, "error": str(e)}, None, metric_key),
            _meas,
            timed_out=True,
        )
        if e.by_deadline and not lost:
            out = _outcome(state, _AT_MEASURE, _cut_by(e.bound))
        elif lost:  # under load: the node is asked when it has not just served cleanly
            out = _serving_outcome(
                at,
                _Symptom(_AT_MEASURE, oc.BENCH_FAILED, oc.SILENT),
                _Proposed(change, claim_class),
                _Seen(load=True, lost=lost, measurement=_meas),
            )
        else:
            out = _outcome(state, _AT_MEASURE, oc.BENCH_FAILED, liveness=oc.ANSWERS)
        if lost:
            from arbor.measure.gate import lost_reason

            state.iteration_notes["server_lost"] = lost
            if oc.booked(out) == oc.REVERT:
                return _lost_revert(at, change, workspace, lost_reason(f"bench: {e}", lost), lost)
            # Not the change's: the reason says what was seen, and blames nothing on it.
            got = ", ".join(str(c) if c else "no answer" for c in lost.get("probe") or []) or "no answer"
            return _settle(
                out, at, _Said(change, f"{e}: the server stopped answering (one-token requests got {got})", claim_class)
            )
        return _settle(out, at, _Said(change, str(e), claim_class))
    except Exception as e:  # noqa: BLE001 - a bench turn that failed is judged below by what the bench wrote
        _logger.debug("the bench turn failed: %s", checkpoints.redact(traceback.format_exc()))
        bench_agent_output = ""
        print(f"[arbor] Bench agent error: {e}", file=sys.stderr, flush=True)
    ended = _iter_bench_after(it, edited, shared_bench)
    if ended is not None:
        return ended
    return bench_agent_output
