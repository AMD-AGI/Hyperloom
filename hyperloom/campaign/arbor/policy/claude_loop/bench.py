# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Claude_loop: the bench as a script: its environment, the host's bench steps, a detached bench and its stop.

A part of ``arbor.policy.claude_loop``, which gives every name here back; import from there.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path
from arbor import component, secret_env

from arbor.policy.claude_loop.values import _BENCH_PID_FILE, _TERM_WAIT_S
from arbor.policy.claude_loop.shapes import _BenchMetric, _BenchPlace, _HOST_RUN_PLAIN, _HostRun


def _mean_script(
    bench_output_path: str, metric_key: str, secondary_key: str | None = None, extra: tuple[str, ...] = ()
) -> str:
    """The fixed block that books the MEAN of the replays' ``<BENCH_OUTPUT>.run*`` files.

    Run as given, never by the agent's own arithmetic: asking a model to average
    numbers it just read is an avoidable way to get a wrong bar. ``extra``: more keys to
    average (what ``component.bench_read`` reads, the guards among them).
    """
    keys = [metric_key, "p90_interactivity", "p50_interactivity"]
    for k in (secondary_key, *extra):
        if k and k not in keys:
            keys.append(k)
    keys_src = ",".join(f"'{k}'" for k in keys)
    return (
        f"   python3 - <<'AGG'\n"
        f"import json, glob, statistics as st\n"
        f"runs = []\n"
        f"for f in sorted(glob.glob('{bench_output_path}.run*')):\n"
        f"    try: runs.append(json.load(open(f)))\n"
        f"    except Exception: pass\n"
        f"ok = [r for r in runs if r.get('status') == 'ok']\n"
        f"if not ok:\n"
        f"    json.dump({{'status':'failed','error':'no successful replay'}},\n"
        f"              open('{bench_output_path}','w'))\n"
        f"else:\n"
        f"    agg = dict(ok[-1])\n"
        f"    for key in ({keys_src}):\n"
        f"        vals = [r[key] for r in ok if isinstance(r.get(key), (int, float))]\n"
        f"        if vals:\n"
        f"            agg[key] = round(st.mean(vals), 5)\n"
        f"            agg[key + '_runs'] = vals\n"
        f"            agg[key + '_spread_pct'] = round(100*(max(vals)-min(vals))/st.mean(vals), 3) if len(vals) > 1 else 0.0\n"
        f"    agg['replays'] = len(ok)\n"
        f"    agg['aggregation'] = 'mean'\n"
        f"    json.dump(agg, open('{bench_output_path}','w'), indent=1)\n"
        f"    print('[bench] mean over', len(ok), 'replays:',\n"
        f"          {{k: agg[k] for k in agg if k.endswith('_runs') or k=='{metric_key}'}})\n"
        f"AGG\n"
    )


# How a pack's second metric is read off a host's client that reports latencies rather than the
# metric itself; the serving pack's validator/bench.sh computes them the same way.
SECONDARY_FROM_LATENCY = {
    "p90_interactivity": "1000 / the p90 time per output token (TPOT) in ms",
    "p50_interactivity": "1000 / the median TPOT in ms",
    # An AgentX host's axis, as InferenceX's harness publishes it (request_metrics.latency.e2e_norm_intvty).
    "e2e_norm_intvty_p50": (
        "1 / the median over requests of (end-to-end latency in s / output tokens); "
        "its `e2e_norm_intvty` p50 when the client publishes that"
    ),
    "e2e_norm_intvty_p90": (
        "1 / the p90 over requests of (end-to-end latency in s / output tokens); "
        "its `e2e_norm_intvty` p90 when the client publishes that"
    ),
}


# component.bench_read's fixed block: the metrics from the host client's report, by dotted path, into a bench output
# file; a report that does not read, a path that is not a number there, or a ``require`` path that is not its value (a
# round the client did not complete keeps its numbers) writes a failed one (NOT_MEASURED). The objective's metric must
# be among the keys.
_READ_BLOCK = r"""   python3 - <<'READ'
import json
from pathlib import Path
out, dest = Path(__OUT__), __DEST__
name, keys, need = __FILE__, __KEYS__, __NEED__
require = json.loads(__REQUIRE__)

def fail(why):
    json.dump({"status": "failed", "error": "bench_read: " + why}, open(dest, "w"))
    print("[bench_read] NOT MEASURED:", why)

def at(doc, path):
    for part in path.split("."):
        doc = doc.get(part) if isinstance(doc, dict) else None
    return doc

missing = [k for k in need if k not in keys]
try:
    doc = None if missing else json.loads((out / name).read_text())
except (OSError, ValueError) as exc:
    doc, why = None, f"{name} under {out} did not read: {exc}"
unmet = [] if doc is None else [(p, want, at(doc, p)) for p, want in require.items()
                                if at(doc, p) != want or isinstance(at(doc, p), bool) != isinstance(want, bool)]
if missing:
    fail(f"no path for {', '.join(missing)}")
elif unmet:
    fail("; ".join(f"{p} is {json.dumps(got)}, not {json.dumps(want)}" for p, want, got in unmet))
elif doc is not None:
    rec, bad = {"status": "ok", "source": "bench_command"}, None
    for key, path in keys.items():
        v = doc
        for part in path.split("."):
            v = v.get(part) if isinstance(v, dict) else None
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            bad = f"{path} is not a number in {out / name}"
            break
        rec[key] = v
    if bad:
        fail(bad)
    else:
        json.dump(rec, open(dest, "w"))
        print("[bench_read]", rec)
else:
    fail(why)
READ
"""


def _read_block(out_dir, dest: str, read: dict, need: list[str]) -> str:
    return (
        _READ_BLOCK.replace("__OUT__", json.dumps(str(out_dir)))
        .replace("__DEST__", json.dumps(dest))
        .replace("__FILE__", json.dumps(read["file"]))
        .replace("__KEYS__", json.dumps(read["keys"]))
        .replace("__NEED__", json.dumps(need))
        .replace("__REQUIRE__", json.dumps(json.dumps(read.get("require") or {})))
    )


#: The served layout, as the bench reads it: the cards it divides a per-GPU figure by (GPU_COUNT) and the sizes it
#: counts them from or labels its row with (TP, DP_SIZE, EP_SIZE, PP_SIZE, PCP_SIZE, DCP_SIZE). A KEEP that changes the
#: launch's layout changes these in the live config (arbor/config.json), and the server runs with them; the bench
#: takes them from there. No other key follows the live config: what defines the measurement (DURATION, the
#: operating point, the corpus, the client, the bench's mode) stays the campaign's, which the agent cannot change.
LAYOUT_ENV = ("GPU_COUNT", "TP", "DP_SIZE", "EP_SIZE", "PP_SIZE", "PCP_SIZE", "DCP_SIZE")


def _bench_env(config: dict, port, bench_output_path: str) -> dict[str, str]:
    """The pack's bench's variables, as every measurement passes them: the iteration's bench, and in component mode the
    root's baseline (arbor/master/), so the bar and the candidates run the same bench. The server's env follows, as
    the bench script may read it; in component mode without GPU masks (the host's hold). A redacted value is not
    here: the bench takes it from Arbor's environment (arbor/secret_env.py).

    The operating point is ``point_env``'s (arbor/execute/bench.py), the one rule an A/B's bench takes too: the
    config's own keys, and the server's env over them, which the loop below does. The served layout (``LAYOUT_ENV``)
    is the live config's: a KEEP that serves on more cards (GPU_COUNT 4 -> 8 for two data-parallel replicas) had its
    next bench still told the campaign's 4, so its per-GPU figure doubled. The live config is the agent's, so the
    layout it gives is held to the served launch's before the bench runs (``scope.layout_mismatch``): a card count
    the launch does not serve is not measured, and neither is one told under a launch whose layout cannot be read."""
    from arbor.execute.bench import _live_env, point_env

    env = {
        "PORT": str(port),
        "MODEL_PATH": config.get("model_path", ""),
        "MODEL_NAME": config.get("model_name", ""),
        **point_env(config),
        "BENCH_OUTPUT": bench_output_path,
        "BENCH_SERVING": config.get("bench_serving_script", ""),
    }
    server_env = secret_env.plain(config.get("server_env", {}))
    live = _live_env(config)
    server_env.update({k: live[k] for k in LAYOUT_ENV if k in live})
    for k, v in (component.strip_masks(server_env) if component.server_on_host(config) else server_env).items():
        env[k] = str(v)
    return env


def _detach_bench(iter_dir, run_block: str, unset: str = "") -> str:
    """The bench's step 1, detached, in both modes (standalone, the script holds the `docker exec` line): the commands
    of ``run_block`` (its ```bash blocks, in order) written to ``iter_N/bench_run.sh``, which the agent starts with
    ``setsid nohup``, so the bench outlives the command that started it. The script writes its PID to
    ``iter_N/bench.pid`` (it leads its own process group) and its output goes to ``iter_N/bench.log``. ``unset``:
    on this host, the line that takes the variables holding a credential out of the bench's environment
    (arbor/secret_env.py ``unset_words``); the script is the agent's child, and inherits what the agent has."""
    import textwrap

    blocks = re.findall(r"```bash\n(.*?)\n[ \t]*```", run_block, re.S)
    script, log, pid = (Path(iter_dir) / name for name in ("bench_run.sh", "bench.log", _BENCH_PID_FILE))
    pid.unlink(missing_ok=True)
    script.write_text(
        "#!/usr/bin/env bash\n# The bench's step 1, written by the harness and started detached by the "
        "bench agent.\necho $$ > "
        + shlex.quote(str(pid))
        + "\n"
        + (unset.rstrip("; ") + "\n" if unset else "")
        + "\n".join(textwrap.dedent(b) for b in blocks)
        + "\n"
    )
    launch = f"setsid nohup bash {shlex.quote(str(script))} > {shlex.quote(str(log))} 2>&1 < /dev/null &"
    return (
        f"1. Start the bench detached, once, with exactly this line: a command the CLI ends takes its children\n"
        f"   with it, and a bench run in your shell would die with it.\n"
        f"   ```bash\n   {launch}\n   ```\n"
        f"   `{script}` holds the bench's commands, written by the harness (`cat` it to see them); do not\n"
        f"   run them yourself. Its output goes to `{log}`. It writes its PID to `{pid}`: to check that it\n"
        f"   still runs, `kill -0 $(cat {shlex.quote(str(pid))})`.\n\n"
    )


#: ``<session>/attempts/``: an earlier attempt of an iteration that ended without a verdict, moved out of ``iter_N/``.
#: No ``iter_*`` scan reads it.
ATTEMPTS_DIR = "attempts"


def _set_aside_earlier_attempt(session_dir_p: Path, iter_dir: Path, iteration: int) -> Path | None:
    """Move what an earlier attempt of ``iteration`` left in ``iter_dir`` to ``<session>/attempts/iter_N.K``.

    An iteration's number is used again when its attempt ended without a verdict (the driver died, or Arbor's own code
    raised). Its files stayed in ``iter_N/``, and the next attempt read them as its own: a bench output the new attempt
    never wrote was booked as the new change's number. So the files go aside first, kept as evidence, and a detached
    bench that attempt left running is stopped. ``None`` when there was nothing to move."""
    try:
        if not iter_dir.is_dir() or not any(iter_dir.iterdir()):
            return None
    except OSError:
        return None
    root = session_dir_p / ATTEMPTS_DIR
    root.mkdir(parents=True, exist_ok=True)
    k = 1
    while (root / f"iter_{iteration}.{k}").exists():
        k += 1
    dest = root / f"iter_{iteration}.{k}"
    iter_dir.rename(dest)
    _stop_detached_bench(dest)
    print(
        f"[arbor] iter_{iteration}/ held an earlier attempt of this iteration that ended without a verdict: moved to "
        f"{ATTEMPTS_DIR}/{dest.name}, so this attempt reads only its own files",
        file=sys.stderr,
        flush=True,
    )
    return dest


#: A host's bench command without ``component.bench_read`` runs detached too, the agent reading its result once its
#: process has ended. On by default: in the agent's shell, a host's replay that outlasts the CLI's 30-minute limit on
#: a command is cut off. ``ARBOR_DETACH_HOST_BENCH=0`` runs it in the agent's shell, as before. A
#: host that gives ``bench_read`` gets the detached bench whatever this says.
DETACH_HOST_BENCH_ENV = "ARBOR_DETACH_HOST_BENCH"


def _detaches_host_bench() -> bool:
    return os.environ.get(DETACH_HOST_BENCH_ENV, "1").strip() != "0"


def _bench_pattern(bench_script) -> str | None:
    """The pack's bench as the container lists it (``ps``'s args), for turns.BENCH_PATTERN: ``bash`` and the script's
    words as a shell leaves them, since step 1's line goes through one (a quoted path loses its quotes). A bracket
    is escaped as ``pgrep`` takes it, so turns.server_tree reads the path literally. None without a script."""
    try:
        words = shlex.split(str(bench_script or ""))
    except ValueError:
        words = str(bench_script or "").split()
    return ("bash " + " ".join(words)).replace("[", "[[]") if words else None


def _detached_bench_pid(iter_dir) -> int | None:
    """The detached bench's PID while it runs: read from iter_N/bench.pid, leading its own process group, not a
    zombie (a starter that never reaps it). Else None."""
    from arbor.execute import turns

    try:
        pid = int((Path(iter_dir) / _BENCH_PID_FILE).read_text().split()[0])
        return pid if os.getpgid(pid) == pid and turns._running(pid) else None
    except (OSError, ValueError, IndexError):
        return None


def _stop_detached_bench(iter_dir) -> None:
    """Stop the detached bench if it still runs (a turn cut off at its cap, a wait that ran out, an earlier
    attempt's): its process group on this host first, with all descended from it (turns.bench_pids), so that no
    further replay starts, then standalone the bench script inside the container, which the death of its
    `docker exec` client does not stop (turns.stop_container_tree). Returns once they are gone, or 30 s after each
    SIGTERM."""
    import signal
    from arbor.execute import turns

    pid = _detached_bench_pid(iter_dir)
    if pid is not None:
        pids = turns.bench_pids(pid)  # read before the signal: a client in a group of its own (`timeout`) is
        try:  # left to init when the script dies, and no killpg reaches it
            os.killpg(pid, signal.SIGTERM)
            turns._term([p for p in pids if turns._pgid(p) != pid])
            turns._wait(pids, _TERM_WAIT_S)
            alive = [p for p in pids if turns._running(p)]
            print(
                f"[arbor] stopped the detached bench (process group {pid})"
                + (f"; still running after SIGTERM: {alive[:8]}" if alive else ""),
                file=sys.stderr,
                flush=True,
            )
        except (ProcessLookupError, PermissionError, OSError):  # the group has exited, or is not ours to stop
            pass
    stopped, alive = turns.stop_container_tree(turns.CONTAINER, turns.BENCH_PATTERN)
    if stopped:
        print(
            f"[arbor] stopped the bench inside {turns.CONTAINER}: {stopped[:8]}"
            + (f"; still running after SIGTERM: {alive[:8]}" if alive else ""),
            file=sys.stderr,
            flush=True,
        )


def _host_bench_outs(iter_dir, repeats: int) -> list[Path]:
    """The directories the host's client writes into, made here: ``iter_N/host_bench/`` for one replay, a ``run<i>``
    under it for each of several."""
    base = Path(iter_dir) / "host_bench"
    outs = [base] if repeats <= 1 else [base / f"run{i}" for i in range(1, repeats + 1)]
    for d in outs:
        d.mkdir(parents=True, exist_ok=True)
    return outs


def _host_bench_read_steps(command: str, place: _BenchPlace, metric: _BenchMetric, read: dict, outs: list[Path]) -> str:
    """The bench agent's step 1 for a host that gives ``bench_read``: each replay followed by the fixed block that
    reads its report (``_read_block``), and with several replays the block that books their mean."""
    port, bench_output_path = place.port, place.bench_output_path
    metric_key, repeats, secondary_key = metric.metric_key, metric.repeats, metric.secondary_key
    rule = (
        "   Use it, exactly as given here, for every measurement this iteration. Change nothing in it,\n"
        "   and do not run the pack's bench script: the host ranks what you keep with this client.\n"
    )
    steps = []
    for i, d in enumerate(outs, 1):
        dest = bench_output_path if repeats <= 1 else f"{bench_output_path}.run{i}"
        steps.append(
            f"   ```bash\n   {component.fill_bench(command, port, d)}\n"
            + _read_block(d, dest, read, [metric_key])
            + "   ```\n"
        )
    tail = (
        ""
        if repeats <= 1
        else (
            "   Then aggregate. Run this EXACTLY:\n   ```bash\n"
            + _mean_script(bench_output_path, metric_key, secondary_key, tuple(read["keys"]))
            + "   ```\n   REPORT THE MEAN that block wrote, not any individual replay.\n"
        )
    )
    return (
        f"1. Run the host's bench command{f' {repeats} times' if repeats > 1 else ''}, each replay followed\n"
        f"   by the block that reads its report (`{read['file']}`). Run each block EXACTLY as given:\n"
        f"   the harness reads the metrics, not you. A block that says NOT MEASURED has written so;\n"
        f"   report it as it is, and do not read the numbers yourself.\n" + rule + "".join(steps) + tail + "\n"
    )


def _host_bench_record(metric_key: str, secondary_key: str | None) -> tuple[str, str, str]:
    """How the agent records the metric it read from the host's client: the command that writes the bench's output
    file, the argument that names the second metric's value in it, and the paragraph that says how to read that
    metric. The last two are "" where the pack names no second metric."""
    if secondary_key:
        record = (
            'python3 -c \'import json, sys; d = {"status": "ok", "'
            + metric_key
            + '": float(sys.argv[1]), "source": "bench_command"}; d.update({"'
            + secondary_key
            + '": float(sys.argv[3])} if len(sys.argv) > 3 else {}); '
            'json.dump(d, open(sys.argv[2], "w"))\''
        )
        sec_arg = f" <{secondary_key}>"
        how = SECONDARY_FROM_LATENCY.get(secondary_key)
        second = (
            f"   Read `{secondary_key}` too, the pack's second metric: the value the client\n"
            f"   reports for it"
            + (f", or {how} when it reports that instead" if how else "")
            + f". Pass it as the\n   last value. If the client gives neither, leave it out: the gate then judges\n"
            f"   `{metric_key}` alone.\n"
        )
    else:
        record = (
            'python3 -c \'import json, sys; json.dump({"status": "ok", "'
            + metric_key
            + '": float(sys.argv[1]), "source": "bench_command"}, open(sys.argv[2], "w"))\''
        )
        sec_arg, second = "", ""
    return record, sec_arg, second


@dataclass(frozen=True)
class _HostStepParts:
    """The parts of the host's step 1 that its two texts share where the agent reads the metric itself
    (``_host_bench_once``, ``_host_bench_replays``): ``start``, the detached start's text (``_detach_bench``), None
    where the bench runs in the agent's shell; ``runs``, the replays' command lines; ``rule``, the paragraph that
    holds every measurement to the host's client; ``after``, how the single replay's results are spoken of;
    ``reports``, what the metric is read from; and ``record``, ``sec_arg`` and ``second``, how it is recorded
    (``_host_bench_record``)."""

    start: str | None
    runs: str
    rule: str
    after: str
    reports: str
    record: str
    sec_arg: str
    second: str


def _host_bench_once(
    place: _BenchPlace, metric: _BenchMetric, detached: bool, outs: list[Path], parts: _HostStepParts
) -> str:
    """The host's step 1 for one replay, the agent reading the metric from what the client wrote and recording
    it."""
    bench_output_path, metric_key = place.bench_output_path, metric.metric_key
    start, runs, rule, after = parts.start, parts.runs, parts.rule, parts.after
    reports, record, sec_arg, second = parts.reports, parts.record, parts.sec_arg, parts.second
    return (
        (
            start + "   The script runs the host's bench command.\n"
            if detached
            else f"1. Run the host's bench command:\n   ```bash\n{runs}   ```\n"
        )
        + rule
        + f"   {after} its results under `{outs[0]}`. Read `{metric_key}` from them ({reports})\n"
        f"   and record it, with this command as it is:\n"
        f"   ```bash\n"
        f"   {record} <value> {bench_output_path}{sec_arg}\n"
        f"   ```\n" + second + "\n"
    )


def _host_bench_replays(
    place: _BenchPlace, metric: _BenchMetric, detached: bool, outs: list[Path], parts: _HostStepParts
) -> str:
    """The host's step 1 for several replays, the agent reading the metric from each and recording it, and the
    fixed block booking their mean (``_mean_script``)."""
    bench_output_path = place.bench_output_path
    metric_key, repeats, secondary_key = metric.metric_key, metric.repeats, metric.secondary_key
    start, runs, rule, reports = parts.start, parts.runs, parts.rule, parts.reports
    record, sec_arg, second = parts.record, parts.sec_arg, parts.second
    return (
        (
            start + f"   The script runs the host's bench command {repeats} times, one replay after another.\n"
            if detached
            else f"1. Run the host's bench command {repeats} times, one replay per line, and aggregate:\n"
            f"   ```bash\n{runs}   ```\n"
        )
        + rule
        + f"   Each replay writes its results under its own directory (`{outs[0]}`, ...). "
        + (
            f"When the script\n   has ended (step 2), for each replay i, read its `{metric_key}` ({reports}) and\n"
            if detached
            else f"After\n   replay i, read its `{metric_key}` ({reports}) and\n"
        )
        + f"   record it, with this command as it is:\n"
        f"   ```bash\n"
        f"   {record} <value> {bench_output_path}.run<i>{sec_arg}\n"
        f"   ```\n" + second + "   Then aggregate. Run this EXACTLY:\n"
        "   ```bash\n" + _mean_script(bench_output_path, metric_key, secondary_key) + "   ```\n"
        "   REPORT THE MEAN that block wrote, not any individual replay.\n\n"
    )


def _host_bench_steps(command: str, place: _BenchPlace, metric: _BenchMetric, run: _HostRun = _HOST_RUN_PLAIN) -> str:
    """The bench agent's step 1 in component mode when the host gives its bench command.

    The host's client, with ``{port}`` and ``{out}`` filled and nothing else changed,
    for every measurement: the candidate, a baseline, a re-run. ``{out}`` is a
    directory per replay under ``iter_N/host_bench/``, made here, empty. The agent
    reads the metric from what the client wrote into BENCH_OUTPUT (one JSON file per
    replay); with replays, the fixed block books the mean, as with the pack's bench.
    The pack's second metric (``metric.secondary_key``) is recorded beside it when the client
    gives it: without it the gate is one-axis, blind to a gain bought with the other
    axis (`secondary: None` on every KEEP).

    With ``run.read`` (``component.bench_read``) nothing is read by the agent: after each replay
    it runs a fixed block that takes every key from the report by its path.

    ``run.detached`` (without ``run.read``): the replays go into ``iter_N/bench_run.sh``, which the agent starts
    detached (``_detach_bench``), and it reads and records the results once the script has ended
    (``DETACH_HOST_BENCH_ENV``).
    """
    outs = _host_bench_outs(place.iter_dir, metric.repeats)
    if run.read:
        return _host_bench_read_steps(command, place, metric, run.read, outs)
    record, sec_arg, second = _host_bench_record(metric.metric_key, metric.secondary_key)
    rule = (
        "   Use it, exactly as given here, for every measurement this iteration: the\n"
        "   candidate, and any baseline or re-measurement you take. Change nothing in it (no\n"
        "   flag, no prompt set, no rate or concurrency) and do not run the pack's bench\n"
        "   script: the host ranks what you keep with this client, and a number from any\n"
        "   other client is not comparable to its gate.\n"
    )
    runs = "".join(f"   {component.fill_bench(command, place.port, d)}\n" for d in outs)
    start = _detach_bench(place.iter_dir, f"```bash\n{runs}   ```\n", run.unset) if run.detached else None
    after = "When the script has ended (step 2), it has written" if run.detached else "It writes"
    # A first metric the client gives as a latency (an objective asked as "P50 interactivity", arbor/objective.py).
    how_first = SECONDARY_FROM_LATENCY.get(metric.metric_key)
    reports = "the value the host's client reports for it" + (
        f",\n   or {how_first} when it reports that instead" if how_first else ""
    )
    parts = _HostStepParts(start, runs, rule, after, reports, record, sec_arg, second)
    if metric.repeats <= 1:
        return _host_bench_once(place, metric, run.detached, outs, parts)
    return _host_bench_replays(place, metric, run.detached, outs, parts)
