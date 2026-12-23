# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Master: the root's baseline: the bench in the container, the screens, their readings into the state, a seeded baseline.

A part of ``arbor.master``, which gives every name here back; import from there.
"""

from __future__ import annotations

import json
import logging
import os
import shlex
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from arbor import component
from arbor.execute.workspace import HOST as _HOST
from arbor.state import CampaignState

from arbor.master.layout import _BASH, _BENCH_FAILED, _MAXIMIZE, _MINUTE_S
from arbor.master.accuracy import UNSERVED_LOG, _keep_unserved_log

# The entry's logger, by its name: the same one as before the module was a package.
_logger = logging.getLogger("arbor.master")


def _map_set_at_start(session_dir: Path) -> bool:
    """Whether the session's map is active as the run starts, as ``arbor.stages seed`` and ``directions.seed_lane``
    leave it. A fresh campaign's map is set by its map pass, after iteration 0, and a resumed run past iteration 0 is
    stopped by ``_root_baseline``'s own guard."""
    from arbor import directions as _directions

    doc, _ = _directions.load(session_dir)
    return bool(doc) and doc.get("phase") == "active"


def _as_mounted(cfg: dict, session_dir: Path, path: Path) -> str:
    """``path``, a file under the session, as the campaign's container sees it: the session's parent is mounted at
    ``session_mount`` (arbor/execute/workspace.py ``session_mount_problem``), as the iteration's bench is told. A path
    that is not under it is given as it is, and said."""
    mount = str(cfg.get("session_mount", "/workspace/sessions")).rstrip("/")
    try:
        rel = Path(path).resolve().relative_to(Path(session_dir).resolve().parent)
    except ValueError:
        print(
            f"[arbor] WARNING: {path} is not under {Path(session_dir).parent}: BENCH_OUTPUT is a host path the "
            "container may not share",
            file=sys.stderr,
        )
        return str(path)
    return f"{mount}/{rel.as_posix()}"


def _container_bench(cfg: dict, port, output: str) -> str:
    """The pack's bench as one shell line that runs it in the campaign's container: the bench's variables on the
    command line, a redacted one passed by name (its value is Arbor's own environment's: arbor/secret_env.py)."""
    from arbor import secret_env
    from arbor.policy import claude_loop

    flags: list[str] = []
    for key, value in claude_loop._bench_env(cfg, port, output).items():
        flags += ["-e", f"{key}={value}"]
    flags += secret_env.docker_flags(secret_env.config_names(cfg))
    return " ".join(
        shlex.quote(part)
        for part in ["docker", "exec", *flags, str(cfg.get("docker_container", "")), _BASH, str(cfg["bench_script"])]
    )


def _stop_bench_inside(cfg: dict) -> list[int]:
    """Stop the pack's bench inside the campaign's container, as the loop stops an iteration's
    (arbor/execute/turns.py ``stop_container_tree``): the container's pids still running after it, [] when none."""
    from arbor.execute import turns
    from arbor.policy import claude_loop

    try:
        stopped, left = turns.stop_container_tree(
            str(cfg.get("docker_container", "")), claude_loop._bench_pattern(cfg.get("bench_script"))
        )
    except Exception as exc:  # a listing that fails must not end the root baseline
        _logger.debug("the bench was not looked for in the container", exc_info=True)
        print(f"[arbor] Root baseline: could not look for the bench in the container ({exc})", file=sys.stderr)
        return []
    if stopped:
        print(
            f"[arbor] Root baseline: stopped the bench in the container (pids {', '.join(map(str, stopped))})"
            + (f"; still running: {', '.join(map(str, left))}" if left else ""),
            flush=True,
        )
    return list(left)


def _measures_bar(campaign) -> bool:
    from arbor.measure import noise

    return noise.asked(campaign) is not None


def _lane_waits(campaign) -> str:
    """Half a sentence for a start whose root was not measured, when the kernel lane is on: no stretch starts while
    the session has no bar (``stretch.has_bar``). A start's line on the lane (``stretch.says``) is printed before the
    root is measured, so it cannot say this; the line that says the root was not measured can, and is read once."""
    try:
        from arbor import stretch

        return "; the kernel lane waits for that measurement" if stretch.mode(campaign) == stretch.TURNS else ""
    except Exception:  # half a sentence must not end the root baseline
        _logger.debug("the kernel lane's mode was not read for the root baseline's line", exc_info=True)
        return ""


@dataclass(frozen=True)
class _RootBench:
    """What a screen of the root is run with: the campaign and its session, the metric the bar is in, the host's
    bench command and how its report is read (both nothing for the pack's own bench), how often the bench is
    replayed, and the caps of the server's phase and the bench's."""

    campaign: object
    session_dir: Path
    metric: str
    host: object
    read: object
    server_cap: float | None
    bench_cap: float | None
    #: The pack's bench where the server is: in the container the config names, unless that is this host.
    inside: bool
    #: Known once the layout is checked: `_root_baseline` fills it in.
    repeats: int = 0

    @property
    def cfg(self) -> dict:
        return self.campaign.config


@dataclass
class _RootReadings:
    """What the root's screens gave, added to as they run: the replays that measured, each screen's mean where the
    bar is a measured one, the folder whose records stand for the root, and each band guard's readings."""

    ok: list
    screens: list
    ref_dir: Path
    guard_reads: dict


def _root_bench(campaign, session_dir: Path) -> _RootBench | None:
    """What the root is benched with, but for the replays; None, with the reason said, where it is not measured: a
    host's bench with no way to read its report, no bench at all, or no time left."""
    cfg = campaign.config
    obj = campaign.pack.objective
    meas = obj.get("measurement") or {}
    metric = obj.get("metric", "output_throughput")
    host, read = component.bench_command(cfg), component.bench_read(cfg)
    if host and not read:
        print(
            "[arbor] Root baseline: not measured: the host's bench command comes without bench_read, so the harness "
            "cannot read its report; iteration 1's measurement is the bar" + _lane_waits(campaign)
        )
        return None
    if not host and not cfg.get("bench_script"):
        print(
            "[arbor] Root baseline: not measured: no bench_script; iteration 1's measurement is the bar"
            + _lane_waits(campaign)
        )
        return None
    server_cap = component.phase_seconds(cfg, "server")
    bench_cap = component.turn_seconds(cfg, "bench", floor_minutes=meas.get("bench_minutes"))
    if (server_cap is not None and server_cap <= 0) or (bench_cap is not None and bench_cap <= 0):
        print(
            "[arbor] Root baseline: not measured: no time is left before the deadline, or before this job's "
            "hand-off time"
        )
        return None
    inside = not host and (cfg.get("docker_container") or _HOST) != _HOST
    return _RootBench(campaign, session_dir, metric, host, read, server_cap, bench_cap, inside)


def _stop_root_server(cfg: dict) -> None:
    """Stop the server the root's screen started, if one runs."""
    from arbor.policy import claude_loop

    claude_loop._stop_server(cfg, cfg.get("docker_container", ""), cfg.get("gpu_ids"))


def _on_the_roots_scale(res: dict, served_from: tuple) -> dict:
    """A replay's result; a failed one where its bench divided by another GPU count than the root's launch serves
    on (``served_from``: arbor/measure/scope.py ``served_tp``, read by the caller). The root's per-GPU figure is
    the bar: such a bench would set a bar no iteration's reading is on."""
    from arbor.measure import scope as _scope

    served, where = served_from
    off = _scope.divisor(served, res) if res.get("status") == "ok" else None
    if off:
        return {
            "status": _BENCH_FAILED,
            "cause": "bench_divisor",
            "divisor": {**off, "from": where},
            "error": _scope.divisor_said(off, where),
        }
    return res


def _root_screen(bench: _RootBench, out: Path) -> list[dict] | None:
    """Serve the root on a server of its own and bench it; its replays, or None when it did not serve."""
    from arbor.policy import claude_loop

    session_dir, cfg, repeats, host = bench.session_dir, bench.cfg, bench.repeats, bench.host
    server_cap, bench_cap, inside = bench.server_cap, bench.bench_cap, bench.inside
    runs: list[dict] = []
    try:
        _stop_root_server(cfg)
        wait = int(server_cap if server_cap is not None else component.server_boot_s(cfg))
        component.phase("server", wait)
        claude_loop._starting("root")
        if not claude_loop._start_server(cfg) or not claude_loop._wait_healthy(cfg, wait):
            _say_root_unserved(bench.campaign, out)
            return None
        (out / UNSERVED_LOG).unlink(missing_ok=True)  # it serves now: an earlier try's log says nothing
        port = cfg.get("port", 8888)
        for i in range(1, repeats + 1):
            component.phase("bench", bench_cap)  # each replay within the bench's cap
            run_dir = out if repeats == 1 else out / f"run{i}"
            run_dir.mkdir(parents=True, exist_ok=True)
            dest = run_dir / "bench_output.json"
            dest.unlink(missing_ok=True)
            if host:
                report = run_dir / "host_bench"
                report.mkdir(parents=True, exist_ok=True)
                script = (
                    component.fill_bench(host, port, report)
                    + "\n"
                    + claude_loop._read_block(report, str(dest), bench.read, [bench.metric])
                )
                # The bench runs on this host, as the harness's own child: without the variables that hold a
                # credential, as an iteration's bench is (arbor/secret_env.py ``host_environ``).
                env = _measurement_env(cfg)
            elif not inside:
                script = f"bash {shlex.quote(str(cfg['bench_script']))}"
                env = {**_measurement_env(cfg), **claude_loop._bench_env(cfg, port, str(dest))}
            else:
                # The server is in a container the config names: the pack's bench runs in it, where its client
                # is, as an iteration's bench does.
                script = _container_bench(cfg, port, _as_mounted(cfg, session_dir, dest))
                env = dict(os.environ)
            why = _run_bench_group(script, env, bench_cap, run_dir / "bench.log")
            from arbor.execute.bench import read_result

            res = read_result(_json_or(dest, {"status": _BENCH_FAILED, "error": why or "the bench wrote no output"}))
            from arbor.measure import scope as _scope

            res = _on_the_roots_scale(res, _scope.served_tp(cfg))
            if why and inside:
                # Stopping `docker exec` here does not stop the bench in the container: stop it there.
                still = _stop_bench_inside(cfg)
                if still:
                    res = {
                        "status": _BENCH_FAILED,
                        "error": f"{why}; the bench is still running in the container "
                        f"(pids {', '.join(map(str, still))})",
                    }
                    runs.append(res)
                    break
            runs.append(res)
    finally:
        if inside:
            _stop_bench_inside(cfg)  # a replay still running would load the next screen's server
        _stop_root_server(cfg)
    return runs


def _root_start(bench: _RootBench) -> Path:
    """Make the folder the root's files go to, say what is about to be served and benched, and give the folder."""
    from arbor.measure import noise

    campaign, repeats = bench.campaign, bench.repeats
    out = bench.session_dir / "root_baseline"
    out.mkdir(parents=True, exist_ok=True)
    print(
        f"[arbor] Root baseline: serving the root and benching it {repeats}x with the gate's bench: the bar for "
        f"iteration 1 ({out})"
        + (
            f"; {noise.asked(campaign)['screens']} screens, each on a server of its own, for the measured bar"
            if noise.asked(campaign)
            else ""
        ),
        flush=True,
    )
    return out


def _say_layout_off(campaign, layout_off: dict, own: bool) -> None:
    """Say that the root is not benched for its layout. The bar divides by the layout the root's config tells the
    bench: one its launch does not serve (arbor/measure/scope.py) would be a bar on another scale, so it is not
    benched, as an iteration's is not."""
    from arbor.measure import scope as _scope

    said = _scope.layout_said(layout_off, own=own)
    print(f"[arbor] Root baseline: not measured ({said}); iteration 1's measurement is the bar" + _lane_waits(campaign))


def _say_root_unserved(campaign, out: Path) -> None:
    """Say that the root did not serve, and keep its server's log beside the root's files."""
    print(
        "[arbor] Root baseline: not measured: the root did not serve; iteration 1's measurement is the bar"
        + _lane_waits(campaign)
    )
    _keep_unserved_log(campaign.config, out)


def _say_screen_missed(k: int, wanted: dict, where: Path) -> None:
    """Say that a screen of a measured bar did not measure, and that it is measured once more after its first try."""
    print(
        f"[arbor] Root baseline: screen {k} of {wanted['screens']} did not measure"
        + (": measured once more" if where.name == f"screen{k}" else ""),
        flush=True,
    )


def _say_no_screen(campaign) -> None:
    """Say that no screen of a measured bar measured."""
    print(
        "[arbor] Root baseline: not measured; iteration 1's measurement is the bar, and the pack's bar "
        "stands" + _lane_waits(campaign)
    )


def _add_screen(bench: _RootBench, got: _RootReadings, held: list, good: list[dict], at: tuple) -> None:
    """Add one screen of a measured bar (arbor/measure/noise.py: each screen on a server of its own, as the gate measures a
    candidate) to the readings: its replays, its folder, each held guard's mean and its own mean, which is said.
    ``at``: the screen's number, how many there are, and its folder."""
    k, of, where = at
    got.ref_dir = where
    got.ok += good
    _guard_reads(got.guard_reads, held, good, each=False)
    got.screens.append(sum(r[bench.metric] for r in good) / len(good))
    print(f"[arbor] Root baseline: screen {k} of {of}: {bench.metric}={got.screens[-1]:.3f}", flush=True)


def _say_root_failed(runs: list[dict], campaign) -> None:
    """Say that the root served and no replay measured, with the last replay's error."""
    last = runs[-1] if runs else {}
    print(
        f"[arbor] Root baseline: not measured ({str(last.get('error', ''))[:200]}); iteration 1's "
        f"measurement is the bar" + _lane_waits(campaign)
    )


def _held_guards(meas: dict) -> list:
    """The metrics of the pack's band guards, each once, in the pack's order. Each one's metric is read over the
    root's readings (arbor/measure/noise.py ``guards``): a screen's mean each, or each replay when the root is served
    once."""
    return list(dict.fromkeys(g.get("metric") for g in meas.get("guards") or [] if "band_pct" in g and g.get("metric")))


def _good_runs(runs: list[dict] | None, metric: str) -> list[dict]:
    """The replays that measured: an ok status and a number for the metric."""
    return [r for r in runs or [] if r.get("status") == "ok" and _number(r.get(metric))]


def _guard_reads(guard_reads: dict, held: list, runs: list[dict], each: bool) -> None:
    """Add to ``guard_reads`` each held guard's metric over ``runs``: every replay, or their mean."""
    from arbor.measure import guards as _guards

    for m in held:
        vals = [v for r in runs if (v := _guards.value(r, m)) is not None]
        if vals:
            guard_reads.setdefault(m, []).extend(vals if each else [sum(vals) / len(vals)])


def _root_into_state(state: CampaignState, bench: _RootBench, got: _RootReadings, meas: dict) -> tuple[float, dict]:
    """Put the root's measurement into ``state``: the bar and the second axis, the root's per-request records, a
    clean serve of this node and the row's notes. The bar's value and the guards' reduction, for what is said
    after the state is saved."""
    from arbor.measure import noise
    from arbor.policy import claude_loop

    cfg, metric = bench.cfg, bench.metric
    ok, screens, ref_dir, guard_reads = got.ok, got.screens, got.ref_dir, got.guard_reads
    secondary = meas.get("secondary_metric") or None
    value = sum(screens) / len(screens) if screens else sum(r[metric] for r in ok) / len(ok)
    secs = [r[secondary] for r in ok if secondary and _number(r.get(secondary))]
    state.record_baseline(float(value))
    if secs:
        state.secondary_name = secondary
        state.secondary_direction = meas.get("secondary_direction", _MAXIMIZE)
        state.baseline_secondary = state.best_secondary = float(sum(secs) / len(secs))
    # The root's per-request records, so iteration 1's guards and second axis compare matched requests too.
    means = {
        m: sum(v) / len(v) for m in claude_loop._matched_metrics(meas) if (v := [r[m] for r in ok if _number(r.get(m))])
    }
    state.request_ref = claude_loop._request_ref(ref_dir, means, meas, len(state.lessons))
    # A clean serve of this node (arbor/outcome.py): the root served and was measured on this node, so a first
    # candidate whose server fails is the change's, with no control.
    from arbor.execute import trees as _trees

    state.node_at(_trees.node_id(cfg.get("docker_container", "")), 0)
    state.node_note(clean=True)
    guarded = noise.guards(meas, guard_reads)
    state.iteration_notes["root_baseline"] = {
        "metric": metric,
        "value": value,
        "replays": len(ok),
        "runs": [r[metric] for r in ok],
        **({"screens": screens} if screens else {}),
        **({"guards": guarded} if guarded else {}),
    }
    return value, guarded


def _say_root(
    bench: _RootBench, got: _RootReadings, state: CampaignState, said: tuple[float, dict], wanted: dict | None
) -> None:
    """After the state is saved: the measured bar, written and applied where every screen measured (``wanted``:
    what the campaign asked of a measured bar, or nothing), and the lines that say the root's bar and its guards."""
    from arbor.measure import noise
    from arbor.policy import claude_loop

    campaign, session_dir, cfg, metric = bench.campaign, bench.session_dir, bench.cfg, bench.metric
    ok, screens = got.ok, got.screens
    value, guarded = said
    meas = campaign.pack.objective.get("measurement") or {}
    secondary = meas.get("secondary_metric") or None
    measured = bool(wanted) and len(screens) == wanted["screens"]
    secs = [r[secondary] for r in ok if secondary and _number(r.get(secondary))]
    if measured:
        doc = noise.reduce(screens, wanted, metric)
        if guarded:
            doc["guards"] = guarded
        noise.write(session_dir, doc)
        noise.apply(campaign.pack.objective, cfg, session_dir)
        print(
            f"[arbor] Measured bar: the {len(screens)} screens differ by {doc['spread_pct']:.2f} %, so the noise "
            f"band is {doc['noise_band_pct']:.2f} % and the bar {doc['bar_pct']:.2f} % ({noise.FILE})"
            + (
                "; the host's bar stands, the band is the measured one"
                if noise._host_bar(campaign.pack.objective)
                else ""
            ),
            flush=True,
        )
    elif wanted:
        print(
            f"[arbor] Measured bar: not measured ({len(screens)} of {wanted['screens']} screens): the pack's bar "
            "stands",
            flush=True,
        )
    print(
        f"[arbor] Root baseline: {metric}={value:.3f} over {len(ok)} replay(s)"
        + (f", {secondary}={state.baseline_secondary:.3f}" if secs else "")
        + ": the bar for iteration 1"
    )
    for line in noise.guards_said(guarded, bool(screens), claude_loop._matched_metrics(meas)):
        print(f"[arbor] WARNING: {line}", file=sys.stderr, flush=True)


def _root_baseline(campaign, state_path: Path, comp, session_dir: Path) -> None:
    """The root's own measurement, once, before iteration 1, when no baseline_record seeded the bar: in component mode
    always, and standalone when the map is set before the run (``_map_set_at_start``), since no map pass measures it.

    Without it the first iteration's measurement became the bar, with nothing to compare it to: a change that gained
    nothing was kept as the baseline, even when it read below the root. The bench is the one
    the gate uses: the host's command read by ``component.bench_read``, else the pack's bench script. The boot and the
    bench are the run's time, within the deadline. A host that measured the root with the same client can pass its
    number as ``baseline_record`` instead (``{"mean": ...}``), and nothing is booted: ``_seed_baseline`` runs first,
    and a bar it seeded ends this.
    """
    state = CampaignState.load(state_path)
    cfg = campaign.config
    if state.baseline is not None or state.iteration > 0 or component.stops_at_map(cfg):
        return
    bench = _root_bench(campaign, session_dir)
    if bench is None:
        return
    if not bench.host:
        from arbor.measure import scope as _scope
        from arbor.policy import claude_loop

        layout_off = _scope.layout_mismatch(
            claude_loop._bench_env(cfg, cfg.get("port", 8888), ""), _scope.served_layout(cfg)
        )
        if layout_off:
            _say_layout_off(campaign, layout_off, bool(_scope.own_config_off(cfg)))
            return
    meas = campaign.pack.objective.get("measurement") or {}
    from arbor.measure import noise
    from arbor.pack import schema as pack_schema

    bench = replace(bench, repeats=pack_schema.bench_repeats(meas, cfg))
    out = _root_start(bench)
    held, wanted = _held_guards(meas), noise.asked(campaign)
    got = _RootReadings([], [], out, {})
    if not wanted:
        runs = _root_screen(bench, out)
        if runs is None:
            return
        got.ok += _good_runs(runs, bench.metric)
        if not got.ok:
            _say_root_failed(runs, campaign)
            return
        _guard_reads(got.guard_reads, held, got.ok, each=True)
    else:
        for k in range(1, wanted["screens"] + 1):
            good: list[dict] = []
            for where in (out / f"screen{k}", out / f"screen{k}.again"):
                where.mkdir(parents=True, exist_ok=True)
                good = _good_runs(_root_screen(bench, where), bench.metric)
                if good:
                    break
                _say_screen_missed(k, wanted, where)
            if not good:
                break
            _add_screen(bench, got, held, good, (k, wanted["screens"], where))
        if not got.ok:
            _say_no_screen(campaign)
            return
    state = CampaignState.load(state_path)
    said = _root_into_state(state, bench, got, meas)
    state.save(state_path)
    _say_root(bench, got, state, said, wanted)


def _number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _json_or(path: Path, default: dict) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return dict(default)


def _measurement_env(config: dict) -> dict:
    """Arbor's environment for a bench the harness itself runs on this host: without the variables that hold a
    credential, but the ones the config's ``server_env`` gives by name and a hub's token."""
    from arbor import secret_env

    return secret_env.host_environ(secret_env.config_names(config))


def _run_bench_group(script: str, env: dict, cap: float | None, log: Path) -> str | None:
    """Run ``script`` under bash in a process group of its own, its output in ``log``; past ``cap`` seconds stop the
    whole group (a replay's client and its workers). None, or why it did not finish."""
    import signal
    import subprocess

    with open(log, "wb") as fh:
        proc = subprocess.Popen(
            [_BASH, "-c", script],
            env=env,
            stdout=fh,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
        try:
            rc = proc.wait(timeout=cap)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=30)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:  # the group has exited meanwhile
                    pass
            return f"the bench ran past its {cap / _MINUTE_S:.0f}-min cap"
    return None if rc == 0 else f"the bench exited {rc} (its log: {log})"


def _mean_of(rec: dict, mean: str, runs: str):
    """The record's ``mean``, else the mean of its ``runs`` where it holds some. ``mean`` is the unbiased estimate
    across replays; a bare list of runs is what a hand-written record has."""
    value = rec.get(mean)
    if value is None and isinstance(rec.get(runs), list) and rec[runs]:
        value = sum(rec[runs]) / len(rec[runs])
    return value


def _seed_baseline(state_path: Path, campaign, direction: str) -> None:
    """Seed campaign state from the frozen baseline record, if there is one.

    Without this, `best_metric` stays None until the FIRST iteration measures
    something — so iteration 1's own number becomes the bar, and a regression
    measured first would be enshrined as "best". The whole point of running
    validator/baseline.sh three times is to establish that bar beforehand.

    `baseline_record` is an optional config key naming the JSON that
    baseline.sh froze. Absent or unreadable, this is a no-op and the old
    behaviour stands.
    """
    record_path = campaign.config.get("baseline_record")
    if not record_path:
        return
    # A host may give the record itself, an object, rather than its file (arbor/measure/accuracy.py reads both).
    p = Path("baseline_record") if isinstance(record_path, dict) else Path(record_path)
    if not isinstance(record_path, dict) and not p.is_file():
        print(f"[arbor] baseline_record not found: {p} — campaign will seed from iteration 1 instead")
        return

    state = CampaignState.load(state_path)
    if state.baseline is not None:
        return  # already seeded; never overwrite a running campaign's bar

    try:
        rec = dict(record_path) if isinstance(record_path, dict) else json.loads(p.read_text())
    except (OSError, ValueError) as e:  # a file that cannot be read, or that is not JSON or not text
        print(f"[arbor] baseline_record unreadable ({e}) — not seeding")
        return

    value = _mean_of(rec, "mean", "runs")
    if not isinstance(value, (int, float)):
        print("[arbor] baseline_record has no usable 'mean' — not seeding")
        return

    state.record_baseline(float(value))
    # A resumed session predates the secondary axis, so re-read the direction
    # from the pack rather than trusting whatever was serialized. Without this
    # a "min" secondary would ratchet the wrong way after an upgrade.
    meas = campaign.pack.objective.get("measurement", {})
    state.secondary_name = meas.get("secondary_metric", "") or state.secondary_name
    state.secondary_direction = meas.get("secondary_direction", _MAXIMIZE)
    sec = _mean_of(rec, "mean_secondary", "runs_secondary")
    if isinstance(sec, (int, float)) and state.best_secondary is None:
        state.baseline_secondary = float(sec)
        state.best_secondary = float(sec)
        print(f"[arbor] Seeded secondary baseline {state.secondary_name}={sec:.3f}")
    elif state.secondary_name and state.best_secondary is None:
        print(f"[arbor] No secondary baseline in {p.name} — {state.secondary_name} will seed from the first KEEP")
    state.save(state_path)
    spread = rec.get("relative_spread")
    extra = f", run-to-run spread {spread * 100:.2f}%" if isinstance(spread, (int, float)) else ""
    print(f"[arbor] Seeded baseline from {p.name}: {value:.3f} {campaign.pack.objective.get('unit', '')}{extra}")
