# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A same-node A/B of two trees of a campaign's workspace, for any pack.

Two uses:

- **A round end's hook** (arbor/launcher/rounds.py): the config's ``round_ab.command``, or ``ARBOR_ROUND_AB``, set to
  ``python3 -m arbor.ab --config <config> --out {out} --deadline {deadline}``. The base is the campaign's start, the
  commit every KEEP's diff is taken from (arbor/execute/workspace.py ``base_commit``: a host's ``component.root``,
  else the workspace's first commit), the current tree its HEAD.
- **An integration's A/B:** ``--base`` and ``--current`` name the two commits, such as the tree integrated so far and
  that tree with one worker's KEEPs merged in.

**An arm is a commit of the workspace.** Its ``arbor/config.json`` (the server's flags and env, which Arbor tracks with
the source) comes with it. A commit without one serves the campaign's own ``server_flags`` and ``server_env``. Each arm
is served by the harness's own helpers (``_start_server``, ``_wait_healthy``, ``_stop_server``), and measured by the
pack's bench script; the current arm's full GSM8K, by the pack's correctness script.

**The rounds** (the estimator of that launcher's hook, which this one generalizes):
- **Round 0** warms each arm (its first server pays the compile), and runs the full GSM8K on the current arm.
- **Rounds 1..N** are measured, alternating which arm goes first (B C, C B, ...), while a pair still fits before the
  deadline.
- **The verdict** (``judge``):
  - ``confirmed``: the current arm is ahead in every pair, its mean gain is above the floor (the pack's
    ``threshold_rel`` and ``noise_band_pct``, or either arm's spread, whichever is largest), and it passes the full
    GSM8K;
  - ``not_confirmed``: any of those fails;
  - ``incomplete``: too few pairs, or no GSM8K result. An arm whose bench divided by another GPU count than its
    server ran on ends the A/B so too, and the summary then says ``cause: "bench_divisor"`` beside its reason
    (arbor/measure/scope.py).

**The tree is put back** however the A/B ends: the workspace returns to the commit it started on. When that fails,
``restore_failed`` is set and arbor/launcher/rounds.py stops the campaign. A workspace with uncommitted changes is refused: a
checkout would lose them.

The summary goes to ``<out>/summary.json``, in the fields arbor/launcher/rounds.py reads, and ``<out>/summary.md``; every
measured row to ``<out>/results.jsonl``.

**Every start of an arm's server leaves what it was,** in that start's own directory ``<out>/r<round>_<arm>/``, beside
its bench (``record_start``):
- ``start.json``: the round, the arm and its tree; how long the server took to answer its health check (``boot_s``),
  with the health poll's period (``poll_s``: a ``boot_s`` is on that grid, and no finer) and the bound the start was
  held to (``bound_s``); whether it became healthy; and what the arm's editable packages were set to for this start;
- ``effective_config.json``: the launch as the live server has it, its argv, its flags and its tracked environment,
  credentials masked (arbor/measure/armcheck.py);
- ``server.log``: the server's log as it stood once the start was over, healthy or not; ``server_end.log``: before
  the server was stopped.
The container keeps one server log and each start overwrites it; and the two arms are held to serve the same launch
but for the change only by what is written here. Without these files a start that took twice as long as the others
could be explained only by starting a server again by hand.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import socket
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from arbor.measure.accuracy import FULL_GSM8K

_logger = logging.getLogger(__name__)

#: Exit code when the workspace could not be put back on its tree (the caller must not serve from it).
EXIT_RESTORE = 3

#: The two arms, as a caller, a row of the results and the summary name them.
BASE, CURRENT = "base", "current"
#: Two of a summary's verdicts: the A/B could not be read, and it was read and the gain is not shown.
INCOMPLETE, NOT_CONFIRMED = "incomplete", "not_confirmed"
#: Measured rounds after the warm-up round, unless the caller says.
ROUNDS = 3
#: Decimal places of a summary's means, gains and floor.
_DIGITS = 5
_PCT = 100
_MINUTE_S = 60
_HEAD = "HEAD"
_UTF8 = "utf-8"
#: The one entry of what an arm entered that is a mapping (the others are lists).
_TREES = "trees"


class Fail(Exception):
    """The A/B cannot go on: the summary says why, as ``incomplete``. ``cause``: the reason in a word a script can
    count, where there is one (an iteration's cause of the same name: ``bench_divisor``)."""

    def __init__(self, message: str = "", cause: str | None = None):
        super().__init__(message)
        self.cause = cause


class _Done(Exception):
    """The summary is complete: nothing more to measure (a round end's one reading)."""


def log(msg: str) -> None:
    print(f"[arbor] A/B: {msg}", flush=True)


def measured(value) -> bool:
    """A reading is a measurement when its metric is a number above 0, as the iteration gate reads it
    (arbor/measure/gate.py): a bench that said ok with a metric of 0 served nothing, and a gain over it, or a mean
    with it, is no measurement."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0


def better(x: float, y: float, direction: str) -> float:
    """x's gain over y: positive when x is better."""
    return (x / y - 1) if direction != "min" else (y / x - 1)


def spread(values: list[float]) -> float:
    return (max(values) - min(values)) / statistics.fmean(values) if len(values) > 1 else 0.0


@dataclass(frozen=True)
class Axes:
    """What an A/B is judged on: the ``metric`` and which ``direction`` is better, and a ``secondary`` metric that is
    carried beside it (None for none)."""

    metric: str
    direction: str
    secondary: str | None


@dataclass(frozen=True)
class Rule:
    """What a gain is held to: the noise ``floors`` it must clear, the current arm's full GSM8K result (``gsm``; None
    when there is none), and the measured pairs it needs (``min_rounds``)."""

    floors: dict[str, float]
    gsm: dict | None
    min_rounds: int


def _measured_pairs(rows: list[dict], metric: str) -> tuple[dict[int, dict], int]:
    """The measured rows by round and arm, and how many rows said ok and measured nothing."""
    by_round: dict[int, dict] = {}
    zero = 0
    for r in rows:
        if r.get("round", 0) >= 1 and r.get("status") == "ok" and isinstance(r.get(metric), (int, float)):
            if not measured(r[metric]):
                zero += 1  # a bench that said ok and measured nothing: not a reading (the gate's rule)
                continue
            by_round.setdefault(r["round"], {})[r["arm"]] = r
    return by_round, zero


def _secondary_means(by_round: dict[int, dict], full: list[int], secondary: str | None) -> dict:
    """The secondary metric and its two means, where every measured pair has it; nothing otherwise."""
    if not secondary:
        return {}
    bs = [by_round[k][BASE].get(secondary) for k in full]
    cs = [by_round[k][CURRENT].get(secondary) for k in full]
    if not all(isinstance(v, (int, float)) for v in bs + cs):
        return {}
    return {
        "secondary_metric": secondary,
        "base_secondary_mean": round(statistics.fmean(bs), _DIGITS),
        "current_secondary_mean": round(statistics.fmean(cs), _DIGITS),
    }


def _verdict(per: list[float], gain: float, floor: float, gsm: dict, pairs: int) -> tuple[str, str]:
    """Confirmed or not, and why: the current arm ahead in every pair, the mean gain above the floor, and the full
    GSM8K passed."""
    reasons = []
    if not all(g > 0 for g in per):
        reasons.append(f"the current arm was not ahead in every pair ({', '.join(f'{_PCT * g:+.2f}%' for g in per)})")
    if gain <= floor:
        reasons.append(f"the mean gain {_PCT * gain:+.2f}% is not above the floor {_PCT * floor:.2f}%")
    if not gsm.get("passed"):
        reasons.append(f"the current arm fails the full GSM8K ({gsm.get('score')})")
    return (
        NOT_CONFIRMED if reasons else "confirmed",
        "; ".join(reasons)
        or (
            f"{_PCT * gain:+.2f}% over {pairs} pairs, ahead in each, above the "
            f"{_PCT * floor:.2f}% floor; GSM8K {gsm.get('score')}"
        ),
    )


def judge(rows: list[dict], axes: Axes, rule: Rule) -> dict:
    """The verdict from the measured rows (round >= 1), as the launcher's round_ab script judges, at one point."""
    metric, direction, secondary = axes.metric, axes.direction, axes.secondary
    floors, gsm, min_rounds = rule.floors, rule.gsm, rule.min_rounds
    by_round, zero = _measured_pairs(rows, metric)
    full = [k for k in sorted(by_round) if {BASE, CURRENT} <= set(by_round[k])]
    b = [by_round[k][BASE][metric] for k in full]
    c = [by_round[k][CURRENT][metric] for k in full]
    out: dict = {"metric": metric, "direction": direction, "rounds": len(full), "base": b, "current": c}
    if len(full) < min_rounds:
        return {
            **out,
            "verdict": INCOMPLETE,
            "reason": f"{len(full)} measured pair(s), {min_rounds} needed"
            + (f"; {zero} reading(s) of {metric} at 0 or below are not measurements" if zero else ""),
        }
    bm, cm = statistics.fmean(b), statistics.fmean(c)
    per = [better(ci, bi, direction) for bi, ci in zip(b, c)]
    gain = better(cm, bm, direction)
    parts = {**floors, "base_spread": spread(b), "current_spread": spread(c)}
    floor = max(parts.values())
    out.update(
        base_mean=round(bm, _DIGITS),
        current_mean=round(cm, _DIGITS),
        gain=round(gain, _DIGITS),
        per_round_gain=[round(g, _DIGITS) for g in per],
        floor=round(floor, _DIGITS),
        floor_parts={k: round(v, _DIGITS) for k, v in parts.items()},
        gsm8k=gsm,
    )
    out.update(_secondary_means(by_round, full, secondary))
    if gsm is None or gsm.get("passed") is None:
        return {**out, "verdict": INCOMPLETE, "reason": "no full GSM8K result for the current arm"}
    verdict, reason = _verdict(per, gain, floor, gsm, len(full))
    return {**out, "verdict": verdict, "reason": reason}


class Workspace:
    """The campaign's workspace as two commits: switched with ``git checkout -f``, and put back where it started."""

    def __init__(self, container: str, path: str):
        from arbor.execute.workspace import git

        self.container, self.path = container, path
        self._git = lambda *args: git(container, path, *args)
        self.start = self.rev(_HEAD)
        self.moved = False  # nothing is checked out, so nothing to put back, until the first switch
        try:  # the branch it is on, so it goes back on it, not on a detached HEAD
            self.branch = self._git("symbolic-ref", "-q", "--short", _HEAD).strip() or None
        except RuntimeError:
            self.branch = None

    def rev(self, ref: str) -> str:
        try:
            sha = self._git("rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}").strip()
        except RuntimeError:
            sha = ""
        if not sha:
            raise Fail(f"{ref} is not a commit of the workspace")
        return sha

    def base(self, config: dict) -> str:
        """The campaign's start: the commit every KEEP's diff is taken from (``base_commit``), so a host's
        ``component.root`` where it names one. Not the history's first commit then: under a host that hands over a
        worktree with history behind it, that is another tree."""
        from arbor.execute.workspace import base_commit

        try:
            return base_commit(self.container, self.path, config)
        except RuntimeError as exc:
            raise Fail(str(exc)) from None

    def dirty(self) -> list[str]:
        return self._git("status", "--porcelain", "--ignore-submodules=dirty", "--untracked-files=no").splitlines()

    def switch(self, sha: str) -> None:
        self.moved = True
        self._git("checkout", "-q", "-f", sha)
        if self.rev(_HEAD) != sha:
            raise Fail(f"the workspace did not switch to {sha[:10]}")

    def restore(self) -> None:
        """Back on the commit it started on, and on its branch when it was on one (the next commit, an integration's,
        moves that branch); a workspace never switched is left as it is, uncommitted work and all."""
        if not self.moved:
            return
        self._git("checkout", "-q", "-f", self.branch or self.start)
        if self.rev(_HEAD) != self.start:
            raise RuntimeError(f"the workspace is not back on {self.start[:10]}")


#: A summary's and a failed row's ``cause`` for an arm whose bench divided by another GPU count than its server
#: ran on: the iteration's cause of the same name (arbor/outcome.py ``BENCH_DIVISOR``).
DIVISOR = "bench_divisor"
#: What a start of an arm's server leaves in ``<out>/r<round>_<arm>/`` (the module's words say each).
START_FILE, LAUNCH_FILE, START_LOG, END_LOG = "start.json", "effective_config.json", "server.log", "server_end.log"


def _server_log(config: dict) -> str:
    """The server's log, its last bytes (as the arm check keeps them): the container's, or in component mode the
    session's on this host. '' when there is none to read: evidence, never worth a failure."""
    from arbor import component
    from arbor.execute.workspace import HOST, run_in
    from arbor.frameworks.base import SERVER_LOG
    from arbor.measure.armcheck import LOG_TAIL_BYTES

    try:
        if component.server_on_host(config):
            log = component.server_paths(component.session_root(config))[1]
            return Path(log).read_bytes()[-LOG_TAIL_BYTES:].decode(_UTF8, errors="replace")
        container = config.get("docker_container", "")
        if not container or container == HOST:
            return ""
        r = run_in(
            container,
            ["tail", "-c", str(LOG_TAIL_BYTES), SERVER_LOG],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=120,
        )
        return r.stdout if r.returncode == 0 else ""
    except Exception:  # a log kept is evidence; a log not kept decides nothing
        _logger.debug("the server's log could not be kept", exc_info=True)
        return ""


def _keep(path: Path, text: str) -> bool:
    """Write ``text`` at ``path`` when there is any; whether the file is there."""
    if text:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding=_UTF8)
        except OSError:  # no file: the caller is told by the answer
            pass
    return path.is_file()


def record_start(config: dict, tag: Path, start: dict) -> dict:
    """Keep what one start of an arm's server was, in its directory ``tag``: the live server's launch
    (``LAUNCH_FILE``), its log (``START_LOG``) and ``START_FILE``, which is ``start`` with where those two are, or why
    the launch could not be read. For a server that never came up there is no launch to read, and its log is the
    more worth keeping. It never raises: the record is evidence about a measurement, not part of it."""
    from arbor import component
    from arbor.measure import armcheck

    doc = dict(start)
    try:
        tag.mkdir(parents=True, exist_ok=True)
        if component.server_on_host(config):
            pid_file, log = component.server_paths(component.session_root(config))
            eff = armcheck.capture(config, tag, pid_file=pid_file, server_log=log)
        else:
            eff = armcheck.capture(config, tag)
    except Exception as exc:  # a start's capture is evidence: one that fails is recorded as such
        _logger.debug("the start's capture failed", exc_info=True)
        eff = {"error": f"capture failed: {exc}"}
    if eff.get("error"):
        doc.update(launch=None, launch_error=str(eff["error"])[:300])
        if not (tag / START_LOG).is_file():
            _keep(tag / START_LOG, _server_log(config))
    else:
        doc["launch"] = LAUNCH_FILE
    doc["log"] = START_LOG if (tag / START_LOG).is_file() else None
    try:
        (tag / START_FILE).write_text(json.dumps(doc, indent=1, default=str) + "\n", encoding=_UTF8)
    except OSError:  # no file: the caller has the record all the same
        pass
    return doc


def _render(s: dict) -> str:
    lines = [f"# A/B: {s.get('verdict')}", "", str(s.get("reason", "")), ""]
    trees = s.get("trees") or {}
    lines.append(f"- **Trees:** base `{str(trees.get('base'))[:10]}`, current `{str(trees.get('current'))[:10]}`")
    if isinstance(s.get("gain"), (int, float)):
        lines.append(
            f"- **{s.get('metric')}:** base {s.get('base_mean')}, current {s.get('current_mean')} "
            f"({_PCT * s['gain']:+.2f}%), {s.get('rounds')} pairs, floor {_PCT * s.get('floor', 0):.2f}%"
        )
    for arm, had in (s.get("arms") or {}).items():
        said = ", ".join(f"`{Path(tree).name}` at `{str(sha)[:10]}`" for tree, sha in (had.get("trees") or {}).items())
        lines.append(
            f"- **Editable packages, {arm} arm:** {said or 'none switched'}"
            + (
                f"; built for the arm: {', '.join(Path(t).name for t in had['built_anew'])}"
                if had.get("built_anew")
                else ""
            )
        )
    if s.get("untold"):
        lines.append(
            "- **Not the campaign's base:** "
            + ", ".join(f"`{t}`" for t in s["untold"])
            + ". Their base commit is gone, or their baselines were taken in a later container, so the "
            "base arm still held what the campaign kept there."
        )
    if s.get("starts"):
        lines.append(
            f"- **Each start of a server:** its launch, its log and how long it took, in "
            f"`r<round>_<arm>/{START_FILE}` ({s['starts']} starts; a `boot_s` is read on the health "
            f"poll's grid of {s.get('poll_s')} s)"
        )
    lines.append(f"- **GSM8K (current, full):** {s.get('gsm8k')}")
    lines.append(f"- **Node:** {s.get('node')}")
    return "\n".join(lines) + "\n"


@dataclass
class _State:
    """What one A/B's steps share.

    What it measures with: the campaign's ``config``, the folder it writes to (``out``), the ``axes`` it is judged
    on, the session's folder, the container and the cards its server is stopped on, and whether each arm gets its
    editable packages (``use_arms``, with the caller's ``arms`` where it named them).

    What it gathers as it goes: the workspace (``ws``) and the two ``trees``, once they are known; the packages each
    arm had at its first entry (``had``); the record of every server start (``starts``); and the operating point
    each arm's last bench says it ran at (``points``)."""

    config: dict
    out: Path
    axes: Axes
    session_dir: Path | str
    container: str
    gpu_ids: object
    use_arms: bool
    arms: dict | None
    ws: Workspace | None = None
    trees: dict[str, str] = field(default_factory=dict)
    had: dict[str, dict] = field(default_factory=dict)
    starts: list[dict] = field(default_factory=list)
    points: dict[str, dict] = field(default_factory=dict)

    @property
    def results(self) -> Path:
        return self.out / "results.jsonl"

    def tag(self, rnd: int, arm: str) -> Path:
        """The folder of one arm of one round."""
        return self.out / f"r{rnd}_{arm}"


def _stop(st: _State) -> None:
    from arbor.policy import claude_loop

    claude_loop._stop_server(st.config, st.container, st.gpu_ids)


def _rows(st: _State) -> list[dict]:
    """The results' rows so far."""
    rows: list[dict] = []
    if st.results.exists():
        # A loop, not a comprehension: before Python 3.12 a comprehension is a frame of its own, and a row is
        # parsed here one function below where it was. The loop keeps each row as deep as it was taken.
        for line in st.results.read_text().splitlines():
            rows.append(json.loads(line))
    return rows


def _enter(st: _State, arm: str) -> dict | None:
    """Give ``arm`` its editable packages, where the A/B gives the arms theirs; what it entered with, which is noted
    and said at the arm's first entry."""
    if not st.use_arms:
        return None
    from arbor.execute import arms as _arms

    entered = _arms.enter(
        st.container,
        st.config,
        st.session_dir,
        arm,
        (st.arms.get(arm) or None) if st.arms is not None else _arms.base(st.session_dir) if arm == BASE else None,
    )
    if entered and arm not in st.had:
        st.had[arm] = {
            k: entered.get(k) or ([] if k != _TREES else {}) for k in (_TREES, "missing", "rebased", "built_anew")
        }
        log(
            f"{arm} arm: editable packages {st.had[arm]['trees'] or 'as they are'}"
            + (
                f"; not the campaign's base: {st.had[arm]['missing'] + st.had[arm]['rebased']}"
                if st.had[arm]["missing"] or st.had[arm]["rebased"]
                else ""
            )
        )
    return entered


def _start(st: _State, rnd: int, arm: str, entered: dict | None) -> float:
    """Start the arm's server and wait for it to be healthy; the seconds that took. The start is recorded whether or
    not it came up, and one that did not ends the A/B."""
    from arbor import component
    from arbor.policy import claude_loop

    tag = st.tag(rnd, arm)
    bound = max(900, component.server_boot_s(st.config))
    t0 = time.time()
    claude_loop._starting(f"ab {tag.name}")  # the same name as this start's directory (``record_start``)
    started = bool(claude_loop._start_server(st.config))
    healthy = started and bool(claude_loop._wait_healthy(st.config, bound))
    boot = time.time() - t0
    # What this start was, kept whether or not it came up: the launch the live server has, its log, and
    # how long it took on the poll's grid. The container's one log is gone at the next start.
    st.starts.append(
        record_start(
            st.config,
            tag,
            {
                "round": rnd,
                "arm": arm,
                "tree": st.trees[arm],
                "started": started,
                "healthy": healthy,
                "boot_s": round(boot, 1),
                "poll_s": claude_loop.WAIT_POLL_S,
                "bound_s": bound,
                "packages": {k: (entered or {}).get(k) or ([] if k != _TREES else {}) for k in (_TREES, "built_anew")}
                if entered
                else None,
            },
        )
    )
    if not started:
        raise Fail(f"{tag.name}: the server did not start")
    if not healthy:
        raise Fail(f"{tag.name}: the server did not become healthy")
    return boot


def _bench(st: _State, rnd: int, arm: str, boot: float) -> None:
    """The arm's bench on its live server: its row in the results, and the operating point it ran at. A bench that
    divided by another GPU count than its server ran on ends the A/B."""
    from arbor.execute.bench import run_bench

    tag = st.tag(rnd, arm)
    metric, secondary = st.axes.metric, st.axes.secondary
    res = run_bench(st.config, tag)
    # An arm's per-GPU figures are its own only when its bench divided by the GPUs its server ran on
    # (arbor/measure/scope.py): the launch this start recorded, else the arm's own live flags.
    from arbor.measure import scope as _scope

    served, where = _scope.served_tp(st.config, _scope.effective_in(tag))
    off = _scope.divisor(served, res) if res.get("status") == "ok" else None
    if off:
        res = {
            **res,
            "status": "failed",
            "cause": DIVISOR,
            "divisor": {**off, "from": where},
            "error": _scope.divisor_said(off, where),
        }
    with st.results.open("a", encoding=_UTF8) as f:
        f.write(
            json.dumps(
                {"round": rnd, "arm": arm, "tree": st.trees[arm][:10], "boot_s": round(boot, 1), **res}, default=str
            )
            + "\n"
        )
    log(
        f"{tag.name}: {metric} {res.get(metric)}"
        + (f", {secondary} {res.get(secondary)}" if secondary else "")
        + f", status {res.get('status')}"
    )
    if off or res.get("cause") == DIVISOR:  # a told layout the launch does not serve (run_bench)
        raise Fail(f"{tag.name}: {res['error']}", cause=DIVISOR)
    if res.get("status") == "ok":
        st.points[arm] = _scope.point_of(res)


def _full_gsm8k(st: _State, tag: Path) -> dict:
    """The full GSM8K against the arm's live server: whether it passed and its score, or neither where the check did
    not run to a score."""
    from arbor.execute.bench import run_correctness

    r = run_correctness(st.config, tag, extra_env={"GSM8K_LIMIT": str(FULL_GSM8K)})
    g = {"passed": r.get("passed"), "score": r.get("score")}
    if r.get("capped") or (r.get("error") and not r.get("score")):
        # The check did not run to a score (the harness, not the tree): nothing is known.
        g = {"passed": None, "score": None, "error": str(r.get("error") or "capped")[:300]}
    log(f"{tag.name}: full GSM8K {g}")
    return g


def _run_arm(st: _State, rnd: int, arm: str, full_gsm8k: bool) -> dict | None:
    """One arm of one round, in this order: its tree checked out, the last server stopped, its packages entered, its
    server started and benched, the full GSM8K when asked for, the server's log kept, the server stopped, its
    packages left. The full GSM8K's result, None when it was not asked for."""
    st.ws.switch(st.trees[arm])
    tag = st.tag(rnd, arm)
    _stop(st)
    entered = _enter(st, arm)
    boot = _start(st, rnd, arm, entered)
    _bench(st, rnd, arm, boot)
    g = _full_gsm8k(st, tag) if full_gsm8k else None
    _keep(tag / END_LOG, _server_log(st.config))  # before the stop: the next start overwrites it
    _stop(st)
    if st.use_arms:
        from arbor.execute import arms as _arms

        _arms.leave(st.container, st.config, st.session_dir, arm)
    return g


def _one_reading(st: _State, summary: dict, deadline: float, pair_minutes: float) -> None:
    """One more reading of the current tree, for a round end at a closed map (arbor/launcher/rounds.py): no base arm, no
    warm-up round (the bench warms itself), no GSM8K (each KEEP had its checks). Nothing is judged."""
    metric, direction, secondary = st.axes.metric, st.axes.direction, st.axes.secondary
    if time.time() + _MINUTE_S * pair_minutes * 0.65 > deadline:
        raise Fail("not enough time before the deadline for one reading")
    _run_arm(st, 1, CURRENT, False)
    got = [
        r
        for r in _rows(st)
        if r.get("arm") == CURRENT and r.get("status") == "ok" and isinstance(r.get(metric), (int, float))
    ]
    if not got:
        raise Fail("the reading did not measure")
    if not measured(got[-1][metric]):
        raise Fail(f"the reading did not measure ({metric} {got[-1][metric]})")
    last = got[-1]
    summary.update(
        verdict="reading",
        metric=metric,
        direction=direction,
        rounds=1,
        current=[last[metric]],
        current_mean=last[metric],
        reason=f"one more reading of the kept tree: {metric} {last[metric]}",
    )
    if secondary and isinstance(last.get(secondary), (int, float)):
        summary.update(secondary_metric=secondary, current_secondary_mean=last[secondary])


def _measure_pairs(st: _State, deadline: float, rounds: int, pair_minutes: float, gsm8k: bool) -> dict | None:
    """The warm-up round, then up to ``rounds`` pairs, each round in the other order than the one before, for as long
    as the deadline leaves room for a pair. The current arm's full GSM8K result, from the warm-up round."""
    t0 = time.time()
    if t0 + _MINUTE_S * pair_minutes * 1.3 > deadline:
        raise Fail("not enough time before the deadline for the warm-up round")
    _run_arm(st, 0, BASE, False)
    gsm = _run_arm(st, 0, CURRENT, gsm8k)
    if not gsm8k:
        gsm = {"passed": True, "score": None, "skipped": "--no-gsm8k"}
    log(f"warm-up round done in {(time.time() - t0) / _MINUTE_S:.0f} min")
    for rnd in range(1, rounds + 1):
        if time.time() + _MINUTE_S * pair_minutes > deadline:
            log(f"round {rnd}: not enough time before the deadline for a pair -- stopping")
            break
        t1 = time.time()
        try:
            for arm in (BASE, CURRENT) if rnd % 2 else (CURRENT, BASE):
                _run_arm(st, rnd, arm, False)
        except Exception as exc:  # the pairs already measured still count
            _logger.debug("a round failed", exc_info=True)
            log(f"round {rnd} failed ({exc}) -- judging the pairs measured so far")
            break
        pair_minutes = max(pair_minutes, (time.time() - t1) / _MINUTE_S * 1.1)
    return gsm


def _say_untold(st: _State, summary: dict) -> None:
    """Where the base arm's editable packages are not the campaign's base, the summary says so: a gain that was not
    confirmed refutes nothing then, and a confirmed one is understated."""
    of_base = st.had.get(BASE) or {}
    # With the arms named by the caller the base arm is the caller's, not the campaign's start: only a commit
    # that is gone is untold.
    untold = sorted(
        {
            Path(t).name
            for t in (of_base.get("missing") or []) + ((of_base.get("rebased") or []) if st.arms is None else [])
        }
    )
    if not untold:
        return
    summary["untold"] = untold
    said = (
        f"the base arm's editable packages are not the campaign's base ({', '.join(untold)}: a base "
        "commit that is gone, or baselines taken in a later container)"
    )
    mean = summary.get("current_mean")
    if summary.get("verdict") == NOT_CONFIRMED and isinstance(mean, (int, float)):
        # Nothing was compared with the campaign's base, so nothing is refuted: the current arm's mean
        # stands as one more reading of the kept tree (arbor/launcher/rounds.py books it so, and stops nothing).
        summary.update(
            verdict="reading",
            judged=NOT_CONFIRMED,
            reason=f"{said}, so nothing was compared with the base: the current arm's mean, "
            f"{mean}, stands as one more reading of the kept tree. Against that base "
            f"arm: {summary.get('reason')}",
        )
    elif summary.get("verdict") == "confirmed":
        summary["reason"] = f"{summary.get('reason')}; {said}, so the gain is understated"


def _put_back(st: _State, summary: dict) -> int:
    """The A/B's end, whatever happened before it: the server stopped, what the arms left behind noted in the
    summary, the workspace and the editable packages put back. ``EXIT_RESTORE`` when either could not be put back,
    else 0."""
    rc = 0
    try:
        _stop(st)
    except Exception:  # the restore below still runs
        _logger.debug("the server could not be stopped at the A/B's end", exc_info=True)
    if st.had:
        summary["arms"] = st.had
    if st.points.get(CURRENT):
        # Where the current tree was measured, as its bench says: what books the summary holds it to the
        # campaign's own point before a mean of it becomes a bar (arbor/launcher/rounds.py).
        summary["point"] = st.points[CURRENT]
    if st.starts:
        summary.update(starts=len(st.starts), poll_s=st.starts[-1].get("poll_s"))
    if st.ws is not None:
        try:
            st.ws.restore()
            log(f"the workspace is back on {st.ws.start[:10]}")
        except Exception as exc:  # whatever failed, the summary says so
            _logger.debug("the workspace could not be put back", exc_info=True)
            log(f"RESTORE FAILED: {exc}")
            summary.update(
                verdict=INCOMPLETE,
                restore_failed=True,
                reason=f"restore failed: {exc}; " + str(summary.get("reason", "")),
            )
            rc = EXIT_RESTORE
    if st.use_arms:
        from arbor.execute import arms as _arms

        try:
            left = _arms.restore(st.container, st.config, st.session_dir)
        except Exception as exc:  # whatever failed, the summary says so
            _logger.debug("the arms' libraries could not be put back", exc_info=True)
            left = [str(exc)]
        if left:
            log(f"RESTORE FAILED (editable packages): {'; '.join(left)}")
            summary.update(
                verdict=INCOMPLETE,
                restore_failed=True,
                reason=(
                    f"the editable packages could not be put back: {'; '.join(left)[:300]}; "
                    + str(summary.get("reason", ""))
                ),
            )
            rc = EXIT_RESTORE
    return rc


def _judged_on(obj: dict) -> tuple[Axes, dict[str, float]]:
    """What a campaign's objective has an A/B judged on, and the two noise floors it states."""
    meas = obj.get("measurement", {}) or {}
    axes = Axes(
        obj.get("metric", "output_throughput"), obj.get("direction", "max"), meas.get("secondary_metric") or None
    )
    floors = {
        "threshold_rel": max(0.0, float(meas.get("threshold_rel", 1.0)) - 1.0),
        "noise_band_pct": float(meas.get("noise_band_pct", 0.0)) / 100.0,
    }
    return axes, floors


def _write_summary(out: Path, summary: dict) -> None:
    """The summary as the A/B's two files, with an incomplete verdict where none was reached, and its last line."""
    summary.setdefault("verdict", INCOMPLETE)
    tmp = out / "summary.json.tmp"
    tmp.write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding=_UTF8)
    os.replace(tmp, out / "summary.json")
    (out / "summary.md").write_text(_render(summary), encoding=_UTF8)
    log(f"verdict: {summary['verdict']} -- {summary.get('reason', '')}")


@dataclass(frozen=True)
class Asked:
    """What an A/B is asked for.

    The two trees: ``base`` and ``current``, each a commit of the workspace (None: the campaign's start, and where
    the workspace stands). How it is measured: up to ``rounds`` pairs, of which ``min_rounds`` must be measured,
    each taken to last ``pair_minutes`` until one has been timed; the current arm's full GSM8K (``gsm8k``); or one
    ``reading`` of the current tree, with nothing judged. ``arms``: each arm's commit for the editable packages,
    ``{"base": {tree: sha}, "current": {tree: sha}}``, from a caller that names both of the workspace's commits
    (the integration of a worker's addition); a tree an arm does not name stays where the A/B found it."""

    base: str | None = None
    current: str | None = None
    rounds: int = ROUNDS
    min_rounds: int = 2
    pair_minutes: float = 20.0
    gsm8k: bool = True
    reading: bool = False
    arms: dict | None = None


#: A plain A/B: the campaign's start against the workspace as it stands, with the module's own rounds and the
#: full GSM8K. What ``run`` does when it is asked for nothing else.
PLAIN = Asked()


def run(config_path: str, out: Path, deadline: float, asked: Asked = PLAIN) -> tuple[dict, int]:
    """The A/B that ``asked`` describes; its summary and exit code (``EXIT_RESTORE`` when the tree could not be put
    back)."""
    from arbor import component
    from arbor.cli.iterate import _find_arbor_root
    from arbor.pack import load_campaign

    base, current, arms = asked.base, asked.current, asked.arms
    rounds, min_rounds, pair_minutes = asked.rounds, asked.min_rounds, asked.pair_minutes
    gsm8k, reading = asked.gsm8k, asked.reading
    out.mkdir(parents=True, exist_ok=True)
    config_path = str(Path(config_path).resolve())
    campaign = load_campaign(config_path, str(_find_arbor_root(Path(config_path))))
    config = campaign.config
    axes, floors = _judged_on(campaign.pack.objective)
    summary: dict = {"node": socket.gethostname().split(".")[0], "job": os.environ.get("SLURM_JOB_ID")}
    # An arm is the workspace's commit and each editable package's (arbor/execute/arms.py): the base arm has
    # the packages at the campaign's start, with the libraries built from them. Not for one reading (it serves
    # the tree as it stands), and not with a base named by hand, whose packages' commits nobody gave.
    st = _State(
        config=config,
        out=out,
        axes=axes,
        session_dir=component.session_root(config),
        container=config.get("docker_container", ""),
        gpu_ids=config.get("gpu_ids"),
        use_arms=not reading and (base is None or arms is not None),
        arms=arms,
    )
    rc = 0
    try:
        st.ws = Workspace(st.container, config["workspace_root"])
        dirty = st.ws.dirty()
        if dirty:
            raise Fail(f"the workspace has uncommitted changes ({len(dirty)} paths), which a checkout would lose")
        st.trees = {
            BASE: st.ws.rev(base) if base else st.ws.base(config),
            CURRENT: st.ws.rev(current) if current else st.ws.start,
        }
        summary["trees"] = {**st.trees, "start": st.ws.start}
        log(
            f"base {st.trees[BASE][:10]} against current {st.trees[CURRENT][:10]} on {summary['node']}, judged on "
            f"{axes.metric} ({axes.direction}); deadline {time.strftime('%H:%M:%S', time.localtime(deadline))}"
        )
        if reading:
            _one_reading(st, summary, deadline, pair_minutes)
            raise _Done
        gsm = _measure_pairs(st, deadline, rounds, pair_minutes, gsm8k)
        summary.update(judge(_rows(st), axes, Rule(floors, gsm, min_rounds)))
        _say_untold(st, summary)
    except _Done:  # one reading was asked for, and it is in the summary
        pass
    except Exception as exc:  # whatever failed, the summary says so, and the tree is put back
        _logger.debug("the A/B could not finish", exc_info=True)
        log(f"the A/B could not finish: {exc}")
        summary.update(verdict=INCOMPLETE, reason=str(exc)[:500])
        if getattr(exc, "cause", None):
            summary["cause"] = exc.cause
    finally:
        rc = _put_back(st, summary)
    _write_summary(out, summary)
    return summary, rc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python3 -m arbor.ab",
        description="A same-node A/B of two trees of a campaign's workspace, for any pack: "
        "a round end's hook, or an integration's A/B.",
    )
    ap.add_argument("--config", required=True, help="the campaign's config")
    ap.add_argument("--out", required=True, help="this A/B's directory (a round end's {out})")
    ap.add_argument("--deadline", type=float, required=True, help="epoch s by which the last pair must end")
    ap.add_argument(
        "--base",
        default=None,
        help="the base tree (a commit); default the campaign's start (a host's "
        "component.root, else the workspace's first commit)",
    )
    ap.add_argument("--current", default=None, help="the current tree (a commit); default the workspace's HEAD")
    ap.add_argument(
        "--rounds", type=int, default=ROUNDS, help=f"measured rounds after the warm-up round (default {ROUNDS})"
    )
    ap.add_argument("--min-rounds", type=int, default=2, help="measured pairs a verdict needs (default 2)")
    ap.add_argument("--pair-minutes", type=float, default=20.0, help="the time a measured pair needs (default 20)")
    ap.add_argument(
        "--no-gsm8k", action="store_true", help="skip the current arm's full GSM8K (a pack with no accuracy check)"
    )
    ap.add_argument(
        "--reading",
        action="store_true",
        help="one more reading of the current tree and no A/B: a round end at a closed map (arbor/launcher/rounds.py)",
    )
    a = ap.parse_args(argv)
    _summary, rc = run(
        a.config,
        Path(a.out),
        a.deadline,
        Asked(a.base, a.current, a.rounds, a.min_rounds, a.pair_minutes, not a.no_gsm8k, reading=a.reading),
    )
    return rc


if __name__ == "__main__":
    sys.exit(main())
