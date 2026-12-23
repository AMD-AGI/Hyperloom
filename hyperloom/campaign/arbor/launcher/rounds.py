# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The end of an optimization round: a same-node A/B, then the next round.

The target is not a STOP: it triggers an A/B and the next round of optimization, and
so does the "every plan item has a verdict" trigger. An early-exit target would stop a
campaign while its last KEEP still gains, on a number that is the chained first-node
scale (arbor/measure/rebaseline.py), each KEEP's single replay carried forward: an upper bound.

A round ends on either trigger:

- ``target``: the best on the bar's scale reaches the target (arbor/driver.py);
- ``map``: every direction on the map is closed (arbor/directions/).

Then, before the next iteration:

0. **Which measurement.** A launcher's hook runs at every round end, as it did. Arbor's own (``builtin``) runs
   the full A/B below at a reached target, and at a closed map only **one more reading** of the kept tree
   (``form``): the bar becomes the mean of that tree's readings (the KEEP's own and this one), the baseline, the
   target and the chained scale stay, and the next round starts. A KEEP books one replay, so the bar read high;
   one more reading mends that for a sixth of an A/B's time, and the gain over the base is a claim about the
   campaign, confirmed where it is claimed. ``"round_ab": "full"`` in the config asks for the A/B at every round end.
   A measurement moves the bar only when it measured what the bar measures (``aside``): one taken at another
   operating point than the campaign's iterations, a reading where the bar is not the kept tree's, and a reading
   far better than the bar are set aside. The row says so, the bar stays, and the next round starts.
1. **A/B.** The hook serves the campaign's base tree and the current tree on this
   node in alternating rounds and writes a verdict to ``<out>/summary.json``. It is
   the launcher's (``ARBOR_ROUND_AB``, or the config's ``round_ab.command``), else
   Arbor's own (``builtin``: arbor/ab.py, for a campaign it can measure).
2. **Confirmed:** the current tree's A/B mean becomes the bar on this node, the base
   tree's the baseline, and the chained scale starts again from them (a ``ROUND_AB``
   lesson; arbor/measure/rebaseline.py resets there). The next target is 1.40x that bar. With
   map rounds on, the dossier update round follows and a new map starts the next round.
3. **Not confirmed** (the gain is within noise, below the base, or GSM8K fails): the
   campaign stops for the operator (``STOP``, ``ROUND_STOP.md`` with the evidence).
4. **Incomplete** (the A/B could not finish its rounds before the deadline): the round
   end stays pending; a rolling chain hands off and the next chunk runs it first.
   Three incomplete attempts stop for the operator, and so does an A/B that could not
   put the campaign's tree back in the container.

Without a hook (``"round_ab": false`` in the config, ``ARBOR_ROUND_AB=0``, or a campaign the built-in A/B
cannot measure) there is no round end: the target exits the driver, an exhausted map
goes straight to its update round, and the bar stays the best single reading. A round
end left pending when a launch has no hook stops for the operator.

State lives in ``<session>/round_end.json``; only the harness writes it.

A round of several workers (arbor/launcher/dealer.py) is the same loop, faster: its round ends
when every worker has reported and nothing is left to deal; its integration is the A/B,
and the next round maps the integrated tree. A worker runs no round end of its own.

Under a host that gates and merges what Arbor keeps (arbor/component.py ``host_gates``)
there are no round ends at all: ``hook`` is None whatever the env or the config say, the
driver reads no target, and an exhausted map goes straight to its update round. Under a
host whose campaign owns its KEEPs (``"keeps": "campaign"``) rounds end as they do
standalone, with the A/B held to the host's deadline and hand-off time.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

_logger = logging.getLogger(__name__)

#: The trigger of a round end that a reached target asks for.
_TARGET = "target"
#: Two of a round end's verdicts (VERDICTS).
_CONFIRMED = "confirmed"
_INCOMPLETE = "incomplete"
#: The decision of a round end's row.
_ROUND_AB = "ROUND_AB"
#: What a booked round end returns: the next round starts.
_NEXT = "next"
#: A summary's keys that a round end's records carry.
_METRIC = "metric"
_SECONDARY_METRIC = "secondary_metric"
_CURRENT_MEAN = "current_mean"
_CURRENT_SECONDARY_MEAN = "current_secondary_mean"
_GAIN = "gain"
_ROUNDS = "rounds"
_NODE = "node"
_OUT = "out"
#: Attributes of a campaign, of its pack and of a state, read where any of them may be absent.
_CONFIG_ATTR = "config"
_PACK_ATTR = "pack"
_POLICY_ATTR = "policy"
_TIER_ATTR = "tier"
_BEST_SECONDARY_ATTR = "best_secondary"
#: Two knobs, by name.
_AB_MINUTES_KNOB = "round_ab_minutes"
_TARGET_RATIO_KNOB = "round_target_ratio"
#: Three: a knob's default and the built-in build's minutes are each three and mean different things.
_THREE = 3
#: One more reading of the kept tree takes a third of the A/B's minutes.
_READING_THIRD = 3
#: Decimal places a next target is rounded to.
_TARGET_DECIMALS = 5

FILE = "round_end.json"
STOP_FILE = "ROUND_STOP.md"
STOP_PREFIX = "round-stop:"  # never "chunk-timer": a cluster launcher's chunk library deletes those
ENV_HOOK = "ARBOR_ROUND_AB"
TRIGGERS = (_TARGET, "map")
#: A round end's own reading of the kept tree (Arbor's own, at a closed map): no base arm, nothing to confirm.
READING = "reading"
VERDICTS = (_CONFIRMED, "not_confirmed", _INCOMPLETE, READING)
#: ``"round_ab": "full"`` in the config: Arbor's own full A/B at every round end, a closed map's included.
FULL = "full"

KNOBS = {
    "round_target_ratio": 1.40,  # the next target, as a ratio over the A/B bar
    "round_ab_minutes": 150,  # time an A/B needs; less left before a chunk's switch hands off
    "round_ab_attempts": _THREE,  # incomplete A/Bs before the round end stops for the operator
    "round_reading_band_pct": 25.0,  # a reading better than the bar by more than this is no second reading of it
}

#: Why a round end's measurement was set aside and moved no bar (the ``ROUND_AB`` row's and the end's ``aside``):
#: it ran at another operating point than the campaign's iterations; the bar is not a reading of the kept tree
#: (the KEEPs since it was set were frontier points, which move no bar); or it read better than the bar by more
#: than two readings of one tree differ.
OTHER_POINT, BAR_NOT_KEPT_TREE, OUT_OF_BAND = "other_point", "bar_not_kept_tree", "out_of_band"
ASIDE = (OTHER_POINT, BAR_NOT_KEPT_TREE, OUT_OF_BAND)


@dataclass(frozen=True)
class _End:
    """A round end as it is booked: the campaign's state, the session's folder, the round ends' document as it was
    loaded with its pending end, the A/B's summary, and the campaign, for its knobs."""

    state: object
    root: object
    doc: dict
    pend: dict
    summary: dict
    campaign: object = None


@dataclass(frozen=True)
class _Standing:
    """What stood when a round end's reading was booked: the bar and the second axis's, and the chained scale's two
    factors."""

    bar: object
    secondary: object
    scale: object
    secondary_scale: object


@dataclass(frozen=True)
class _Confirmed:
    """A confirmed A/B as it moved the bars: the current tree's means that are now the bar (``new``), the base
    tree's that are now the baseline (``base``), what each replaced (``old``), and the next target with the ratio
    it was made with."""

    new: object
    new_sec: object
    base: object
    base_sec: object
    old: object
    old_sec: object
    old_base: object
    target: dict
    ratio: float


def log(msg: str) -> None:
    print(f"[arbor] round: {msg}", flush=True)


def knob(name: str, campaign=None) -> float:
    for src in (
        (getattr(campaign, _CONFIG_ATTR, None) or {}).get("policy") or {},
        (getattr(getattr(campaign, _PACK_ATTR, None), _POLICY_ATTR, None) or {}),
    ):
        if isinstance(src, dict) and name in src:
            try:
                return float(src[name])
            except (TypeError, ValueError):
                pass
    return float(KNOBS[name])


#: The measured pairs the built-in A/B needs for a verdict, and the minutes a server takes beside each bench.
BUILTIN_PAIRS, BUILTIN_BOOT_MIN = 2, 10
#: The minutes the base arm's first start adds where the campaign has editable packages: their libraries are
#: built from the base's sources once, in the warm-up round (arbor/execute/arms.py). From one measurement, a
#: model that loads five libraries, built in under a minute; `round_ab_minutes` is the config's own number.
BUILTIN_BUILD_MIN = _THREE


#: ``ARBOR_ROUND_AB`` set to one of these turns the round end's A/B off, as ``"round_ab": false`` does in the config.
ENV_OFF = ("0", "off", "false", "no")


def off(campaign=None) -> bool:
    """Whether the round end's A/B is turned off: ``"round_ab": false`` in the config, or ``ARBOR_ROUND_AB`` set to
    one of ``ENV_OFF`` (a launcher's switch, which cannot edit the config)."""
    if os.environ.get(ENV_HOOK, "").strip().lower() in ENV_OFF:
        return True
    return (getattr(campaign, _CONFIG_ATTR, None) or {}).get("round_ab") is False


def _pair_minutes(campaign) -> float | None:
    """The time one measured pair of the built-in A/B takes, from the bench time the pack declares
    (``measurement.bench_minutes``): two arms, each a server start and a bench. None when the pack declares none."""
    meas = (getattr(getattr(campaign, _PACK_ATTR, None), "objective", None) or {}).get("measurement") or {}
    bench = meas.get("bench_minutes")
    if isinstance(bench, bool) or not isinstance(bench, (int, float)) or bench <= 0:
        return None
    return 2 * (float(bench) + BUILTIN_BOOT_MIN)


def builtin(campaign=None) -> list[str] | None:
    """Arbor's own same-node A/B (arbor/ab.py) as the hook's command, for a campaign it can measure: one whose
    config was read from a file and names a workspace and a bench script. None otherwise.

    The current arm's full GSM8K is skipped where GSM8K does not judge the workload (the accuracy gate off, or a
    launch that simulates speculative acceptance: arbor/measure/accuracy.py)."""
    config = getattr(campaign, _CONFIG_ATTR, None) or {}
    path = getattr(campaign, "config_path", "")
    if not (path and config.get("workspace_root") and config.get("bench_script")):
        return None
    from arbor import component

    if component.server_on_host(config):  # Arbor's own A/B serves in a container (arbor/ab.py)
        return None
    cmd = [sys.executable, "-m", "arbor.ab", "--config", str(path), "--out", "{out}", "--deadline", "{deadline}"]
    pair = _pair_minutes(campaign)
    if pair:
        cmd += ["--pair-minutes", f"{pair:g}"]
    from types import SimpleNamespace

    from arbor.measure import accuracy

    policy = SimpleNamespace(
        accuracy_gate=bool((getattr(campaign.pack, _POLICY_ATTR, None) or {}).get("accuracy_gate", False))
    )
    if not accuracy.gsm8k_workload(config, policy)[0]:
        cmd.append("--no-gsm8k")
    return cmd


def hook(campaign=None):
    """The A/B command template, or None: the launcher's env first (a string), then the config's
    ``round_ab.command``, in any of the forms of arbor/measure/commands.py (a list, a string, a declared
    shell line), then Arbor's own (``builtin``).

    None under a host that gates and merges every KEEP (``component.host_gates``), whatever any
    of them says: a round end would run an A/B and write STOP or ROUND_STOP.md on the host's
    node. None too when the config says ``"round_ab": false``.
    """
    from arbor import component

    if campaign is not None and component.host_gates(campaign):
        return None
    if off(campaign):
        return None
    cmd = os.environ.get(ENV_HOOK, "").strip()
    if not cmd:
        cfg = (getattr(campaign, _CONFIG_ATTR, None) or {}).get("round_ab") or {}
        cmd = cfg.get("command") if isinstance(cfg, dict) else None
        cmd = cmd.strip() if isinstance(cmd, str) else cmd
    return cmd or (builtin(campaign) if campaign is not None else None)


def form(campaign=None, trigger: str | None = None) -> str:
    """What a round end ended by ``trigger`` measures: ``"reading"``, one more reading of the kept tree, for
    Arbor's own at a closed map; ``"ab"``, the A/B against the base, at a reached target, for a launcher's hook at
    either, and at either when the config says ``"round_ab": "full"``."""
    config = getattr(campaign, _CONFIG_ATTR, None) or {}
    if trigger == "map" and is_builtin(campaign) and config.get("round_ab") != FULL:
        return READING
    return "ab"


def is_builtin(campaign=None) -> bool:
    """Whether the campaign's round ends run Arbor's own A/B: no launcher's hook, and one it can measure."""
    cmd = hook(campaign)
    return bool(cmd) and cmd == builtin(campaign)


def ab_minutes(campaign=None, trigger: str | None = None) -> float:
    """The time a round end's measurement needs before its deadline. The A/B: ``round_ab_minutes`` when the config
    or the pack sets it; else, for the built-in A/B of a pack that declares its bench time, a warm-up round and
    ``BUILTIN_PAIRS`` measured pairs; else the knob's default. One more reading of the kept tree (``form``): one
    arm, half a pair of a pack that declares its bench time, else a third of the A/B's."""
    reading = form(campaign, trigger) == READING
    pair = _pair_minutes(campaign) if is_builtin(campaign) else None
    for src in (
        (getattr(campaign, _CONFIG_ATTR, None) or {}).get("policy") or {},
        (getattr(getattr(campaign, _PACK_ATTR, None), _POLICY_ATTR, None) or {}),
    ):
        if isinstance(src, dict) and "round_ab_minutes" in src:
            return knob(_AB_MINUTES_KNOB, campaign) / (_READING_THIRD if reading else 1)
    if reading:
        return pair / 2 if pair else knob(_AB_MINUTES_KNOB, campaign) / _READING_THIRD
    build = BUILTIN_BUILD_MIN if (getattr(campaign, _CONFIG_ATTR, None) or {}).get("editable_packages") else 0
    return (1 + BUILTIN_PAIRS) * pair + build if pair else knob(_AB_MINUTES_KNOB, campaign)


def ab_from(campaign=None) -> str:
    """Where ``ab_minutes`` has an A/B's time from: ``stated`` (``round_ab_minutes`` in the config's or the pack's
    policy), ``declared`` (the bench time the pack declares, for Arbor's own A/B), or ``default`` (the knob's
    default, which nothing of this campaign states or measured: a guess)."""
    for src in (
        (getattr(campaign, _CONFIG_ATTR, None) or {}).get("policy") or {},
        (getattr(getattr(campaign, _PACK_ATTR, None), _POLICY_ATTR, None) or {}),
    ):
        if isinstance(src, dict) and "round_ab_minutes" in src:
            return "stated"
    return "declared" if is_builtin(campaign) and _pair_minutes(campaign) else "default"


# ── state ──────────────────────────────────────────────────────────────────────


def path(root) -> Path:
    return Path(root) / FILE


def new_doc() -> dict:
    return {"version": 1, "pending": None, "target": None, "ends": [], "stop": None}


def load(root) -> dict:
    p = path(root)
    if not p.exists():
        return new_doc()
    try:
        doc = json.loads(p.read_text())
    except (OSError, ValueError) as exc:
        log(f"{p} unreadable ({exc}) -- starting a new one")
        return new_doc()
    for k, v in new_doc().items():
        doc.setdefault(k, v)
    return doc


def save(root, doc: dict) -> None:
    p = path(root)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=2) + "\n")
    os.replace(tmp, p)


def pending(root) -> dict | None:
    return load(root).get("pending")


def target(root, metric: str):
    """The target the last confirmed A/B set for ``metric``, or None (the config's then holds)."""
    t = load(root).get("target") or {}
    v = t.get(metric)
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def request(root, state, trigger: str, detail: str, map_round: int | None = None) -> bool:
    """Open a round end. False when one is already pending (the first trigger stands)."""
    if trigger not in TRIGGERS:
        raise ValueError(f"trigger {trigger!r} is not one of {TRIGGERS}")
    doc = load(root)
    if doc.get("pending"):
        return False
    n = len(doc["ends"]) + 1
    doc["pending"] = {
        "end": n,
        "trigger": trigger,
        "detail": detail,
        "map_round": map_round,
        "requested_at": state.iteration,
        "ts": time.time(),
        "attempts": [],
    }
    doc["stop"] = None
    save(root, doc)
    _annotate(state, n, "requested", f"round end {n} ({trigger}): {detail}")
    log(f"end {n} requested by the {trigger}: {detail}")
    return True


def _annotate(state, n: int, phase: str, change: str, **extra) -> None:
    state.lessons.append(
        {
            "iteration": state.iteration,
            "decision": "ROUND_END",
            "round_end": n,
            "phase": phase,
            "change": change,
            "tier": getattr(state, _TIER_ATTR, None),
            "ts": time.time(),
            **extra,
        }
    )


# ── the A/B ────────────────────────────────────────────────────────────────────


def out_dir(root, n: int, attempt: int = 1) -> Path:
    job = os.environ.get("SLURM_JOB_ID", "local")
    rst = os.environ.get("SLURM_RESTART_COUNT", "0")
    return Path(root) / "rounds" / f"end_{n}" / "ab" / f"{job}.r{rst}.a{attempt}"


def run_ab(campaign, root, deadline: float, timeout_s: float | None = None) -> dict:
    """Run the hook for the pending end; its summary, or an ``incomplete`` one on failure.

    The hook is a command template (arbor/measure/commands.py): ``{out}`` is this attempt's directory,
    ``{deadline}`` the epoch second by which its last measured pair must end. Its status is journaled
    (kind ``command``, ``round_ab``).
    """
    from arbor.measure import commands

    doc = load(root)
    pend = doc.get("pending")
    if not pend:
        raise RuntimeError("no round end is pending")
    cmd = hook(campaign)
    if not cmd:
        raise RuntimeError(f"no A/B hook ({ENV_HOOK}, the config's round_ab.command, or Arbor's own)")
    out = out_dir(root, pend["end"], len(pend.get("attempts") or []) + 1)
    if out.exists():
        # An attempt the driver never booked (it died mid-A/B): its files are not this one's.
        out.rename(out.with_name(f"{out.name}.stale-{time.time_ns()}"))
    out.mkdir(parents=True)
    t0 = time.time()
    if form(campaign, pend.get("trigger")) == READING:
        cmd = [*cmd, "--reading"]  # Arbor's own, at a closed map: the kept tree once more, no base arm
    values = {"out": str(out), "deadline": int(deadline)}
    filled = commands.fill_hook(cmd, values, say=log)
    if filled is None:
        return {
            "verdict": _INCOMPLETE,
            "reason": f"the hook {cmd!r} is not a command (arbor/measure/commands.py FORMS)",
            "out": str(out),
            "rc": None,
            "minutes": 0.0,
        }
    left = commands.unfilled(filled, values)
    if left:
        log(f"the hook has {', '.join(left)}, not one of its placeholders ({', '.join(values)}): kept as written")
    log(f"A/B for end {pend['end']}: {' '.join(filled.args())}")
    env = None
    if is_builtin(campaign):
        # Arbor's own A/B is this Arbor's: found wherever the campaign was started from.
        here = str(Path(__file__).resolve().parent.parent.parent)
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in (here, os.environ.get("PYTHONPATH")) if p)}
    ran = commands.run(
        filled,
        name="round_ab",
        session=root,
        process=commands.Process(timeout=timeout_s or max(60.0, deadline - time.time() + 900), env=env),
    )
    rc = ran.rc
    if rc is None:
        rc, summary = -1, {"verdict": _INCOMPLETE, "reason": f"hook failed: {ran.error}"}
    else:
        try:
            summary = json.loads((out / "summary.json").read_text())
        except (OSError, ValueError) as exc:
            summary = {"verdict": _INCOMPLETE, "reason": f"no summary.json (rc {rc}): {exc}"}
    if summary.get("verdict") not in VERDICTS:
        summary = {
            **summary,
            "verdict": _INCOMPLETE,
            "reason": f"verdict {summary.get('verdict')!r} is not one of {VERDICTS}",
        }
    summary.update(out=str(out), rc=rc, minutes=round((time.time() - t0) / 60, 1))
    return summary


def _attempt(summary: dict) -> dict:
    """What a pending round end keeps of one attempt's summary."""
    return {
        k: summary.get(k)
        for k in ("verdict", "reason", "cause", _OUT, "rc", "minutes", _ROUNDS, _GAIN, _NODE, "restore_failed")
    }


def _unmeasured(summary: dict, verdict) -> str | None:
    """What of a confirmed A/B or of a reading did not measure, in words; None when it measured, or when the
    verdict claims no measurement."""
    from arbor.ab import measured

    if verdict in (_CONFIRMED, READING) and not measured(summary.get("current_mean")):
        return "reading" if verdict == READING else "A/B's current mean"
    return None


#: The endings of a round end's A/B that book nothing (``_no_booking``).
_TREE_NOT_BACK, _SAME_AGAIN, _AT_LIMIT, _TRY_AGAIN = "tree_not_back", "same_again", "at_limit", "try_again"


def _no_booking(end: _End, verdict) -> tuple[str, int] | None:
    """A round end whose A/B books nothing: which of the four endings it is, and the attempts' limit where that
    was read (0 where it was not). It reads and compares and makes no words: those are made once the caller has
    saved the document (``_no_booking_words``). None when the A/B completed."""
    summary = end.summary
    if summary.get("restore_failed"):
        # The container no longer serves the campaign's tree: no iteration may run on it.
        return _TREE_NOT_BACK, 0
    if verdict == _INCOMPLETE and summary.get("cause") == "bench_divisor":
        # The bench divides by another GPU count than its server ran on (arbor/ab.py): the config says so, and
        # another attempt, a boot and a replay for each arm, would end the same.
        return _SAME_AGAIN, 0
    if verdict == _INCOMPLETE:
        limit = int(knob("round_ab_attempts", end.campaign))
        return (_AT_LIMIT if len(end.pend["attempts"]) >= limit else _TRY_AGAIN), limit
    return None


def _no_booking_words(end: _End, which: str, limit: int) -> tuple[bool, str, str]:
    """For the ending ``_no_booking`` named: whether it stops the campaign, and the words before and after the
    summary's own reason, which the caller puts between them."""
    n = end.pend["end"]
    if which == _TREE_NOT_BACK:
        return (
            True,
            f"round end {n}'s A/B could not put the campaign's tree back (",
            ("); the container is not the session's tree"),
        )
    if which == _SAME_AGAIN:
        return True, f"round end {n}'s A/B cannot be measured, and another attempt would end the same: ", ""
    if which == _AT_LIMIT:
        return True, f"round end {n}'s A/B did not complete in {limit} attempts (last: ", ")"
    return False, f"round end {n}: A/B incomplete (", f"); attempt {len(end.pend['attempts'])} of {limit}"


def _raise_bars(end: _End) -> _Confirmed:
    """A confirmed A/B's two means become the bar and the baseline on this node, and the chained scale restarts
    here (scale 1.0, which the dashboard reads off the newest lesson that carries one). The next target is made
    from the new bar."""
    state, summary = end.state, end.summary
    new = summary["current_mean"]
    new_sec = summary.get("current_secondary_mean")
    base, base_sec = summary.get("base_mean"), summary.get("base_secondary_mean")
    old, old_sec = state.best_metric, getattr(state, _BEST_SECONDARY_ATTR, None)
    old_base = state.baseline
    state.best_metric = new
    if new_sec is not None and hasattr(state, _BEST_SECONDARY_ATTR):
        state.best_secondary = new_sec
    if isinstance(base, (int, float)):
        state.baseline = base
    if isinstance(base_sec, (int, float)) and hasattr(state, "baseline_secondary"):
        state.baseline_secondary = base_sec
    ratio = knob(_TARGET_RATIO_KNOB, end.campaign)
    tgt = {summary.get("metric"): round(new * ratio, _TARGET_DECIMALS)}
    if new_sec is not None and summary.get("secondary_metric"):
        tgt[summary["secondary_metric"]] = round(new_sec * ratio, _TARGET_DECIMALS)
    return _Confirmed(new, new_sec, base, base_sec, old, old_sec, old_base, tgt, ratio)


def _confirmed_lesson(end: _End, c: _Confirmed, change: str) -> dict:
    """The state's row of a confirmed round end."""
    state, pend, summary = end.state, end.pend, end.summary
    return {
        "iteration": state.iteration,
        "decision": _ROUND_AB,
        "round_end": pend["end"],
        "trigger": pend["trigger"],
        "metric": c.new,
        "secondary": c.new_sec,
        "bar_before": c.old,
        "secondary_before": c.old_sec,
        "base_mean": c.base,
        "base_secondary_mean": c.base_sec,
        "baseline_before": c.old_base,
        "scale": 1.0,
        "secondary_scale": 1.0,
        "gain": summary.get("gain"),
        "verdict": summary.get("verdict"),
        "node": summary.get("node"),
        "record": summary.get("out"),
        "target_after": c.target,
        "tier": getattr(state, _TIER_ATTR, None),
        "ts": time.time(),
        "change": change,
    }


def _confirmed_record(end: _End, c: _Confirmed) -> dict:
    """The round ends' document's entry of a confirmed round end."""
    summary = end.summary
    return {
        **end.pend,
        "verdict": summary.get("verdict"),
        "ab": {
            k: summary.get(k)
            for k in (
                _METRIC,
                "base_mean",
                _CURRENT_MEAN,
                _GAIN,
                _ROUNDS,
                _NODE,
                _SECONDARY_METRIC,
                "base_secondary_mean",
                _CURRENT_SECONDARY_MEAN,
                "gsm8k",
                _OUT,
                "digest",
            )
        },
        "bar_before": c.old,
        "bar_after": c.new,
        "target_after": c.target,
        "closed_ts": time.time(),
    }


def apply(campaign, state, root, summary: dict) -> str:
    """Book an A/B's verdict: "next" (the next round starts), "pending" or "stop"."""
    doc = load(root)
    pend = doc.get("pending")
    if not pend:
        raise RuntimeError("no round end is pending")
    n, verdict = pend["end"], summary.get("verdict")
    what = _unmeasured(summary, verdict)
    if what:
        # One more reading with a metric of 0 (a bench that said ok and served nothing) is no reading: as the bar's
        # half it halved the bar. A confirmed A/B whose current mean is missing, None or not a number has nothing
        # to set the bar to (booking it raised, and nothing was saved). Either is an A/B that did not complete,
        # attempted again within the limit.
        summary = {
            **summary,
            "verdict": _INCOMPLETE,
            "reason": f"the {what} did not measure ({summary.get('metric')} {summary.get('current_mean')})",
        }
        verdict = _INCOMPLETE
    pend["attempts"].append(_attempt(summary))
    end = _End(state, root, doc, pend, summary, campaign)
    early = _no_booking(end, verdict)
    if early:
        # The summary's reason is a hook's own words: it is put into the sentence here, in this frame.
        save(root, doc)
        stops, before, after = _no_booking_words(end, *early)
        said = f"{before}{summary.get('reason')}{after}"
        if stops:
            return stop(state, root, said)
        _annotate(state, n, _INCOMPLETE, said)
        log(f"end {n}: A/B incomplete ({summary.get('reason')}) -- still pending")
        return "pending"

    why = aside(state, summary, campaign)
    if why:
        return _set_aside(end, *why)
    if verdict == READING:
        return _apply_reading(end)

    metric = summary.get("metric")
    gain = summary.get("gain")
    text = (
        f"A/B on {summary.get('node')} ({summary.get('rounds')} measured rounds): {metric} base "
        f"{summary.get('base_mean')} vs current {summary.get('current_mean')} "
        f"({100 * gain:+.2f}%)"
        if isinstance(gain, (int, float))
        else f"A/B: {summary}"
    )
    if verdict == "not_confirmed":
        save(root, doc)
        return stop(
            state,
            root,
            f"round end {n}'s A/B did not confirm the gain: {text}; {summary.get('reason', '')}".rstrip("; "),
        )

    c = _raise_bars(end)
    change = (
        f"round end {n} ({pend['trigger']}) confirmed. {text}. On this node the bar "
        f"is now the current tree's A/B mean {c.new} (was {c.old}) and the baseline the "
        f"base tree's {c.base} (was {c.old_base}); the chained scale restarts here. "
        f"Next target {c.target.get(metric)} ({c.ratio:g}x)."
    )
    state.lessons.append(_confirmed_lesson(end, c, change))
    doc["ends"].append(_confirmed_record(end, c))
    doc["pending"] = None
    doc["target"] = c.target
    save(root, doc)
    log(f"end {n} confirmed: bar {c.old} -> {c.new}, next target {c.target}")
    return _NEXT


def campaign_point(lessons, campaign=None) -> dict:
    """The operating point the campaign's iterations run at (``concurrency``, ``isl``, ``osl``): each from the
    newest row that measured and whose scope says it; {} when no such row carries a scope. Only a row whose bench
    ran counts: its scope is what the bench said, where one whose bench did not run holds only the config's own
    keys, which the server's env can overrule (a top-level ``concurrency`` of 64 under a ``CONCURRENCY`` of 32).
    With the campaign, also ``num_prompts``: what its benches are told (arbor/execute/bench.py ``point_env``),
    since no row keeps it."""
    from arbor.measure import scope as _scope

    point: dict = {}
    config = getattr(campaign, _CONFIG_ATTR, None)
    if isinstance(config, dict):
        try:
            from arbor import secret_env
            from arbor.execute.bench import point_env

            told = _scope._int(point_env(config, secret_env.plain(config.get("server_env") or {})).get("NUM_PROMPTS"))
            if told:
                point["num_prompts"] = told
        except Exception:  # a point that cannot be read holds nothing back
            _logger.debug("the operating point's prompts were not read", exc_info=True)
    for row in reversed(lessons or []):
        if not isinstance(row, dict) or row.get("decision") == _ROUND_AB or not isinstance(row.get("scope"), dict):
            continue
        read = row.get("metric")
        if isinstance(read, bool) or not isinstance(read, (int, float)) or not read > 0:
            continue  # its bench did not run: its scope is the config's word, not a bench's
        for key in _scope.POINT:
            if key not in point and row["scope"].get(key) is not None:
                point[key] = row["scope"][key]
        if all(key in point for key in _scope.POINT):
            break
    return point


def bar_is_kept_tree(lessons) -> bool:
    """Whether the bar is a reading of the kept tree. It is not after a KEEP booked as a frontier point, which
    changes the tree and moves no bar (arbor/state.py): the bar is then an earlier tree's. A round end that set
    the bar since (a confirmed A/B, a reading that joined) makes it the kept tree's again, and so does a rolling
    job's REBASELINE, which reads the kept tree on its node and sets the bar from it. True where no row says."""
    for row in reversed(lessons or []):
        if not isinstance(row, dict):
            continue
        if row.get("decision") == "REBASELINE":
            return True
        if row.get("decision") == _ROUND_AB and row.get("verdict") in (_CONFIRMED, READING) and not row.get("aside"):
            return True
        if row.get("decision") == "KEEP" and row.get("verdict") == "KEEP":
            return row.get("frontier") is not True
    return True


def aside(state, summary: dict, campaign=None) -> tuple[str, str] | None:
    """Why a round end's measurement moves no bar, ``(one of ASIDE, the reason in words)``; None when it may.

    A mean becomes a bar only when it measured what the bar measures. One that did not once did: a reading taken
    at another input length than the campaign's iterations read three times the kept tree's figure, was averaged
    with a bar that was the baseline's (the KEEPs had been frontier points), and no later change could reach it.

    - Any verdict: the measurement's own operating point (the summary's ``point``, which Arbor's A/B writes from
      its bench's output) differs from the campaign's iterations' (``campaign_point``).
    - A reading: the bar is not a reading of the kept tree (``bar_is_kept_tree``); or the reading is better than
      the bar by more than ``round_reading_band_pct``, which two readings of one tree are not. One that is worse
      still joins: a bar its own tree cannot reproduce read high."""
    from arbor.measure import scope as _scope

    lessons = getattr(state, "lessons", None) or []
    off = _scope.point_differs(summary.get("point"), campaign_point(lessons, campaign))
    if off:
        return OTHER_POINT, f"it was measured at another operating point: {_scope.point_said(off)}"
    if summary.get("verdict") != READING:
        return None
    old, reading = state.best_metric, summary.get("current_mean")
    if not isinstance(old, (int, float)) or isinstance(old, bool) or not old or not isinstance(reading, (int, float)):
        return None
    if not bar_is_kept_tree(lessons):
        return BAR_NOT_KEPT_TREE, (
            f"the bar, {old}, is not a reading of the kept tree: the KEEPs since it was set "
            "were frontier points, which move no bar"
        )
    band = knob("round_reading_band_pct", campaign)
    better = (old - reading) if getattr(state, "metric_direction", "max") == "min" else (reading - old)
    pct = 100.0 * better / abs(old)
    if band > 0 and pct > band:
        return OUT_OF_BAND, (
            f"it is {pct:.1f}% better than the bar, {old}: more than the {band:g}% two readings of "
            "one tree differ by (`round_reading_band_pct`), so it is not a second reading of what "
            "the bar measured"
        )
    return None


def _target_after(end: _End, bar, secondary) -> dict | None:
    """The target after a round end that compared nothing with the base: the one that stood; or, where a reached
    target asked for the round end, the next one, made from ``bar`` (and from ``secondary`` when it is given and
    the summary names the second axis), which is then the document's too."""
    target_after = end.doc.get("target")
    metric = end.summary.get("metric")
    if end.pend.get("trigger") == _TARGET and isinstance(bar, (int, float)) and metric:
        ratio = knob(_TARGET_RATIO_KNOB, end.campaign)
        target_after = {metric: round(bar * ratio, _TARGET_DECIMALS)}
        if secondary is not None and end.summary.get("secondary_metric"):
            target_after[end.summary["secondary_metric"]] = round(secondary * ratio, _TARGET_DECIMALS)
        end.doc["target"] = target_after
    return target_after


def _aside_lesson(end: _End, code: str, stood: _Standing, target_after, said: str) -> dict:
    """The state's row of a round end whose measurement was set aside."""
    state, pend, summary = end.state, end.pend, end.summary
    judged = summary.get("verdict")
    return {
        "iteration": state.iteration,
        "decision": _ROUND_AB,
        "round_end": pend["end"],
        "trigger": pend["trigger"],
        "metric": stood.bar,
        "secondary": stood.secondary,
        "reading": summary.get("current_mean"),
        "secondary_reading": summary.get("current_secondary_mean"),
        "bar_before": stood.bar,
        "secondary_before": stood.secondary,
        "scale": stood.scale,
        "secondary_scale": stood.secondary_scale,
        "verdict": READING,
        "aside": code,
        **({"judged": judged} if judged != READING else {}),
        **({"point": summary["point"]} if summary.get("point") else {}),
        "node": summary.get("node"),
        "record": summary.get("out"),
        "target_after": target_after,
        "tier": getattr(state, _TIER_ATTR, None),
        "ts": time.time(),
        "change": said,
    }


def _aside_record(end: _End, code: str, why: str, bar, target_after) -> dict:
    """The round ends' document's entry of a round end whose measurement was set aside."""
    summary = end.summary
    return {
        **end.pend,
        "verdict": READING,
        "aside": code,
        "why": why,
        "ab": {
            k: summary.get(k)
            for k in (
                _METRIC,
                _CURRENT_MEAN,
                "base_mean",
                _GAIN,
                _ROUNDS,
                _NODE,
                _SECONDARY_METRIC,
                _CURRENT_SECONDARY_MEAN,
                _OUT,
                "point",
            )
            if summary.get(k) is not None
        },
        "bar_before": bar,
        "bar_after": bar,
        "target_after": target_after,
        "closed_ts": time.time(),
    }


def _set_aside(end: _End, code: str, why: str) -> str:
    """Book a round end whose measurement moves no bar (``aside``): the bar, the baseline and the chained scale
    stay, the row keeps what was read and why it was set aside, and the next round starts. Nothing is stopped:
    the measurement says nothing against the campaign. At a reached target the next target is set from the bar
    as it stands, since the same target would ask for a round end again at once."""
    from arbor.measure import rebaseline

    state, doc, pend, summary = end.state, end.doc, end.pend, end.summary
    n, metric = pend["end"], summary.get("metric")
    reading = summary.get("current_mean")
    old, old_sec = state.best_metric, getattr(state, _BEST_SECONDARY_ATTR, None)
    scale, scale_sec = rebaseline.current(state.lessons)
    target_after = _target_after(end, old, old_sec if isinstance(old_sec, (int, float)) else None)
    judged = summary.get("verdict")
    said = (
        f"round end {n} ({pend['trigger']}): the "
        + ("kept tree read" if judged == READING else f"A/B ({judged}) read the current tree at")
        + f" {reading} on {summary.get('node')}, and it is set aside: {why}. The bar stays {old}; the baseline "
        "and the scale stay."
        + (
            f" Next target {target_after.get(metric)}."
            if pend.get("trigger") == _TARGET and target_after
            else " The target stays."
        )
    )
    state.lessons.append(_aside_lesson(end, code, _Standing(old, old_sec, scale, scale_sec), target_after, said))
    doc["ends"].append(_aside_record(end, code, why, old, target_after))
    doc["pending"] = None
    save(end.root, doc)
    log(f"end {n}: the measurement is set aside ({why}); the bar stays {old}")
    return _NEXT


def _mean(old, new):
    """The mean of the kept tree's two readings; the new one alone when the bar held no number."""
    if isinstance(old, (int, float)) and not isinstance(old, bool) and isinstance(new, (int, float)):
        return round((old + new) / 2.0, 6)
    return new


def _reading_lesson(end: _End, stood: _Standing, after: tuple, target_after, said: str) -> dict:
    """The state's row of a round end's one more reading that joined the bar; ``after`` is the bar and the second
    axis's as they are now."""
    state, pend, summary = end.state, end.pend, end.summary
    return {
        "iteration": state.iteration,
        "decision": _ROUND_AB,
        "round_end": pend["end"],
        "trigger": pend["trigger"],
        "metric": after[0],
        "secondary": after[1],
        "reading": summary["current_mean"],
        "secondary_reading": summary.get("current_secondary_mean"),
        "bar_before": stood.bar,
        "secondary_before": stood.secondary,
        "scale": stood.scale,
        "secondary_scale": stood.secondary_scale,
        "verdict": READING,
        "node": summary.get("node"),
        "record": summary.get("out"),
        "target_after": target_after,
        "tier": getattr(state, _TIER_ATTR, None),
        "ts": time.time(),
        "change": said,
    }


def _reading_record(end: _End, old, new, target_after) -> dict:
    """The round ends' document's entry of a round end's one more reading that joined the bar."""
    summary = end.summary
    return {
        **end.pend,
        "verdict": READING,
        "ab": {
            k: summary.get(k)
            for k in (_METRIC, _CURRENT_MEAN, _ROUNDS, _NODE, _SECONDARY_METRIC, _CURRENT_SECONDARY_MEAN, _OUT)
        },
        "bar_before": old,
        "bar_after": new,
        "target_after": target_after,
        "closed_ts": time.time(),
        **({"untold": summary["untold"]} if summary.get("untold") else {}),
    }


def _apply_reading(end: _End) -> str:
    """Book a round end's one more reading of the kept tree: the bar becomes the mean of that tree's readings. The
    baseline, the target and the chained scale stay: nothing was compared with the base.

    A full A/B whose base arm was not the campaign's base (arbor/ab.py ``untold``) is booked this way too. When
    a reached target asked for that round end, the next target is set from the new bar, as a confirmed A/B sets
    it: left where it was, the same target would ask for a round end again at once."""
    from arbor.measure import rebaseline

    state, doc, pend, summary = end.state, end.doc, end.pend, end.summary
    n, metric = pend["end"], summary.get("metric")
    reading, reading_sec = summary["current_mean"], summary.get("current_secondary_mean")
    old, old_sec = state.best_metric, getattr(state, _BEST_SECONDARY_ATTR, None)
    new, new_sec = _mean(old, reading), (_mean(old_sec, reading_sec) if reading_sec is not None else None)
    state.best_metric = new
    if new_sec is not None and hasattr(state, _BEST_SECONDARY_ATTR):
        state.best_secondary = new_sec
    scale, scale_sec = rebaseline.current(state.lessons)
    target_after = _target_after(end, new, new_sec)
    off_pct = (100.0 * (reading - old) / abs(old)) if isinstance(old, (int, float)) and old else None
    said = (
        f"round end {n} ({pend['trigger']}): the kept tree read {reading} once more on {summary.get('node')}"
        + (f" ({off_pct:+.2f}% from the bar it was booked at)" if off_pct is not None else "")
        + f". The bar is now the mean of its readings, {new} (was {old}); the baseline and the scale stay: "
        "nothing was compared with the base."
        + (
            f" The base arm's editable packages were not the campaign's base ({', '.join(summary['untold'])}), "
            "so the A/B could not tell."
            if summary.get("untold")
            else ""
        )
        + (
            f" Next target {target_after.get(metric)}."
            if pend.get("trigger") == _TARGET and target_after
            else " The target stays."
        )
    )
    state.lessons.append(
        _reading_lesson(end, _Standing(old, old_sec, scale, scale_sec), (new, new_sec), target_after, said)
    )
    doc["ends"].append(_reading_record(end, old, new, target_after))
    doc["pending"] = None
    save(end.root, doc)
    log(f"end {n}: the kept tree read {reading} once more; bar {old} -> {new}")
    return _NEXT


def stop(state, root, reason: str) -> str:
    """Stop the campaign for the operator: STOP, and ROUND_STOP.md with the evidence."""
    root = Path(root)
    doc = load(root)
    doc["stop"] = {"reason": reason, "iteration": state.iteration, "ts": time.time()}
    save(root, doc)
    ends = (
        "\n".join(
            f"| {e['end']} | {e['trigger']} | {e.get('verdict')} | "
            f"{(e.get('ab') or {}).get('gain')} | {e.get('bar_after')} |"
            for e in doc["ends"]
        )
        or "| – | | | | |"
    )
    tries = "\n".join(f"- {json.dumps(a)}" for a in (doc.get("pending") or {}).get("attempts", [])) or "- none"
    (root / STOP_FILE).write_text(
        f"# The round end stopped the campaign\n\n**Why:** {reason}.\n\n"
        f"Stopped after iteration {state.iteration}.\n\n## Earlier round ends\n\n"
        f"| End | Trigger | Verdict | Gain | Bar after |\n|---|---|---|---|---|\n{ends}\n\n"
        f"## This end's A/B attempts\n\n{tries}\n\n"
        f"## To resume\n\nReview the round's KEEPs against the A/B evidence (each attempt's directory "
        f"holds results.jsonl and summary.md). Then remove `STOP` and, in a rolling chain, "
        f"`chain/CHAIN_STOP`, and launch again: the pending round end runs its A/B again first, unless "
        f"you clear `pending` in {FILE}.\n"
    )
    (root / "STOP").write_text(f"{STOP_PREFIX} {reason}\n")
    n = (doc.get("pending") or {}).get("end", 0)
    _annotate(state, n, "stop", reason)
    print(f"[arbor] round: STOP -- {reason} (see {root / STOP_FILE})", file=sys.stderr, flush=True)
    return "stop"
