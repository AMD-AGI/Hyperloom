# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""What a campaign does before its first iteration, read from its pack and config: the plan a person approves.

A new session stops at the review gate before anything runs (arbor/cli/review.py). The gate showed what the campaign is:
its goal, its bar, its rules, its skills. It did not show what happens next: which steps gather what, which of them
serve the model and profile it on the GPUs, what each writes, and how long each may take. That is the plan.

It is computed, not written by an agent: nothing runs before the approval. Every line comes from something already
declared:

- **the steps:** the pack's run skills in the chapters before the first iteration (``chapters.turn_runs``), each with
  what its own metadata declares: its chapter, the files it writes (``produces``) and whether it needs a GPU
  (``gpu``);
- **what is served and profiled:** the config's model, framework and cards, the profiler skill when it is loaded,
  and whether the map waits for a profile (arbor/profile_gate.py);
- **the bounds:** the campaign's time and each turn's cap (arbor/component.py);
- **what is not known:** what the plan cannot say before it runs, said plainly.

``of`` returns it as data, which ``arbor check`` carries as ``plan`` (``arbor.host`` 2.36), so a host that reviews
the campaign on a page of its own can show it; ``text`` renders it for REVIEW.md.
"""

from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

#: Seconds in a minute.
_MINUTE_S = 60
#: What the plan shows for nothing: no form of skills, no skill.
_NONE = "none"

#: What a plan says (``of``'s keys).
FIELDS: dict[str, str] = {
    "form": "how the pack states its skills: `lifecycle` (chapters with their own turns), `skills` (one list for every "
    "turn's agent), or `none`",
    "steps": "the turns before the first iteration, in order: each one's `chapter` and what the chapter is for "
    "(`says`), the `skill` it runs, the files it `writes` and which of them are `there` already, whether it "
    "needs a `gpu`, and the skills its agent may `use`",
    "serves": "what a step on the GPUs serves: `model`, `framework`, `tp`, `gpu_ids`, `server_flags`",
    "profile": "how the profile is taken: whether the profiler skill is `loaded`, whether the map `waits` for a "
    "profile of what is served, why not when it does not (`reason`), how many passes it waits "
    "(`wait_passes`), and whether a host's profile stands for the first map (`host_profile`)",
    "dossier": "where the dossier is (`path`), whether one is there already (`exists`), and what happens to it "
    "(`state`: `written` by this run, `read` from an earlier one, or `none`)",
    "map": "whether the campaign maps (`rounds`), where its map comes from (`source`), and how long the map is "
    "(`length`)",
    "bounds": "the limits: the `mode`, how the campaign is run (`runs_under`: `launcher`, `process` or `host`, as "
    "`queries.check.fields.runs_under` says; in a check, how `python3 -m arbor run` would run the config; "
    "in a run's own plan, how it is run), the campaign's time (`budget_minutes`, or a host's `deadline`; "
    "`spent_s`: the seconds a standalone session has already spent of its budget, null for a new "
    "session and for one a host has always run; `changing_from`: the mode the session was last run "
    "in when this start would take it over from the other one, else null; "
    "`no_deadline` is true for a host's run that says it has none, and `deadline` is then null), each turn's cap "
    "in minutes (`turn_minutes`), the declared length of one bench (`bench_minutes`), and the time each "
    "round end's A/B takes when it is Arbor's own (`round_ab_minutes`, at a reached target; null without one), "
    "the time one more reading of the kept tree takes at a closed map (`round_reading_minutes`; null when "
    "that round end runs the A/B, or nothing), and the measured `bar` "
    "the campaign asks for (its `screens`, `factor` and `min_pct`, and what the session `measured`; there, "
    "`guards_under` names each band guard whose `band_pct` is under the screens' spread on its metric, "
    "absent when none is; null when the bar is the pack's), and the `kernel_lane` (null unless the policy's `kernel_lane` is "
    "`turns`; `asked_by`: the `config` or the `pack`; a pack's lane that does not apply to this run, "
    "under a host or with a master that deals its map, reads `mode: off` with `why`; else "
    "up to `iterations` go to a planned rewrite after every `every` on increments, each judged "
    "by its plan's stage gates; `iterations` is the limit of a stretch on a rewrite that has not passed "
    "S3, and `past_s3` says what holds once a design of it has: `until_judged`, the stretch runs until "
    "the rewrite's items are judged; `forge`: `off`, or `auto` when a forge does the lane's S2 and S3, "
    "and then `group` (how many rewrites take those stages together), `wave_minutes` (the forge's "
    "bound) and `forge_iteration_minutes` (the estimate of an iteration that carries a forge, for this "
    "config and what the session has measured: the forge's bound plus one ordinary iteration until a "
    "forged one is measured); `ready`: the staged work on the session's map now, `plans`, their open "
    "`items`, and the `wanted` two stretches' worth, null before the session has a map; `started`: what "
    "holds for a rewrite the lane has started, `at_once` with a forge (its rounds and its stretch past "
    "the forge's stages do not wait `every` iterations while its items close; two turns in a row that "
    "close none and it is paced again) and `paced` without one, as for a rewrite whose stage went back "
    "to the agent); and, for a run "
    "whose master deals its map to workers in slots (`--split workers`), `workers`: the `slots` (each "
    "`name` and `gpu_ids`, as `arbor.slots_plan/3` names them), the order `size`, the integration's "
    "reserve (`reserve_s`, `reserve_from`, `ab_s`, `ab_from`, as `dealing.reserve` says), the round's "
    "floor (`floor_s`: the least time left with which a round starts, the reserve and, once this "
    "session's workers have measured an iteration, one such iteration; `iteration_s` is that "
    "iteration's estimate and `iteration_from` says whether it is `measured` or the `default` guess, "
    "which the floor leaves out), and `worker_s`, the time in seconds a worker gets in a round that "
    "starts now: the campaign's time left less the reserve, 0 when the time left is under `floor_s` "
    "(no round starts), null with no deadline. A "
    "launcher that hands over to a next job gives a worker less: the job's hand-off time less the "
    "reserve. `workers` is absent for any other split, and null for a `workers` block that does not "
    "plan. The kernel lane is said once, in `kernel_lane`: with a dealing master a pack's lane reads "
    "`mode: off` there",
    "ends_at_map": "true when a host asked the run to end once the map is set",
    "skills": "the skills the pack loads, by name",
    "lacks": "what a serving campaign goes without, one line each; empty when nothing is missing",
    "unknown": "what the plan cannot say before it runs, one line each",
}

#: What cannot be said before a campaign has run.
UNKNOWN = (
    "how long each step takes: only its cap is known",
    "how many tokens the agents spend: Arbor does not estimate them before a run",
    "which directions the map will hold: they come from the dossier and its profile",
)


def _steps(campaign, arbor_root, session_dir) -> list[dict]:
    from arbor import chapters, lifecycle, skillcheck

    try:
        declared = lifecycle.declared(campaign, arbor_root)
    except Exception:  # a pack whose skills do not resolve is the start's to refuse, not the plan's
        log.debug("the pack's declared skills were not read for the plan", exc_info=True)
        declared = None
    if declared is None:
        return []
    found = skillcheck.find(Path(arbor_root))
    values = chapters.places(campaign, session_dir, arbor_root)
    says = dict(lifecycle.CHAPTERS)
    steps = []
    for run in chapters.turn_runs(campaign, lifecycle.MAP, arbor_root):
        meta = found[run.skill].arbor if run.skill in found else {}
        files = [chapters.resolve(pattern, values) for pattern in run.produces]
        steps.append(
            {
                "chapter": run.chapter,
                "says": says.get(run.chapter, ""),
                "skill": run.skill,
                "writes": [str(f) for f in files],
                "there": [str(f) for f in files if f.exists()],
                "gpu": bool(meta.get("gpu")),
                "use": list(declared.uses(run.chapter)),
            }
        )
    return steps


def _minutes(seconds) -> float | None:
    return None if seconds is None else round(seconds / _MINUTE_S, 1)


def _bounds(campaign) -> dict:
    from arbor import component

    config = campaign.config
    measurement = (campaign.pack.objective or {}).get("measurement") or {}
    hosted = component.is_component(campaign)
    block = component.block(config) if hosted else {}
    bench = measurement.get("bench_minutes")
    floor = bench + component.DECLARED_MARGIN_MIN if isinstance(bench, (int, float)) and bench > 0 else None
    turns = {}
    for phase in ("agent", "server", "bench", "critic"):
        try:
            turns[phase] = _minutes(
                component.turn_seconds(config, phase, floor_minutes=floor if phase == "bench" else None)
            )
        except Exception:  # a bound that cannot be read is not shown; the start reports the config
            log.debug("a turn's bound was not read for the plan", exc_info=True)
            turns[phase] = None
    from arbor.launcher import rounds
    from arbor.measure import noise

    return {
        "mode": campaign.mode,
        "bar": noise.describe(campaign),
        "round_ab_minutes": (round(rounds.ab_minutes(campaign, "target"), 1) if rounds.is_builtin(campaign) else None),
        "round_reading_minutes": (
            round(rounds.ab_minutes(campaign, "map"), 1) if rounds.form(campaign, "map") == rounds.READING else None
        ),
        "budget_minutes": None if hosted else config.get("time_budget_minutes"),
        "deadline": (None if component.no_deadline(config) else block.get("deadline")) if hosted else None,
        "no_deadline": bool(hosted and component.no_deadline(config)),
        "turn_minutes": turns,
        "bench_minutes": bench,
    }


def _lane(campaign, session_dir, deals: bool | None = None) -> dict | None:
    """The kernel lane, when the campaign's policy turns it on (arbor/stretch/ ``plan``). ``deals``: whether the
    run's master deals its map to workers (``--split workers``), where a pack's lane does not run."""
    from arbor import stretch

    try:
        return stretch.plan(campaign, session_dir, deals)
    except Exception:  # a map that does not read is the start's to report, not the plan's
        log.debug("the session's map was not read for the plan's lane", exc_info=True)
        return stretch.plan(campaign, None, deals)


def time_left_s(campaign, session_dir) -> float | None:
    """The campaign's time still to run, in seconds, as a plan can know it before a start: a time budget less what
    the session has spent of it, or a host's deadline from now; None for a campaign with no deadline.

    A host's run that has started counts from its first start, which the session records with the deadline that
    follows from it (``component.json``; a deadline its host moved is there too). The block's seconds alone are the
    whole time only for a session that has not started."""
    import time

    from arbor import component

    config = campaign.config
    spent = (component.spent_s(session_dir) if session_dir else None) or 0.0
    if not component.is_component(campaign):
        budget = config.get("time_budget_minutes")
        return 60.0 * budget - spent if _number(budget) and budget > 0 else None
    if component.no_deadline(config):
        return None
    block, now = component.block(config), time.time()
    started = (component._read_json(Path(session_dir) / component.STATE_FILE) or {}) if session_dir else {}
    if _number(started.get("deadline_epoch")):
        return started["deadline_epoch"] - now
    try:
        if block.get("deadline") is not None:
            return component.parse_deadline(block["deadline"]) - now
    except (ValueError, TypeError):
        return None
    if not _number(block.get("seconds")):
        return None
    if _number(started.get("first_start")):
        return started["first_start"] + float(block["seconds"]) - now
    return float(block["seconds"]) - spent


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def workers(campaign, session_dir) -> dict | None:
    """The workers of a run whose master deals its map (``bounds.workers``, with ``--split workers``): the slots in
    ``arbor.slots_plan/3``'s names, the order size, the integration's reserve as ``slots.reserve`` gives it, and a
    worker's time in a round that starts now, the campaign's less the reserve, with the round's floor
    (``slots.round_floor``: ``iteration_s``, ``iteration_from``, ``floor_s``). None for a config whose ``workers``
    block does not plan: the start refuses it, and the check says why."""
    from arbor import slots

    config = campaign.config
    if not slots.enabled(config):
        return None
    try:
        pool = slots.plan(config)
    except (ValueError, TypeError):
        return None
    kept = slots.round_floor(config, campaign, session_dir)
    left = time_left_s(campaign, session_dir)
    # Under the floor no round starts, and a worker gets nothing: the reserve alone left it a time it never had.
    worker_s = None if left is None else 0.0 if left < kept["floor_s"] else round(left - kept["reserve_s"], 1)
    return {
        "slots": [{"name": s.name, "gpu_ids": list(s.gpu_ids)} for s in pool],
        "size": slots.size(config),
        **kept,
        "worker_s": worker_s,
    }


def _runs_under(campaign) -> str:
    """How this campaign is run, when nobody says (a run's own plan): a host's run is its host's, and the host may
    be Arbor's launcher; else it is the command's own."""
    from arbor import component
    from arbor.launcher import prepare

    if not component.is_component(campaign):
        return prepare.PROCESS
    return prepare.LAUNCHER if component.block(campaign.config).get("host") == component.LAUNCHER_HOST else prepare.HOST


@dataclass(frozen=True)
class How:
    """What a caller knows of the run beyond the config: the review gate as the command sets it; ``runs_under``, how
    ``arbor run`` would run the config (``arbor check`` knows, of a config that is not running yet); ``deals``, the
    run's master deals its map to workers in slots (``--split workers``): the limits gain ``workers``, and a pack's
    kernel lane reads off."""

    review_gate: bool | None = None
    runs_under: str | None = None
    deals: bool = False


def of(campaign, arbor_root, session_dir, how: How | None = None) -> dict:
    """The plan of ``campaign`` before its first iteration (``FIELDS``). ``how``: what the caller knows of the run
    (``How``); a run's own plan gives none."""
    from arbor import component, directions, profile_gate
    from arbor.lifecycle import makeup

    review_gate, runs_under, deals = dataclasses.astuple(how or How())
    config = campaign.config
    made = makeup.of(campaign, arbor_root, review_gate)
    hosted = component.is_component(campaign)
    block = component.block(config) if hosted else {}
    asked, reason = profile_gate._setting(campaign)
    policy = {**(campaign.pack.policy or {}), **(config.get("policy") or {})}
    from arbor.state import Policy

    wait = policy.get("map_profile_wait_iters", Policy().map_profile_wait_iters)
    return {
        "form": made["skills"]["form"] or _NONE,
        "steps": _steps(campaign, arbor_root, session_dir),
        "serves": {key: config.get(key) for key in ("model_path", "framework", "tp", "gpu_ids", "server_flags")},
        "profile": {
            "loaded": made["profiler"]["loaded"],
            "chapters": made["profiler"]["chapters"],
            "waits": profile_gate.required(campaign),
            "reason": reason if asked is False else "",
            "wait_passes": wait,
            "host_profile": bool(block.get("profile")),
        },
        "dossier": {key: made["dossier"][key] for key in ("path", "exists", "state", "written_by", "read_by")},
        "map": {**made["map"], "length": directions.length(campaign)},
        "bounds": {
            **_bounds(campaign),
            "runs_under": runs_under or _runs_under(campaign),
            "kernel_lane": _lane(campaign, session_dir, True if deals else None),
            **({"workers": workers(campaign, session_dir)} if deals else {}),
            "spent_s": component.spent_s(session_dir) if session_dir else None,
            "changing_from": component.changing_from(config, session_dir),
        },
        "ends_at_map": bool(hosted and component.stops_at_map(config)),
        "skills": made["skills"]["loaded"],
        "lacks": made["lacks"],
        "unknown": list(UNKNOWN),
    }


# ── for a person ─────────────────────────────────────────────────────────────────────────────────────────────────────


def _cap(minutes) -> str:
    return "no cap" if minutes is None else f"{minutes:g} min"


def _short(path: str, roots: list[str]) -> str:
    """``path`` under the first of ``roots`` it is in, so a table stays readable."""
    for root in roots:
        if root and path.startswith(root.rstrip("/\\") + "/"):
            return path[len(root.rstrip("/\\")) + 1 :]
    return path


def _steps_text(plan: dict, arbor_root) -> list[str]:
    steps = plan["steps"]
    if steps:
        lines = [
            (
                "After the approval the master runs these turns, in this order. Each is an agent's turn of its own, "
                "given a brief that names the files it must write."
            ),
            "",
            "| # | Chapter | What it is for | Skill | It writes | On the GPUs |",
            "|---|---|---|---|---|---|",
        ]
        for n, step in enumerate(steps, 1):
            roots = [plan["dossier"]["path"], str(arbor_root)]
            written = ", ".join(f"`{_short(f, roots)}`" for f in step["writes"]) or "nothing it declares"
            there = f" ({len(step['there'])} of {len(step['writes'])} there already)" if step["there"] else ""
            lines.append(
                f"| {n} | `{step['chapter']}` | {step['says']} | `{step['skill']}` | {written}{there} | "
                f"{'**yes**' if step['gpu'] else 'no'} |"
            )
        use = sorted({name for step in steps for name in step["use"]})
        if use:
            lines += ["", f"The agents of these turns may also use: {', '.join(f'`{n}`' for n in use)}."]
        return lines
    if plan["form"] == "skills":
        dossier = plan["dossier"]
        lines = [
            "This pack has no turns of its own before the first iteration: its agent gets the same skills in "
            f"every turn ({', '.join(f'`{n}`' for n in plan['skills']) or _NONE})."
        ]
        if dossier["written_by"]:
            lines.append(
                f"- **The dossier** is the first iteration's work: with `{dossier['written_by'][0]}` the "
                "agent looks one up and writes it when it is missing, which serves the model and profiles "
                "it on the GPUs."
            )
        return lines
    return [
        "This pack loads no skill, so nothing happens before the first iteration: no dossier is written, "
        "nothing is profiled, and the agent starts on the program below."
    ]


def _served_text(plan: dict, parts: tuple) -> list[str]:
    """What is served and profiled before the first iteration, whether the map waits for a profile, and the
    dossier. ``parts``: the plan's ``serves``, ``profile`` and ``dossier``."""
    serves, profile, dossier = parts
    on_gpu = [step for step in plan["steps"] if step["gpu"]]
    lines = ["", "**What is served and profiled**"]
    if on_gpu or plan["form"] == "skills":
        cards = serves.get("gpu_ids")
        lines.append(
            "- **Served:** "
            + "; ".join(
                part
                for part in (
                    f"model `{serves['model_path']}`" if serves.get("model_path") else "",
                    f"framework `{serves['framework']}`" if serves.get("framework") else "",
                    f"TP {serves['tp']}" if serves.get("tp") is not None else "",
                    f"GPUs {cards}" if cards not in (None, "") else "the GPUs the launch gives it",
                )
                if part
            )
            + '. The launch is under "What it runs".'
        )
    else:
        lines.append("- **Served:** nothing before the first iteration.")
    from arbor import lifecycle

    where = [c for c in lifecycle.CHAPTER_NAMES if c in profile["chapters"]]
    lines.append(
        "- **Profiled with:** "
        + (
            "the `profiler` skill"
            + (f", which the agents of {', '.join(f'`{c}`' for c in where)} may use" if where else "")
            if profile["loaded"]
            else "no profiler skill is loaded: a profile is taken however the agent chooses, or not at all"
        )
        + "."
    )
    if profile["waits"]:
        lines.append(
            "- **The map waits for it:** a map is set only after a profile of what is served"
            + (" (the host's profile stands for the first map's)" if profile["host_profile"] else "")
            + f". A map that has waited {profile['wait_passes']} passes without one stops the run."
        )
    else:
        lines.append(
            f"- **The map does not wait for a profile:** {profile['reason'] or 'the pack or config opts out'}."
        )
    lines.append(
        f"- **The dossier:** `{dossier['path']}`"
        + (", which exists already" if dossier["exists"] else ", not there yet")
        + {
            "written": "; this run writes it",
            "read": "; this run reads it and does not write it",
            "none": "; no skill writes or reads one",
        }[dossier["state"]]
        + "."
    )
    return lines


def _run_text(bounds: dict) -> list[str]:
    """How the campaign is run: under Arbor's launcher, by the command itself, or as its host's run."""
    dealt = bool(bounds.get("workers"))
    how = {
        "launcher": "under Arbor's launcher, which `python3 -m arbor run` starts: "
        + (
            "the master, which deals its map; a worker in each slot, started by the launcher; then "
            "the master again, which takes the round in and integrates it"
            if dealt
            else "the master, then each worker"
        )
        + ", each a command of its own, as a host's run in which the campaign owns its KEEPs. "
        "`python3 -m arbor launch --config <this config>"
        + (" --split workers" if dealt else "")
        + " --check` checks a start as the launcher makes it",
        "process": "by the command itself, with no launcher: one process that switches between the two sides, "
        "or with `--split` a process for each",
        "host": "as its host's run: the host starts each command and owns the clock",
    }.get(bounds.get("runs_under"))
    return [f"- **How it is run:** {how}."] if how else []


def _time_text(bounds: dict) -> list[str]:
    """The campaign's time: a host's deadline, or that it has none; else the config's budget. And a session that
    changes hands."""
    lines: list[str] = []
    if bounds["mode"] == "component":
        if bounds.get("changing_from"):
            lines.append(
                f"- **The session changes hands:** it was last run in {bounds['changing_from']} mode. "
                "The campaign owns its KEEPs before and after; its map, its kept tree and a pending "
                "round end carry over."
                + (
                    f" It has spent {bounds['spent_s'] / _MINUTE_S:.0f} minutes of its time budget."
                    if isinstance(bounds.get("spent_s"), (int, float))
                    else ""
                )
            )
        if bounds.get("no_deadline"):
            lines.append(
                "- **The campaign's time:** none. The host gives this run no deadline, so it ends only "
                "at a STOP, a pause, the iteration limit, a job's hand-off time or a map that stops; "
                "and, where the campaign owns its KEEPs, at a reached target or a round end that "
                "stops. A phase with no cap (`phase_minutes` -1) is then bounded by nothing."
            )
        else:
            lines.append(
                "- **The campaign's time:** the host's deadline"
                + (f" (`{bounds['deadline']}`)" if bounds["deadline"] else "")
                + "."
            )
    else:
        lines.append(
            "- **The campaign's time:** "
            + (
                f"{bounds['budget_minutes']} minutes (`time_budget_minutes`)"
                if bounds["budget_minutes"]
                else "no budget set: it runs until `--max-iters`, a STOP file or its target"
            )
            + "."
        )
    return lines


def _bar_text(bar: dict) -> list[str]:
    """A bar that is measured on this node, and each guard that is under its own noise."""
    got = bar["measured"]
    lines = [
        f"- **The bar is measured on this node**, not the pack's fixed one: the root baseline is "
        f"measured {bar['screens']} times, each on a server of its own, before the first iteration. "
        f"The bar is {bar['factor']:g} times their spread, never under {bar['min_pct']:g} %, so it "
        "goes up on a noisy node. "
        + (
            f"Measured: a spread of {got['spread_pct']:g} %, a bar of {got['bar_pct']:g} %."
            if got
            else "That is " + str(bar["screens"] - 1) + " more benches than one baseline."
        )
    ]
    for metric, g in ((got or {}).get("guards_under") or {}).items():
        lines.append(
            f"  - **A guard under its own noise:** `{metric}` holds a change within {g['band_pct']:g} %, "
            f"and the root's screens differ by {g['spread_pct']:g} % on it, so a change that does "
            "nothing can break it by chance."
        )
    return lines


def _round_text(bounds: dict) -> list[str]:
    """What a round's end takes of the GPUs: one more reading of the kept tree, and the same-node A/B."""
    lines: list[str] = []
    if bounds.get("round_reading_minutes"):
        lines.append(
            f"- **A round that closes every direction ends with one more reading of the kept tree:** "
            f"about {bounds['round_reading_minutes']:g} minutes of the GPUs. The bar becomes the mean "
            "of that tree's readings, where a KEEP's single reading reads high."
        )
    lines.append(
        "- **A reached target ends the round with a same-node A/B** of the campaign's first tree "
        "against its current one"
        + ("" if bounds.get("round_reading_minutes") else ", and so does a map with every direction closed")
        + f": about {bounds['round_ab_minutes']:g} minutes of the GPUs. Its mean becomes the bar. "
        '`"round_ab": false` in the config turns both off; the bar is then the best single reading.'
    )
    return lines


def _limits_text(bounds: dict) -> list[str]:
    """The limits: how the campaign is run, its time, a turn's and a bench's, the bar, and a round's end."""
    lines = ["", "**The limits**"]
    lines += _run_text(bounds)
    lines += _time_text(bounds)
    turns = bounds["turn_minutes"]
    lines.append(
        f"- **One turn at most:** an agent's {_cap(turns['agent'])}, a server's start {_cap(turns['server'])}, "
        f"a bench {_cap(turns['bench'])}, the critic's {_cap(turns['critic'])}. A cap is a backstop "
        "against a hang, not an estimate."
    )
    if bounds["bench_minutes"]:
        lines.append(f"- **One bench runs** {bounds['bench_minutes']:g} minutes, as the pack declares.")
    if bounds.get("bar"):
        lines += _bar_text(bounds["bar"])
    if bounds.get("round_ab_minutes"):
        lines += _round_text(bounds)
    return lines


def _workers_text(dealt: dict | None) -> list[str]:
    """The workers a dealing master has at once, what it keeps of the campaign's time for them, and a worker's."""
    if not dealt:
        return []
    ab, reserve = dealt["ab_s"] / _MINUTE_S, dealt["reserve_s"] / _MINUTE_S
    made = (
        "`workers.reserve_minutes` in the config"
        if dealt["reserve_from"] == "config"
        else f"one A/B of {ab:g} minutes for each slot"
        + (", a default that nothing of this campaign states" if dealt["ab_from"] == "default" else "")
    )
    return [
        f"- **{len(dealt['slots'])} workers at once,** one in each slot ("
        + "; ".join(f"{s['name']} on cards {','.join(map(str, s['gpu_ids']))}" for s in dealt["slots"])
        + f"), up to {dealt['size']} directions an order. The master keeps {reserve:g} minutes before "
        f"the campaign's end to measure what they kept ({made}), and "
        + (
            "a worker is bounded by its order alone: the campaign has no deadline."
            if dealt["worker_s"] is None
            else f"a worker has {dealt['worker_s'] / _MINUTE_S:.0f} minutes."
            if dealt["worker_s"] or dealt.get("iteration_from") != "measured"
            else f"no round starts now: less is left than the {dealt['floor_s'] / _MINUTE_S:.0f} minutes a round "
            f"starts with, the reserve and one worker iteration of "
            f"{dealt['iteration_s'] / _MINUTE_S:.0f} minutes, as this session's workers measured."
        )
    ]


def _lane_text(lane: dict | None) -> list[str]:
    """The kernel lane: that it is off, and why; or what it runs and what the map holds for it now."""
    if lane and lane.get("mode") == "off":
        return [f"- **No kernel lane in this run:** {lane.get('why')}."]
    if not lane:
        return []
    ready = lane.get("ready")
    return [
        f"- **A kernel lane runs** (the {lane.get('asked_by', 'policy')} asks for it): after every "
        f"{lane['every']} iterations on increments, up to "
        f"{lane['iterations']} go to a planned rewrite, judged by its plan's own stages and not by the "
        "campaign's bar. "
        + (
            "Past S3 a stretch runs until the rewrite's items are judged. "
            if lane.get("past_s3") == "until_judged"
            else ""
        )
        + (
            "With the forge, a rewrite the lane has started does not wait those iterations while its "
            "items close: its rounds follow at once, and the increments, the round end and the map's "
            "update wait meanwhile. Two of its turns in a row that close no item, and it is paced "
            "again. "
            if lane.get("started") == "at_once"
            else ""
        )
        + (
            "The map is not set yet, so what the lane will have is not known."
            if ready is None
            else f"On the map now: {ready['plans']} planned rewrite(s) ready, {ready['items']} staged item(s) "
            f"not yet judged; two stretches want {ready['wanted']}."
            + (
                " The lane will run dry: the map's next update should plan more."
                if ready["items"] < ready["wanted"]
                else ""
            )
        )
    ]


def _then_text(plan: dict) -> list[str]:
    """What follows the plan: the map and the iterations that work it, and what the campaign goes without."""
    lines = ["", "**Then**"]
    if plan["ends_at_map"]:
        lines.append("- The run ends once the map is set: the host asked for the map only.")
    elif plan["map"]["source"] == "none":
        lines.append("- No map is written: the iterations follow the program below, with no ranked directions.")
    else:
        source = {
            "seeded": "The session already holds a map, and works that one",
            "written": "The map is set from the dossier's directions",
        }[plan["map"]["source"]]
        lines.append(
            f"- {source} (`directions.json`; length `{plan['map']['length']}`). The iterations then work "
            "its directions, one change each: an agent's turn, the server, the bench, the correctness "
            "check, the critic, then the gate's verdict."
        )
    if plan["lacks"]:
        lines += ["", "**What this campaign goes without**"] + [f"- {line}" for line in plan["lacks"]]
    return lines


def text(plan: dict, arbor_root="") -> str:
    """``plan`` as the section of REVIEW.md a person reads before approving: its parts in their order, each a
    function of its own that words what the plan holds."""
    parts, bounds = (plan["serves"], plan["profile"], plan["dossier"]), plan["bounds"]
    lines = [
        "## The plan: what happens before the first iteration",
        "",
        "Nothing below has run. It is what this pack and config make Arbor do once you approve.",
        "",
    ]
    lines += _steps_text(plan, arbor_root)
    lines += _served_text(plan, parts)
    lines += _limits_text(bounds)
    lines += _workers_text(bounds.get("workers"))
    lines += _lane_text(bounds.get("kernel_lane"))
    lines += ["", "**Not known before it runs**"] + [f"- {line}" for line in plan["unknown"]]
    lines += _then_text(plan)
    return "\n".join(lines) + "\n"
