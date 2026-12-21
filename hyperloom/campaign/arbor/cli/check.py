# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""``python3 -m arbor check --config C`` (``arbor.host`` 2.7): what a start of C would meet, without starting it, and
what the campaign is made of (``makeup``, 2.21), and what it does before its first iteration (``plan``, 2.36).

It runs the start's own checks (arbor/master/ ``start_refusals``), the skill conflicts and the review gate's, and
writes nothing in the session: a start that is refused clears the exit record of the run before it, a check never does.
It judges the config that ``arbor run`` would run: a campaign's own config that the launcher runs (``runs_under``
``launcher``) is judged as the launcher starts it, a host's config with the launcher as its host, so the check and
the command give one answer.
One JSON object (``arbor.check/1``, ``FIELDS``) on stdout, each refusal on stderr too; exit 0 when nothing refuses the
start, 2 otherwise. A host runs it before it leases cards, instead of copying Arbor's refusals into its own code.

It takes the flags of ``arbor run`` that change what a start meets (``TAKES``, from ``arbor.host`` 2.10), so a host
checks with the flags it launches with: the review gate's, the objective's, the skill conflicts' and a pack's results.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

_MINUTE_S = 60

SCHEMA = "arbor.check/1"
#: What a check says (the contract's ``queries.check``).
FIELDS: dict[str, str] = {
    "ok": "true when nothing refuses the start (exit 0)",
    "refused": "what refuses the start (exit 2), each as a start would write it in refused.json. Where `runs_under` "
               "is `launcher` (@since(check-as-launched)) it is what refuses the start the launcher makes: the same "
               "campaign as a host's config, with the launcher as its host and the config's own `component` block "
               "kept. So `python3 -m arbor check` and `python3 -m arbor run` give one answer for one config: what "
               "the launcher's start refuses is refused here (a config with no time budget, a policy that runs in "
               "one process only, a `component` block a host's config may not hold), and what only a run in one "
               "process refuses is not",
    "warnings": "what a start would say, and go on",
    "waits": "what a start would wait for before anything runs: `review` (a new session's review gate), `conflicts` "
             "(skill conflicts a person decides)",
    "held_by": "the driver that holds the session now (`host pid driver`), or null: a start waits a minute for it to "
               "end, then exits 73",
    "config": "the config, resolved", "session": "its session directory", "mode": "standalone or component",
    "runs_under": "how `python3 -m arbor run` would run this config, by the config and the environment: `launcher` "
                  "(Arbor's default launcher, which `arbor run` starts on a campaign's own config, in the default "
                  "split and with `--split workers`; `python3 -m arbor launch --config C --check`, with the split, "
                  "checks the start as the launcher makes it), `process` (the command itself, with no launcher: "
                  "`ARBOR_STANDALONE=1`, `ARBOR_ROLL=1`, `--split processes`; and with `--exit-at-handover`, which "
                  "a check does not take), or `host` (a config in component mode); null when the config does not "
                  "read",
    "makeup": "what the campaign is made of (arbor/lifecycle/makeup.py, the contract's `queries.check.makeup`): the pack, its "
              "skills and where each takes part, the dossier, the map, the profiler, the knowledge skills, the gates, "
              "and what a serving campaign `lacks`; null when the config does not load",
    "plan": "what the campaign does before its first iteration (arbor/cli/plan.py, the contract's `queries.check.plan`): "
            "the turns in order with what each writes and whether it needs a GPU, what is served and profiled, the "
            "limits, and what cannot be known yet; what a new session's REVIEW.md shows a person. Null when the "
            "config does not load, or the plan cannot be computed",
}
#: The flags of ``arbor run`` a check takes, as a start reads them (the contract's ``queries.check.takes``).
TAKES: dict[str, str] = {
    "--allow-pack-results": "a pack's results/ directory is kept, not refused",
    "--review-gate": "a new session waits for a person's review (the default)",
    "--no-review-gate": "a new session starts without the review",
    "--opt-objective": "TEXT: the metric to optimize in place of the pack's",
    "--skill-conflicts": "pause or merge: what a start does with two skills that write the same thing",
    "--split": "loop, processes or workers: how the run is split (also `ARBOR_SPLIT`). With `workers` the master "
               "deals its map to workers in slots: the plan's limits gain `workers`, a config whose `workers` "
               "block is missing or does not plan is refused, and a campaign whose time is under the "
               "integration's reserve is warned about",
}


@dataclass(frozen=True)
class Flags:
    """The flags of ``arbor run`` that change what a start meets (``TAKES``), as a start reads them:
    ``allow_results`` as ``--allow-pack-results``; ``review_gate`` as ``--review-gate`` (True) or
    ``--no-review-gate`` (False) say it; ``skill_conflicts`` and ``opt_objective`` as ``--skill-conflicts`` and
    ``--opt-objective`` do; ``split`` as ``--split`` does (``ARBOR_SPLIT`` when None)."""

    allow_results: bool = False
    review_gate: bool | None = None
    skill_conflicts: str | None = None
    opt_objective: str | None = None
    split: str | None = None


def check(config_path, flags: Flags | None = None) -> dict:
    """What a start of ``config_path`` would meet (``FIELDS``), with the start's ``flags``."""
    import os

    import yaml

    from arbor import checkpoints, component, objective
    from arbor.lifecycle import makeup
    from arbor.cli.iterate import _find_arbor_root
    from arbor.launcher import prepare as launcher_prepare
    from arbor.pack import load_campaign

    flags = flags or Flags()
    if flags.opt_objective:
        import arbor
        arbor.set_by_this_run(objective.ENV, flags.opt_objective)     # as `arbor run --opt-objective` sets it
    config_path = str(Path(config_path).resolve())
    out = _blank(config_path)
    split = str(flags.split or os.environ.get(launcher_prepare.SPLIT_ENV) or "loop").strip()
    deals = split == WORKERS
    runs = out["runs_under"] = launcher_prepare.runs_under(config_path,
                                                         {**os.environ, launcher_prepare.SPLIT_ENV: split})
    try:
        arbor_root = str(_find_arbor_root(Path(config_path)))
        campaign = load_campaign(config_path, arbor_root)
    except (*component.UNLOADABLE, yaml.YAMLError) as exc:
        out["refused"] = [component.unloadable_reason(config_path, exc)]
        return out
    session = Path(campaign.session_root)
    out.update(session=str(session), mode=component.mode_of(campaign.config),
               makeup=makeup.of(campaign, arbor_root, flags.review_gate))
    try:
        from arbor.cli import plan
        out["plan"] = plan.of(campaign, arbor_root, session, plan.How(flags.review_gate, runs, deals))
    except Exception:  # a plan that cannot be computed is null; what refuses the start is said below
        log.debug("the plan could not be computed", exc_info=True)
        out["plan"] = None
    try:
        judged, under = _judged(campaign, session, runs)
    except _Refused as exc:
        out["refused"] = [str(exc)]
        return out
    refused, warnings = _start_says(judged, session, flags.allow_results, deals, under)
    out.update(refused=refused, warnings=warnings)
    _add_waits(out, judged, arbor_root, flags.review_gate, flags.skill_conflicts)
    holder = checkpoints.driver_holding(session)
    if holder is not None:
        warnings.append(f"a driver holds this session ({holder}): a start now waits {checkpoints.HOLD_WAIT_S:.0f} s "
                        f"for it to end, then exits 73")
    out.update(ok=not refused, held_by=holder)
    return out


def _blank(config_path: str) -> dict:
    """A check's answer before anything is known of the config: every field of ``FIELDS``, with nothing in it."""
    from arbor import interface
    from arbor.version import provenance

    return {"schema": SCHEMA, "ok": False, "config": config_path, "session": None, "mode": None, "refused": [],
            "warnings": [], "waits": [], "held_by": None, "makeup": None, "plan": None, "runs_under": None,
            "interface": interface.ID,
            "arbor": provenance()}


class _Refused(Exception):
    """The start is refused before its own checks run; the exception's text is the refusal."""


def _judged(campaign, session, runs):
    """The campaign a start is judged on, and what refuses it under Arbor's launcher before the start's own checks.

    `python3 -m arbor run` on a campaign's own config starts Arbor's launcher (arbor/driver.py ``launches``), which
    writes the config Arbor runs (the same campaign as a host's, arbor/launcher/prepare.py) and checks that one.
    So the start is judged on that config, as the launcher's own check judges it: what it refuses is refused here,
    and what only the campaign's own config would refuse is not (a `component.root` the config names counts, as
    it does in the run). Nothing is written: the launcher's config is made in memory. Raises ``_Refused`` where the
    launcher cannot derive its config."""
    from arbor.launcher import prepare as launcher_prepare

    if runs != launcher_prepare.LAUNCHER:
        return campaign, []
    says = "`python3 -m arbor run` runs this config under Arbor's launcher, and that start is refused: {why}"
    try:
        judged = _launched(campaign, session)
    except (launcher_prepare.LauncherError, OSError, ValueError) as exc:
        raise _Refused(says.format(why=exc)) from exc
    # A policy other than the loop runs in the one process only: the command refuses it before the launcher
    # starts (arbor/driver.py).
    from arbor import policy as policies
    wrong = policies.refusal(campaign.config, launched=True)
    return judged, ([says.format(why=wrong)] if wrong else [])


def _start_says(judged, session, allow_results: bool, deals: bool, under: list[str]):
    """What a start of ``judged`` refuses and what it warns of: the start's own checks (arbor/master/
    ``start_refusals``, nothing written), after ``under`` (what the launcher refuses), then the editable packages'
    notes, the dealing's, and the kernel lane's words."""
    from arbor import master

    refused, warnings = master.start_refusals(judged, session, allow_results, write=False)
    refused = under + [r for r in refused if r not in under]
    warnings += _package_notes(judged)
    if deals:
        more, notes = _dealing(judged, session)
        refused += [r for r in more if r not in refused]
        warnings += notes
    # Planned rewrites on the session's map that no kernel lane will start (arbor/stretch/ ``says``): a start
    # warns of them too. The lane's own state is in the plan (``bounds.kernel_lane``).
    try:
        from arbor import stretch
        lane_warns = stretch.says(judged, session, True if deals else None)[1]
    except Exception:  # a check is not refused for a lane's words
        log.debug("the kernel lane's words could not be read", exc_info=True)
        lane_warns = None
    if lane_warns and lane_warns not in warnings:
        warnings.append(lane_warns)
    return refused, warnings


def _add_waits(out: dict, judged, arbor_root, review_gate, skill_conflicts) -> None:
    """Into the answer ``out``: what a start would wait for (a new session's review, skill conflicts a person
    decides), and what open conflicts add otherwise: a warning where an agent merges them, a refusal under a host."""
    from arbor import component
    from arbor.cli import review
    from arbor.lifecycle import conflicts

    session = Path(out["session"])
    gate_on, _said = review.decision(judged.config, review_gate)
    if gate_on and not (session / "session.json").exists() and review.status(session) != review.APPROVED:
        out["waits"].append("review")
    open_ = conflicts.pending_now(judged, arbor_root, session)
    if not open_:
        return
    mode, _source = conflicts.policy(judged.config, skill_conflicts)
    if mode == conflicts.MERGE:
        out["warnings"].append(f"{len(open_)} skill conflict(s): an agent merges them as the start begins")
    elif component.is_component(judged):
        out["refused"].append(conflicts.hosted_refusal(open_, session))
    else:
        out["waits"].append("conflicts")


def _launched(campaign, session):
    """The campaign as Arbor's launcher starts it (arbor/launcher/prepare.py ``prepare``): the same campaign with the
    config the launcher derives, a host's (``mode: component``, the launcher as its host, the config's own
    ``component`` block kept), and the place the launcher writes that config to as its path. Made in memory: a check
    writes nothing in the session. Raises ``LauncherError`` where the launcher cannot derive it (no time budget)."""
    import dataclasses

    from arbor import component
    from arbor.launcher import prepare

    doc = json.loads(Path(campaign.config_path).read_text(encoding="utf-8"))
    taken = prepare.taken_over(Path(session))       # a session the launcher took over keeps the deadline it was given
    derived, _seconds = prepare.component_config(doc, deadline=taken["deadline"] if taken else None)
    return dataclasses.replace(campaign, config=derived, mode=component.mode_of(derived),
                               config_path=str(Path(session) / prepare.DIR / prepare.CONFIG))


def _package_notes(campaign) -> list[str]:
    """What a start would say of the campaign's editable packages (arbor/execute/builds.py ``notes``), asked now
    when their container answers: a path that is a directory inside a larger repository, libraries whose sources
    are somewhere untracked. [] when there is no such package, under a host, or when the container cannot be asked:
    a check never fails for a note."""
    try:
        from arbor.execute import builds, trees
        from arbor.execute.workspace import run_in

        config = campaign.config
        container = config.get("docker_container", "")
        if not container or not trees.paths(config):
            return []
        if run_in(container, ["true"], capture_output=True, timeout=builds.NOTE_CALL_S).returncode != 0:
            return []
        return [f"editable packages: {line}" for line in builds.notes(container, config)]
    except Exception:  # a note that cannot be made is no finding
        log.debug("the editable packages' notes could not be made", exc_info=True)
        return []


#: The split in which the master deals its map to workers in slots (arbor/driver.py ``SPLITS``).
WORKERS = "workers"


def _dealing(campaign, session) -> tuple[list[str], list[str]]:
    """What a start whose master deals its map (``--split workers``) is refused for, and what it is warned of."""
    from arbor import slots, stretch
    from arbor.cli import plan

    config = campaign.config
    if not slots.enabled(config):
        return [f"--split {WORKERS}: the config has no `{slots.KEY}` block, which says where the workers' slots are "
                f"(their containers, cards and ports)"], []
    try:
        pool = slots.plan(config)
    except (ValueError, TypeError) as exc:
        return [f"--split {WORKERS}: {exc}"], []
    refused = [said for said in [stretch.refusal(campaign, deals=True)] if said]
    kept, warnings = slots.round_floor(config, campaign, session), []
    reserve, ab = kept["reserve_s"] / _MINUTE_S, kept["ab_s"] / _MINUTE_S
    if kept["reserve_from"] == slots.STATED and kept["reserve_s"] < len(pool) * kept["ab_s"]:
        warnings.append(f"`{slots.KEY}.reserve_minutes` is {reserve:g} minutes, under one A/B of {ab:g} minutes for "
                        f"each of the {len(pool)} slots: an addition whose A/B does not fit before the campaign's "
                        f"end is not measured, and nothing unmeasured is kept")
    left = plan.time_left_s(campaign, session)
    changes = (f". `{slots.KEY}.reserve_minutes` or a longer time budget changes it"
               if kept["reserve_from"] == slots.STATED else ", and so does a longer time budget")
    if left is not None and left < kept["reserve_s"]:
        warnings.append(f"the campaign has {left / _MINUTE_S:.0f} minutes left and its integration's reserve is "
                        f"{reserve:g}: "
                        f"the master deals no round, and the run ends `done` at once with nothing tried"
                        + slots.reserve_says(kept) + changes)
    elif left is not None and left < kept["floor_s"]:
        # Over the reserve and under the floor: a session whose workers have run, with too little left for one more.
        warnings.append(f"the campaign has {left / _MINUTE_S:.0f} minutes left, under the {kept['floor_s'] / _MINUTE_S:.0f} a "
                        f"round starts with: its integration's reserve is {reserve:g}, and one iteration of this "
                        f"session's workers takes {kept['iteration_s'] / _MINUTE_S:.0f} (measured). The master deals no "
                        f"round, and the run ends `done` at once" + slots.reserve_says(kept) + changes)
    return refused, warnings


def parser() -> argparse.ArgumentParser:
    from arbor.pack.loader import PACK_RESULTS_FLAG
    p = argparse.ArgumentParser(prog="python3 -m arbor check",
                                description="What a start of a config would meet, without starting it: one JSON "
                                            "object; exit 0, or 2 when the start would be refused.")
    from arbor.lifecycle import conflicts
    p.add_argument("--config", required=True, help="the campaign config a start would run")
    p.add_argument(PACK_RESULTS_FLAG, dest="allow_pack_results", action="store_true",
                   help="as `arbor run` takes it: a pack's results/ directory is kept, not refused")
    gate = p.add_mutually_exclusive_group()
    gate.add_argument("--review-gate", dest="review_gate", action="store_true", default=None,
                      help="as `arbor run` takes it: a new session waits for a person's review (the default)")
    gate.add_argument("--no-review-gate", dest="review_gate", action="store_false",
                      help="as `arbor run` takes it: a new session starts without the review")
    p.add_argument("--opt-objective", default=None, metavar="TEXT",
                   help="as `arbor run` takes it: the metric to optimize in place of the pack's")
    p.add_argument("--skill-conflicts", choices=conflicts.POLICIES, default=None,
                   help="as `arbor run` takes it: pause for a person, or merge with an agent")
    from arbor import driver
    p.add_argument("--split", choices=driver.SPLITS, default=None,
                   help=f"as `arbor run` takes it (also {driver.SPLIT_ENV}): with `workers` the plan's limits gain "
                        "the workers, their reserve and a worker's time")
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    doc = check(args.config, Flags(args.allow_pack_results, args.review_gate, args.skill_conflicts,
                                   args.opt_objective, args.split))
    for reason in doc["refused"]:
        print(f"[arbor] check: a start would be refused: {reason}", file=sys.stderr, flush=True)
    if doc["makeup"] and sys.stderr.isatty():           # for a person at a terminal; a host reads the object
        from arbor.lifecycle import makeup
        print(makeup.table(doc["makeup"], doc["arbor"]), file=sys.stderr, flush=True)
    print(json.dumps(doc))
    return 0 if doc["ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
