# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``hyperloom optimize``: one campaign on the engine, from the command line Hyperloom 1.x took.

The order of a new run. Everything that can refuse comes before anything is made:

1. the command line (``flags``), and the engine's checkout (``engine``);
2. the machine's cards (``card``), the base launch (``launch``), the bench and its staged tools (``bench``) and
   the served tree (``tree``);
3. the tree as a git repository, then the session directory and its manifest;
4. the engine's config (``config``), and the launch line (``launch_info``);
5. the engine, as a child process, until it ends;
6. the deliverables (``deliver``), from what the engine left, also when it ended badly;
7. for a campaign that finished, the engine's export of what it kept (``export``): the kept tree and launch as
   something a merge of campaigns, and a campaign that starts from this one, can take;
8. for a campaign that finished, what the session asks to follow it: an AgentX campaign's accuracy check,
   then the concurrency sweep, as a flow of the workflow (``hyperloom.workflow.after``). Each is apart
   from the campaign's hours.

A resume skips 2 to 4: the session has its config, and the engine carries on from its own records. A resume in a
new container, where the served tree is as installed, lays the campaign's tree in first (``jobs``).
"""

from __future__ import annotations

import dataclasses
import json
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from hyperloom.frontdoor import (
    Refused,
    agentx,
    begin,
    bench,
    card,
    config,
    deliver,
    engine,
    export,
    flags,
    forge,
    hostenv,
    jobs,
    launch,
    launch_info,
    machine,
    session,
    tree,
)
from hyperloom.power import budget as power_budget
from hyperloom.power import watts
from hyperloom.roofline import ceiling as roofline


def _say(text: str) -> None:
    print(f"[hyperloom] {text}", flush=True)


ROOFLINE = "roofline"


def _ceiling(settings: flags.Settings, campaign: flags.Campaign, base: launch.Launch, seen: card.Card) -> dict:
    """The record of the session's roofline ceiling (``hyperloom.roofline.ceiling``): the model's files, the launch
    and the card give it, and no GPU time. A ceiling that cannot be worked out is recorded with the reason, and
    refuses nothing."""
    if not campaign.roofline:
        return {"available": False, "why": "--no-enable-roofline"}
    try:
        return roofline.session_ceiling(
            campaign.model, card=seen.facts, framework=campaign.framework, tp=base.tp, concurrency=campaign.conc,
            isl=campaign.isl, osl=campaign.osl, server_args=base.flags,
            precision=str(settings.recorded.get("precision") or ""),
        )  # fmt: skip
    except Exception as error:  # noqa: BLE001 - no ceiling is no reason to refuse a campaign
        return {"available": False, "why": f"{type(error).__name__}: {error}"}


def _share_of(ceiling: dict, share: float | None) -> float | None:
    """``share`` percent of the session's ceiling, as the throughput the campaign's target is: the record gets the
    share and the figure. ``None`` with no share asked. A share of a ceiling that is not there is refused, before
    anything is made."""
    if share is None:
        return None
    if not ceiling.get("available"):
        raise Refused(
            f"--target-roofline is a share of the session's roofline ceiling, and there is none: {ceiling.get('why')}",
            "give the throughput itself with --target-tput",
        )
    target = round(float(ceiling["theoretical_peak_tok_per_sec"]) * share / 100.0, 4)
    ceiling.update(target_pct=share, target_tok_per_sec=target)
    return target


def _new(
    settings: flags.Settings, argv: Sequence[str], environ: Mapping[str, str], engine_root: Path
) -> tuple[Path, dict]:
    """Make a new session and its config. Returns the session directory and its manifest."""
    campaign = flags.campaign(settings, environ)
    if campaign.no_source_changes and not engine.holds_to_settings(engine_root):
        raise Refused(
            f"--no-source-changes needs an engine that holds a campaign to its settings, and the one at "
            f"{engine_root} does not: it would only ask the agent to keep to them"
        )
    seen = card.read()
    if not campaign.gpu_type and seen.label:
        campaign = dataclasses.replace(campaign, gpu_type=seen.label)
    # The machine is held to what the command line declares of it before anything of a session is made.
    measured_under = machine.check(settings, environ, say=_say)
    measured_by = bench.which(environ)
    of_agentx = campaign.workload == agentx.AGENTX
    if of_agentx and measured_by != bench.SUITE:
        how = "--benchmark-config" if campaign.benchmark_config else f"${agentx.ENV_SWITCH}=1"
        raise Refused(
            f"${bench.ENV_BENCH}={measured_by} is refused with {how}: only a round of inference_suite replays AgentX"
        )
    # A power budget is held to every round's power: refused before anything is made where no round gives it.
    budget = power_budget.of(dataclasses.asdict(campaign))
    unmeasurable = power_budget.unmeasurable(budget, by_suite=measured_by == bench.SUITE)
    if unmeasurable:
        raise Refused(unmeasurable)
    if campaign.benchmark_config:
        # What the file says and the command line left out is recorded as if a flag had said it.
        of_file = agentx.recorded(agentx.bound(agentx.read(campaign.benchmark_config)))
        settings = dataclasses.replace(settings, recorded={**of_file, **settings.recorded})
    # Where the campaign begins, when the command line says: a session, whose kept launch is then the launch it
    # begins with, or the tree as installed. Not said, it begins on the tree as it stands.
    begun = begin.of(settings)
    started = begin.held(begun, campaign) if isinstance(begun, Path) else None
    if isinstance(begun, Path) and started is not None:
        base = begin.launch_of(begun, started, campaign)
    else:
        base = launch.resolve(campaign, environ, recorded=settings.recorded, card=seen)
    # The cards the budget is held to: the ones the server runs on, as a round's recorder names them.
    power_cards: tuple[int, ...] = ()
    if budget:
        power_cards, usable, unheld = power_budget.serving(base.tp, environ)
        unheld = unheld or power_budget.not_usable(budget, usable)
        if unheld:
            raise Refused(unheld)
    # The roofline's ceiling, worked out once, here, where the card can be read: a report written later, or on
    # another machine, reads it from the manifest. A target that is a share of it becomes a throughput now.
    ceiling = _ceiling(settings, campaign, base, seen)
    target = _share_of(ceiling, campaign.target_roofline)
    staged = digest = None
    if measured_by == bench.SUITE:
        staged = bench.tool_cache(session.workspace_root(environ), environ)
        digest = bench.base_digest(base.document)
    _under_the_serving_python(campaign.framework, environ)
    workspace = tree.find(
        campaign.framework, campaign.framework_path or hostenv.framework_path(environ, campaign.framework)
    )
    tree.writable(workspace)
    session_dir = session.place(settings, campaign, environ)

    # The first thing made is the tree's repository: if that fails, no session is left behind.
    made_repository = tree.make_repository(workspace, environ)
    # A tree that was a repository already may hold uncommitted changes: the campaign begins on a commit of them.
    stood = (0, 0) if made_repository else tree.commit_as_it_stands(workspace, environ)
    # The engine measures a campaign's changes against a repository's first commit unless it is told another: a
    # tree with a history of its own (a checkout, or a tree an earlier campaign committed in) begins elsewhere.
    begins = tree.head(workspace)
    # A campaign that is given its start is laid there by the engine, which then knows where it began by itself.
    root = begins if begun is None and begins and begins != tree.first_commit(workspace) else None
    session.create(session_dir, base)
    if campaign.benchmark_config:
        session.keep_benchmark(session_dir, campaign.benchmark_config)
    elif of_agentx:
        # The workload the flags gave, kept as 1.x keeps it: a file the session, or another, can be started from.
        session.write_benchmark(
            session_dir,
            agentx.text(
                agentx.from_flags(
                    framework=campaign.framework, model=campaign.model_id, precision=str(
                        settings.recorded.get("precision") or agentx.DEFAULT_PRECISION
                    ),
                    model_path=campaign.model if Path(campaign.model).is_dir() else "", tp=base.tp,
                    ep=int(settings.recorded.get("ep") or 1), conc=campaign.conc,
                    docker_image=str(settings.recorded.get("docker_image") or ""),
                )
            ),
        )  # fmt: skip
    session_dir = session_dir.resolve()
    document = session.manifest(
        session_dir,
        settings,
        campaign,
        base,
        workspace=workspace,
        engine={"root": str(engine_root), "commit": engine.commit(engine_root)},
        argv=argv,
        environ=environ,
        bench=(
            {"by": "inference_suite", "tool_cache": str(staged[0]), "tool_manifest_sha256": staged[1]}
            if staged
            else {"by": "engine"}
        ),
        tree_commit=tree.head(workspace),
    )
    document[ROOFLINE] = ceiling
    # The files the campaign begins on, by their hash: a commit's id is new in every repository, and a merge of
    # two campaigns asks whether both began on the same tree.
    document["tree"] = tree.tree_hash(workspace)
    document.update(measured_under)
    if budget:
        document[POWER_BUDGET] = {**budget.document(), "cards": list(power_cards)}
        each = ", ".join(f"GPU {card} at most {limit:g} W" for card, limit in sorted(budget.per_gpu_w.items()))
        total = f"the server's cards together at most {budget.total_w:g} W" if budget.total_w else ""
        _say(
            f"a power budget: {'; '.join(part for part in (total, each) if part)}, as the mean over a measured "
            "round. A change over it is not kept, nor one whose round reported no power; the baseline is judged "
            "when the campaign has ended"
        )
    session.write_manifest(session_dir, document)
    for flag in settings.noted:
        _say(f"{flag}: taken; Hyperloom 2.0 does not run what it turns off")
    if document[ROOFLINE].get("available"):
        _say(
            f"the roofline's ceiling for this model, launch and card: "
            f"{document[ROOFLINE]['theoretical_peak_tok_per_sec']:,.0f} tok/s for the whole server "
            f"({document[ROOFLINE]['roofline_bound_kind']}-bound); a bound from a model of the operators, not a "
            "measurement"
        )
    elif settings.verbose:
        _say(f"no roofline ceiling: {document[ROOFLINE].get('why')}")
    if target is not None:
        _say(
            f"--target-roofline {campaign.target_roofline:g}: the campaign's target is {target:,.1f} tok/s for the "
            "whole server, that share of the ceiling"
        )
    if campaign.workload == agentx.AGENTX:
        minutes = agentx.bench_minutes(campaign.conc, campaign.duration_sec)
        _say(
            f"AgentX: one measurement may take up to {minutes} minutes; this campaign has {campaign.max_hours:g} hours"
        )
        if settings.no_agentx_accuracy:
            _say("AgentX: --no-agentx-accuracy: nothing scores the launch the campaign keeps")
        else:
            _say(
                "AgentX: the engine checks each change with a smoke; when the campaign has finished, the launch it "
                "kept is scored against the one it began with (GSM8K, each on a server of its own)"
            )
    if made_repository:
        _say(f"{workspace} was not a git repository: made it one, with one commit of the tree as it stands")
    if stood[0]:
        _say(
            f"{workspace} held {stood[0]} uncommitted path(s): committed them ({tree.head(workspace)[:12]}), so that "
            "the campaign begins on the tree as it stands"
        )
    if stood[1]:
        _say(
            f"{workspace}: {stood[1]} path(s) are still uncommitted after that commit (a submodule's own changes "
            "are not this repository's to commit); the campaign begins with them"
        )
    if root:
        _say(
            f"{workspace} has a history of its own: the campaign's changes are measured against the commit it "
            f"begins on ({root[:12]}), not against that history's first commit"
        )
    if config.one_prompt_a_request(base.env):
        _say(
            f"the launch serves through vLLM's Rust frontend ({config.RUST_FRONTEND}), which refuses a request with "
            f"several prompts: the accuracy check sends one a request ({config.CHECK_BATCH}=1)"
        )
    if config.shares(environ):
        _say(f"${config.ENV_SHARE_URL} is set: this campaign's records are shared with that knowledge base at its end")
    if campaign.kernel_forge:
        _say(
            f"${forge.ENV_ORDER} asks for KernelForge: the campaign works a planned kernel rewrite in turns, and may "
            f"hand its stages to KernelForge, {campaign.forge_minutes} minutes each"
        )
    if forge.others(environ):
        _say(
            f"${forge.ENV_ORDER} also names {', '.join(forge.others(environ))}: Hyperloom 2.0 has no such kernel agent; "
            "the engine's own kernel work runs"
        )
    given = None
    if staged and watts.unavailable():
        # Said once, here: every round's bench.json then says the same and carries no watts.
        _say(f"the rounds' GPU power is not measured: {watts.unavailable()}")
    if staged:
        round_config = bench.round_config(
            campaign, base, session_dir=session_dir, cache=staged[0], manifest_sha256=staged[1], digest=str(digest),
            port=config.port(environ),
        )  # fmt: skip
        given = bench.component(
            bench.write_round_config(round_config, session_dir),
            campaign,
            power_keys=power_budget.read_keys(power_cards) if budget else (),
        )
    else:
        _say(f"${bench.ENV_BENCH}={bench.ENGINE}: the engine's own bench measures this campaign, not inference_suite")
    config.write(
        config.build(
            campaign,
            base,
            session_dir=session_dir,
            engine_root=engine_root,
            workspace=workspace,
            environ=environ,
            bench=given,
            target_tput=target,
            root=root,
            max_rounds=_rounds_asked(document, settings),
            power_cards=power_cards,
        ),  # fmt: skip
        session_dir,
    )
    if begun is not None:
        # The engine lays what the campaign begins on, now that the session has a config for it to read.
        laying = engine.environment(engine_root, environ, tree.identity(workspace, environ))
        begin.lay(session_dir, document, begun, laying, _say)
    return session_dir, document


def run(argv: Sequence[str], environ: Mapping[str, str] | None = None) -> int:
    """Run ``hyperloom optimize`` with ``argv`` and return its exit code. Raises ``Refused`` for a run that cannot
    start."""
    return start(argv, environ)[0]


def _credentialed(environ: Mapping[str, str]) -> None:
    """Refuse a campaign whose agent has no credential, before anything is made: without one the engine starts,
    tries its agent again and again, and ends long after with nothing done. The rule is ``hyperloom check``'s."""
    from hyperloom_common.llm import llm_config

    if not llm_config.anthropic_agent_credentialed(environ):
        raise Refused(
            "the environment names no credential the campaign's agent can use: set ANTHROPIC_API_KEY "
            "(or ANTHROPIC_AUTH_TOKEN, CLAUDE_CODE_OAUTH_TOKEN)",
            "`hyperloom check <model directory>` says what else a campaign needs here",
        )


def _under_the_serving_python(framework: str, environ: Mapping[str, str]) -> None:
    """Refuse a run under another Python than the one setup installed the framework into: the server would be
    started with a Python that does not have it."""
    other = hostenv.other_python(environ, framework)
    if other:
        raise Refused(
            f"setup installed {framework} into an environment of its own, and this is another Python ({sys.executable})",
            f"run the campaign with that one: {other} -m hyperloom optimize ...",
        )


def _of_the_host(session_dir: Path, document: dict, taken: Mapping[str, str], environ: Mapping[str, str]) -> None:
    """Say what a new session's run took from the host file, and keep it in the session's manifest: it is part of
    what the campaign ran with, and no command line shows it. A host file that is not this account's own lends
    nothing, and the run says why."""
    if hostenv.unused(environ):
        _say(hostenv.unused(environ))
    if not taken:
        return
    _say(hostenv.said(taken, environ))
    document["host_settings"] = dict(taken)
    session.write_manifest(session_dir, document)


SWEEP = "conc_sweep"


def _sweep_asked(document: dict, settings: flags.Settings) -> None:
    """Keep in the manifest whether the campaign is swept over concurrencies when it has finished, and over which:
    what this command line says, else what the session held, else the default."""
    held = document.get(SWEEP) if isinstance(document.get(SWEEP), dict) else {}
    concs = list(settings.conc_sweep_concs) if settings.conc_sweep_concs else list(held.get("concs") or [])
    asked = settings.conc_sweep
    if asked is None:
        asked = True if settings.conc_sweep_concs else held.get("asked", flags.SWEEP_BY_DEFAULT)
    document[SWEEP] = {**held, "asked": bool(asked), "concs": concs}


#: The manifest's key for a campaign's power budgets and the cards they are held to.
POWER_BUDGET = "power_budget"
ROUNDS = "rounds"
#: The engine's policy key for it, and what its stop says in the engine's own words.
ROUNDS_KEY = "map_max_rounds"


def _rounds_asked(document: dict, settings: flags.Settings) -> int:
    """Keep in the manifest how many rounds of its plan the campaign works: what this command line says, else
    what the session held, else the default. 0 stands for no limit."""
    held = document.get(ROUNDS) if isinstance(document.get(ROUNDS), dict) else {}
    most = settings.max_rounds if settings.max_rounds is not None else held.get("max", flags.DEFAULT_MAX_ROUNDS)
    document[ROUNDS] = {**held, "max": int(most)}
    return int(most)


def _rounds_of_a_resume(session_dir: Path, document: dict) -> None:
    """Give the engine the session's number of rounds at a resume, which may be another than the last job's. A
    campaign that ended because it had worked its rounds through left the engine's stop in its session: with a
    number that allows another round the stop is taken away, as the engine's own note on it says to, and the
    campaign plans again; else this says why the campaign will not go on."""
    most = int(document[ROUNDS]["max"])
    path = session_dir / session.ENGINE_CONFIG
    try:
        held = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return  # a session whose config cannot be read is the engine's to refuse
    before = (held.get("policy") or {}).get(ROUNDS_KEY)
    if before != most:
        held.setdefault("policy", {})[ROUNDS_KEY] = most
        config.write(held, session_dir)
    stop = session_dir / session.ENGINE_DIR / "STOP"
    try:
        said = stop.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return
    if f"`{ROUNDS_KEY}`" not in said:
        return  # another stop: not this command's to take away
    if most == 0 or (isinstance(before, int) and most > before):
        stop.unlink()
        _say(
            "the campaign had worked its rounds through and ended there: it plans again and goes on "
            f"(--max-rounds {most}{', no limit' if most == 0 else ''})"
        )
    else:
        _say(
            f"the campaign worked its rounds through and ended there (--max-rounds {most}): a greater number, "
            "or 0 for no limit, lets it plan again and go on"
        )


ACCURACY = "agentx_accuracy"


def _accuracy_asked(document: dict, settings: flags.Settings) -> None:
    """Keep in the manifest whether the campaign's kept launch is scored when it has finished: an AgentX campaign's
    is, as in Hyperloom 1.x, unless ``--no-agentx-accuracy`` says no, at the start or at a resume. No other
    workload has the check, and the switch is refused for one."""
    held = document.get(ACCURACY) if isinstance(document.get(ACCURACY), dict) else {}
    of_agentx = (document.get("campaign") or {}).get("workload") == agentx.AGENTX
    if settings.no_agentx_accuracy and not of_agentx:
        raise Refused(flags.NO_ACCURACY_TO_TURN_OFF)
    document[ACCURACY] = {**held, "asked": bool(held.get("asked", of_agentx)) and not settings.no_agentx_accuracy}


#: What follows a campaign that has finished, in order: the manifest's key, the flow's step, and its name in a line.
AFTER: tuple[tuple[str, str, str], ...] = (
    (ACCURACY, "accuracy", "accuracy check"),
    (SWEEP, "sweep", "concurrency sweep"),
)
#: A step's state in the manifest when it did not end: cut at a job's hand-off time, which the next job carries
#: on, or left by a flow that another call drives or that a signal stopped. A resume carries both on without the
#: engine: a campaign that ended before its hours would go on.
HANDED, NOT_ENDED = "handed over", "not ended"
#: The line a kept launch that lost accuracy gets: the check's verdict against it.
DROPPED = "the launch the campaign kept scores more than {tolerance} below the one it began with: its speed is not a result to use as it stands"


def _owed(document: dict) -> list[str]:
    """The names of what a finished campaign is still to be followed by: each step the session asks for that has
    not ended."""
    return [name for key, _, name in AFTER if document[key]["asked"] and document[key].get("state") != "ended"]


def _followed(session_dir: Path, document: dict, environ: Mapping[str, str]) -> int:
    """Run what follows a finished campaign, as a flow of the workflow (``hyperloom.workflow.after``): each step the
    session asks for that has not ended, the accuracy check before the sweep, each a job the runner starts once.
    The runner keeps the run's record in the session, and a later call carries a run on that a job's hand-off time
    cut.

    Returns the command's exit code. 75 when a step was handed over: the next job's ``--resume-from`` carries it
    on without the engine. Else the session is asked whether it has a result to deliver (``deliver.no_result``): a
    campaign whose kept launch failed the accuracy check has none, and the command fails. Hyperloom 1.x never
    delivers such a launch. A step that fails or is refused takes nothing from a campaign that finished, and the
    sweep runs also after a drop: its figures are the session's.

    A flow that did not end and was not handed over is not 75: another call drives the same run and its reports
    are that call's to write, or a signal stopped it before a step. A next job would meet the same. The command
    says so and exits as the campaign did; the step is left not ended, for a later ``--resume-from``."""
    from hyperloom.workflow import after  # the workflow's jobs run the front door: imported where it is used

    owed = [
        (key, step, name)
        for key, step, name in AFTER
        if document[key]["asked"] and document[key].get("state") != "ended"
    ]
    if not owed:
        return engine.FAILED if _no_result(session_dir) else engine.COMPLETED
    steps = {step for _, step, _ in owed}
    if "accuracy" in steps:
        _say("the campaign has finished: scoring the launch it kept against the one it began with")
    if "sweep" in steps:
        _say("the campaign has finished: sweeping the launch it began with and the one it kept over concurrencies")
    listed = after.steps_of(
        session_dir, accuracy="accuracy" in steps, sweep="sweep" in steps, concs=document[SWEEP].get("concs") or ()
    )
    try:
        got = after.after(session_dir, listed, environ=environ)
    except Exception as error:  # noqa: BLE001 - the campaign's result stands whatever follows it does
        _say(f"what follows the campaign failed ({type(error).__name__}: {error}); the campaign's result stands")
        return engine.COMPLETED
    for line in got.refused:
        _say(f"what follows the campaign was refused: {line}")
    handed = got.exit_code == after.HANDED_OVER
    cut = False
    for key, step, name in owed:
        left = got.steps.get(step) or {}
        code = got.code_of(step)
        for line in left.get("refused") or ():
            _say(f"the {name} was refused: {line}")
        if got.refused:
            continue
        if code is None or code == engine.HANDED_OVER:
            # Cut at this job's hand-off time, or not started: the first such step says a resume carries the flow
            # on; a step behind it waits for it and holds no state.
            if not cut:
                document[key] = {**document[key], "state": HANDED if handed else NOT_ENDED}
            cut = True
            continue
        if left.get("status"):
            _say(
                f"the {name} ended: {left['status']}"
                + (f"; its report is {left['report']}" if left.get("report") else "")
            )
        if step == "accuracy" and left.get("passed") is False:
            _say(DROPPED.format(tolerance=(left.get("document") or {}).get("tolerance")))
        document[key] = {**document[key], "state": "ended"}
    session.write_manifest(session_dir, document)
    try:
        deliver.write(session_dir)  # the reports again, with what the steps left in them
    except Exception as error:  # noqa: BLE001
        _say(f"the session's reports were not written again ({type(error).__name__}: {error})")
    if cut and handed:
        return engine.HANDED_OVER
    if cut:
        why = (
            "another call drives it, and the reports are that call's to write"
            if got.exit_code == after.driver.EXIT_HELD
            else f"it was stopped before a step ended (the flow exited {got.exit_code})"
        )
        _say(
            f"what follows the campaign did not end here: {why}; its record is {got.run_dir}, and "
            f"hyperloom optimize --resume-from {session_dir} carries it on"
        )
    return engine.FAILED if _no_result(session_dir) else engine.COMPLETED


def _no_result(session_dir: Path) -> str:
    """Why the session has no result to deliver, as its reports say it (``deliver.no_result``); "" when it has
    one, and when its records cannot be read: that is no proof of anything."""
    try:
        return deliver.no_result(deliver.Records(session_dir))
    except Exception:  # noqa: BLE001
        return ""


def _time_of_a_resume(session_dir: Path, document: dict, settings: flags.Settings) -> list[str]:
    """The engine's flag for the campaign's time at a resume. The campaign's hours are the hours it runs: what the
    wait for a job, or the time between a stop and this resume, took is not spent (``jobs.time_flags``).
    ``--extend-hours`` adds to the campaign's hours, and the manifest keeps each grant."""
    if settings.extend_hours:
        document.setdefault("extended", []).append({"utc": session.utc_now(), "hours": settings.extend_hours})
    granted = sum(
        float(grant.get("hours") or 0.0) for grant in document.get("extended") or [] if isinstance(grant, dict)
    )
    hours = float((document.get("campaign") or {}).get("max_hours") or flags.DEFAULT_MAX_HOURS) + granted
    words, ran, left = jobs.time_flags(session_dir / session.ENGINE_DIR, hours * 3600.0)
    if not words and granted:
        # A campaign that never started has all its time: the grant is added to the config's own.
        words = ["--minutes", f"{hours * 60.0:.2f}"]
    if words:
        more = f" ({granted:g} of them given since)" if granted else ""
        _say(
            f"the campaign has run {ran / 3600.0:.1f} of its {hours:g} hours{more}: {left / 3600.0:.1f} are left, "
            "counted in the time it runs" + ("" if left > 0 else "; --extend-hours H gives it more")
        )
    return words


def _tree_of_a_resume(session_dir: Path, document: dict, environ: Mapping[str, str], lay_in: Callable[[], int]) -> None:
    """Hold a resumed session to the tree it is resumed on. A session may be resumed on another machine, or in another
    container of the same image, where the served tree is as installed: no repository, and none of the commits a
    campaign made. A session whose campaign never started gets its repository made there, as a new one would. One
    whose campaign has run gets the campaign's tree laid in before anything runs on it: by the engine at its start
    when the last job handed the campaign over, else here, by ``lay_in`` (the engine's restore of the session's
    latest checkpoint; its exit code). A last job that still runs towards its hand-off time is waited for."""
    workspace = Path(str(document.get("workspace_root") or ""))
    if not workspace.is_dir():
        raise Refused(f"the session's served tree, {workspace}, is not here")
    tree.writable(workspace)
    if tree.unfinished(workspace):
        # An earlier resume here stopped between making this repository and laying the campaign's tree into it.
        tree.unmake(workspace)
    if tree.is_repository(workspace):
        began = str(document.get("tree_commit") or "")
        if began and not tree.has_commit(workspace, began):
            # A repository that is not the campaign's: another container of an image whose framework is a
            # checkout, or another clone. The campaign's commits are not in it, and nothing lays them in yet.
            raise Refused(
                f"the session's campaign began on commit {began[:12]} of {workspace}, and the repository here does "
                "not hold it: this is another tree than the campaign's",
                "a campaign on a tree with a history of its own is carried on only where that tree is: the same "
                "container, or the same clone",
            )
        return
    assert isinstance(document, dict)
    engine_session = session_dir / session.ENGINE_DIR
    if not (engine_session / "session.json").is_file():
        if tree.make_repository(workspace, environ):
            _say(f"{workspace} was not a git repository: made it one, with one commit of the tree as it stands")
        document["tree_commit"] = tree.head(workspace)  # the tree the campaign begins on, here
        return
    # The campaign ran in another container, and this tree is as installed. Nothing is made while its last job runs.
    jobs.lay(engine_session, workspace, environ, _say, lay_in, starts_the_engine=True)


def prepare(argv: Sequence[str], environ: Mapping[str, str] | None = None) -> Path:
    """Make the session ``hyperloom optimize <argv>`` would make, and start no engine: the base launch resolved, the
    served tree taken, the manifest and the configs written. Readings can be made of it, and a campaign started on it
    later with ``--resume-from``. Raises ``Refused`` as a run would."""
    environ, taken = hostenv.under(os.environ if environ is None else environ)
    settings = flags.parse(argv, environ)
    if settings.resume_from:
        raise Refused("a session is prepared once: --resume-from names one that is made already")
    session_dir, document = _new(settings, argv, environ, engine.root(environ))
    _of_the_host(session_dir, document, taken, environ)
    return session_dir


def start(argv: Sequence[str], environ: Mapping[str, str] | None = None) -> tuple[int, Path]:
    """Run ``hyperloom optimize`` with ``argv``: its exit code, and the session it ran in. Raises ``Refused`` for a
    run that cannot start."""
    environ, taken = hostenv.under(os.environ if environ is None else environ)
    settings = flags.parse(argv, environ)
    engine_root = engine.root(environ)
    _credentialed(environ)
    job = jobs.flags(environ)  # before a resume waits for the last job: the minutes of this job count from here
    # What follows the campaign is started hours later, each step a process of its own: it is given the time.
    environ = jobs.as_a_time(environ, job)
    clock: list[str] = []
    if settings.resume_from:
        session_dir, document = session.resume(settings, argv)
        _under_the_serving_python(str(document.get("framework") or ""), environ)
    else:
        session_dir, document = _new(settings, argv, environ, engine_root)
        _of_the_host(session_dir, document, taken, environ)
        _sweep_asked(document, settings)
        _accuracy_asked(document, settings)
        session.write_manifest(session_dir, document)

    starts = len(document["starts"])
    log = session_dir / session.RUNS_DIR / f"engine-{starts:03d}.log"
    config_path = session_dir / session.ENGINE_CONFIG
    workspace = Path(str(document["workspace_root"]))
    if (document.get("campaign") or {}).get("kernel_forge"):
        # The engine's work runs `kernelforge` as a module: this tree's root, where the package is, goes on its path.
        environ = {**environ, "PYTHONPATH": forge.module_path(environ)}
    # The engine commits in the tree, at a start and when it lays a checkpoint in: both get the same identity.
    env = engine.environment(engine_root, environ, tree.identity(workspace, environ))
    cut = False
    if settings.resume_from:
        _accuracy_asked(document, settings)  # may refuse: before anything is made or laid in
        # The machine is held again to what the session was measured under, and to what this command line says.
        document.update(machine.check(settings, environ, held=document, say=_say))
        # A session with a power budget is carried on only where a round's power can still be measured.
        unmeasurable = power_budget.unmeasurable(
            power_budget.of(document.get("campaign")),
            by_suite=(document.get("bench") or {}).get("by") != bench.ENGINE,
        )
        if unmeasurable:
            raise Refused(unmeasurable)
        _sweep_asked(document, settings)
        _rounds_asked(document, settings)
        _tree_of_a_resume(
            session_dir, document, environ, lambda: engine.run(engine.restore_command(config_path), env, log)
        )
        clock = _time_of_a_resume(session_dir, document, settings)
        _rounds_of_a_resume(session_dir, document)
        # The campaign finished in an earlier job, and what follows it was handed over: this job carries that on.
        cut = any(document[key].get("state") in (HANDED, NOT_ENDED) for key, _, _ in AFTER) and bool(_owed(document))
        if not cut:
            for key, _, _ in AFTER:  # the engine runs again: what followed the campaign follows it again
                document[key].pop("state", None)
            document.pop(export.KEY, None)  # and what it keeps by its next end is exported again
        session.write_manifest(session_dir, document)
        if hostenv.unused(environ):
            _say(hostenv.unused(environ))
        if taken:
            _say(hostenv.said(taken, environ))
    launch_info.emit(
        launch_info.LaunchInfo(
            pid=os.getpid(),
            session_dir=session_dir,
            session_id=str(document["session_id"]),
            run_log=str(log),
            manifest=session_dir / session.MANIFEST,
            gpu_type=str(document.get("gpu_type") or ""),
            framework=str(document["framework"]),
            model=str(document["model"]),
        ),
        launch_info_file=settings.launch_info_file,
    )
    if cut:
        # The engine is not started again: a campaign that ended before its hours would go on.
        owed = " and its ".join(_owed(document))
        _say(f"the campaign finished in an earlier job: carrying its {owed} on")
        result = _followed(session_dir, document, environ)
        if result == engine.FAILED:
            _say(f"{_no_result(session_dir)}: the campaign has no result to deliver; the reports say why")
        _say(f"session: {session_dir}")
        if result == engine.HANDED_OVER:
            _say(f"what follows the campaign is handed over, not ended: the next job carries it on with: "
                 f"hyperloom optimize --resume-from {session_dir}")  # fmt: skip
        return result, session_dir
    command = engine.command(config_path, job=[*job, *clock])
    if settings.verbose:
        _say(f"engine: {' '.join(command)}")

    def laid(line: bytes = b"restored") -> None:
        # A repository this resume made for a handed-over campaign stays marked as unfinished until the engine has
        # laid the campaign's tree in: looked at when the engine says it restored, and once more at its end.
        if b"restored" in line and tree.laid_in(workspace):
            tree.settle(workspace)

    code = engine.run(command, env, log, on_line=laid if settings.resume_from else None)
    if settings.resume_from:
        laid()
    end = engine.ended(session_dir / session.ENGINE_DIR)
    result = engine.exit_code(code, end)
    outcome = (end or {}).get("outcome") or "no record of its end"
    reason = (end or {}).get("reason")
    if reason and (end or {}).get("detail"):
        reason = f"{reason}: {end['detail']}"  # what stopped it, in the engine's words
    what = "this job's part of the campaign ended" if result == engine.HANDED_OVER else "the campaign ended"
    _say(f"{what}: {outcome}{f' ({reason})' if reason else ''}; the engine exited {code}")
    try:
        for path in deliver.write(session_dir):
            _say(f"wrote {path}")
    except Exception as error:  # noqa: BLE001 - the campaign's result stands whatever the report's writing does
        _say(f"the session's reports were not written ({type(error).__name__}: {error}); "
             f"write them with: hyperloom session breakdown {session_dir}")  # fmt: skip
    what, why = "the campaign", ""
    if result == engine.COMPLETED and _no_result(session_dir):
        # A campaign that ended in its own way and counted no baseline has nothing to score or to sweep.
        result, why = engine.FAILED, _no_result(session_dir)
        _say(f"{why}: the campaign has no result to deliver; the engine's own words are in {log}")
    elif result == engine.COMPLETED:
        export.ask(session_dir, document, env, _say)
        result, what = _followed(session_dir, document, environ), "what follows the campaign"
        if result == engine.FAILED:
            why = _no_result(session_dir)
            _say(f"{why}: the campaign has no result to deliver; the reports say why")
    _say(f"session: {session_dir}")
    if result == engine.FAILED and not why:
        _say(f"to carry it on: hyperloom optimize --resume-from {session_dir}")
    if result == engine.HANDED_OVER:
        _say(f"{what} is handed over, not ended: the next job carries it on with: "
             f"hyperloom optimize --resume-from {session_dir}")  # fmt: skip
    return result, session_dir


def main(argv: Sequence[str] | None = None) -> int:
    try:
        return run(list(sys.argv[1:] if argv is None else argv))
    except Refused as refused:
        for line in refused.lines:
            print(f"hyperloom optimize: {line}", file=sys.stderr)
        return engine.INVALID


if __name__ == "__main__":
    sys.exit(main())
