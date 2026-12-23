# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Claude_loop: what the harness says to an agent: the proposing turn's prompt, the server's, the bench's, the critic's.

A part of ``arbor.policy.claude_loop``, which gives every name here back; import from there.
"""

from __future__ import annotations

import json
import logging
import shlex
from pathlib import Path
from arbor import chapters, component, frameworks
from arbor.records import decisions as _decisions
from arbor.measure.intents import fill as _fill_intents, resolve
from arbor.policy import waits as _turn_waits
from arbor.state import CampaignState

from arbor.policy.claude_loop.values import (
    _AGENT,
    _BENCH,
    _DEFAULT_METRIC,
    _DEFAULT_PORT,
    _MARGIN_PARTS,
    _NOT_KNOWN,
    _SERVER,
    _THIRDS,
    _TWO_MINUTES_S,
    _WAIT_FLOOR_S,
)
from arbor.policy.claude_loop.shapes import _BUILT_IN_FORM, _CriticForm, _Gated, _Pass, _Shown, _Turn
from arbor.policy.claude_loop.server import _server_launch_cmd

# The entry's logger, by its name: the same one as before the module was a package.
_logger = logging.getLogger("arbor.policy.claude_loop")


# ── Agent prompt ────────────────────────────────────────────────────────────

#: Where the iteration's template takes the lines that ask for the turn's pick (``_pick_lines``).
PICK_PLACEHOLDER = "{{PICK}}"
#: Why a turn is asked for no pick when the loop would have asked: the campaign's template has no placeholder.
NO_PLACE = "template"


def _work_named(context: _Turn, chapter) -> str | None:
    """Why this iteration's agent turn has no item of the map to choose, or None when it chooses one.

    The turn's prompt asks for its pick (arbor/records/decisions.py, the ``pick`` line: which direction, over which
    others, why now) only where the agent chose. It did not where the harness named the work: a chapter's own
    turn (a skill's command line), a kernel lane's stretch, a seeded lane or a dealt order (the map is a lane),
    a revisit's iteration (a change put back to be measured as it is) and a due sub-floor bundle (the prompt
    says to serve it). Nor where there is nothing to choose among: no map, or fewer than two open directions.
    What could not be told is not asked: a line asked for wrongly is booked as one the agent withheld."""
    campaign, arbor_root, map_doc = context.campaign, context.arbor_root, context.map_doc
    state, session_dir, iteration = context.at.state, context.at.session_dir_p, context.at.iteration
    try:
        if chapters.turn_runs(campaign, chapter, arbor_root):
            return "chapter"
        if not isinstance(map_doc, dict):
            return "no map"
        from arbor import directions
        from arbor.directions import revisit, subfloor

        if directions.is_lane(map_doc):
            return "lane"
        if revisit.armed(session_dir, iteration):
            return "revisit"
        if subfloor.due(session_dir, campaign, state):
            return "bundle"
        opened = [d for d in map_doc.get("directions") or [] if isinstance(d, dict) and d.get("status") == "open"]
        return None if len(opened) >= 2 else "no choice"
    except Exception as exc:  # not told is not asked
        _logger.debug("what the iteration works on was not read for its account line", exc_info=True)
        return f"not told ({type(exc).__name__})"


def _not_asked(named: str | None, prompt: str) -> str | None:
    """Why the iteration's agent turn is asked for no pick, for its account line (arbor/records/account.py,
    ``not_asked``): the loop's reason (``_work_named``), or ``NO_PLACE`` where the loop would have asked and the
    campaign's own template has no place for the lines. None where the prompt asks."""
    return named or (None if _decisions.PICK in _decisions.asked_in(prompt) else NO_PLACE)


def _pick_lines() -> str:
    """What the iteration's prompt says of the pick, around the line's form (the record's own, ``decisions.asks``);
    empty when the record asks for none."""
    form = _decisions.asks(_AGENT)
    if not form:
        return ""
    return (
        "Before `INTENT:`, on a line of its own, say which of the map's open directions you took and why "
        "this one now. One line, valid JSON after the tag, never on the `INTENT:` line:\n\n"
        f"{form}\n"
        "`over` names the other open directions you could have taken now, each with why not. The harness keeps "
        "the line with the iteration's record; it changes no verdict.\n\n"
    )


def _build_agent_prompt(program: str, campaign, at: _Pass, notes: str = "", pick: str = "") -> str:
    """The agent's prompt; ``at``, the iteration at hand, of which the state and the number are read; ``notes``, the
    inbox's notes for this iteration (arbor/records/inbox.py), in either mode, before the host's rules; ``pick``, the lines
    that ask for the turn's pick (``_pick_lines``), or nothing where the harness named the work (``_work_named``)."""
    state, iteration = at.state, at.iteration
    config = campaign.config
    container = config.get("docker_container", "")
    workspace = config.get("workspace_root", "")

    # The template: the built-in, or the campaign's prompt profile (arbor/policy/prompts.py).
    from arbor.policy import prompts

    prompt_file = prompts.template(config, "main", campaign.session_root, prompts.base_dir(campaign))
    instructions = _fill_intents(prompt_file.read_text()) if prompt_file.exists() else ""
    # A template of a prompt profile that has no placeholder asks for no pick, and the record then owes none.
    instructions = instructions.replace(PICK_PLACEHOLDER + "\n", pick).replace(PICK_PLACEHOLDER, pick)

    # Component mode: a dossier pass says so, then this turn's time, then the host's
    # profile and what it has already merged (its notes), each read every iteration, then
    # the host's rules, last, so they are what the agent reads after the pack's knowledge
    # (which may say `docker exec` or `pkill`).
    rules = ""
    if component.is_component(config):
        blocks = (
            component.dossier_pass_block(config),
            component.turn_block(config),
            component.profile_block(config),
            component.notes_block(config),
        )
        rules = "".join(f"\n{b}" for b in blocks if b) + f"\n{_component_rules(config)}"
    from arbor.directions import subfloor

    sub = subfloor.block(campaign.session_root, campaign, state)
    if sub:
        instructions = f"{sub}\n{instructions}"
    return (
        f"{program}\n\n"
        f"---\n\n"
        f"## Iteration {iteration} — tier: {state.tier}\n\n"
        f"{instructions}\n\n"
        f"Container: `{container}`\n"
        f"Workspace: `{workspace}`\n"
        f"\n{ALONE_RULE}" + _build_rule(config) + (f"\n{notes}" if notes else "") + f"{rules}"
    )


def _build_rule(config: dict) -> str:
    """The proposing turn's rule for a compiled package whose config names its sources (arbor/execute/builds.py)."""
    from arbor.execute import builds

    said = builds.prompt_rule(config)
    return f"\n{said}" if said else ""


#: The bench turn's rule while its bench runs (arbor/measure/company.py): the turn that starts and watches the bench
#: is where an agent with an hour to wait starts other work.
BENCH_ALONE_RULE = (
    "**While the bench runs, start nothing else on the node:** no microbenchmark, tuner, eval or profile, on any "
    "card. Only watch. The bench runs alone: work of yours beside it is stopped, the bench with it, and the "
    "iteration is not measured."
)
#: The proposing turn's rule for what it starts (arbor/measure/company.py): the bench that follows runs alone.
ALONE_RULE = (
    "**What this turn starts, it ends.** Anything you start on a GPU of the node (a microbenchmark, a tuner, an "
    "eval sent to the background) must have ended when your turn ends. The bench that follows runs alone: the "
    "harness stops what is left of yours before it, and an iteration whose bench shared the node with your work is "
    "not measured.\n"
)


# ── Critic prompt ───────────────────────────────────────────────────────────

#: How much of each block of evidence the critic's prompt takes, in characters. The whole of each is on disk and the
#: prompt says where. A prompt longer than the model takes fails the critic's turn, and a critic that cannot run
#: reviews nothing: one iteration's prompt once reached five megabytes.
CRITIC_BOUNDS = {"diff": 120_000, "bench": 40_000, "response": 4_000, "out_of_tree": 20_000, "arm": 20_000}


def _bounded(text: str, limit: int, whole: str) -> str:
    """``text`` in at most ``limit`` characters: its head and its tail, with how much was left out and where the whole
    is (``whole``)."""
    if len(text) <= limit:
        return text
    head, tail = limit * 2 // _THIRDS, limit // _THIRDS
    return (
        f"{text[:head]}\n\n[... {len(text) - head - tail:,} of {len(text):,} characters left out here; the whole "
        f"is {whole} ...]\n\n{text[-tail:]}"
    )


def _critic_instructions(template: Path | None) -> str:
    """The critic's instructions, read from ``template`` (None: the built-in one) with the intents filled in: ""
    where the file is not there."""
    # The built-in template, or the campaign's prompt profile's (arbor/policy/prompts.py).
    critic_template = template or Path(__file__).parent.parent / "critic_prompt.md"
    return _fill_intents(critic_template.read_text()) if critic_template.exists() else ""


def _critic_rules_block(constraints: list[str] | None) -> str:
    """The block of the critic's prompt that holds the pack's rules: "" where the pack gives none."""
    # The pack's rules decide what each class is allowed to claim. Without them
    # the critic cannot tell a foundation step from a failed optimization, and
    # Check 2 degenerates into a coin flip.
    constraints_block = ""
    if constraints:
        rules = "\n".join(f"- {c}" for c in constraints)
        constraints_block = f"### Pack rules — these define what each class may claim\n\n{rules}\n\n"
    return constraints_block


def _critic_agent_block(agent_output: str) -> str:
    """The block of the critic's prompt that holds the end of the proposing turn's output: "" where there is none."""
    # The agent's own reasoning is the evidence for a class-A or PROBE claim.
    # Tail it: the declaration and its justification land at the end.
    agent_block = ""
    if agent_output:
        tail = agent_output.strip()[-4000:]
        agent_block = f"### Agent's report\n\n```\n{tail}\n```\n\n"
    return agent_block


def _critic_bundle_line(bundle: dict | None) -> str:
    """The line of the critic's prompt that names the bundle the turn declared: "" where it declared none."""
    # A declared bundle is one claim (arbor/measure/bundles.py): the diff should
    # carry its members and nothing that is not the bundle.
    bundle_line = ""
    if bundle and bundle.get("enabled", True):
        bundle_line = (
            f"Bundle: `{bundle['id']}` — {', '.join(bundle.get('members', []))} ({bundle.get('reason', '')})\n"
        )
    elif bundle:
        bundle_line = f"Bundle: `{bundle['id']}` declared, but bundles are not enabled in this pack\n"
    return bundle_line


def _critic_accuracy_line(accuracy: dict | None) -> str:
    """The line of the critic's prompt that gives the accuracy check's result: "" where none ran."""
    accuracy_line = ""
    if accuracy:
        accuracy_line = (
            f"Accuracy, full GSM8K (for {', '.join(accuracy.get('by') or [])}): "
            f"{accuracy.get('score')} against {accuracy.get('golden')} "
            f"− {accuracy.get('tolerance')} ({accuracy.get('source')})\n"
        )
    return accuracy_line


def _critic_records_block(paths: dict | None) -> str:
    """The block of the critic's prompt that says where the iteration's and the session's records are: "" where
    no directory is named."""
    # Where the records are, so the critic reads them instead of searching for them (a `find /` over network
    # storage can run without end).
    paths_block = ""
    if paths and paths.get("iteration"):
        paths_block = (
            f"### Where the records are\n"
            f"This iteration: `{paths['iteration']}` (bench_output.json, patch.diff, the server log's tail)\n"
            + (f"The session: `{paths['session']}`\n" if paths.get("session") else "")
            + "Everything you need is above or under these directories. Never search the filesystem for "
            "them (`find /`, `grep -r /`): over network storage that runs for hours.\n\n"
        )
    return paths_block


def _build_critic_prompt(
    state: CampaignState, iteration: int, shown: _Shown, gated: _Gated, form: _CriticForm = _BUILT_IN_FORM
) -> str:
    obj = state.metric_name or _DEFAULT_METRIC
    direction = state.metric_direction or "max"
    best = state.best_metric
    critic_instructions = _critic_instructions(form.template)
    constraints_block = _critic_rules_block(gated.constraints)
    agent_block = _critic_agent_block(shown.agent_output)
    bundle_line = _critic_bundle_line(shown.bundle)
    accuracy_line = _critic_accuracy_line(shown.accuracy)
    # Each block of evidence is bounded (``CRITIC_BOUNDS``): the critic reads the rest where the note says.
    paths = form.paths
    here = f"`{paths['iteration']}/" if paths and paths.get("iteration") else "the iteration's directory, `"
    git_diff = _bounded(shown.git_diff, CRITIC_BOUNDS["diff"], f"{here}patch.diff`, or `git show` in the workspace")
    bench_text = _bounded(json.dumps(shown.bench_output, indent=2), CRITIC_BOUNDS["bench"], f"{here}bench_output.json`")
    response = _bounded(
        str(shown.correctness.get("response", shown.correctness.get("error", _NOT_KNOWN))),
        CRITIC_BOUNDS["response"],
        f"{here}correctness_output.json`",
    )
    out_of_tree_block = _bounded(shown.out_of_tree_block, CRITIC_BOUNDS["out_of_tree"], "in the iteration's records")
    arm_block = _bounded(shown.arm_block, CRITIC_BOUNDS["arm"], "in the iteration's records")
    paths_block = _critic_records_block(paths)
    return (
        f"{critic_instructions}\n\n"
        f"---\n\n"
        f"## Evidence for Iteration {iteration}\n\n"
        f"{paths_block}"
        f"### Gate decision (already applied — you may only downgrade)\n"
        f"**{gated.gate_decision}** — {gated.gate_reason}\n\n"
        f"### Claim\n"
        f"Declared intent: **{resolve(gated.claim_class).name}**\n"
        f"Change: {gated.change}\n"
        f"{bundle_line}\n"
        f"{constraints_block}"
        f"### Objective\n"
        f"Metric: `{obj}` (direction: {direction})\n"
        f"Current best: {best}\n"
        f"Threshold for a class-B claim: {gated.threshold}x\n\n"
        f"### Validator Integrity\n"
        f"{'PASS' if gated.integrity_ok else 'FAIL'}: {gated.integrity_reason}\n\n"
        f"### Correctness\n"
        f"Passed: {shown.correctness.get('passed', False)}\n"
        f"Response: {response}\n"
        f"{accuracy_line}\n"
        f"{arm_block}"
        f"{agent_block}"
        f"{out_of_tree_block}"
        f"### Git Diff\n"
        f"```diff\n{git_diff}\n```\n\n"
        f"### Bench Output\n"
        f"```json\n{bench_text}\n```\n\n"
        f"{_request_accounting(shown.bench_output)}"
        f"Now decide: UPHOLD, REVERT or RECHECK."
    )


def _num(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _request_accounting(bench_output: dict) -> str:
    """The critic's Check 3 input: the measured window's successes against the window's own total. A replay's
    warmup phase is not the window, and its requests are not failures (AgentX: the aggregate's total includes them,
    its successes do not)."""
    ok, total = bench_output.get("num_requests_successful"), bench_output.get("num_requests_total")
    window, warm = bench_output.get("num_requests_measured"), bench_output.get("num_requests_warmup")
    if not _num(ok):
        return ""
    if not _num(window) and _num(warm) and _num(total):
        window = total - warm
    if _num(window) and window > 0:
        failed = max(window - ok, 0)
        text = (
            f"{int(ok)} of {int(window)} requests in the measured window succeeded "
            f"({100.0 * failed / window:.1f} % failed)."
        )
        if _num(warm) and warm:
            text += f" {int(warm)} warmup requests ran before the window: neither successes nor failures."
    elif _num(total):
        text = (
            f"The bench reports {int(ok)} successful of {int(total)} in all, and no total for the measured window. "
            f"The total may include a warmup phase the window does not count: a gap that is the same in every "
            f"run is that warmup, not failures."
        )
    else:
        return ""
    return f"### Request accounting (the harness's reading, for Check 3)\n{text}\n\n"


def _inside(container: str) -> bool:
    """Whether ``container`` is one a command can be run in with ``docker exec`` (not this host itself)."""
    from arbor.execute.workspace import HOST

    return bool(container) and container != HOST


def _or_inside(container: str, port) -> str:
    """For a prompt's wait on the server's health from this host: ask inside the container too, when there is one."""
    return (
        f" || docker exec {container} curl -sf http://localhost:{port}/health >/dev/null" if _inside(container) else ""
    )


def _dq(value) -> str:
    """``value`` as one shell word for the bench command: in double quotes, as the command has always written it,
    when nothing in it is special there; else quoted as the shell needs. A value with a double quote of its own (a
    JSON object) ended its quotes early before, and the bench read another value than the server was started with."""
    value = str(value)
    return f'"{value}"' if not any(c in value for c in '"\\$`') else shlex.quote(value)


#: The bench turn's rule for the pinned validators: the integrity check reads the pinned files, never what ran.
PINNED_VALIDATOR_RULE = (
    "\nThe pack's validator files (its `protected` paths, the pack's bench script among them) are pinned: never\n"
    "edit one, and never run a copy you changed. If the pack's bench fails as written, do not patch it: stop and\n"
    "say `BENCH_FAILED: <the error>`, so the operator fixes the pack.\n"
)


# The server agent's steps that do not depend on where the server runs: the same
# text in the container's prompt and in component mode's.
_NEVER_WEAKEN = (
    "3. **Never weaken a performance-affecting flag to get the server up.**\n"
    "   `--max-num-batched-tokens`, `--max-num-seqs`, `--max-model-len`,\n"
    "   `--gpu-memory-utilization` and the speculative config define WHAT IS BEING\n"
    "   MEASURED. The baseline was taken with the configured values; a server that\n"
    "   only starts with smaller ones produces a number that cannot be compared to\n"
    "   it, and reporting that number as the iteration's result is worse than\n"
    "   reporting no number at all. If the configured values crash, say\n"
    "   `SERVER_FAILED: <reason>` and stop. Reducing them to reach a green health\n"
    "   check is never the right answer.\n\n"
)


def _server_ready_steps(config: dict, port, container: str = "") -> str:
    inside = (
        f"   If the port does not answer from this host though the server is up (the container has a network "
        f"of its own, or runs on another node), put `docker exec {container}` in front of each `curl`.\n"
        if _inside(container)
        else ""
    )
    return (
        f"4. Once `/health` returns OK, send 3 real inference requests to confirm the server handles actual load:\n"
        f"   ```bash\n"
        f"   for i in 1 2 3; do\n"
        f"     curl -sf http://localhost:{port}/v1/chat/completions \\\n"
        f"       -H 'Content-Type: application/json' \\\n"
        f'       -d \'{{"model":"{config.get("model_name", "")}","messages":[{{"role":"user","content":"say hi"}}],"max_tokens":10}}\' \\\n'
        f"       && echo OK || echo FAIL\n"
        f"   done\n"
        f"   ```\n"
        f"   If any request fails or the server crashes, investigate the server log, fix the root cause, and restart.\n"
        + inside
        + "\n5. When health passes AND inference requests succeed, say:\n"
        "   ```\n"
        "   SERVER_READY\n"
        "   ```\n"
        "   If you cannot get it stable after 3 restart attempts, say:\n"
        "   ```\n"
        "   SERVER_FAILED: <reason>\n"
        "   ```\n"
    )


def _component_kill(pid_file) -> str:
    """The one way an agent stops the server in component mode: its process group."""
    return f"kill -TERM -- -$(cat {shlex.quote(str(pid_file))})"


def _component_rules(config: dict) -> str:
    """What every agent is told in component mode (docs/component-mode.md).

    Each rule closes a failure a host's sandbox guards against: stopping the host's
    servers with a pattern pkill, running on cards outside the lease, and loading
    kernel tables from paths outside the workspace, which the host never merges.
    With a named container (``component.server_on_host`` is false) the rules about the PID file,
    docker and the GPU masks give way to one about the container: the server runs in it.
    """
    session = component.session_root(config)
    pid_file, _ = component.server_paths(session)
    host = component.block(config).get("host") or "a host"
    container = config.get("docker_container", "")
    serving = (
        (
            f"- Stop the server only with `{_component_kill(pid_file)}`: its own process group, by "
            f"the PID its launch wrote. Never `pkill`, `killall` or `pgrep` by pattern, and never "
            f"`kill -9`: the other servers on this node are the host's, and a server killed with "
            f"SIGKILL leaks its GPU memory.\n"
            f"- Never run `docker`: there is no container. The server and the bench run on this host.\n"
            f"- Never set `ROCR_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES` or `CUDA_VISIBLE_DEVICES`, in "
            f"`arbor/config.json` or on a command line: the host sets them for its GPU lease, and "
            f"the harness drops them from the launch.\n"
        )
        if component.server_on_host(config)
        else (
            f"- The workspace, the server and the bench are in the container `{container}`: reach them "
            f"with `docker exec {container}`. Never stop, remove or recreate it, and leave every other "
            f"container and process on this node alone: they are the host's.\n"
        )
    )
    return (
        f"## HARD CONSTRAINTS — Arbor runs inside {host}\n"
        f"The host owns this node: its GPUs, the other servers on it, and the clock. These "
        f"rules override anything the pack's knowledge or a skill says.\n"
        f"{serving}"
        f"- Use only port {config.get('port', _DEFAULT_PORT)}.\n"
        f"- A kernel-table variable (`AITER_CONFIG_*`) whose value is a `:`-separated list was "
        f"given by the host: its default-table copies first, then the start's tuned rows, last. "
        f"Add to it, never replace it. Keep every part in order and append your own rows file, "
        f"holding only shapes the given parts do not (aiter refuses a shape listed twice). To "
        f"retune a shape the start's rows hold, put your own copy in place of the start's rows "
        f"file: those rows less the shapes, plus your new rows. Never drop or edit the "
        f"default-table parts: without the start's rows the first A/B measures a regression.\n"
        f"- Keep every file you write in the workspace (`{config.get('workspace_root', '')}`) or "
        f"the session (`{session}`), never in /tmp or anywhere else: a kernel table or tuning "
        f"file outside the workspace is not there when the host merges the change.\n"
    )


#: What the server's wait can say, for the prompt (arbor/policy/waits.py ``server_script``).
SERVER_WAIT_WORDS = (
    "`HEALTHY`, `EXITED` (the server's process is gone: the log says why) or `TIMEOUT` (still "
    "neither when the wait's time is up, which is near the end of this turn's: read the log and "
    "report what it shows, without waiting again)"
)
#: A server turn may start the server more than once (a flag it had to take out), and waits for each start.
SERVER_WAIT_ONCE = "start it once for each start of the server"
#: What a wait leaves of its turn's time for the turn to read the log and report (``_wait_bound``).
WAIT_MARGIN_S = _TWO_MINUTES_S
#: And the bench's (``bench_script``).
BENCH_WAIT_WORDS = (
    "`WRITTEN` (the bench's output file is there), `ENDED` (the bench's process is gone without one) or `TIMEOUT`"
)


def _wait_bound(config: dict, phase: str, floor_minutes=None) -> float | None:
    """How long a turn's wait script runs at most: the turn's own cap or bound when it has one, less a margin
    (``WAIT_MARGIN_S``, a tenth of a short turn's, and never less than one pass of the script can take past its
    bound), else the script's default. A wait that ran to the turn's own end said ``TIMEOUT`` to a turn that was
    being ended: the word must leave the turn time to read the log and report. The bound is read between passes,
    and a pass whose every look hangs to its limit runs that much past it (``waits.pass_s``): with a margin
    shorter than that, a short turn was ended before its script spoke."""
    try:
        left = component.turn_seconds(config, phase, floor_minutes=floor_minutes)
    except Exception:  # a bound that cannot be read is no bound
        _logger.debug("a turn's bound was not read for its wait", exc_info=True)
        left = None
    if not left:
        return None
    left = float(left)
    margin = max(min(WAIT_MARGIN_S, left / _MARGIN_PARTS), _turn_waits.pass_s(_SERVER if phase == _SERVER else _BENCH))
    return max(_WAIT_FLOOR_S, left - margin)


def _component_server_prompt(config: dict, workspace: str, port) -> str:
    """The server agent's prompt in component mode: the launch on this host, its log and
    PID file in the session, and the component rules in place of the container's."""
    pid_file, log = component.server_paths(component.session_root(config))
    # The wait is the harness's (arbor/policy/waits.py), beside the PID file it reads.
    wait = _turn_waits.write(
        pid_file.parent,
        _turn_waits.SERVER,
        _turn_waits.server_script(
            port,
            process=_turn_waits.Process(pid_file=pid_file),
            pace=_turn_waits.Pace(bound_s=_wait_bound(config, _SERVER)),
            health_path=frameworks.get(config).health_path,
        ),
    )
    return (
        f"The harness has committed your change. Now start the server and confirm it is healthy.\n\n"
        f"{_component_rules(config)}\n"
        f"Workspace: `{workspace}`\n"
        f"Port: {port}\n"
        f"Server log: `{log}`\n"
        f"Server PID file: `{pid_file}`\n\n"
        f"## What to do\n\n"
        f"1. Start the server with this command. It carries the live `server_env` (as `env K=V ...`,\n"
        f"   without GPU masks) and `server_flags` from `{workspace}/arbor/config.json`, starts the\n"
        f"   server in a process group of its own, and writes its PID to the PID file:\n"
        f"   ```bash\n"
        f"   {_server_launch_cmd(config)}\n"
        f"   ```\n"
        f"   If you change `arbor/config.json` to get the server up, rebuild the command the\n"
        f"   same way: every `server_env` entry as `env K=V` in front of the server, every\n"
        f"   flag after it, inside the same `setsid bash -c 'echo $$ > <PID file>; exec ...'`.\n"
        f'   An entry written `{{"sha256": ...}}` stays off the command: the server takes that\n'
        f"   variable from the environment.\n"
        f"   A server started any other way is not the arm being measured, the harness reads\n"
        f"   the live process's env and flags by that PID, and only that PID can be stopped.\n\n"
        f"2. {_turn_waits.says(wait, SERVER_WAIT_WORDS, 'startup', SERVER_WAIT_ONCE)}\n"
        f"   Then read the log once with Bash and act on it:\n"
        f"   ```bash\n"
        f"     tail -30 {shlex.quote(str(log))}\n"
        f"   ```\n\n"
        + _NEVER_WEAKEN
        + f"4. If the log shows an error (invalid flag, missing module, OOM, crash), **fix it immediately**:\n"
        f"   - Invalid flag → edit `{workspace}/arbor/config.json` to remove or replace it\n"
        f"   - Missing module → remove the flag that requires it; check valid options with: `{frameworks.get(config).help_cmd()} 2>&1 | grep <flag>`\n"
        f"   - Stop a crashed server with `{_component_kill(pid_file)}`, wait until\n"
        f"     `kill -0 -- -$(cat {shlex.quote(str(pid_file))})` fails, then start it again with fixed flags\n\n"
        + _server_ready_steps(config, port)
    )
