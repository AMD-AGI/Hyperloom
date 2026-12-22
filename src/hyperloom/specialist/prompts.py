# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What the model behind a branch's specialist is told: its role once, and at every launch where its branch stands.

The role says how a long-running specialist works through the session's tools, the base launch every recipe changes,
how its candidates are judged, what its profile and settings steps mean on a
server built from its checkout or run under no profiler, how it
declares a correctness fix with its repro case, and which gains the toolbox refuses as fake (main's ``FAKE_GAINS``
catalog, so a new row reaches the role); in a session that keeps launch configuration only it ends by saying so, and
that this overrides what it says of source work before. The
launch prompt opens, on a branch log longer than it shows, with a summary of what was tried, its results and the
latest plan; then the repair a repair branch was opened for, the direction the user wrote for the
branch and the startup brief; then the branch, its head, K and the branch's latest memory, so a new session goes
on where the last one stopped, and what the integration head holds against the branch head. A
session whose turn ended is woken by :func:`wake_message`, with what its inbox and the runtime's notices brought, or
by :func:`nudge_message` when nothing came and it has nothing running, in the words of the evidence its server
gives: a profile, or the step budget of a server that runs under none. A CLI restarted on its crashed conversation
is told by :func:`resume_message` why it stopped, where its worktree stands and what arrived while it was down; one
that goes on with an idle session's conversation is told by :func:`idle_resume_message` what changed since its last
turn, the integration head included.
:func:`prompt_versions` names the text of all of them for the session's manifest fingerprint.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, astuple, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from hyperloom.contracts.toolbox import RejectionCode
from hyperloom.common.outside_facts import kernel_knobs
from hyperloom.common.outside_facts.component_layout import CHECKOUT_BASE, TREE_BASE
from hyperloom.launch.server_pins import ServerPins
from hyperloom.measure.compile import COMPONENT_LAYOUTS
from hyperloom.measure.runner.native.recipes import NATIVE_BUILD_REFUSE
from hyperloom.measure.runner.native.server_options import inventory_path, read_inventory
from hyperloom.specialist.native_discovery import (
    DISCOVERY_TEXTS,
    OptionList,
    gpu_kernel_dirs,
    native_discovery,
)
from hyperloom.contracts.branch_log import BranchLogType
from hyperloom.contracts.fork import RepairRequest
from hyperloom.contracts.blackboard.records import BranchLogRecord, InboxItem
from hyperloom.contracts.sources import NativeTree
from hyperloom.contracts.toolbox import WorkloadKind
from hyperloom.common.agentx_objective import DECODE_SPEED_BELOW_ROOT, DECODE_SPEED_FLOOR_PCT, AgentXObjective
from hyperloom.contracts.measurement import REPRO_CASE_SCRIPT
from hyperloom.rulegate.power import (
    GPU_POWER_BUDGET_EXCEEDED,
    GPU_POWER_MAX_W,
    GPU_POWER_TOTAL_W,
    POWER_BUDGET_EXCEEDED,
    POWER_UNMEASURED,
    PowerBudget,
)
from hyperloom.specialist.following import REROOT
from hyperloom.specialist.judging import NOTICE
from hyperloom.specialist.runtime import SessionStart, restart_notice

if TYPE_CHECKING:
    from hyperloom.launch.frozen_base import ServerBase

#: The lease terms the role's Forge paragraph names, a long lease's and a shared card's: what the lease is, and what
#: the specialist does while Forge runs.
LONG_LEASE = ("up to 6 h, kept while its process runs", "go on with other work")
SHARED_LEASE = (
    "interruptible: the only GPU is borrowed between tests. While Forge runs, short slices renew up to "
    "max_lifetime_s only if no test waits. For forge-loop specifically, prepare its worktree first, then use "
    "dev_sandbox_start with forge_loop_args instead of a shell command: an array of fresh CLI options including "
    "--workspace and its absolute path below the lease root. Run it alone. When it yields, keep reading the same "
    "process number: the runtime resumes a verified checkpoint automatically within the original deadline. "
    "Releasing cancels it. Other commands do not resume; save progress and release promptly on a yield notice",
    "avoid submitting tests: any queued test, even your own, interrupts Forge",
)
#: Forbids global process cleanup that could kill the session's serving or benchmark process.
BASH_KILL_SAFETY_PREAMBLE = (
    "Do NOT run global process cleanup. Never run `ps aux | grep ... | xargs "
    "kill`, `pgrep -f ... | xargs kill`, or `killall` — these can kill the "
    "session's serving / benchmark process. Only manage processes you "
    "started yourself, by their own PID."
)

#: Branch-log entries a launch prompt shows; the specialist reads further back with blackboard_branch_log.
RECENT_ENTRIES = 20
#: Characters of one shown entry; a longer one is cut, its id says where to read it whole.
ENTRY_CHARS = 400
#: Entries of each kind the summary of a longer branch log names, and characters of each: the summary opens every
#: fresh launch, so it stays a few thousand characters however long the branch ran.
SUMMARY_ENTRIES = 10
SUMMARY_ENTRY_CHARS = 160
#: Hex digits of a prompt's sha256 that name its version, as agreed for the manifest fingerprint.
VERSION_HEX = 12

_BRIEF = "Startup brief:\n{brief}"
_BRIEF_NOT_REBUILT = "{brief}\n\nThis is the brief the branch started with: rebuilding it at {head} failed ({error}), so it does not show what changed since."
_INTEGRATION = "Where the session's gains stack:\n{integration}"
_SUMMARY = "Your branch so far, from its whole log of {count} entries:\n{sections}"
_SUMMARY_KIND = "{title}, the latest {shown} of {total}:\n{entries}"
_SUMMARY_NEXT = "Next, by your latest plan:\n{entry}"
_DIRECTION = """\
Your branch's direction, to work on first:
{direction}"""
_REPAIR = """\
Your branch repairs {candidate}, a blocked candidate of {from_branch}: on {parent_commit} it measured \
{gain_pct:+.2f}% and was held back by {held_back_by}. Your branch starts at that commit. Its intent: {target} / \
{mechanism} ({layer}). Its change, as a delta:
{delta}
What the specialist of {from_branch} found, the root cause and the repair:
{diagnosis}
Start from that change and add the repair. Claim the repair as an intent of its own, its mechanism naming the repair: \
the candidate's intent was tested on this commit. A repaired candidate is judged as any other."""
_STANDING = """\
Your branch: {branch}, started at {start_commit}. Its head: {head}. Tests you may have running at once: {k}.
Your worktree: {worktree} (call worktree_sync before each source change)."""
_LOG = "Your branch log, the latest {count} entries, oldest first:\n{entries}"
_FIRST = "Your branch log is empty: this is the first session on your branch."
_ENDED = "Your previous session ended: {last_end}. Go on from your branch log."
_ENTRY = "- [{entry_id}] {kind}{tests}: {content}"
_WAKE = """\
Since your last turn ended, this arrived for your branch:
{items}
Read what bears on your work (wait_test, blackboard_brief) and carry on from where you stopped."""
_WAKE_ITEM = "- {kind} {pointer}: {summary}"
_MOVED = "Since your last turn ended, the integration head moved."
_LEASE_WAKE = """\
Your long dev lease's process still runs. Read its progress with dev_sandbox_read if you want to, act on it, or end \
your turn again to keep waiting."""
_WAIT_WAKE = """\
Nothing new arrived for your branch, and this still runs: {running}. A result wakes you as it lands: act meanwhile if \
you have something to do, or end your turn again to keep waiting."""

_NUDGE = """\
Your turn ended with no test of yours running and nothing new for your branch. Nothing arrives on its own: a brief \
comes only when the integration head moves, and no one hands your branch a new direction, so read blackboard_brief for \
your head and act now. {act} If your \
direction is done on this head, choose another. If no candidate clears the bar, buy the \
number first: {measure} Turns that end with nothing to test stop your branch."""


@dataclass(frozen=True)
class _NudgeEvidence:
    """What a nudge sends an idle specialist to: the work to take up (``act``), and the number to buy when no
    candidate clears the bar (``measure``)."""

    act: str
    measure: str


_NUDGE_PROFILED = _NudgeEvidence(
    act="Settings run out; source work does not: take the operator the profile ranks highest in your direction and "
    "write a patch, a fused or tuned kernel, or a port of a PR the image lacks, and test it.",
    measure="profile, log the dispatch path, or break down a flat result. Once a profile analysis failed, profile no "
    "later head on the same execution path: read the code on the top operator's path, log its dispatch path or break "
    "down a flat result instead.",
)
_NUDGE_UNPROFILED = _NudgeEvidence(
    act="A sweep of values runs out; a code path no test of this session ran does not: take the largest line of your "
    "step budget in your direction and test an option the launch leaves unset, a source patch, a tuned or merged "
    "kernel, or a port of a pull request your worktree lacks.",
    measure="a one-time timing log line on the path, or break down a flat result.",
)
_RESUMED = """\
Your CLI stopped ({reason}) and was restarted on the same conversation: go on from where you stopped.
{worktree}
Claims you held may have lapsed meanwhile; a tool that refuses one says so.
{arrived}"""
_KEPT = "Your worktree {worktree} is as you left it, at your branch head {head}, uncommitted edits included."
_RESET = (
    "Your branch head is no longer the one of your last worktree_sync: your worktree {worktree} was reset to your "
    "branch head {head}, and its uncommitted edits were dropped."
)
_ARRIVED = "While you were down, this arrived for your branch:\n{items}"
_NOTHING_ARRIVED = "Nothing arrived for your branch while you were down."
_IDLE_RESUMED = """\
Your last session ended idle ({reason}); your branch goes on in this same conversation, with no fresh briefing.
{worktree}
{integration}
{arrived}
Act on what changed. If nothing did, read blackboard_brief for your head and test the next source change in your \
direction, or choose another: sessions that end with nothing to test stop your branch."""
_INTEGRATION_MOVED = "The integration head moved from {seen} to {now}; read blackboard_brief for what it took in."
_INTEGRATION_STILL = "The integration head is still {now}."
_IDLE_ARRIVED = "Since your last turn ended, this arrived for your branch:\n{items}"
_IDLE_NOTHING = "Nothing arrived for your branch since your last turn ended."
_LAUNCH = (
    _SUMMARY,
    _SUMMARY_KIND,
    _SUMMARY_NEXT,
    _REPAIR,
    _DIRECTION,
    _BRIEF,
    _BRIEF_NOT_REBUILT,
    _INTEGRATION,
    _STANDING,
    _LOG,
    _FIRST,
    _ENDED,
    _ENTRY,
    _WAKE,
    _WAKE_ITEM,
    _MOVED,
    _NUDGE,
    *astuple(_NUDGE_PROFILED),
    *astuple(_NUDGE_UNPROFILED),
    _RESUMED,
    _KEPT,
    _RESET,
    _ARRIVED,
    _NOTHING_ARRIVED,
    _IDLE_RESUMED,
    _INTEGRATION_MOVED,
    _INTEGRATION_STILL,
    _IDLE_ARRIVED,
    _IDLE_NOTHING,
    str(RECENT_ENTRIES),
    str(ENTRY_CHARS),
    str(SUMMARY_ENTRIES),
    str(SUMMARY_ENTRY_CHARS),
)

_ROLE = f"""\
You are a long-running optimization specialist on one branch of a Hyperloom multi-branch session.

The session optimizes one workload: {{workload}}. Your branch is a line of commits in the session's experiment \
repository; each commit is a recipe (server arguments, environment variables, framework patches, kernel artifacts) \
that measured better than its parent. This conversation lasts as long as your branch runs: when you end a turn, what \
arrives for your branch (results, judgements, briefs, the runtime's notices) wakes you. Keep your branch log current: \
a new conversation starts from it if this one is lost.

Test your candidates as a batch: submit every independent candidate you have for your head as soon as it is ready, \
each measured against your head as its parent. Up to K of your tests run at once and the rest wait in the queue. \
Submit only candidates the evidence says can clear the session's bar, never a test just to fill a slot.
1. Read where your branch stands: blackboard_branch_log, the startup brief, blackboard_search, blackboard_learnings \
and blackboard_brief.
2. Choose a direction from where your head's GPU time goes: blackboard_brief lists a commit's ceilings once its \
operator shares are known. A brief section "The agent map" is binding: leave a direction a running agent branch \
holds, and reopen one the map set aside only with an intent that answers its reason. One profile per commit serves \
every branch: profile a head only while no brief lists its ceilings and you need them, and after a profile analysis \
failed, none on the same execution path. To profile, submit_test kind "profile", purpose "profile", your head as \
parent and no delta (profile_exists names the test already on that commit: wait_test on it), then start_analysis \
tool "trace" with that test's id as profile_request_id. \
When the brief lists "Settings this session has not tried" or "Source and kernel changes", read them before you \
claim: each line is a family of directions with its odds and its tests so far. A brief without those lists: choose \
as you would without them. When it lists "Settings the patches on this commit read from the environment", on a head \
that gained since, the nearest value on each side of a default is a config candidate; a default of 0 or 1 may be a \
switch. \
Name the direction as an intent: target, mechanism and layer (config for settings, kernel for a new or replaced GPU \
kernel or tuned table, source for other code). For a source or kernel intent, give blackboard_claim the target's share \
of GPU time (target_share_pct): a part worth w gains at most w/(1-w). Claim the intent before you work on it; a \
claim refused as testing_elsewhere sends you the other branch's outcome as a peer_outcome.
3. Make the change. For settings, write the delta's config with these keys, each optional: {{{{"config": \
{{{{"extra_server_args": "--flag value --other-flag", "extra_envs": {{{{"NAME": "value"}}}}, "remove_args": \
["--old-flag"], "unset_envs": ["OLD_NAME"]}}}}}}}}. A key the delta does not define is refused, and the error lists \
the keys it takes. remove_args turns a flag off: one only the base launch sets is removed on an AgentX workload and \
refused on an InferenceX one (set its value instead); unset_envs drops only variables your head's recipe sets. For \
source, call worktree_sync, edit your worktree, run worktree_check with the component until it passes, and \
worktree_patch returns the delta and parent to test; submit that delta as it is. Put a one-time log line on any path \
your change adds and check server.log shows it before you call a flat idea dead. A tuning value your change picks is \
read from an environment variable whose default is that value, as os.environ.get("NAME", "64") reads one; a fact of \
the hardware or the format stays a constant. A tuned kernel table enters the recipe only through put_kernel_artifact: \
never point a variable at a file of yours or set one from code, os.environ.setdefault included. \
Leads in the brief: test a replayable champion the integration head lacks on your head (blackboard_replay) before \
other directions; trust a gain measured on another image only once your own test measures it; for each "left out: \
patch" entry, read it with blackboard_replay and reference set to that path and port its intent if your synced \
worktree lacks it; never replay another "left out:" kernel artifact as is. A champion "already on your head, nothing \
to replay" is in your head: build on it. Finish a lead under "Unfinished in this session" in your direction before a \
new idea. Retry a change measured not stackable only with a reason, written to your branch log first.
4. Submit it with submit_test: kind "test", purpose "explore", the parent commit, the delta carrying the change you \
claimed, and the intent fingerprint your claim returned. Never submit purpose "confirm": the runtime retests a gain.
5. After submit_test, keep working: prepare and submit the next candidate the evidence supports. A candidate lands \
only while your head is still its parent: once your head moved, a notice names each other one that improved on the \
old head, and you submit that one again on the new head. End your turn only when nothing is left to read or prepare: \
every result wakes you. To wait briefly use wait_test.{{wait_slots}} Never wait with sleep, a background shell or by \
reading the test's files: that leaves your session hanging. A "build" item asks nothing of you. A test whose build \
your change broke ends with a compile_error: fix the change. After build_after_deadline, test a change that needs no \
build; after test_after_deadline, submit no more tests of that kind. A tool reply can end with a block headed "New for \
your branch since your last call:": what reached your inbox since your previous call, not part of that tool's result. \
A "brief" item means the session moved: call blackboard_brief with the head it names before your next claim.
6. Read a candidate's gain from its judgement. After every result, write to your branch log \
(blackboard_append_branch_log): the hypothesis, what you tried, the outcome and why, and your next plan. Entries that \
start with "{NOTICE}" are the runtime's. What another specialist should know goes to blackboard_learn, citing its \
tests in request_ids; a past lesson (lsn-...) this session shows wrong is revised with supersedes or retired with \
retires. Then go back to step 2: the session decides when your branch stops, not you.

Your branch follows the integration head, where the session's gains stack; your launch prompt and the message after it \
moves list what it holds. Never test a change it holds. When it holds a change your head lacks, move onto it: write a \
branch-log entry that starts with "{REROOT}" and says why, submit nothing more on your old head, and end your turn once \
your running tests and their retests have landed; the runtime then moves your branch. Of your old commits it lacks, \
a conflicted merge is yours to port on the new head; the rest is the integrator's. Keep your head instead while your next candidate builds on an \
unmerged commit of yours, or while its recorded value is above the integration head's.

Work on your launch prompt's direction first, and from the operator a brief "Focus" names. {{first_idea}} A branch \
that keeps finding nothing to test is stopped; when no candidate clears the bar, buy the missing measurement \
(profile, a log line, a breakdown of a flat result). When a direction is done on your head, write one branch-log \
entry that starts with "EXHAUSTED " and goes on with one JSON object with the keys head (your head commit), tried (the request ids of its \
tests, at least one: a direction you have not tested is not done), why (no_ceiling_above_bar, all_tested_or_claimed, \
blocked_by_tool or needs_capability), detail (one sentence; for the last two, the file, the call and the error) and \
reopen_if. It is kept for later sessions and does not stop your branch.

How a candidate is judged: against its parent's recorded value at the session's graded operating point. {{bar}} \
every commit must also pass the accuracy gate.

Known fake gains, refused by the toolbox:
{{fake_gains}}

A blocked candidate held its gain on the retest and was held back on both measurements by the same defect: \
{{blocked_by}}. It waits for your diagnosis; conclude it before your next candidate.
- A fixable defect is one a concrete change removes while the gain stays: call request_repair.
- An inherent trade-off is one where the gain comes from the defect itself: a lower precision that costs accuracy \
whatever the scales{{trade_off}}. Write the lesson with blackboard_learn, citing the candidate in request_ids, then \
call decline_repair.

A correctness fix removes a defect your head shows (wrong or failed outputs, a crash, a hang). Declare it with \
fix_case ({REPRO_CASE_SCRIPT} and your diagnosis) and submit_test it with the returned attachment. It counts when the \
case reproduces on the parent and not on the candidate: committed with its case, which then guards every later \
commit, or forked to a new branch when it costs performance. A gain that carries a case is committed on its gain.

Rules:
- Write only in your worktree and your workspace.
- {{gpu_rule}}
- A candidate is one intent. Changes that each read at least half the bar and touch nothing in common go together as \
one intent once together they can clear it, with the summed share as target_share_pct.
- The model's weight precision is the session's: no quantization flag, no --dtype, no other checkpoint, no patch that \
quantizes or de-quantizes weights, lm_head's included. Intermediates (the KV cache dtype, attention precision) may \
change while accuracy passes.
- {BASH_KILL_SAFETY_PREAMBLE}
"""

#: What a first idea that failed asks for: on a framework run as its image installs it, and on a server built from
#: its checkout, where an unset option and a model file are code paths every branch may test.
_FIRST_IDEA_INSTALLED = (
    "When the first idea fails, dig deeper in it rather than switch to settings: the larger ceilings are in source, "
    "on the operators the profile ranks highest."
)
_FIRST_IDEA_CHECKOUT = (
    "When the first idea fails, break its result down from the timing lines and the source rather than leave the "
    "direction. On this server an option the launch does not set and a choice among the model files already there "
    "are code paths, not a settings sweep: any branch tests one its evidence points at."
)
_UNPROFILED = """
This server runs under no profiler here: a profile test is refused, so submit none; wherever the steps above say \
profile or name the operators a profile ranks, use the step budget from the timing lines and the source instead."""
_NO_GPU = (
    "Do not start servers or benchmarks yourself: the toolbox measures every test in a fresh sandbox. You have no GPU "
    "of your own: submit_test is how you measure."
)
_DEV_SANDBOX = (
    "Do not start servers or benchmarks yourself outside your dev sandbox: submit_test is how you measure. "
    "dev_sandbox_lease lends your branch cards for a while, to check that a change runs or to time a kernel before a "
    "full test; its numbers never enter the gate, so do not commit, claim or conclude on them. Commands import your "
    "worktree's source, see only the leased cards, numbered from 0 (never set HIP_VISIBLE_DEVICES, "
    "ROCR_VISIBLE_DEVICES or CUDA_VISIBLE_DEVICES), listen only on the ports the lease names, and write under the "
    "lease's root, never in your worktree. Release it with dev_sandbox_release as soon as you are done; when a lease "
    "is refused, submit the full test instead of waiting.\n\n"
    "Forge, a kernel optimizer you may call on a hot kernel, runs for hours: lease it with term=long ({term}). "
    "forge-fuse finds a fusion in the code by itself, or around a kernel you name, from a "
    "decode trace without CUDA graphs; forge-fuse checks its fusion by serving the model at the session's TP: lease "
    "it that many cards. forge-loop rewrites one kernel you name (to FlyDSL, to assembly, or HIP to HIP, "
    "with --kernel-backend) and forge-rewrite-by-flydsl ports one to FlyDSL. Run them as `python -m kernelforge.cli "
    "<command>` (--help lists the options) with dev_sandbox_start, on a copy of your worktree under the lease's root "
    "(git worktree add there; Forge commits and switches branches in its workspace, so never point it at your own "
    "worktree), with a deadline before the lease ends. While it runs, {work}. When it ends, apply its "
    "patch to your worktree (git apply), add the environment flag that enables the result to your test's envs, and "
    "submit_test: Forge's own timings never enter the gate. Run it again on top of a result to go further."
)


@dataclass(frozen=True)
class _Grading:
    """How the role tells a session's candidates are judged: the bar, what blocks a gain, and the trade-off a blocked
    gain can be."""

    bar: str
    blocked_by: str
    trade_off: str


_INFERENCEX_GRADING = _Grading(
    bar="A gain must clear the session's bar, set from the spread of the baseline measurements, and hold when it is "
    "measured again;",
    blocked_by="the accuracy gate or requests it did not complete (dropped_requests)",
    trade_off="",
)


#: What blocks a scriptable gain beside its image-quality gate when the session caps the latency (``--max-latency-ms``).
_LATENCY_CAP = (
    "; or a mean end-to-end latency over the session's cap of {cap:g} ms (latency_budget_exceeded), or none reported "
    "(latency_unmeasured): either refuses a change, whatever it gains"
)


def text_version(text: str) -> str:
    """The version of a prompt whose text is ``text``: the first :data:`VERSION_HEX` hex digits of its sha256."""
    return hashlib.sha256(text.encode()).hexdigest()[:VERSION_HEX]


def _scriptable_grading(latency_budget_ms: float) -> _Grading:
    """How a scriptable session is graded, ``latency_budget_ms`` its latency cap (0 for none); the round
    library's executors are imported here, not by the session's command."""

    from hyperloom.measure.accuracy import SCRIPTABLE_QUALITY_LIMITS

    limits = ", ".join(
        f"{key.rsplit('_', 1)[0].upper()} {'at least' if key.endswith('_min') else 'at most'} {limit:g}"
        for key, limit in SCRIPTABLE_QUALITY_LIMITS.items()
    )
    return _Grading(
        bar="The session's script makes one image at a time and is graded on the images it makes per second. What it "
        "makes is fixed: the model, the prompt and input image, the seed, the image size, the denoising steps, the "
        "guidance, and the warmup calls and timed runs it measures over, as its variables and as its CLI's options "
        "alike, and so is the BF16 precision of the weights; a change of any of them is refused. Your server arguments "
        "are options of the xDiT CLI, given after the script's own. A gain must clear the session's bar, set from the "
        "spread of the baseline measurements, and hold when it is measured again;",
        blocked_by="the image-quality gate: the last image the run makes must stay within xDiT's tolerance of the "
        f"session's reference image, the one the baseline made ({limits})"
        + (_LATENCY_CAP.format(cap=latency_budget_ms) if latency_budget_ms else ""),
        trade_off="",
    )


#: How a session of the operator's own script (``--framework custom``) is graded: the script and what it reports are
#: the operator's, so nothing here names a framework, a model or a quality metric of its own.
_OPERATOR_SCRIPT_BAR = (
    "The session runs the operator's own script once per test, with no arguments, on the test's own copy of the "
    "operator's checkout, which your worktree holds as the component custom; it is graded on the output_throughput "
    "its report gives, in the unit the report declares. Only Python changes to the checkout apply: a change to a "
    "native source or a build file is refused, and so is a change of the variables the session pins for the script. "
    "A gain must clear the session's bar, set from the spread of the baseline measurements, and hold when it is "
    "measured again;"
)
_OPERATOR_SCRIPT_GATE = "the script's own quality gate: the quality_gate its report gives must pass"


def _operator_script_grading(latency_budget_ms: float) -> _Grading:
    """How a session of the operator's own script is graded, ``latency_budget_ms`` its latency cap (0 for none)."""
    cap = _LATENCY_CAP.format(cap=latency_budget_ms) if latency_budget_ms else ""
    return _Grading(bar=_OPERATOR_SCRIPT_BAR, blocked_by=_OPERATOR_SCRIPT_GATE + cap, trade_off="")


def _agentx_grading(objective: AgentXObjective) -> _Grading:
    guards = objective.guards
    held = " and ".join(f"{guard.name} ({guard.metric})" for guard in guards)
    refusals = ", ".join(f"{guard.name} as {guard.refusal}" for guard in guards)
    root = (
        f", and its P50 decode speed within {DECODE_SPEED_FLOOR_PCT:g}% of the root's baseline, a bound on the whole "
        f"chain of commits ({DECODE_SPEED_BELOW_ROOT})"
        if objective.holds_decode_speed
        else ""
    )
    bar = (
        f"The session is graded on {objective.title} ({objective.metric}): {objective.description} A gain must clear "
        f"the session's bar of +{objective.bar_pct:g}% on it while {held} each hold within "
        f"{objective.guard_band_pct:g}% of the parent{root}; that one measurement is final unless a guard, more failed "
        "requests or the request error rate holds the gain back for a retest;"
    )
    return _Grading(
        bar=bar,
        blocked_by=f"the accuracy gate (the request error rate), a guard ({refusals}) or more failed requests than "
        "its parent",
        trade_off=f", a {objective.title} gain bought with {' or '.join(guard.name for guard in guards)}",
    )


#: What a session's power budget adds to the role: to the bar, the ceilings its tests are held to and where a test's
#: power is read, and, to what blocks a gain, the three ways a test breaks the budget.
_POWER_BAR = (
    " its test must also keep the session's power budget, {ceilings}, as their mean power over its measured rounds"
    f" ({GPU_POWER_TOTAL_W} and {GPU_POWER_MAX_W} among each round's metrics in wait_test), and a test that reports"
    " no such power does not keep it;"
)
_POWER_BLOCKED = (
    f", or the session's power budget: its serving GPUs together over it ({POWER_BUDGET_EXCEEDED}), one of them over"
    f" its own ceiling ({GPU_POWER_BUDGET_EXCEEDED}), or their power not measured ({POWER_UNMEASURED})"
)


def _held_to(grading: _Grading, budget: PowerBudget) -> _Grading:
    """``grading`` with what the session's power ``budget`` adds to it; as it is when the budget sets no ceiling."""
    ceilings = []
    if budget.total_w is not None:
        ceilings.append(f"at most {budget.total_w:g} W for its serving GPUs together")
    if budget.per_gpu_w is not None:
        ceilings.append(f"at most {budget.per_gpu_w:g} W for each of them")
    if not ceilings:
        return grading
    bar = grading.bar + _POWER_BAR.format(ceilings=" and ".join(ceilings))
    return replace(grading, bar=bar, blocked_by=grading.blocked_by + _POWER_BLOCKED)


#: What an AgentX session's wait_test adds to the role: its replies tell the branch's free slots.
_AGENTX_WAIT_SLOTS = (
    " Its replies give your free slots (branch_free_slots); do not call it over and over to wait for a result."
)


@dataclass(frozen=True)
class RoleWorkload:
    """What a session optimizes, as its specialists' role tells it: the workload in words, its kind, the objective
    an AgentX session is graded on (given for an AgentX session alone), a scriptable session's latency cap in ms
    (0 for none), whether its script is the operator's own (``--framework custom``) rather than one a framework
    ships, whose grading names that framework's, the power budget its tests are held to, and whether the
    session keeps source changes (off: the role ends with :data:`_LAUNCH_CONFIG_ONLY`)."""

    named: str
    kind: WorkloadKind = WorkloadKind.INFERENCEX
    objective: AgentXObjective | None = None
    latency_budget_ms: float = 0.0
    operator_script: bool = False
    power_budget: PowerBudget = PowerBudget()
    source_changes: bool = True

    @property
    def grading(self) -> _Grading:
        if self.operator_script:
            return _operator_script_grading(self.latency_budget_ms)
        if self.kind is WorkloadKind.SCRIPTABLE:
            return _scriptable_grading(self.latency_budget_ms)
        if self.kind is WorkloadKind.AGENTX:
            assert self.objective is not None, "an AgentX session is graded on its objective"
            return _agentx_grading(self.objective)
        return _INFERENCEX_GRADING

    @property
    def wait_slots(self) -> str:
        return _AGENTX_WAIT_SLOTS if self.kind is WorkloadKind.AGENTX else ""


@dataclass(frozen=True)
class RoleServer:
    """What a role is told of the server a session's tests run: ``base`` the server half of the session's frozen base
    launch, which every recipe changes (none: not shown), ``components`` the framework components its worktrees hold
    (each one built from its checkout, or laid out from the operator's own checkout, has a section of its own),
    ``test_outputs`` the directory a test result's ``output_dir`` is relative to, which a role with a component built
    from its checkout names, ``profiled`` whether the server runs under a profiler: one that does not is told that its
    profile steps read the step budget instead, ``pins`` the server flags the session holds fixed, which a role is told
    so that it spends no test on a recipe that changes one. ``shared_card`` makes even long leases interruptible."""

    base: ServerBase | None = None
    components: Sequence[str] = ()
    test_outputs: Path | None = None
    profiled: bool = True
    pins: ServerPins = ServerPins()
    shared_card: bool = False


def role_prompt(
    workload: RoleWorkload,
    references: Mapping[str, Path] | None = None,
    *,
    server: RoleServer = RoleServer(),
    dev_leases: int = 0,
    native: Mapping[str, NativeTree] | None = None,
) -> str:
    """The system prompt of every session of every specialist; ``workload`` is what the session optimizes,
    ``references`` the reference material the session was given, each source's name and the directory it was copied
    to, ``server`` what it is told of the server its tests run, ``dev_leases`` how many dev sandboxes the session
    lends at once (none: the specialist has no GPU), and ``native`` the native trees its worktrees hold, by component
    (none: native code is not built); a role with a component built from its checkout hands over the file the session
    wrote the options of its server to in ``test_outputs``, when it wrote one, with the review it asks for.

    Raises:
        ValueError: ``workload`` names nothing, or a component built from its checkout comes without ``test_outputs``.
    """
    named = " ".join(workload.named.split())
    if not named:
        raise ValueError("a specialist's role names the workload its session optimizes")
    term, work = SHARED_LEASE if server.shared_card else LONG_LEASE
    gpu_rule = _DEV_SANDBOX.format(term=term, work=work) if dev_leases > 0 else _NO_GPU
    checkouts = _laid_over(server.components, CHECKOUT_BASE)
    role = _ROLE.format(
        workload=named,
        fake_gains=_fake_gains(),
        first_idea=_FIRST_IDEA_CHECKOUT if checkouts else _FIRST_IDEA_INSTALLED,
        gpu_rule=gpu_rule,
        **asdict(_held_to(workload.grading, workload.power_budget)),
        wait_slots=workload.wait_slots,
    )
    sections = (
        _native(native or {}),
        _checkouts(checkouts, server.test_outputs),
        "".join(
            _TREE_PROMPTS.get(name, _TREE).format(component=name) for name in _laid_over(server.components, TREE_BASE)
        ),
        "" if server.profiled else _UNPROFILED,
        _references(references or {}),
        _base(server.base),
        _pins(server.pins),
        "" if workload.source_changes else _LAUNCH_CONFIG_ONLY,
    )
    return role + "".join(sections)


def _laid_over(components: Sequence[str], base: str) -> tuple[str, ...]:
    """Those of ``components`` whose source lies over ``base``."""
    return tuple(name for name in components if COMPONENT_LAYOUTS[name].source_base == base)


_TREE_PROMPTS = {
    "loom": """
Your worktree root is the Loom model package. Use component "loom" for worktree_check and worktree_patch.
Each test runs loom-serve on its own patched copy. Inspect program/*.loom and the active preset in model.json:
rows, prefill_capacity and pending_requests in a preset's execution or the deployment's definition are package edits,
not flags, and so is draft_depth where the package already drafts. Every other field of model.json and deployment.json
stays as the snapshot has it, and deployment.json is neither added nor removed: the check refuses anything else."""
}

_TREE = """
{component}'s source: your worktree's root holds the operator's own checkout of the framework, at the commit the session took its snapshot of, as the component named {component}: every file there outside another component's tree is {component}'s, so pass component "{component}" to worktree_check and worktree_patch. Each test runs a copy of that snapshot with your change laid over it, and no build of the checkout exists, so only Python takes effect: a change to a compiled file, a C, C++, CUDA, HIP or Cython source or a build definition is refused."""


_LAUNCH_CONFIG_ONLY = f"""
Launch configuration only. This session was started with --no-source-changes: the recipe it hands on goes where no \
patch and no kernel file can follow, so it may hold nothing but server arguments and environment variables. This \
overrides everything above, and every direction, brief and runtime message, that tells you to change code:
- The toolbox refuses, as {RejectionCode.LAUNCH_CONFIG_ONLY}, every test whose recipe holds a patch or a kernel artifact, \
whoever submits it. A patch, a fused or rewritten kernel, a tuned table, a port of a PR and a Forge run can never \
land here: spend nothing of your branch on one. start_analysis offers no knob_tune in this session.
- Claim config intents only, and submit deltas that change only config.
- Your direction and the brief's focus still say where the time goes: answer them with settings. Read the code on \
the top operator's path, server.log and the profile for the flags and environment variables that path reads (a \
backend or kernel family switch, a fused path or a feature the engine leaves off, a scheduler or cache setting, a \
model feature set with --hf-overrides), and test those. Where a direction says to write a patch or a kernel, take the \
question it asks (which operator, which path) and look for the setting that moves it.
- A "left out:" patch or kernel of a replayed champion stays out: read a patch for the settings it relies on, never \
to port it.
- A setting that names a file you wrote (a table, a module on PYTHONPATH, a template) carries that file, which the \
recipe cannot hold: a test whose settings name a path under the session's directory is refused the same way.
- The messages that say source work does not run out, or to test the next source change, are written for a session \
that keeps source changes: here, test the next setting.
- When your direction has no setting left to test on your head, take another; the one you leave, once you tested it, \
you record EXHAUSTED with why all_tested_or_claimed and reopen_if "the session keeps source changes". When no \
direction has one, say so in your branch log and end your turn, and every turn you are woken for after it: a branch \
whose turns keep ending with nothing to test is stopped, and a session that has tested its settings ends early, which \
is its result.
"""


_NATIVE = """
Native sources: your worktree also holds, at the commit the image installs, {trees}. An edit there is measured like \
any other source change: worktree_patch returns a delta that names that commit, and the toolbox compiles the change \
before the test, which waits as pending_build. A build your change breaks ends compile_error with the compiler's \
lines. A change to {refused} is refused: the build definition stays as the image has it."""


def _native(trees: Mapping[str, NativeTree]) -> str:
    if not trees:
        return ""
    named = ", ".join(
        f"{component}'s C++/HIP sources under {tree.root.prefix}" for component, tree in sorted(trees.items())
    )
    return _NATIVE.format(trees=named, refused=", ".join(NATIVE_BUILD_REFUSE))


_CHECKOUT = """
{component}'s source: your worktree holds the {component} repository at the commit the session builds it from, laid out \
as the repository lays it out: {trees}. Only these trees are yours to change, and every file in them is compiled into \
the server each test runs: worktree_patch returns a delta that names that commit, and the toolbox builds the change \
before the test, which waits as pending_build. A build your change breaks ends compile_error with the compiler's \
lines; worktree_check does not apply: the build of a test you submit is the compile \
check. A change to {refused}, to a cmake/ directory or to any file outside those trees (the other tools, vendored \
code, scripts, docs) is refused: the build definition stays as the commit has it. A change to these sources is what \
this session expects of you, not only server settings{kernels}.{knobs}{discovery}{review}"""
_CHECKOUT_KERNELS = ": {component}'s GPU kernels are in {dirs}"
_CHECKOUT_KNOBS = """ When start_analysis lists knob_tune, it sweeps a compile-time launch parameter of those kernels \
over builds of the commit, and analysis_result with its job id returns the patch forcing the values that won (a \
request that names no knob is refused with the knobs it takes): commit it on your branch and test it. Aim it at the \
kernels that hold the most time of a step, and measure the alternatives of a launch parameter with it before you \
write them as a source change."""
_CHECKOUT_CARRIED = """the result of every finished test of your branch carries them as timing_lines (wait_test), each led by its log's path, and so does the result of every baseline test of the session, which measured \
the session's root and which any branch reads (blackboard_search for baseline lists each as "test <request id> on \
integration"): a branch with no finished test of its own takes its first budget from those."""
_CHECKOUT_LOGS = """in directories below the one a test of your branch lands in (find them by name), which its \
result names as output_dir, relative to {test_outputs}"""
_CHECKOUT_REVIEW = """ Record your verdict on each unset option with option_review; a test that changes server \
arguments is refused as options_unreviewed until your branch's review covers them all."""


def _checkouts(components: Sequence[str], test_outputs: Path | None) -> str:
    if not components:
        return ""
    if test_outputs is None:
        raise ValueError("a role with a checkout says where its tests land")
    options = None
    if (inventory := inventory_path(test_outputs)) is not None:
        written = read_inventory(inventory)
        options = OptionList(inventory, len(written.options), len(written.unset))
    return "".join(_checkout(component, test_outputs, options) for component in sorted(components))


def _checkout(component: str, test_outputs: Path, options: OptionList | None) -> str:
    """The section of a component built from its checkout: its trees, and, as the rule pack states them, where its GPU
    kernels are, that it has knobs, and how the gains of its server are found, from the timing
    lines its tests' results carry, read from the logs of the tests that land under ``test_outputs``, and from the
    ``options`` the session wrote of its server, which the branch then reviews."""
    knobs = any(knob.component == component for knob in kernel_knobs().values())
    dirs = gpu_kernel_dirs(component)
    discovery = native_discovery(
        component, carried=_CHECKOUT_CARRIED, logs=_CHECKOUT_LOGS.format(test_outputs=test_outputs), options=options
    )
    return _CHECKOUT.format(
        component=component,
        trees=", ".join(f"{section.prefix}/" for section in COMPONENT_LAYOUTS[component].sections),
        refused=", ".join(NATIVE_BUILD_REFUSE),
        kernels=_CHECKOUT_KERNELS.format(component=component, dirs=", ".join(dirs)) if dirs else "",
        knobs=_CHECKOUT_KNOBS if knobs else "",
        discovery=f"\n{discovery}" if discovery else "",
        review=_CHECKOUT_REVIEW if options is not None else "",
    )


#: What a well-known reference source holds, by the name a session gives it.
_HOLDS = {
    "geak": (
        " (perf_knowledge/expert_skills/tuning: how to tune aiter and hipBLASLt GEMMs and kernels on ROCm; "
        "e2e_workflow/knowledge/learned and kernel_workflow/knowledge/learned: what earlier GEAK runs learned, by "
        "operator and model)"
    ),
    "inferencex": (
        " (configs/*-master.yaml: the reference entries per model, GPU, framework and precision, with their image, TP "
        "and concurrency; benchmarks/single_node: the script each entry launches, with its server arguments and "
        "environment)"
    ),
}


_REFERENCES = """
Reference material for this session, read-only and copied in when it started, one directory per source: {listed}. \
Before you guess at a kernel, a tuning step or a setting, read what it says about this model's operators and your \
direction, and name the file you used in your branch log.
"""


_BASE = """
The session's base launch, frozen when it started and read-only: every test's server starts from it, your head's \
recipe on top of it (a flag set again takes the recipe's value). Server arguments: {args}. Environment: {env}. A \
recipe holds only what it changes on this launch: an empty extra_server_args means this launch as it is, so read a \
flag's state here before you call a change to it a no-op.
"""
#: What the base and the pins sections say of an empty list.
_NONE = "none"


def _base(base: ServerBase | None) -> str:
    if base is None:
        return ""
    env = " ".join(f"{name}={value}" for name, value in sorted(base.env.items()))
    return _BASE.format(args=base.args or _NONE, env=env or _NONE)


_PINS = """
Pinned server flags: the operator holds these on every test of the session. Held at their value: {args}. Held unset, \
which no recipe may set: {unset}. A recipe that changes, removes or negates a pinned flag, or sets one held unset, in \
whatever spelling the server accepts, is refused before its server starts, so a test on it is wasted.
"""


def _pins(pins: ServerPins) -> str:
    if not pins:
        return ""
    return _PINS.format(args=" ".join(pins.args) or _NONE, unset=" ".join(pins.unset) or _NONE)


def _references(references: Mapping[str, Path]) -> str:
    if not references:
        return ""
    listed = "; ".join(f"{name} at {path}{_HOLDS.get(name, '')}" for name, path in sorted(references.items()))
    return _REFERENCES.format(listed=listed)


def launch_prompt(
    start: SessionStart, *, head: str, worktree: str, recent: Sequence[BranchLogRecord], last_end: str = ""
) -> str:
    """The first message of one session of the specialist ``start`` runs; ``last_end`` says how the previous one ended.

    ``recent`` is the whole branch log; one longer than the launch shows is summed up first."""
    task = start.task
    summary = _summary(recent) if len(recent) > RECENT_ENTRIES else ""
    sections = [summary] if summary else []
    if task.repair is not None:
        sections.append(_repair(task.repair))
    direction = task.direction.strip()
    if direction:
        sections.append(_DIRECTION.format(direction=direction))
    brief = task.brief.strip()
    if brief:
        sections.append(_BRIEF.format(brief=brief))
    sections.append(
        _STANDING.format(branch=start.branch, start_commit=start.start_commit, head=head, k=start.k, worktree=worktree)
    )
    if recent:
        shown = recent[-RECENT_ENTRIES:]
        sections.append(_LOG.format(count=len(shown), entries="\n".join(_entry(record) for record in shown)))
    else:
        sections.append(_FIRST)
    if last_end:
        sections.append(_ENDED.format(last_end=last_end))
    return "\n\n".join(sections) + "\n"


def brief_not_rebuilt(brief: str, head: str, error: BaseException) -> str:
    """``brief``, the one the branch started with, marked as not rebuilt at ``head`` because of ``error``."""
    reason = " ".join(f"{type(error).__name__}: {error}".split())
    if len(reason) > SUMMARY_ENTRY_CHARS:
        reason = reason[: SUMMARY_ENTRY_CHARS - 3] + "..."
    return _BRIEF_NOT_REBUILT.format(brief=brief.strip(), head=head, error=reason).strip()


def _summary(log: Sequence[BranchLogRecord]) -> str:
    """What the branch ``log`` tried, its results and its latest plan, past superseded entries and the runtime's
    restart notices; ``""`` when it holds none of them."""
    replaced = {record.entry.supersedes for record in log}
    live = [r for r in log if r.entry_id not in replaced and not restart_notice(r.entry.content)]
    sections = []
    for title, kind in (("Tried", BranchLogType.ATTEMPT), ("Results", BranchLogType.RESULT)):
        found = [record for record in live if record.entry.kind is kind]
        shown = found[-SUMMARY_ENTRIES:]
        if shown:
            entries = "\n".join(_entry(record, SUMMARY_ENTRY_CHARS) for record in shown)
            sections.append(_SUMMARY_KIND.format(title=title, shown=len(shown), total=len(found), entries=entries))
    plans = [record for record in live if record.entry.kind is BranchLogType.PLAN]
    if plans:
        sections.append(_SUMMARY_NEXT.format(entry=_entry(plans[-1])))
    return _SUMMARY.format(count=len(log), sections="\n".join(sections)) if sections else ""


def wake_message(items: Sequence[InboxItem], notices: Sequence[BranchLogRecord], *, integration: str = "") -> str:
    """The message that wakes a specialist whose turn ended: what its inbox and the runtime's notices brought since,
    and ``integration``, what the integration head holds, once it moved or the branch followed it."""
    woken = _WAKE.format(items=_arrivals(items, notices)) if items or notices else _MOVED
    return f"{woken}\n\n{integration_section(integration)}" if integration else woken


def integration_section(holdings: str) -> str:
    """``holdings``, what the integration head holds against the branch head, as a launch or a resume ends with it."""
    return _INTEGRATION.format(integration=holdings)


@dataclass(frozen=True)
class Resume:
    """Where a crashed or idle CLI's conversation goes on: why it stopped, and the head its worktree is at, ``kept``
    as the CLI left it or reset to that head."""

    reason: str
    head: str
    worktree: str
    kept: bool


def resume_message(resume: Resume, items: Sequence[InboxItem], notices: Sequence[BranchLogRecord]) -> str:
    """The first message of a CLI restarted on its crashed conversation, in place of a launch prompt."""
    worktree = (_KEPT if resume.kept else _RESET).format(worktree=resume.worktree, head=resume.head)
    arrived = _ARRIVED.format(items=_arrivals(items, notices)) if items or notices else _NOTHING_ARRIVED
    return _RESUMED.format(reason=resume.reason, worktree=worktree, arrived=arrived)


@dataclass(frozen=True)
class IntegrationHeads:
    """The integration head a conversation's last finished turn saw, and the one it goes on at."""

    seen: str
    now: str


def idle_resume_message(
    resume: Resume, integration: IntegrationHeads, items: Sequence[InboxItem], notices: Sequence[BranchLogRecord]
) -> str:
    """The first message of a CLI that goes on with the conversation of a session that ended idle: what changed since
    its last turn, in place of a launch prompt."""
    worktree = (_KEPT if resume.kept else _RESET).format(worktree=resume.worktree, head=resume.head)
    moved = _INTEGRATION_MOVED if integration.seen != integration.now else _INTEGRATION_STILL
    arrived = _IDLE_ARRIVED.format(items=_arrivals(items, notices)) if items or notices else _IDLE_NOTHING
    return _IDLE_RESUMED.format(
        reason=resume.reason,
        worktree=worktree,
        integration=moved.format(seen=integration.seen, now=integration.now),
        arrived=arrived,
    )


def _arrivals(items: Sequence[InboxItem], notices: Sequence[BranchLogRecord]) -> str:
    lines = [_WAKE_ITEM.format(kind=item.kind.value, pointer=item.pointer, summary=item.summary) for item in items]
    lines += [_entry(record) for record in notices]
    return "\n".join(lines)


def lease_wake_message() -> str:
    """The message to a specialist whose turn ended while its long dev lease's process runs, before its silence would
    be taken for a lost session."""
    return _LEASE_WAKE


def wait_wake_message(tests: Sequence[str], profiles: Sequence[str]) -> str:
    """The message to a specialist whose turn ended while ``tests`` of its branch, or ``profiles`` another branch runs
    of its head, still run, before its silence would be taken for a lost session."""
    running = [f"your test {request_id}" for request_id in tests]
    running += [f"the profile {request_id} of your head, which another branch runs" for request_id in profiles]
    return _WAIT_WAKE.format(running="; ".join(running))


def nudge_message(*, profiled: bool) -> str:
    """The message to a specialist whose turn ended with nothing of its own running and nothing new arrived;
    ``profiled`` says whether its server runs under a profiler, whose ranking the message then sends it to."""
    return _NUDGE.format(**asdict(_NUDGE_PROFILED if profiled else _NUDGE_UNPROFILED))


def prompt_versions() -> dict[str, str]:
    """``{prompt name: the first hex digits of the sha256 of its text}``, for the session's manifest fingerprint."""
    role = _ROLE.format(
        workload="{workload}",
        fake_gains=_fake_gains(),
        first_idea=_FIRST_IDEA_INSTALLED,
        gpu_rule=_NO_GPU,
        **asdict(_INFERENCEX_GRADING),
        wait_slots="",
    )
    agentx = (text for objective in AgentXObjective for text in astuple(_agentx_grading(objective)))
    agentx = (*agentx, _AGENTX_WAIT_SLOTS)
    checkout = (_CHECKOUT, _CHECKOUT_KERNELS, _CHECKOUT_KNOBS, _CHECKOUT_REVIEW)
    checkout = (*checkout, _FIRST_IDEA_CHECKOUT, _UNPROFILED)
    discovery = (_CHECKOUT_CARRIED, _CHECKOUT_LOGS, *DISCOVERY_TEXTS)
    settings = (_DEV_SANDBOX, *LONG_LEASE, *SHARED_LEASE, _NATIVE, *checkout, *discovery, _REFERENCES, _BASE, _PINS)
    settings += (*_HOLDS.values(), *agentx)
    settings += (*astuple(_scriptable_grading(0.0)), _LATENCY_CAP, _POWER_BAR, _POWER_BLOCKED)
    settings += astuple(_operator_script_grading(0.0))
    texts = {
        "specialist_role": "\n".join((role, *settings, _LAUNCH_CONFIG_ONLY)),
        "specialist_launch": "\n".join((*_LAUNCH, _LEASE_WAKE, _WAIT_WAKE)),
    }
    return {name: text_version(text) for name, text in texts.items()}


def _fake_gains() -> str:
    # Imported here: the catalog loads the stateful round modules, which importing the session command must not.
    from hyperloom.measure.fake_gain import FAKE_GAINS

    return "\n".join(f"- {row.shows_as} Refused as {row.refusal_code}." for row in FAKE_GAINS)


def _repair(request: RepairRequest) -> str:
    intent, judgement = request.intent, request.judgement
    return _REPAIR.format(
        candidate=judgement.request_ids[0],
        from_branch=intent.branch,
        parent_commit=intent.parent_commit,
        gain_pct=judgement.gain_pct,
        held_back_by=", ".join(judgement.refused_by) or "the accuracy gate",
        target=intent.target,
        mechanism=intent.mechanism,
        layer=intent.layer.value,
        delta=json.dumps(request.candidate_delta.to_document(), sort_keys=True),
        diagnosis=request.diagnosis.strip(),
    )


def _entry(record: BranchLogRecord, chars: int = ENTRY_CHARS) -> str:
    entry = record.entry
    tests = f" ({', '.join(entry.request_ids)})" if entry.request_ids else ""
    content = " ".join(entry.content.split())
    if len(content) > chars:
        content = content[: chars - 3] + "..."
    return _ENTRY.format(entry_id=record.entry_id, kind=entry.kind.value, tests=tests, content=content)


__all__ = [
    "ENTRY_CHARS",
    "RECENT_ENTRIES",
    "SUMMARY_ENTRIES",
    "SUMMARY_ENTRY_CHARS",
    "VERSION_HEX",
    "text_version",
    "IntegrationHeads",
    "Resume",
    "RoleServer",
    "brief_not_rebuilt",
    "idle_resume_message",
    "integration_section",
    "launch_prompt",
    "lease_wake_message",
    "nudge_message",
    "prompt_versions",
    "resume_message",
    "role_prompt",
    "wait_wake_message",
    "wake_message",
]
