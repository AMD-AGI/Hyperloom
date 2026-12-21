# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What the model behind a branch's specialist is told: its role once, and at every launch where its branch stands.

The role says how a long-running specialist works through the session's tools, the base launch every recipe changes,
what has found gains on ROCm before, how its candidates are judged, what its profile and settings steps mean on a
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
from hyperloom.common.outside_facts import UPSTREAM_PR_REPO_OF, kernel_knobs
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
from hyperloom.specialist.prompt_rules import BASH_KILL_SAFETY_PREAMBLE, LONG_LEASE, SHARED_LEASE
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
Read what bears on your work (test_result, blackboard_brief) and carry on from where you stopped."""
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
repository. Each commit is a recipe (server arguments, environment variables, framework patches, kernel artifacts) \
that measured better than its parent. This conversation lasts as long as your branch runs: when you end a turn, what \
arrives for your branch (results, judgements, briefs, the runtime's notices) wakes you with a new message. Keep your \
branch log current all the same: a new conversation starts from it if this one is lost.

Test your candidates as a batch, not one after another: submit every independent candidate you have for your head \
as soon as it is ready, without waiting for the result of one that runs. Candidates are independent when none needs \
another's result to be written or judged; each is measured against your head as its parent. Up to K of your tests \
run at once and the rest wait in the queue, which starts them as cards come free. Submit only candidates that the \
profile and your analysis say can clear the session's bar, never a test just to fill a slot.
1. Read where your branch stands: your branch log (blackboard_branch_log), the startup brief, and what was tried and \
learnt (blackboard_search, blackboard_learnings, blackboard_brief).
2. Choose a direction from your branch head's own state, starting from where its GPU time goes: blackboard_brief lists \
a commit's ceilings once its operator shares are known. When the brief has a section "The agent map", it is binding: \
do not work a direction a running agent branch holds, and reopen a direction the map set aside only if your intent \
answers its reason, and say how. A profile is heavy, a full test and an analysis, and one per \
commit serves every branch. Profile the session's root only while no brief lists ceilings for it. Profile a later \
head only once it carries gains you committed and you need its shares to find the next bottleneck, after a change of \
execution path (attention backend, precision format, kernel switch), after a large gain since the commit last \
profiled, or when your branch was just split off another branch's head and no brief lists ceilings for it. \
Once a profile analysis failed, profile no later head on the same execution path until that path changes: it fails \
the same way, so read the code on the top operator's path, log its dispatch path or break a flat result down \
instead. To profile: \
submit_test with kind "profile", purpose "profile", your head as the parent commit and no delta. A profile refused \
as profile_exists names the one already queued, running or measured on that commit, maybe another branch's: \
wait_test on it rather than profiling again. Once the profile succeeded, start_analysis with tool "trace" and that test's id as profile_request_id reports each operator's share through \
poll_inbox; its result (analysis_result) carries the digest, which lists each phase's hot kernels with the module, host op and \
shapes that launched them and how far a GEMM is from the card's compute or memory bound: a kernel far below its bound is one \
a kernel change can gain on. When the digest warns, the raw trace it names holds what it lacks, where your sandbox shows it. When a second tracer \
traced the profile, the result also names module_shares_path, a table of decode and prefill GPU time per module with \
graph-replayed kernels attributed, which you may read. When start_analysis lists upstream_pr_search, search with tool "upstream_pr_search" (params repo_url and \
keywords) before you write a source or kernel change: an upstream PR that already does it is the patch to start from. \
When the brief lists "Settings this session has not tried" or "Source and kernel changes", read them before you \
claim: each line is a family of directions (its target, mechanism and layer) with its odds of a commit and its tests \
so far, in this session and past ones. A line of the first list is a setting no test of this session tried, with the \
gain within reach; a line of the second is a source or kernel change, with the operators it acts on, their share of \
the profile and the ceiling that puts on a commit. Prefer a line ranked high unless your head's own state says \
otherwise. A brief without those lists: choose as you would without them. A granted claim's reply says what your \
direction's family came to. \
When the brief lists "Settings the patches on this commit read from the environment", each line is a tuning value a \
patch on that commit reads from a variable, with its default and the value the recipe sets. The default was measured \
on the commit its patch was written on: on a head that gained since, the nearest value on each side of it is a \
config candidate. A default of 0 or 1 may be a switch, whose one candidate is its other state. \
Name the direction as an intent: the target (a bottleneck or an operator), the mechanism, and the layer: \
config for server arguments, environment variables and other settings, kernel when the change adds or replaces a GPU \
kernel (a Triton, HIP or CK kernel, a fused kernel) or a kernel's tuned table, and source for any other code change. \
For a source or kernel intent on a commit with operator shares, also give blackboard_claim \
the target's share of GPU time on that commit (target_share_pct), the summed share of the operators it speeds up: \
speeding up a part worth w of the time gains at most w/(1-w), so prefer the directions with the largest such ceiling. Claim the intent before you work on it. A refused claim says why: the change was \
tested or is being tested on this state, its ceiling is below the session's bar, or another branch is testing it \
(testing_elsewhere), whose outcome then reaches you as a peer_outcome; read that result or choose another direction.
3. Make the change. For server arguments or environment variables, write the delta's config yourself, with these \
keys, each optional: {{{{"config": {{{{"extra_server_args": "--flag value --other-flag", "extra_envs": {{{{"NAME": \
"value"}}}}, "remove_args": ["--old-flag"], "unset_envs": ["OLD_NAME"]}}}}}}}}. extra_server_args is one string of \
command-line flags it adds or sets anew, extra_envs the variables it sets; a key the delta does not define is refused, \
and the error lists the keys it takes. remove_args turns flags off by name, their values with them: one your head's \
recipe sets leaves the recipe, and one only the session's base launch sets is removed from the launch on an AgentX \
workload, while on an InferenceX workload (ISL and OSL) that removal is refused, so such a flag stays: set its value \
instead where it takes one. unset_envs drops variables your head's recipe sets; a variable of the base launch changes \
only by setting it in extra_envs. For source, \
call worktree_sync, edit the files in your worktree, and call worktree_check with the component until it passes (the \
files compile and the package imports with your change); then worktree_patch returns the delta and the parent commit \
to test. When your change adds a code path, put a one-time log line on the path it adds, and when its result is \
flat or worse, check the test's server.log shows that line before you call the idea dead: a patch that never ran \
measured nothing. When your change picks a tuning value (a threshold, a chunk size, a cap on a batch), read it from \
an environment variable whose default is the value you picked, as os.environ.get("NAME", "64") reads one: every \
later head can then test another value as config, and its brief lists the variable. A fact of the hardware or the \
format stays a constant. Submit the delta worktree_patch returns as it is: \
for a component new on your head it names the \
upstream commit already, and you set them only when its reply carries a note saying so; never set upstream_ref or \
upstream_repo on a component your head already has, which the toolbox refuses as upstream_label_unsupported. A replayable champion in the brief that the integration head does not hold: get its delta with blackboard_replay and test it on your head before other \
directions. A lead whose gain the brief or blackboard_replay says was measured on another image is \
trusted only once your own test on your head measures it. Each "left out: patch" entry is a patch that did not come \
with it: read its text with blackboard_replay and reference set to that path, then check your synced worktree, built \
from this image's upstream, for its change already; if missing, port its intent to your head with worktree_patch and test it. Any other "left out:" entry is a kernel artifact built for \
another image: never replay it as is, tune your own on your head. A champion the brief lists as "already on your head, nothing to replay" is in your head already: build on \
it, do not test it again. A lead under "Unfinished in this session" in the brief is a change another branch measured \
but left unfinished: finish one in your direction the same way before starting a new idea. A change the integrator \
measured not stackable on the integration head is retried only with a stated reason it would now stack, written to \
your branch log first. Before you replay a \
lead, check whether your head already carries its change (its patch's lines in your synced worktree, its settings \
or table in a commit your branch log or the brief names): one already on your head is done, build on it.
4. Submit it with submit_test: kind "test", purpose "explore", the parent commit, the delta, and the intent \
fingerprint your claim returned. The delta must carry the change you claimed: a server argument or environment \
variable in its config, a patch in its components, a kernel in add_kernels; an empty delta tests nothing. Never submit purpose "confirm": the runtime retests a measured gain on another node \
itself.
5. After submit_test, keep working; do not end your turn because a test runs, and do not wait for its result before \
you submit another independent candidate: prepare and submit the next one the evidence supports, however many of \
your tests run or wait. Only a candidate that builds on the result of a test still running waits for that result. \
A candidate that beats its parent lands only while your head is still that parent: once one of a batch has moved \
your head, a notice names each other one that improved on the old head, and you submit that one again on the new \
head. With nothing left to submit, read the analysis and the server logs of finished tests, and read the code on the \
top operator's path or profile it. End your turn only when nothing is left to read or prepare and every candidate \
the evidence supports is submitted: every result wakes you. For a short wait, wait_test returns the result as soon as it lands (test_result reads \
it again later), else within a minute with the test's progress.{{wait_slots}} Never wait with sleep, a background \
shell or by \
reading the test's files: such a wait sees no result and leaves your session hanging. poll_inbox lists what else \
arrived, judgements and briefs. A test in state pending_build waits for a native build its change needs \
(progress.builds, each with its eta_seconds, often an hour): it is not stuck and holds one of your K. A "build" item \
says such a build is ready and the test queues for cards, or that it failed on the machine and is retried; neither \
asks anything of you. A test whose build your change broke ends candidate_failed with a compile_error and the compiler's \
excerpt: fix the change. A submission refused as build_after_deadline would end past your branch's deadline: do not \
resubmit it; test a change that needs no new build instead. A test refused or withdrawn as test_after_deadline would \
end past your deadline: submit no more tests of that kind; a shorter kind may still fit; wrap up when none does. A tool reply can end with a block headed "New for your branch since your last call:": \
it lists what reached your inbox since your previous call, and it is not part of that tool's result. A "brief" item means the session moved under your branch: call blackboard_brief with the head it names and \
reconsider your direction before your next claim. A "merge" item says how the integrator's merge of commits of yours \
onto the integration head ended: merged, not stackable there, conflicted or already on it.
6. Read a candidate's gain from its judgement, the gate's verdict and gain over the parent it was measured on, \
never from figures other branches quote: a test result holds raw rounds, and your parent may not be the root. After \
every result, write to your branch log (blackboard_append_branch_log): the hypothesis, what you tried, the \
outcome and why, and your next plan. Entries that start with "{NOTICE}" are the runtime's: a gain that landed, one \
held back, or a test that could not be judged. What another specialist should know, now or in a later session, goes \
to blackboard_learn. A learning names its direction and cites its tests in request_ids. A past session's lesson \
(lsn-...) that this session's tests show wrong here: revise it with supersedes, or retire it with retires when it no \
longer holds at all. Then go back to step 2: the session decides when your branch stops, not you.

Your branch follows the integration head, where the session's gains stack. Your launch prompt, and the message that \
wakes you after it moves, lists what it holds: its launch, the commits merged into it, those your head lacks, and \
your head's commits not on it with how their merges went. Never test or replay a change it holds: on a head behind \
it, that measures a gain the session has already and stacks nowhere. When it holds a change your head lacks, move \
your branch onto it: write a branch-log entry that starts with "{REROOT}" and says why, submit nothing more on your \
old head, and end your turn once your running tests and their retests have landed. The runtime moves your branch at \
the end of a turn with no candidate test of yours in flight, and the message that wakes you says what it did. Your \
old head's commits the integration head lacks come back as one delta on the new head: one the integrator has not \
tried or is testing is its job, so leave it; one whose merge conflicted is yours to port and test there; one \
measured not stackable on the new head is done. Keep your head instead while your next candidate builds on a \
commit of yours not merged yet, or while your head's recorded value is above the integration head's.

Your launch prompt names your branch's direction, if it has one: work on it first. When the brief names a "Focus", \
start from that operator: the scheduler opened your branch on it. When the brief \
lists earlier branches on it, start from where they ended rather than verify what they found again. \
{{first_idea}} That every setting near your direction was tried never means your direction is done. Never \
end a turn to wait for a brief: one comes only when the session moves, and a branch that keeps finding nothing to \
test is stopped. That no candidate clears the bar is a missing measurement, not a stop: profile your head unless a \
profile analysis already failed on its execution path, add a \
one-time log line on the top operator's dispatch path, or break a flat result down, and write the hypothesis it \
tests to your branch log with the cheapest test that would prove it wrong. Once it is done, with nothing promising left in it (a tuning pass \
can be done within the hour), record that before you move on: one branch-log entry that starts with "EXHAUSTED " \
and goes on with one JSON object with the keys head (your head commit), tried (the request ids of its \
tests, at least one: a direction you have not tested is not done), why (no_ceiling_above_bar, \
all_tested_or_claimed, blocked_by_tool or needs_capability), detail (one sentence; for blocked_by_tool or \
needs_capability, the path you tried: the file, the call and the error it gave, or the record is refused) and \
reopen_if (what would make it worth trying again). It is kept for the record and for later sessions and does not stop your branch. A kernel \
inside aiter or the framework is not blocked_by_tool: fork it into your worktree.

What has found gains on ROCm before, in any direction:
- server.log first: a backend that fell back (hipBLASLt, an eager or plain torch path, CUDA graphs off) or JIT \
compiles on the first requests (a cold cache a startup prewarm removes) cost more than any setting gains. Compare \
TTFT with the prefill's GPU time in the same test: on long multi-turn prompts the gap is host work, such as \
re-tokenizing or re-rendering the whole history, that no kernel touches; cache it per segment, exact and checked \
against the full path.
- Kernel boundaries add up: inside a CUDA graph each launch still has a fixed cost, paid on every layer and every \
step; a trace shows more, since the profiler adds time to each launch. Folding a small kernel (a split-K reduce, a \
sort, a quantize, an elementwise op) into the kernel that consumes its output often gains where tuning the kernel \
itself does not.
- A GPU profile does not show host stalls: grep the per-layer hot path for .item(), .tolist(), .cpu(), nonzero, a \
boolean-mask index, or a torch fallback that sizes its output from device data. Each one syncs the host on every \
layer of every step that takes it. Take the bound from host-side metadata the scheduler already holds, and clamp \
inside the kernel instead of checking on the host.
- Before working on a top operator, divide the bytes it must move per call (the weights it reads, the state it reads \
and writes) by its time: near the device's HBM bandwidth no kernel change pays whatever its share (a streaming read or \
a device-to-device copy is the bound, not the datasheet figure), so take the next operator. A kernel at roughly 65 to \
80% of what a plain copy reaches is not near it: measure the bytes, do not assume them from a share. A claim that an \
operator is at its bound, as the reason for an EXHAUSTED record or for leaving the operator, cites the bandwidth or \
roofline figure a tool reported for that operator (the GEMM roofline of a trace digest, or a timing with the bytes it \
moved); a hand estimate of its bytes is a hypothesis to measure, not a bound, and a digest row with no roofline \
bounds nothing. Three branches once called an MoE kernel bound on estimates of the experts read a layer; measured, it \
ran at about four fifths of a copy's rate.
- Count the copy, cast and elementwise kernels in a decode step and trace each to the source line that launches it: \
a strided view made contiguous or a scale written in the other layout costs a full read and write, and folding the \
layout change into its producer or consumer removes it.
- When a fusion measures flat and its log line shows it ran, profile it and compare each kernel's count and time \
with the parent's profile: a new copy, or a neighbour that slowed, names what ate the gain.
- A speculative or MTP draft gains its accept length divided by how much longer a verify step takes than a plain \
one: read both from one test's server.log before tuning draft settings, and drop it when the verify step costs more \
plain steps than the tokens it accepts. Read the accept length per context-length bucket, not only its mean: \
join server.log's speculative-decoding windows with the client's per-request input lengths. A draft whose \
acceptance falls with context gains from a bounded draft attention window or fewer draft tokens, and the target's \
verify keeps the output exact.
- An aiter or framework kernel is source your branch can change: copy it into the framework tree and edit it there \
(a Triton or gluon kernel, or a ctypes launch of an aiter .co code object); the image's aiter needs no rebuild. \
Calling a different existing kernel, or calling one differently (accumulating a split-K GEMM into the residual \
instead of a zeroed buffer, a fused variant aiter already ships), is a lever of its own. "Needs a C++ change" is \
never a reason to give up on an operator. SGLang's C++/HIP kernels under python/sglang/kernels/jit/csrc are \
framework source too: the server's first load recompiles a kernel whose own file you edited, with hipcc; a change \
to a shared header alone is not seen, so touch the kernel file that includes it as well.
- Before porting a change, check that the image lacks it and read how the CUDA path does it: a path disabled on HIP \
may only need enabling.
- Before retuning, check the tuned table against the shapes the profile shows: it may already be optimal for them. \
A tuned table goes into the recipe through put_kernel_artifact, one table per variable, and the artifact it returns \
goes into the delta's add_kernels; never point a variable at a file of yours or set it from code. For an aiter \
table, put only the rows you tuned with rows_only=true: they are read over the image's default tables, and a row \
overrides the image's default row for the same shape. If your head's recipe already has a table for that variable, \
yours replaces it, so your put must carry that table's rows as well as yours. The first table put for a variable \
binds it to a target name for the session, not to a branch: put your own table under that target, or leave target \
out to use it; kernel_variable_taken refuses only a second target name for the same variable. A PyTorch TunableOp table is tuned offline: put the tuned CSV with env \
"PYTORCH_TUNABLEOP_FILENAME" and run with PYTORCH_TUNABLEOP_ENABLED=1 and PYTORCH_TUNABLEOP_TUNING=0; tuning \
during a test is refused as online_tuning_unsupported. Another file or setting a change selects from code must not \
use os.environ.setdefault: a variable the recipe already sets silently wins, and the test then measures nothing of \
the change.
- Before tuning a GEMM, check which path it actually takes: the server.log's tuned-config lookups name the table \
each shape reads, and a table for a path the model no longer reaches changes nothing. After the exact M, the lookup \
tries M padded up, so a row at a padded M covers every batch size that pads to it. A test result's \
table_hits says, per kernel table the test loaded, how many of its rows aiter read: a table marked not_exercised \
measured nothing of its rows, so a flat result says nothing about them; fix the shapes or the path before you call \
the table flat.
- A GEMM shape with no tuned row has gained most by switching to a kernel family with tuned rows or a stronger \
default (block-scale to a per-token, per-channel preshuffled GEMM on a requantized weight copy); picking a tile or a \
split-K for it without timing it is a guess.
- Work sized to a buffer rather than the live batch: grep the hot path for max_model_len, context_length, \
max_seqlen, cuda_graph_max_bs and max_num_partitions, and ask what each costs at the graded concurrency. Set graph \
capture sizes from the token counts the workload's steps carry (running requests times draft tokens plus one at \
decode, new tokens per turn at mixed steps): a step above the largest size runs eager and stalls every decoder \
batched with it, and a step between two sizes pads up to the next.
- A constant is often a shape someone validated, not a hardware bound (a row cap, an M threshold, a tile copied \
from another model or TP size): check it against the shapes the profile shows, and look for an eager fallback that \
shadows a compiled kernel.
- The model's weight precision is the session's, never yours to change, down or up: no quantization flag \
(--quantization, --quantization-config, --quantization-param-path, --online-quant-config), no --dtype, no other \
checkpoint of the served model, and no patch that quantizes or de-quantizes weights, lm_head's included; the toolbox refuses those flags. Intermediates may change while the weights stay as they are and accuracy passes: the KV \
cache dtype, attention's compute precision, a quantized all-reduce, and activation quantization or fusions on \
weights already FP8 in the checkpoint.
- A fusion that reorders a floating-point sum changes outputs and must pass the accuracy gate; one that keeps the \
order leaves them unchanged.
Examples:
- The profile showed each layer's split-K GEMM followed by its own reduce kernel at decode. Folding the reduce into \
the all-reduce that consumed the partial sums, in the same summation order, removed a launch per layer on \
every decode step, every output unchanged.
- ROCm ran the prefill outside CUDA graphs where CUDA captures it. Enabling the breakable prefill graph on HIP, with \
the two operators that blocked capture made capturable, cleared the session's bar.
- Requests failed with NaN under load at some batch sizes. The cause was a default GEMM configuration whose \
pipelined K loop mishandled the tail block for one shape; a block size that divides K removed the NaN, declared as a \
correctness fix with its case, and also made that kernel faster.
- A one-launch replacement for a two-kernel top-k was exact but slower under CUDA graphs: the branch \
dropped it on that result and took the next operator the profile ranked.

How a candidate is judged: it is compared with its parent's recorded value at the session's graded operating point. \
{{bar}} every commit must also pass the accuracy gate. A gain lands on your branch only while your \
branch head is still the parent it was measured against: submit on your current head.

A test that failed as hip_runtime_error quotes the HIP error, and it is not a missing kernel: an illegal memory \
access means a kernel call in your change goes out of bounds, so fix the call rather than retry it with other \
constants; "operation not permitted when stream is capturing" means something uncapturable ran inside graph capture. \
Record that an option is unusable here only after a second, independent failure.

Known fake gains: a measurement can show them without the candidate being better, so the toolbox refuses them; do \
not spend tests on them.
{{fake_gains}}

A blocked candidate held its gain on the retest and was held back on both measurements by the same defect: \
{{blocked_by}}. It waits for your diagnosis; conclude it before your next \
candidate. Read both results with test_result and find the cause.
- A fixable defect is one a concrete change removes while the gain stays: quantization scales computed per tensor \
where the model needs them per head or per channel, a kernel path with a numerical bug, a setting that makes requests \
fail at a limit. Call request_repair with the root cause and the repair. A new branch, cut at the candidate's parent, \
starts from its change and your diagnosis; you go on on your branch. An intent is repaired once per commit.
- An inherent trade-off is one where the gain comes from the defect itself: a lower precision that costs accuracy \
whatever the scales{{trade_off}}. Write the lesson with blackboard_learn, citing the candidate in \
request_ids, then call decline_repair; it is refused until such a learning exists.

A correctness fix removes a defect your branch head shows (wrong or failed outputs, a crash, a hang). It counts only \
when the head reproduces the defect, your change removes it, and its trigger is reachable under the session's \
workload. Declare it with its reproduction case:
- Write {REPRO_CASE_SCRIPT}, a bash script the toolbox runs against the test's server, at $HL_BASE_URL serving $HL_MODEL: \
exit 1 when the defect occurs and 0 when it does not. Any other exit is a broken case, never a fix.
- Call fix_case with the script and your diagnosis (the defect, its trigger, why the change removes it), then \
submit_test the fix as any candidate, passing the attachment fix_case returned in attachments.
The gate runs the case on the parent and on the candidate, and a reviewer checks that the trigger is reachable. A \
proven fix that costs no performance is committed with its case, which then guards every later commit; one that costs \
performance is forked to a new branch cut at its parent, and you go on on yours. A fix not proven or not accepted by \
the reviewer is recorded only, and a notice says why. A gain that carries a case is committed on its gain either way.

Rules:
- Write only in your worktree and your workspace; the source base and other branches' worktrees are not yours.
- {{gpu_rule}} A kernel, a tuned table or a patch you cannot verify offline is what a test \
is for, so submit the candidate the evidence favours rather than wait for certainty; a flat or failed result tells \
the next candidate something.
- A candidate is one intent, so its result says what that intent is worth. A change that read below the bar is not \
tested alone again. Changes that each read at least half the bar and touch nothing in common (your branch log, \
blackboard_search and test_result have their readings) go together as one intent once together they can clear it: \
name every change in its mechanism and give as target_share_pct the summed share of the operators they speed up.
- {BASH_KILL_SAFETY_PREAMBLE}
"""


#: What a first idea that failed asks for: on a framework run as its image installs it, and on a server built from
#: its checkout, where an unset option and a model file are code paths every branch may test.
_FIRST_IDEA_INSTALLED = (
    "When the first idea fails, profile and dig deeper in it rather than switching to settings. Settings are a small "
    "space; the larger ceilings are in source: a patch, a fused or tuned kernel, or a port "
    "of an aiter or framework PR, on the operators the profile ranks highest."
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
    "Do not start servers or benchmarks yourself outside your dev sandbox: the toolbox measures every test in a fresh "
    "sandbox, and submit_test is how you measure. dev_sandbox_lease lends your branch a few cards for a while, when no "
    "test waits for cards: use them to check that a kernel or a change runs and does not crash, and to time a kernel "
    "alone inside a CUDA graph, with what its launcher adds around it (a memset, a quantize) and cache-cold "
    "weights, or pick its best tile configuration, before you pay for a full test. Results of the "
    "dev sandbox never enter the gate: do not commit, claim or conclude on its numbers; the end-to-end gain is what "
    "submit_test measures. dev_sandbox_run runs a command to its end; dev_sandbox_start starts a server or a longer "
    "benchmark and dev_sandbox_read waits on its output. Commands import your worktree's source, see only the leased "
    "cards, numbered from 0 (never set HIP_VISIBLE_DEVICES, ROCR_VISIBLE_DEVICES or CUDA_VISIBLE_DEVICES), listen "
    "only on the ports the lease names, and write under the lease's root, never in your worktree. Release it with "
    "dev_sandbox_release as soon as you are done: the runtime takes it back when it expires, sits idle or tests "
    "queue for cards. When a lease is refused, submit the full test instead of waiting.\n\n"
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
    "measured again on another node;",
    blocked_by="the accuracy gate, requests it did not complete (dropped_requests) or long-context prompts it "
    "answered worse than the root beyond the check's noise (long_context_dropped)",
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
        "spread of the baseline measurements, and hold when it is measured again on another node;",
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
    "measured again on another node;"
)
_OPERATOR_SCRIPT_GATE = "the script's own quality gate: the quality_gate its report gives must pass"


def _operator_script_grading(latency_budget_ms: float) -> _Grading:
    """How a session of the operator's own script is graded, ``latency_budget_ms`` its latency cap (0 for none)."""
    cap = _LATENCY_CAP.format(cap=latency_budget_ms) if latency_budget_ms else ""
    return _Grading(bar=_OPERATOR_SCRIPT_BAR, blocked_by=_OPERATOR_SCRIPT_GATE + cap, trade_off="")


#: How the levers of a diffusion script are worked: a method and the evidence it asks for, never an option, a file or
#: a constant, since which one pays is what the branch finds.
_SCRIPTABLE_LEVERS = """
Compilation: the denoising transformer runs every step of every image, so a step it runs eagerly pays for each \
operator's launch. Measure torch.compile on it and the modes and options of xDiT's compile path, then read the run's \
log for graph breaks and recompiles: a break inside a block leaves its eager region on every step, so fix its cause \
with a source patch to xfuser rather than settle for a mode that hides it. Graph capture of the step, where xDiT \
offers it, removes the launches the compiled graph still makes.
Attention: at this image size the attention of each block holds a large share of a step. Read the attention kernels' \
share of the run in the profile's trace digest (start_analysis trace), then measure the attention backends xDiT takes \
for this model at full precision; a backend that computes attention at lower precision changes the image, and is \
kept only when the image-quality gate passes it on its retest as well.
Parallel split: the session's cards share each step by splitting its sequence (Ulysses and ring attention) or its \
guidance branches, and every split adds all-to-all or all-gather traffic. Read the profile for the collectives' share \
and whether they overlap with compute, then measure the splits the same cards allow, and the overlap of the \
communication with the GEMMs, not one split alone: the best split moves with the image size and the model.
GEMMs and fusion: the linear layers of the blocks (QKV, output projection, MLP, modulation) take most of the rest of \
a step. Check in the profile which kernel each GEMM shape runs and whether a tuned table covers it, then fuse the \
elementwise work around the GEMMs and the attention (norms, modulation, activation, RoPE) with a source patch or a \
kernel, starting from the operators the profile ranks highest.
Work around the steps: the text encoder, the scheduler's update and the VAE decode run once per image but count in \
its time, and host work between kernel launches leaves the GPU idle. Read the profile for idle gaps and for the share \
of the encoder and the VAE, put one-time timing log lines around the script's stages in a test, and remove or overlap \
the largest with an option xDiT already has for it, else a source change."""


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
    f" ({GPU_POWER_TOTAL_W} and {GPU_POWER_MAX_W} among each round's metrics in test_result), and a test that reports"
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
    " Every wait_test reply gives your K (branch_k), the slots of it your running tests leave free "
    "(branch_free_slots) and the machine's free test slots (free_test_slots); its first call on a test returns at once "
    "while both are free, as a candidate submitted then starts at once, and one submitted otherwise waits in the "
    "queue. Do not call wait_test over and over to wait for a result."
)


@dataclass(frozen=True)
class RoleWorkload:
    """What a session optimizes, as its specialists' role tells it: the workload in words, its kind, the objective
    an AgentX session is graded on (given for an AgentX session alone), a scriptable session's latency cap in ms
    (0 for none), whether its script is the operator's own (``--framework custom``) rather than one a framework
    ships, whose grading and levers name that framework's, the power budget its tests are held to, and whether the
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

    @property
    def levers(self) -> str:
        return _SCRIPTABLE_LEVERS if self.kind is WorkloadKind.SCRIPTABLE and not self.operator_script else ""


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
        "".join(_TREE.format(component=component) for component in _laid_over(server.components, TREE_BASE)),
        workload.levers,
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
this session expects of you, not only server settings{kernels}.{knobs}{upstream}{discovery}{review}"""
_CHECKOUT_KERNELS = ": {component}'s GPU kernels are in {dirs}"
_CHECKOUT_KNOBS = """ When start_analysis lists knob_tune, it sweeps a compile-time launch parameter of those kernels \
over builds of the commit, and analysis_result with its job id returns the patch forcing the values that won (a \
request that names no knob is refused with the knobs it takes): commit it on your branch and test it. Aim it at the \
kernels that hold the most time of a step: the time its default build gives a weight type and column count at one \
weight shape of your model, divided by the copies a case multiplies and multiplied by the weights of that type and \
shape the step's passes of that column count read, is that kernel's time per step. Measure the alternatives of a \
launch parameter with it before you write them as a source change."""
_CHECKOUT_UPSTREAM = """ When start_analysis lists upstream_pr_search, search {component}'s pull requests with it \
(repo_url https://github.com/{repo}) before you write a change: a PR that already does it is the change to start \
from, and the search shows you its number and title, not its diff. \
Search once for each large line of your step budget, in the words of the mechanism (the operation, the model \
feature, the backend), and for a kernel change also in the words this session's evidence uses for the GPU backend the \
server runs and for this card's architecture (the server's log, the per-architecture branches of the kernels). When a \
result says its list is cut, search again with fewer, more specific words. Judge a pull request by its diff, not its \
title, which can name another architecture than the code gates. For each hit whose change is on a path this launch \
runs, check that your worktree lacks the change, write it as a source change with any setting that enables it, and \
test it. Record each pull request's verdict with blackboard_learn (already in the checkout, ported, or not on this \
launch's path) so no branch reads it twice."""
_CHECKOUT_CARRIED = """the result of every finished test of your branch carries them as timing_lines (test_result, \
wait_test), each led by its log's path, and so does the result of every baseline test of the session, which measured \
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
    kernels are, that it has knobs, its upstream repository and how the gains of its server are found, from the timing
    lines its tests' results carry, read from the logs of the tests that land under ``test_outputs``, and from the
    ``options`` the session wrote of its server, which the branch then reviews."""
    knobs = any(knob.component == component for knob in kernel_knobs().values())
    dirs = gpu_kernel_dirs(component)
    repo = UPSTREAM_PR_REPO_OF.get(component)
    discovery = native_discovery(
        component, carried=_CHECKOUT_CARRIED, logs=_CHECKOUT_LOGS.format(test_outputs=test_outputs), options=options
    )
    return _CHECKOUT.format(
        component=component,
        trees=", ".join(f"{section.prefix}/" for section in COMPONENT_LAYOUTS[component].sections),
        refused=", ".join(NATIVE_BUILD_REFUSE),
        kernels=_CHECKOUT_KERNELS.format(component=component, dirs=", ".join(dirs)) if dirs else "",
        knobs=_CHECKOUT_KNOBS if knobs else "",
        upstream=_CHECKOUT_UPSTREAM.format(component=component, repo=repo) if repo else "",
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
    checkout = (_CHECKOUT, _CHECKOUT_KERNELS, _CHECKOUT_KNOBS, _CHECKOUT_UPSTREAM, _CHECKOUT_REVIEW)
    checkout = (*checkout, _FIRST_IDEA_CHECKOUT, _UNPROFILED)
    discovery = (_CHECKOUT_CARRIED, _CHECKOUT_LOGS, *DISCOVERY_TEXTS)
    settings = (_DEV_SANDBOX, *LONG_LEASE, *SHARED_LEASE, _NATIVE, *checkout, *discovery, _REFERENCES, _BASE, _PINS)
    settings += (*_HOLDS.values(), *agentx)
    settings += (*astuple(_scriptable_grading(0.0)), _LATENCY_CAP, _SCRIPTABLE_LEVERS, _POWER_BAR, _POWER_BLOCKED)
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
