# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a specialist can call on the campaign's MCP service: tests, results, the queue, the blackboard.

:func:`register_specialist_tools` puts the specialist-scoped tools on a :class:`~hyperloom.mcp.server.McpServer`
and :class:`McpSpecialistTokens` issues and revokes the token each specialist gets. A tool is one row of that
registration: its name, the description and the input schema a client is given (the texts and schemas below, which are
the interface a model reads), and its handler. Every handler takes the branch from the token and never from the
arguments, so a specialist submits, cancels, claims, logs and reads its test results for its own branch only, but for a
profile test, which every branch reads, as it does a baseline test of a session whose server is built from its
checkout; the blackboard's search and record reads are shared across branches, as the blackboard contract has them:

* ``submit_test``, ``cancel_test`` and ``queue_state`` go through the toolbox interface;
* ``wait_test`` reads one test of the branch: it answers the test's record at once when it is over, else blocks until
  it is or the wait runs out, and then reports how far it has got (the toolbox's ``progress``);
* ``start_analysis`` starts one of the analysis tools the toolbox serves (``trace``, ``knob_tune``, ...:
  its :attr:`~.analysis.AnalysisStarter.analysis_tools`, which the tool's schema and description list, no more) on the
  branch's head commit (an :class:`~.analysis.AnalysisStarter`, the real toolbox);
* ``analysis_result``, served with an analysis tool, reads the result record of a job of the branch from the toolbox,
  in pages when it is over :data:`ANALYSIS_RESULT_MAX_CHARS`: the inbox carries a job's summary, and a specialist's
  sandbox does not show the toolbox's files;
* ``option_review``, served where the session laid an option inventory, records the branch's verdicts on the options
  the launch leaves unset (:class:`~.option_reviews.OptionReviews`) and answers what its review still leaves out;
* the ``blackboard_*`` tools are the blackboard's own specialist tools (lookup, claim, release, search, record, branch log,
  brief), bound per call to the blackboard handle of the caller's branch.

Every reply to a specialist also carries what reached its branch's inbox since the token's last reply, as one more text
block after the tool's own content (:func:`reply_inbox`), from the cursor the service keeps per token: the blackboard's,
and the items a full block left for the next reply.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import enum
import functools
import json
import threading
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, TypeVar, cast

from hyperloom.contracts.toolbox import RejectionCode
from hyperloom.common.outside_facts import (
    TUNABLEOP_ENABLED_ENV,
    TUNABLEOP_TABLE_ENV,
    TUNABLEOP_TUNING_ENV,
)
from hyperloom.contracts.measurement import Purpose, TestKind
from hyperloom.contracts.measurement import TestRequest as MeasuredRequest
from hyperloom.contracts.recipe import KernelKind
from hyperloom.mcp.server import (
    CallContext,
    InvalidParamsError,
    McpServer,
    ReplyAnnotator,
    ReplyCall,
    ReplyNote,
    ToolError,
    ToolForbidden,
    ToolHandler,
)
from hyperloom.measure.compile import LOADABLE_KERNEL_KINDS
from hyperloom.contracts.blackboard.interfaces import Blackboard, BlackboardError, StartupBriefProvider
from hyperloom.contracts.toolbox import (
    BranchSlots,
    SpecialistGrant,
    Backpressure,
    RequestRejected,
    TestProgress,
    Toolbox,
    ToolboxError,
    WorkloadKind,
)
from hyperloom.blackboard.tools import ERROR, blackboard_tools
from hyperloom.toolbox.analysis import AnalysisStarter
from hyperloom.toolbox.option_reviews import NOTE_CHARS, OptionReviews, OptionVerdict, ReviewEntry, ReviewRefused
from hyperloom.toolbox.tools.knob_tune import KNOB_TUNE_TOOL
from hyperloom.toolbox.tools.trace import TRACE_TOOL

if TYPE_CHECKING:
    from hyperloom.blackboard.learning_search import LearningFinder

T = TypeVar("T")

SPECIALIST_TOKEN_ENV = "HYPERLOOM_SPECIALIST_MCP_TOKEN"
_OBJECT = "object"
_STRING = "string"
_NULL = "null"
_ARRAY = "array"
_INTEGER = "integer"
_BOOLEAN = "boolean"


def _closed(properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    """The schema of an object that takes ``properties`` and nothing else, the ``required`` of them always."""
    return {"type": _OBJECT, "properties": properties, "required": required, "additionalProperties": False}


_NO_ARGUMENTS: dict[str, Any] = {"type": _OBJECT, "properties": {}, "additionalProperties": False}
_REQUEST_ID = _closed({"request_id": {"type": _STRING, "minLength": 1}}, ["request_id"])
#: The longest one ``wait_test`` call blocks; a specialist waits longer by calling it again. Claude Code aborts an
#: HTTP MCP request after 60 s, so a longer block answers nothing.
WAIT_TEST_MAX_SECONDS = 45
#: How often ``wait_test`` reads the test's record while it waits.
WAIT_POLL_SECONDS = 5.0
#: How many inbox items one reply's block lists; the rest are counted, and listed in the next reply.
REPLY_INBOX_LINES = 20
REPLY_INBOX_HEADER = "New for your branch since your last call:"
# This reply carries the test it was asked about, so an inbox item naming it would say it twice.
_CARRIES_REQUEST = "wait_test"
# The keys of the reply cursor: the blackboard's inbox cursor, and the (pointer, line) items a reply left for the next.
_FEED = "feed"
_HELD = "held"
#: The longest ``analysis_result`` reply, under the 50,000 characters Claude Code shows; a longer record is paged.
ANALYSIS_RESULT_MAX_CHARS = 45_000
_ANALYSIS_RESULT_TOOL = "analysis_result"
_ANALYSIS_RESULT = _closed(
    {
        "job_id": {"type": _STRING, "minLength": 1},
        "offset": {
            "type": _INTEGER,
            "minimum": 0,
            "description": "Where a page of a long record starts: the next_offset of the page before; 0 when left out.",
        },
    },
    ["job_id"],
)
_WAIT_TEST = _closed(
    {
        "request_id": {"type": _STRING, "minLength": 1},
        "wait_seconds": {
            "type": _INTEGER,
            "description": f"Seconds to wait at most, held to 1..{WAIT_TEST_MAX_SECONDS}; the most when omitted.",
        },
    },
    ["request_id"],
)
#: What a specialist tests, as ``(kind, purpose)`` pairs: a change of its own (``test`` for ``explore``) or the profile
#: of its head (``profile`` for ``profile``). The other purposes and kinds are the session's (a baseline, a health check,
#: a final candidate, an integration, the confirm retest of a measured gain, a regression's reproduction, a final
#: sweep): the queue exempts most of them from the branch's K and its backpressure, so a specialist that could send them
#: would take the session's capacity. Kind and purpose are checked as one pair: a measured test sent as a profile would
#: be queued at the profile's priority, ahead of every branch's explores, skip the explore-only checks and escape the
#: profile dedup, which is keyed on the kind.
SPECIALIST_PAIRS = ((TestKind.TEST, Purpose.EXPLORE), (TestKind.PROFILE, Purpose.PROFILE))
_SPECIALIST_PAIR_VALUES = [(kind.value, purpose.value) for kind, purpose in SPECIALIST_PAIRS]
# The caller's branch is the token's; a request that names a branch or an id, a priority (the purpose's default is the
# queue's to give) or a purpose or kind that is not the specialist's is refused by the schema, and a pair of the two
# that is not one of SPECIALIST_PAIRS by the handler (the schema check has no keyword that ties two properties).
_SUBMIT_TEST = _closed(
    {
        "kind": {"enum": [kind for kind, _ in _SPECIALIST_PAIR_VALUES]},
        "purpose": {
            "enum": [purpose for _, purpose in _SPECIALIST_PAIR_VALUES],
            "description": (
                "explore (with kind test) for a change of yours, profile (with kind profile) for the profile of your "
                "head; any other pair is refused. The runtime retests a measured gain itself (confirm) and the session "
                "runs its own baselines, finals and integrations."
            ),
        },
        "parent_commit": {"type": _STRING, "minLength": 1},
        "delta": {
            "type": _OBJECT,
            "description": (
                "The recipe delta document: config, components, kernels. A component the recipe has takes patches "
                "only: its upstream_ref and upstream_repo are refused as upstream_label_unsupported."
            ),
        },
        "intent_fingerprint": {"type": [_STRING, _NULL]},
        "avoid_nodes": {"type": _ARRAY, "items": {"type": _STRING}},
        "accuracy": {"type": _BOOLEAN},
        "concurrency": {"type": _ARRAY, "items": {"type": _INTEGER, "minimum": 1}},
        "attachments": {"type": _ARRAY, "items": {"type": _OBJECT}},
        "diff_ref": {"type": _STRING},
    },
    ["kind", "purpose", "parent_commit"],
)
_ANALYSIS_BLURBS = {
    TRACE_TOOL: (
        "digest a trace: op shares by phase, hot kernels with their module, op and shapes, GEMM roofline; "
        "for Loom, HAL dispatches ranked by summed device time"
    ),
    KNOB_TUNE_TOOL: "sweep a compile-time kernel knob on one card",
}
#: Whose tests ``wait_test`` reads: as a session of an installed framework is told, and as one whose server is built
#: from its checkout is, which shares its baseline tests and their timing lines.
_WAIT_TEST_READS = "The state and result of one test this branch submitted, or of any branch's profile test"
_WAIT_TEST_READS_NATIVE = (
    "The state and result of one test this branch submitted, of any branch's profile test, or of a baseline test "
    "of the session (blackboard_search for baseline names them)"
)
_TIMING_LINES = (
    " timing_lines are the last lines each server log of the test timed its requests with, each led by the log's "
    "path below output_dir; a server that logs none has none."
)
_WAIT_TEST_SLOTS = (
    " Every reply gives this branch's K (branch_k), the slots of it no running test of the branch takes "
    "(branch_free_slots) and the machine's test slots no test runs in or waits for (free_test_slots); the first call "
    "on a test returns at once while both are free, for the next candidate to be submitted before waiting."
)
_RESULT_GUIDE = (
    " An AgentX test's "
    "request_classes has an entry for each measured round: how many requests the client marked failed, as "
    "failed_transport (the server did not serve it) and failed_no_content (it answered and the client found nothing in "
    "the answer; failed_empty and failed_short split these by output tokens when the export says, else null with the "
    "reason), and export, the round's per-request records (aiperf's profile_export.jsonl: input length, output length "
    "and TTFT of a served request, the error of a failed one) as a path relative to the result's output_dir. A null "
    "count was not computed; it is not zero. phases says where the test's wall time went, in the order it happened "
    "(the sandbox starting, the environment rebuilt, the server booting, each round, the result signed and landed): "
    "each phase's name, seconds, gpu_seconds and, for a round's phase, the measurement point it ran for. "
    "unaccounted_seconds is the part of the wall "
    "time no phase covers, so the phases and it add up to it; both are empty or null on a result recorded without them."
)
_KNOB_TUNE_GUIDE = (
    " knob_tune: sweeps a compile-time launch parameter of a native kernel of a component the toolbox builds from its "
    "pinned checkout. params.knob names a knob the rule pack declares for such a component: a request that names none, "
    "or one the pack does not declare, is refused with the knobs it takes, each with its axes, their values and the "
    "values it may be given. A key is one value of each axis. params.axes maps an axis of the knob to the values of it "
    "to sweep (an axis left out takes all its values), params.values the values to force (all of the knob's when "
    "omitted). params.shapes is the "
    "weight shapes [m, k] of your model each key is timed at (required), params.copies the weights of each shape "
    "multiplied in one launch so they exceed the GPU's cache as a model's do (default 4), params.rounds the timed "
    "rounds (default 5). A case must be larger than the GPU's cache (copies times the weight's bytes): otherwise its "
    "repeats read a cached matrix and overstate the gain. "
    "It builds the pinned commit once per value, no card held, then times every key with the component's own operator "
    "benchmark on a card "
    "leased per round, the default build twice per round for the noise (refused with lease_leaves_no_measurement when "
    "no card can be spared). Your inbox shows the job's summary, how many keys beat the default; analysis_result "
    "returns its result: the ranked table, the noise, each key's winning value where it beat the default beyond the "
    "noise and matched the CPU backend, and the patch forcing the winners (a git patch over the pinned commit). Commit "
    "it on your branch and submit a test: the microbenchmark is advice only."
)


def _start_analysis_schema(served: Sequence[str]) -> dict[str, Any]:
    """The ``start_analysis`` schema: ``tool`` is one of ``served``, the tools the toolbox serves, and nothing else.

    The commit is the branch head, read by the server; a request that names a commit or a branch is refused by the
    schema. With nothing served ``tool`` has no ``enum``, so a call reaches the toolbox's own refusal by name.
    """
    needing = TRACE_TOOL if TRACE_TOOL in served else ""
    profile_note = f"required for {needing}, checked by the server" if needing else "checked by the server"
    tool: dict[str, Any] = {"type": _STRING, "description": f"One of: {', '.join(served) or 'none served here'}."}
    if served:
        tool["enum"] = list(served)
    return _closed(
        {
            "tool": tool,
            "params": {
                "type": _OBJECT,
                "description": "The tool's own parameters. trace_input, commit_id and profile_request_id are set by the server and refused here.",
            },
            "profile_request_id": {
                "type": _STRING,
                "description": f"The id of a profile test of this branch's head commit, run by any branch, whose trace is analysed; {profile_note}.",
            },
        },
        ["tool"],
    )


def _start_analysis_description(served: Sequence[str]) -> str:
    if not served:
        return "This toolbox serves no analysis tool: every call is refused by name."
    named = " or ".join(f"{name} ({_ANALYSIS_BLURBS[name]})" if name in _ANALYSIS_BLURBS else name for name in served)
    return (
        f"Start {named} for this branch; returns the job id at once. When the job ends its summary arrives in your "
        f"inbox, and {_ANALYSIS_RESULT_TOOL} with the job id returns its result. The commit "
        "analysed is this branch's head, set by the server; with a profile_request_id of any branch's profile test of "
        "its recipe the pointer carries its op shares." + (_KNOB_TUNE_GUIDE if KNOB_TUNE_TOOL in served else "")
    )


_PUT_KERNEL_ARTIFACT = _closed(
    {
        "kind": {"enum": sorted(kind.value for kind in LOADABLE_KERNEL_KINDS)},
        "target": {
            "type": _STRING,
            "minLength": 1,
            "description": (
                "The operator or shape the table serves, one path segment (letters, digits and ._=,+-); the merge "
                "slot of the artifact: two branches that put a table of one target compete for it. Optional when env "
                "is bound already in this session: leave it out to put under the bound target, which the returned "
                "artifact names. Required for an env no table has been put for yet (refused as target_required)."
            ),
        },
        "env": {
            "type": _STRING,
            "minLength": 1,
            "description": (
                "The environment variable the service reads the table's path from: an aiter table, e.g. "
                f"AITER_CONFIG_GEMM_A8W8, or a TunableOp results file, {TUNABLEOP_TABLE_ENV} (the delta must also "
                f"set {TUNABLEOP_ENABLED_ENV}=1 and {TUNABLEOP_TUNING_ENV}=0)."
            ),
        },
        "content": {
            "type": _STRING,
            "minLength": 1,
            "description": "The table as UTF-8 text, a CSV: the whole table, or with rows_only just your tuned rows.",
        },
        "rows_only": {
            "type": _BOOLEAN,
            "description": (
                "Only for an aiter table (AITER_CONFIG_*). content is just the rows you tuned, under the header of "
                "the image's table. The test loads the image's default table for the env and then your rows, and a "
                "shape in both is read from your rows, so you need not carry the default's rows. Give each shape "
                "once and keep the columns that identify it (M, N, K and the rest of the key, cu_num; gfx may be "
                "left out), else the test is refused before its server starts."
            ),
        },
    },
    ["kind", "env", "content"],
)
_PUT_KERNEL_ARTIFACT_DESCRIPTION = (
    "Store a tuned table, a CSV the service loads from a file named by an environment variable, and get the "
    "kernel artifact to put in the add_kernels of the delta of submit_test. Put every shape of an operator "
    "in one table: a variable loads one file, so the first table put for an env, by any branch, binds the env "
    "to its target for the session. Any branch may then put its own table (new content, its own reference) "
    "under that target, and may leave target out to take it: the returned artifact names the bound target. "
    "Only a table of another target name for the same env is refused, as kernel_variable_taken, and its "
    "message names the bound target; an env no table was put for yet needs a target (target_required). The "
    "same table put twice, by any branch, is the same artifact. With rows_only the table is just the rows you tuned: the test reads the image's "
    "default table for the env and then your rows, a shape in both from your rows, so you need not upload "
    "the default's rows. A table replaces the one your head's recipe already loads for the same env, so when "
    "your head has one, put its rows as well as yours."
)
_OPTION_REVIEW_TOOL = "option_review"
#: How many of the options still without a verdict one reply names; the count says how many there are.
_OPTION_REVIEW_REMAINING_NAMED = 30
_OPTION_REVIEW = _closed(
    {
        "entries": {
            "type": _ARRAY,
            "items": _closed(
                {
                    "option": {"type": _STRING, "minLength": 1, "description": "Any spelling the server lists."},
                    "verdict": {"enum": [verdict.value for verdict in OptionVerdict]},
                    "note": {"type": _STRING, "description": f"One line, {NOTE_CHARS} characters at most."},
                },
                ["option", "verdict", "note"],
            ),
        }
    },
    ["entries"],
)
_OPTION_REVIEW_DESCRIPTION = (
    "Record your verdict on options the session's server takes and the launch leaves unset (the inventory "
    "file your role names). Each entry names an option by any of its spellings, a verdict (candidate: you "
    "will test it; no_effect_on_step: it cannot change the time of a decode step of this workload; "
    "default_already: the launch already gets this behaviour by default, name the default you read in the "
    "source; changes_workload_or_weights: it would change what is served or measured; not_usable_here: this "
    "build, card or launch cannot run it) and a note of one line with the evidence, which is that option's "
    "own: a review in which two options share a note fails the call. Entries accumulate over "
    "calls, a later verdict on an option replacing your earlier one; the reply lists what is still without "
    "a verdict, and a call with no entry only reads that. A test that changes server arguments is refused "
    "until none is. An entry that cannot be taken fails the call, naming it, and nothing of that call is "
    "recorded."
)
_SUBMIT_TEST_DESCRIPTION = (
    "Submit a test of a recipe change for this branch; returns the request id once accepted. A profile of a "
    "commit that already has one queued, running or measured is refused as profile_exists and names that "
    "request: wait_test on it, or read the commit's op shares from the blackboard."
)
#: What ``submit_test`` adds for a session that keeps option reviews.
_SUBMIT_TEST_REVIEWED = (
    f" A test that changes server arguments is refused as {RejectionCode.OPTIONS_UNREVIEWED} while your branch's "
    f"review ({_OPTION_REVIEW_TOOL}) leaves an option the launch does not set without a verdict."
)
_QUEUE_STATE_DESCRIPTION = "Queue lengths by priority, running tests by branch, and the sandbox cold start time."
_ANALYSIS_RESULT_DESCRIPTION = (
    "The result record of a job start_analysis started for this branch: its status and summary and, once it "
    "ended, the tool's whole result, of which your inbox shows the summary only, or the error it failed with. "
    f"A job that still runs answers its status alone. A record over {ANALYSIS_RESULT_MAX_CHARS} characters "
    "is returned in pages: page is a part of the record's JSON text, chars the length of the whole text and "
    "next_offset where the next page starts. Call again with it as offset until next_offset is null, and "
    "join the pages in order to have the record."
)

BlackboardFor = Callable[[str], Blackboard]
BriefingFor = Callable[[str], StartupBriefProvider]


class McpSpecialistTokens:
    """:class:`~hyperloom.contracts.toolbox.SpecialistTokens` on the campaign's MCP service.

    One token per branch, kept in memory: asking again for a branch with a live token returns it,
    so a restarted specialist keeps working with the token its environment already has.
    """

    def __init__(self, server: McpServer) -> None:
        self._server = server
        self._lock = threading.Lock()
        self._live: dict[str, SpecialistGrant] = {}

    def issue(self, branch: str) -> SpecialistGrant:
        with self._lock:
            held = self._live.get(branch)
            if held is not None:
                return held
            token = self._server.issue_token(branch, branch)
            sink = functools.partial(self._server.attach_heartbeat, branch)
            grant = SpecialistGrant(self._server.url, SPECIALIST_TOKEN_ENV, token, sink)
            self._live[branch] = grant
            return grant

    def revoke(self, branch: str) -> None:
        with self._lock:
            self._live.pop(branch, None)
            self._server.revoke_specialist(branch)


def jsonable(value: Any) -> Any:
    """``value`` as JSON data: dataclasses become objects, enums their values, mappings string-keyed objects."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {field.name: jsonable(getattr(value, field.name)) for field in dataclasses.fields(value)}
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, Mapping):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [jsonable(item) for item in value]
    return value


async def on_home_loop(home: asyncio.AbstractEventLoop | None, call: Awaitable[T]) -> T:
    """Await ``call`` on the home loop, or hop there with ``run_coroutine_threadsafe`` and ``wrap_future``."""
    # The service answers each request on a loop that ends with it, while the toolbox runs its tests as tasks of the
    # loop it was started on: a call made on the request's loop would be cancelled the moment the reply went out.
    if home is None or asyncio.get_running_loop() is home:
        return await call
    return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(call, home))  # type: ignore[arg-type]


def wait_budget(requested: int | None) -> int:
    """The seconds a ``wait_test`` call waits at most: ``requested`` held to 1..:data:`WAIT_TEST_MAX_SECONDS`."""
    if requested is None:
        return WAIT_TEST_MAX_SECONDS
    return min(max(int(requested), 1), WAIT_TEST_MAX_SECONDS)


@dataclasses.dataclass(frozen=True)
class SpecialistToolOptions:
    """What :func:`register_specialist_tools` may be told besides the toolbox and the blackboards.

    ``claim_ttl_seconds`` is how long a claim a specialist takes lives. ``toolbox_loop`` is the loop the toolbox was
    started on; every call to the toolbox is made on it. When omitted it is the running loop of the caller, so
    registering from the coroutine that started the toolbox is enough; without a running loop the toolbox is called on
    the loop of each request, which suits a toolbox that keeps no tasks.
    ``learnings`` is the session's one finder of the specialists' learnings (the blackboard's ``LessonRecall``, which
    adds past sessions' lessons); without it ``blackboard_learnings`` finds this session's only.
    ``briefing_for`` gives the provider of the brief of a branch (the blackboard's ``SessionBriefs.for_branch``), called
    with the caller's branch from the token at every ``blackboard_brief``; without it the blackboard's own brief is
    returned. ``analysis`` starts ``start_analysis`` jobs (the real toolbox is one); without it that tool refuses by
    name. ``wait_poll_seconds`` is how often ``wait_test`` reads the record of the test it waits for.
    ``option_reviews`` keeps each branch's review of the options the session's server takes and its launch leaves
    unset; with it ``option_review`` is served and ``submit_test`` holds a test to its branch's review
    (:meth:`~.option_reviews.OptionReviews.check`), and without it (a session that laid no option inventory) neither.
    ``native_server`` says the session's server is built from its framework's checkout: every branch then reads the
    session's baseline tests, whose results carry the server's timing lines, and ``wait_test`` says so. ``workload``
    is the kind of the session's workload: an AgentX session's ``wait_test`` tells the branch's free slots and returns
    early while a test of it would start now.
    """

    claim_ttl_seconds: float = 600.0
    toolbox_loop: asyncio.AbstractEventLoop | None = None
    learnings: LearningFinder | None = None
    briefing_for: BriefingFor | None = None
    analysis: AnalysisStarter | None = None
    wait_poll_seconds: float = WAIT_POLL_SECONDS
    option_reviews: OptionReviews | None = None
    native_server: bool = False
    workload: WorkloadKind = WorkloadKind.INFERENCEX


def _wait_test_description(options: SpecialistToolOptions) -> str:
    return (
        f"{_WAIT_TEST_READS_NATIVE if options.native_server else _WAIT_TEST_READS}: returns at once for a test "
        "that is over, else as soon as its result lands, or after wait_seconds with the test's progress; call it "
        "again to keep waiting. A test in state pending_build is waiting for the native builds its change needs "
        "(progress.builds, each with its eta_seconds), not stuck."
        + (_TIMING_LINES if options.native_server else "")
        + _RESULT_GUIDE
        + (_WAIT_TEST_SLOTS if options.workload is WorkloadKind.AGENTX else "")
    )


def _is_over(record: Any) -> bool:
    return record.withdrawn_at is not None or record.result is not None


def _result_document(request_id: str, record: Any) -> dict[str, Any]:
    """What ``wait_test`` answers for the blackboard's ``record`` of ``request_id``, a test that is over."""
    return {
        "request_id": request_id,
        "state": "withdrawn" if record.withdrawn_at is not None else "measured",
        "withdrawal_reason": record.withdrawal_reason,
        "result": jsonable(record.result),
        "judgement": jsonable(record.judgement),
        "conclusion": jsonable(record.conclusion),
    }


def _waiting_document(request_id: str, waited: float, progress: TestProgress | None) -> dict[str, Any]:
    """What ``wait_test`` answers for a test that is not over: its state and the toolbox's progress, in seconds.

    A test the toolbox neither queues nor runs (its outcome is logged but not yet in the blackboard) is ``in_flight``
    with no progress. A ``pending_build`` test's progress lists its native builds: key, component, state and eta.
    """
    document: dict[str, Any] = {
        "request_id": request_id,
        "state": "in_flight" if progress is None else progress.state,
        "waited_seconds": round(waited),
    }
    if progress is not None:
        document["progress"] = {
            name: round(value) if isinstance(value, float) else value
            for name, value in jsonable(progress).items()
            if name not in ("state", "builds") and value is not None
        }
        if progress.builds:
            document["progress"]["builds"] = [
                {"key": b.key, "component": b.component, "state": b.state.value, "eta_seconds": round(b.eta_seconds)}
                for b in progress.builds
            ]
    return document


def _slot_fields(slots: BranchSlots) -> dict[str, Any]:
    hint = (
        f"{slots.free} free slot(s): prepare and submit your next candidate"
        if slots.start_now
        else "no slot free: a test submitted now waits in the queue"
    )
    return {"branch_k": slots.k, "branch_free_slots": slots.free, "free_test_slots": slots.free_tests, "hint": hint}


def _record_page(job_id: str, text: str, offset: int) -> dict[str, Any]:
    """The page of ``text``, the JSON of the result record of ``job_id``, that starts at ``offset``: as much of it as
    one reply of :data:`ANALYSIS_RESULT_MAX_CHARS` holds beside the page's other fields, but always one character so
    that every page moves on. The reply is JSON too, so a quote or a backslash of the page is sent as two characters.
    The pages joined in order are the record's JSON."""

    def upto(end: int) -> dict[str, Any]:
        page = {"job_id": job_id, "chars": len(text), "offset": offset, "page": text[offset:end], "next_offset": None}
        if end < len(text):
            page |= {"next_offset": end, "more": f"call {_ANALYSIS_RESULT_TOOL} with offset {end} for the next page"}
        return page

    # An empty page names its own offset twice as the next; the real next has at most the digits of the length.
    room = ANALYSIS_RESULT_MAX_CHARS - len(json.dumps(upto(offset))) - 2 * (len(str(len(text))) - len(str(offset)))
    end = offset
    while end < len(text) and (room := room - (2 if text[end] in '"\\' else 1)) >= 0:
        end += 1
    return upto(max(end, offset + 1))


def _inbox_cursor(feed: str, held: Sequence[tuple[str, str]]) -> str:
    return json.dumps({_FEED: feed, _HELD: [list(item) for item in held]}, separators=(",", ":"))


def reply_inbox(blackboards: BlackboardFor) -> ReplyAnnotator:
    """The reply annotator that adds what arrived in the caller's branch inbox since its token's last reply.

    A token's first call is asked with no cursor, so the whole feed is read and the service drops that text: a late
    first call or a restarted service starts from the end. The cursor, kept by the service per token, holds the
    blackboard's own and the items past :data:`REPLY_INBOX_LINES` that a reply only counted, which the next reply lists
    first. A ``wait_test`` reply carries the test it was asked about, so the item naming that test is left out of it.
    """

    async def annotate(call: ReplyCall, cursor: str | None) -> ReplyNote:
        branch = call.principal.branch
        kept = json.loads(cursor) if cursor else {_FEED: "", _HELD: []}
        unread = await blackboards(branch).poll(branch, kept[_FEED])
        if cursor is None:
            return ReplyNote("", _inbox_cursor(unread.cursor, ()))
        asked = call.arguments.get("request_id") if call.tool == _CARRIES_REQUEST and not call.is_error else None
        new = [(item.pointer, f"{item.kind.value} {item.pointer}: {item.summary}") for item in unread.items]
        items = [(pointer, line) for pointer, line in [*kept[_HELD], *new] if pointer != asked]
        lines = [line for _, line in items[:REPLY_INBOX_LINES]]
        if len(items) > REPLY_INBOX_LINES:
            lines.append(f"... {len(items) - REPLY_INBOX_LINES} more, listed in your next tool reply")
        text = "\n".join([REPLY_INBOX_HEADER, *lines]) if lines else ""
        return ReplyNote(text, _inbox_cursor(unread.cursor, items[REPLY_INBOX_LINES:]))

    return annotate


@dataclasses.dataclass
class _SpecialistTools:
    """The handlers of the specialist tools of one session. Each takes the branch from the caller's token, and every
    call to the toolbox is made on ``home``, the loop the toolbox runs its tests on (:func:`on_home_loop`)."""

    toolbox: Toolbox
    blackboards: BlackboardFor
    options: SpecialistToolOptions
    home: asyncio.AbstractEventLoop | None
    #: The tests ``wait_test`` was asked about. In an AgentX session the first wait on a test returns at once while
    #: a test of its branch would start now, so that the slot is filled before the specialist waits; later waits on
    #: that test block, so a branch with nothing to submit does not spin on the call.
    waited_on: set[str] = dataclasses.field(default_factory=set)

    async def submit_test(self, arguments: dict[str, Any], ctx: CallContext) -> dict[str, str]:
        kind, purpose = arguments["kind"], arguments["purpose"]
        if (kind, purpose) not in _SPECIALIST_PAIR_VALUES:
            own = " and ".join(f"kind {one} with purpose {other}" for one, other in _SPECIALIST_PAIR_VALUES)
            raise InvalidParamsError(f"kind {kind} does not go with purpose {purpose}: a specialist submits {own}")
        try:
            request = MeasuredRequest.from_document({**arguments, "branch_id": ctx.principal.branch})
        except ValueError as exc:  # MeasurementError and RecipeError both are
            raise InvalidParamsError(str(exc)) from exc
        try:
            if self.options.option_reviews is not None:
                self.options.option_reviews.check(request)
            return {"request_id": await on_home_loop(self.home, self.toolbox.submit_test(request))}
        except RequestRejected as exc:
            raise ToolError(f"rejected ({exc.code}): {exc.reason}") from exc
        except Backpressure as exc:
            raise ToolError(f"backpressure: {exc}; submit again later") from exc

    async def put_kernel_artifact(self, arguments: dict[str, Any], _ctx: CallContext) -> dict[str, object]:
        try:
            data = arguments["content"].encode()
        except UnicodeEncodeError as exc:
            raise InvalidParamsError("content is not UTF-8 text") from exc
        kind, rows_only = KernelKind(arguments["kind"]), arguments.get("rows_only", False)
        call = self.toolbox.put_kernel_artifact(kind, arguments.get("target"), arguments["env"], data, rows_only)
        try:
            artifact = await on_home_loop(self.home, call)
        except RequestRejected as exc:
            raise ToolError(f"rejected ({exc.code}): {exc.reason}") from exc
        return artifact.to_document()

    async def _record(self, ctx: CallContext, request_id: str, *, or_shared: bool) -> Any:
        """The blackboard's record of ``request_id``, when the caller's branch asked for it or, with ``or_shared``,
        when it is a test every branch reads.

        Such is a PROFILE test of any branch: ``submit_test`` refuses a second profile of a commit with the id of the
        first (``profile_exists``), which may be another branch's, and the caller waits on it. In a session whose
        server is built from its checkout so is a BASELINE test, which only the session submits: it measured the root
        every branch starts from, so its result is what a branch with no test of its own yet has of the server's timing.
        """
        try:
            record = await self.blackboards(ctx.principal.branch).record(request_id)
        except BlackboardError as exc:
            raise ToolError(f"{type(exc).__name__}: {exc}") from exc
        request = record.request
        shared = or_shared and (
            request.kind is TestKind.PROFILE or (self.options.native_server and request.purpose is Purpose.BASELINE)
        )
        if request.branch != ctx.principal.branch and not shared:
            raise ToolForbidden("a specialist reads the tests of its own branch only")
        return record

    async def _slots(self, branch: str) -> BranchSlots | None:
        """What an AgentX session's ``wait_test`` tells of the branch's slots; ``None`` in any other session."""
        if self.options.workload is not WorkloadKind.AGENTX:
            return None
        return (await on_home_loop(self.home, self.toolbox.queue_state())).slots_of(branch)

    async def wait_test(self, arguments: dict[str, Any], ctx: CallContext) -> dict[str, Any]:
        request_id, branch = arguments["request_id"], ctx.principal.branch
        budget, started = wait_budget(arguments.get("wait_seconds")), time.monotonic()
        record = await self._record(ctx, request_id, or_shared=True)
        first, slots = request_id not in self.waited_on, await self._slots(branch)
        self.waited_on.add(request_id)
        if not (first and slots is not None and slots.start_now):
            while not _is_over(record) and (left := budget - (time.monotonic() - started)) > 0:
                await asyncio.sleep(min(self.options.wait_poll_seconds, left))
                record = await self._record(ctx, request_id, or_shared=True)
            slots = await self._slots(branch)
        shown = {} if slots is None else _slot_fields(slots)
        if _is_over(record):
            return _result_document(request_id, record) | shown
        progress = await on_home_loop(self.home, self.toolbox.progress(request_id))
        return _waiting_document(request_id, time.monotonic() - started, progress) | shown

    async def cancel_test(self, arguments: dict[str, Any], ctx: CallContext) -> dict[str, str]:
        """Take back a test of the caller's own branch: a shared test stays with the branch that asked for it."""
        await self._record(ctx, arguments["request_id"], or_shared=False)
        try:
            return {"outcome": (await on_home_loop(self.home, self.toolbox.cancel(arguments["request_id"]))).value}
        except ToolboxError as exc:
            raise ToolError(f"{type(exc).__name__}: {exc}") from exc

    async def queue_state(self, _arguments: dict[str, Any], _ctx: CallContext) -> dict[str, Any]:
        state = await on_home_loop(self.home, self.toolbox.queue_state())
        return {**jsonable(state), "queued": state.queued, "running": state.running}

    async def start_analysis(self, arguments: dict[str, Any], ctx: CallContext) -> dict[str, str]:
        analysis = self.options.analysis
        if analysis is None:
            raise ToolError(
                f"rejected ({RejectionCode.NO_TOOL_EXECUTOR}): this campaign runs no asynchronous tool executor"
            )
        call = analysis.submit_analysis(
            ctx.principal.branch,
            str(arguments["tool"]),
            arguments.get("params") or {},
            str(arguments.get("profile_request_id") or ""),
        )
        try:
            return {"job_id": await on_home_loop(self.home, call)}
        except RequestRejected as exc:
            raise ToolError(f"rejected ({exc.code}): {exc.reason}") from exc

    async def analysis_result(self, arguments: dict[str, Any], ctx: CallContext) -> dict[str, Any]:
        """The result record of a job of the caller's branch: whole, or the page at ``offset`` of one too long for a
        reply. Served only with an analysis starter."""
        job_id = arguments["job_id"]
        assert self.options.analysis is not None
        try:
            call = self.options.analysis.analysis_result(ctx.principal.branch, job_id)
            record = await on_home_loop(self.home, call)
        except PermissionError:
            raise ToolForbidden("a specialist reads the jobs of its own branch only") from None
        except LookupError:
            raise ToolError(f"this toolbox ran no job {job_id!r}") from None
        text, offset = json.dumps(record, default=str), int(arguments.get("offset") or 0)
        if not offset and len(text) <= ANALYSIS_RESULT_MAX_CHARS:
            return dict(record)
        if offset >= len(text):
            raise ToolError(
                f"offset {offset} is past the end of the {len(text)} characters of the result record of {job_id}"
            )
        return _record_page(job_id, text, offset)

    def option_review(self, arguments: dict[str, Any], ctx: CallContext) -> dict[str, object]:
        """Record the entries in the caller's branch's review and answer where it stands. Served only with option
        reviews."""
        entries = [
            ReviewEntry(entry["option"], OptionVerdict(entry["verdict"]), entry["note"])
            for entry in arguments["entries"]
        ]
        assert self.options.option_reviews is not None
        try:
            standing = self.options.option_reviews.record(ctx.principal.branch, entries)
        except ReviewRefused as exc:
            raise ToolError(f"nothing recorded: {exc}") from exc
        return {
            "total": standing.total_unset,
            "covered": standing.covered,
            "remaining": len(standing.remaining),
            "first_remaining": list(standing.remaining[:_OPTION_REVIEW_REMAINING_NAMED]),
            "complete": standing.complete,
            "candidates": list(standing.candidates),
        }

    async def blackboard(self, arguments: dict[str, Any], ctx: CallContext) -> str:
        """The blackboard's own tool ``ctx.tool``, bound to the blackboard handle and the brief of the caller's
        branch."""
        branch, options = ctx.principal.branch, self.options
        briefing = options.briefing_for(branch) if options.briefing_for is not None else None
        bound = blackboard_tools(
            self.blackboards(branch),
            briefing,
            branch=branch,
            ttl_seconds=options.claim_ttl_seconds,
            learnings=options.learnings,
        )
        text = await {tool.name: tool for tool in bound}[ctx.tool].handler(arguments)
        if text.startswith(ERROR):
            raise ToolError(text[len(ERROR) :].strip())
        return text


def register_specialist_tools(
    server: McpServer,
    *,
    toolbox: Toolbox,
    blackboards: BlackboardFor,
    options: SpecialistToolOptions = SpecialistToolOptions(),
) -> None:
    """Register every specialist tool; ``blackboards(branch)`` is the blackboard handle that writes as that branch.

    ``analysis_result`` is served with an analysis tool and ``option_review`` with option reviews; the blackboard's
    tools come last, under the definitions the blackboard itself owns.
    """
    home = options.toolbox_loop
    if home is None:
        with contextlib.suppress(RuntimeError):
            home = asyncio.get_running_loop()
    tools = _SpecialistTools(toolbox, blackboards, options, home)
    served = options.analysis.analysis_tools if options.analysis is not None else ()
    reviewed = _SUBMIT_TEST_REVIEWED if options.option_reviews is not None else ""
    offered: list[tuple[str, str, Mapping[str, Any], ToolHandler]] = [
        ("submit_test", _SUBMIT_TEST_DESCRIPTION + reviewed, _SUBMIT_TEST, tools.submit_test),
        ("put_kernel_artifact", _PUT_KERNEL_ARTIFACT_DESCRIPTION, _PUT_KERNEL_ARTIFACT, tools.put_kernel_artifact),
        ("wait_test", _wait_test_description(options), _WAIT_TEST, tools.wait_test),
        ("cancel_test", "Take back a test of this branch that has not finished.", _REQUEST_ID, tools.cancel_test),
        ("queue_state", _QUEUE_STATE_DESCRIPTION, _NO_ARGUMENTS, tools.queue_state),
        ("start_analysis", _start_analysis_description(served), _start_analysis_schema(served), tools.start_analysis),
    ]
    if served:
        offered.append((_ANALYSIS_RESULT_TOOL, _ANALYSIS_RESULT_DESCRIPTION, _ANALYSIS_RESULT, tools.analysis_result))
    if options.option_reviews is not None:
        offered.append((_OPTION_REVIEW_TOOL, _OPTION_REVIEW_DESCRIPTION, _OPTION_REVIEW, tools.option_review))
    # Binding to no blackboard is enough to read the definitions; no handler of this probe is ever called.
    for tool in blackboard_tools(cast(Blackboard, None), branch="", ttl_seconds=options.claim_ttl_seconds):
        offered.append((tool.name, tool.description, tool.input_schema, tools.blackboard))
    server.attach_reply_annotator(reply_inbox(blackboards))
    for name, description, schema, handler in offered:
        server.register(name, description=description, schema=schema, handler=handler)


__all__ = [
    "REPLY_INBOX_HEADER",
    "REPLY_INBOX_LINES",
    "SPECIALIST_PAIRS",
    "SPECIALIST_TOKEN_ENV",
    "BriefingFor",
    "BlackboardFor",
    "McpSpecialistTokens",
    "SpecialistToolOptions",
    "WAIT_POLL_SECONDS",
    "WAIT_TEST_MAX_SECONDS",
    "jsonable",
    "on_home_loop",
    "register_specialist_tools",
    "reply_inbox",
    "wait_budget",
]
