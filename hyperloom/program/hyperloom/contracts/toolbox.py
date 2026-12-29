# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The toolbox as the other multi-branch modules call it: submit a test, cancel it, read the queue and its progress.

A module hands the toolbox a :class:`~hyperloom.contracts.measurement.TestRequest` and gets the ``request_id`` back
once the toolbox accepted it. Acceptance is the toolbox's checks (the request validates, the
parent recipe is read, the delta applies, the measurement surface matches), so a request that cannot be measured is
refused here and never queues. The result does not come back through this interface: the toolbox writes it to the
blackboard, which pushes it to the submitting branch's inbox. The writer protocols it uses are the blackboard's
:class:`~hyperloom.contracts.blackboard.interfaces.TestRecordSink` (``write_request`` when it accepts,
``write_result`` when the result is in, ``write_withdrawal`` when it takes a test back unmeasured) and
:class:`~hyperloom.contracts.blackboard.interfaces.NodeHealth` (the cards lost for good).

Like the blackboard's interfaces, every method is a coroutine.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Literal, Protocol

from hyperloom.contracts.measurement import PRIORITY_HIGHEST, PRIORITY_LOWEST, AttachmentRef, TestRequest
from hyperloom.contracts.recipe import KernelArtifact, KernelKind
from hyperloom.contracts.blackboard.vocab import LeaseKind


class ToolboxError(Exception):
    """Base of every error the toolbox raises."""


class RejectionCode(str, Enum):
    """The checks the toolbox can refuse a request on, as the ``code`` of :class:`RequestRejected`: a stable name that
    crosses the MCP boundary to the agent, which may react to one of them."""

    INVALID_REQUEST = "invalid_request"  # the request breaks the contract of 3.7
    UNKNOWN_PARENT = "unknown_parent"  # the parent commit is not in the experiment repository
    PARENT_NOT_HEAD = (
        "parent_not_head"  # an explore of a specialist branch names a parent commit that is not the branch's head
    )
    # the delta does not fit the parent recipe, a patch does not apply, or it changes the root's weight precision or
    # makes the launch one the frameworks read in two ways
    DELTA_NOT_APPLICABLE = "delta_not_applicable"
    BASE_IMAGE_MISMATCH = "base_image_mismatch"  # the recipe's base image is not the active framework image
    SURFACE_MISMATCH = "surface_mismatch"  # the measurement surface differs from the active canonical one
    UNKNOWN_RETEST = "unknown_retest"  # ``retest_of`` names no accepted request
    BRANCH_STOPPED = (
        "branch_stopped"  # the queue policy lists the branches that may submit and this one is not among them
    )
    SPECULATIVE_CONTEXT_COPY_ON_SYNTHETIC = (
        "speculative_context_copy_on_synthetic"  # an InferenceX candidate introduces or changes a context-copy draft
    )
    SPECULATIVE_DECODING_PINNED = "speculative_decoding_pinned"  # a candidate simulates the acceptance of a draft its parent verifies, or an AgentX one changes the draft or simulated acceptance its parent pins
    SPECULATIVE_ACCEPTANCE_NOT_GOLDEN_ON_SYNTHETIC = "speculative_acceptance_not_golden_on_synthetic"  # an InferenceX candidate turns a model-based draft on without forcing the acceptance InferenceX records for it
    HARNESS_FLAG_CHANGED = "harness_flag_changed"  # a benchmark-harness flag (--no-enable-prefix-caching) is in effect, over the session's base, for the candidate or its parent alone
    UNSUPPORTED_KIND = "unsupported_kind"  # the toolbox's backend does not run this kind of test (a local backend: profile, repro), or has no cards to lease
    PROFILE_EXISTS = "profile_exists"  # a PROFILE of this commit and recipe is already queued, running or measured: ``existing_request_id``
    EMPTY_DELTA = "empty_delta"  # an explore test whose delta changes nothing
    NO_EFFECTIVE_CHANGE = "no_effective_change"  # an explore test whose candidate recipe equals its parent's: the delta restates the parent
    UPSTREAM_LABEL_UNSUPPORTED = (
        "upstream_label_unsupported"  # a delta moves the upstream_ref or upstream_repo of a component the parent has
    )
    ONLINE_TUNING_UNSUPPORTED = "online_tuning_unsupported"  # the candidate runs TunableOp with tuning on: its test never ends in a bounded time
    LAUNCH_CONFIG_ONLY = "launch_config_only"  # a candidate whose recipe holds a patch or a kernel artifact, in a session that keeps launch configuration only (``run --no-source-changes``)
    CONTEXT_BELOW_EVAL = "context_below_eval"  # an accuracy test whose launch serves less context than its evaluation runs in (every request answers 400)
    QUALITY_REFERENCE_MISSING = "quality_reference_missing"  # a scriptable test that compares with the quality reference before PRELUDE established it
    RANKS_NOT_CARDS = (
        "ranks_not_cards"  # the launch would start its framework on more or fewer ranks than the cards its test holds
    )
    ATTACHMENT_TOO_LARGE = (
        "attachment_too_large"  # ``put_attachment``: the data, or what a directory archive expands to, passes the cap
    )
    ATTACHMENT_UNREADABLE = "attachment_unreadable"  # ``put_attachment``: a ``dir`` attachment is not a tar archive
    ATTACHMENT_UNSAFE = "attachment_unsafe"  # ``put_attachment``: a ``dir`` archive has a path that escapes, a link, or too many entries
    ATTACHMENTS_UNSUPPORTED = (
        "attachments_unsupported"  # ``put_attachment``, ``put_kernel_artifact``: this toolbox has no blob store
    )
    KERNEL_ARTIFACT_INVALID = (
        "kernel_artifact_invalid"  # ``put_kernel_artifact``: the table, target or variable cannot be loaded as given
    )
    KERNEL_VARIABLE_TAKEN = (
        "kernel_variable_taken"  # ``put_kernel_artifact``: the variable already loads the table of another target
    )
    TARGET_REQUIRED = "target_required"  # ``put_kernel_artifact``: no target given and the variable is bound to none yet in this session
    LEASE_LEAVES_NO_MEASUREMENT = (
        "lease_leaves_no_measurement"  # leasing would leave too few cards for a test without sharing
    )
    LEASE_EXISTS = "lease_exists"  # ``lease_branch_sandbox``: the branch already holds a lease
    BUILD_AFTER_DEADLINE = "build_after_deadline"  # the native builds the stack still needs and one test of its kind would end past the branch's deadline
    TEST_AFTER_DEADLINE = "test_after_deadline"  # a test that needs no new build: one test of its kind would end past the branch's deadline
    OPTIONS_UNREVIEWED = "options_unreviewed"  # a specialist's explore changes server arguments while its branch's option review leaves an unset option without a verdict
    OPTION_SET_BY_ENV = (
        "option_set_by_env"  # a specialist's explore sets the environment variable the server reads an option from
    )
    TOOL_NOT_ALLOWED = "tool_not_allowed"  # ``start_analysis``: a tool a specialist may not start
    SERVER_OWNED_PARAM = (
        "server_owned_param"  # ``start_analysis``: a parameter the server sets from the branch or its profile test
    )
    COMMIT_UNKNOWN = "commit_unknown"  # ``start_analysis``: the branch's head commit cannot be read
    PROFILE_REQUEST_UNVERIFIED = (
        "profile_request_unverified"  # ``start_analysis``: the named request is no profile test of the branch's head
    )
    PROFILE_REQUIRED = "profile_required"  # ``start_analysis``: the tool reads a profile test and none is named
    NO_TOOL_EXECUTOR = "no_tool_executor"  # ``start_analysis``: this toolbox runs no analysis tools
    TOOL_UNAVAILABLE_ON_BACKEND = (
        "tool_unavailable_on_backend"  # ``start_analysis``: the toolbox's backend does not run this tool
    )
    PROFILE_WITHOUT_TRACE = "profile_without_trace"  # ``start_analysis``: the profile test left no trace to analyse

    def __str__(self) -> str:
        return self.value


class RequestRejected(ToolboxError):
    """The toolbox refused the request; it was not queued and nothing was written. ``reason`` says why.

    ``code`` is a short stable name of the refused check, for a caller that reacts to one of them
    (:class:`RejectionCode`); ``reason`` is the text for a person or a log. ``existing_request_id`` is set by the
    refusals that point at a request already accepted (``profile_exists``): the one the caller waits for instead.
    """

    def __init__(
        self,
        reason: str,
        code: RejectionCode = RejectionCode.INVALID_REQUEST,
        *,
        existing_request_id: str | None = None,
    ) -> None:
        super().__init__(f"{code}: {reason}")
        self.reason = reason
        self.code = code
        self.existing_request_id = existing_request_id


class Backpressure(ToolboxError):
    """The branch has too many tests queued; the request was not accepted and the caller submits it again later."""

    def __init__(self, branch_id: str, queued: int, limit: int) -> None:
        super().__init__(f"branch {branch_id!r} has {queued} tests queued, the limit is {limit}")
        self.branch_id = branch_id
        self.queued = queued
        self.limit = limit


class UnknownTestRequest(ToolboxError, LookupError):
    """The toolbox accepted no request with this ``request_id``."""


class TestWithdrawn(ToolboxError):
    """The test was withdrawn before it produced a result; ``reason`` is what the toolbox wrote to the blackboard."""

    __test__ = False

    def __init__(self, request_id: str, reason: str) -> None:
        super().__init__(f"{request_id} was withdrawn: {reason}")
        self.request_id = request_id
        self.reason = reason


class WorkloadKind(str, Enum):
    """The kind of workload a campaign measures; the judging rule differs."""

    INFERENCEX = "inferencex"  # fixed workload: the rule gate refuses a result without an accuracy score
    AGENTX = "agentx"  # accuracy is a separate ``accuracy`` test after a positive result
    SCRIPTABLE = "scriptable"  # a server-less script (xDiT): its accuracy is its image-quality gate, read as a pass


class CancelOutcome(str, Enum):
    WITHDRAWN = "withdrawn"  # queued or running and not finished: the toolbox wrote a withdrawal
    FINISHED = "finished"  # the result was already written; nothing was changed


class BuildState(str, Enum):
    """Where one native build a waiting test needs stands."""

    QUEUED = "queued"
    BUILDING = "building"
    READY = "ready"
    FAILED = "failed"


@dataclass(frozen=True)
class BuildStatus:
    """One native build by its store ``key`` and ``component``.

    ``eta_seconds`` is always set while the build is not over: the median wall time of earlier builds of that component
    on that image, else the recipe's budget; it is 0 once the build is ``ready`` or ``failed``. ``build_seconds`` is the
    CPU time of a finished build (0 before it finishes).
    """

    key: str
    component: str
    state: BuildState
    eta_seconds: float
    build_seconds: float = 0.0


@dataclass(frozen=True)
class BranchSlots:
    """A branch's K, the slots of it its running tests leave and the test slots free now: a test of the branch
    submitted now starts at once only while both are free (:attr:`start_now`)."""

    k: int
    free: int
    free_tests: int

    @property
    def start_now(self) -> bool:
        return self.free > 0 and self.free_tests > 0


@dataclass(frozen=True)
class QueueState:
    """What the scheduler reads: queue lengths by priority, running tests by branch, cold start time.

    ``queued_by_priority`` has a key for every priority of 0 to 4, ``running_by_branch`` only for branches with a test
    running. ``queued_by_branch`` counts what each branch has waiting, the number the backpressure limit applies to.
    ``cold_start_seconds`` is the recent sandbox cold start (``None`` before the first one).
    ``pending_build_by_branch`` counts each branch's tests that wait for native builds; they hold no card and are in
    neither ``queued`` nor ``running``, but they count against the branch's K for backpressure. ``builds`` is the
    session's ledger of the builds this toolbox ran: queued, building and done, each with its ``build_seconds``.
    ``k_by_branch`` is the K of every branch the queue's policy names or holds a test of, and ``free_slots_by_branch``
    the slots of that K its running tests leave (a purpose exempt from K takes none): the queue starts the branch's
    queued tests in them. ``free_test_slots`` is how many more tests could start now: what the policy and the cards not
    leased out run at once, less the tests running and the queued tests their branch's K does not hold back.
    ``idle_test_slots`` is how many more tests the queue would start at once beside those running, under its global
    concurrency lowered to what the cards and sandboxes the leases leave run, whatever waits; 0 while a lease holds
    cards the running tests were started under, and from a toolbox that reports no queue. A profile runs alone: both
    ``free_test_slots`` and ``idle_test_slots`` are 0 while one runs, and while one waits at its turn for the running
    tests to end. ``queued_behind_alone`` is how many of the queued tests would start now did no test run alone: they
    wait for that test, and the rest (:attr:`queued_for_cards`) for a card or for their branch's K.
    """

    queued_by_priority: Mapping[int, int] = field(default_factory=lambda: dict.fromkeys(_PRIORITIES, 0))
    running_by_branch: Mapping[str, int] = field(default_factory=dict)
    queued_by_branch: Mapping[str, int] = field(default_factory=dict)
    cold_start_seconds: float | None = None
    pending_build_by_branch: Mapping[str, int] = field(default_factory=dict)
    builds: tuple[BuildStatus, ...] = ()
    k_by_branch: Mapping[str, int] = field(default_factory=dict)
    free_slots_by_branch: Mapping[str, int] = field(default_factory=dict)
    free_test_slots: int = 0
    idle_test_slots: int = 0
    queued_behind_alone: int = 0

    def slots_of(self, branch: str) -> BranchSlots:
        return BranchSlots(
            self.k_by_branch.get(branch, 0), self.free_slots_by_branch.get(branch, 0), self.free_test_slots
        )

    @property
    def queued(self) -> int:
        return sum(self.queued_by_priority.values())

    @property
    def queued_for_cards(self) -> int:
        return self.queued - self.queued_behind_alone

    @property
    def running(self) -> int:
        return sum(self.running_by_branch.values())


_PRIORITIES = range(PRIORITY_HIGHEST, PRIORITY_LOWEST + 1)


@dataclass(frozen=True)
class TestProgress:
    """How far a test that has not finished has got, as the toolbox knows it; a field it cannot tell is ``None``.

    A ``queued`` test has ``queued_ahead``, the waiting tests whose turn the queue puts before its own (a test of
    a branch at its K is counted, though it may not start first). A ``running`` test has ``running_seconds`` since it
    left the queue and, when its live output can be read, ``last_output_seconds_ago`` (since its newest server or
    benchmark log was written) and ``last_line`` (that log's last non-empty line, cleaned and shortened). A
    ``pending_build`` test waits for the native builds its stack needs and holds no card; ``builds`` has one status per
    build, and is empty in any other state.
    """

    __test__ = False

    state: Literal["pending_build", "queued", "running"]
    queued_ahead: int | None = None
    running_seconds: float | None = None
    last_output_seconds_ago: float | None = None
    last_line: str | None = None
    builds: tuple[BuildStatus, ...] = ()


@dataclass(frozen=True)
class MeasurementCapacity:
    """How many cards the toolbox can still measure on. The scheduler stops a session when ``usable_cards`` falls below
    the cards one test needs (``scheduling.events.no_measurement_cards``).

    ``total_cards`` is the card pool the toolbox owns; ``usable_cards`` is the total minus the cards that are lost for
    good (those whose holder processes the toolbox no longer expects to go). ``known`` is ``False`` for
    a toolbox that has no card pool of its own to read (both counts are then 0 and mean nothing): the caller does not
    compare against them. ``leased_cards`` are the usable cards any lease holds (branch sandboxes, through
    ``RealToolbox.lease_branch_sandbox``, and tool jobs such as ``knob_tune``), which no test runs on until they are
    released, and those withheld until the processes an ended sandbox left on them are gone.
    """

    total_cards: int
    usable_cards: int
    known: bool = True
    leased_cards: int = 0

    def __post_init__(self) -> None:
        if not 0 <= self.usable_cards <= self.total_cards:
            raise ValueError(f"usable_cards {self.usable_cards} must be between 0 and total_cards {self.total_cards}")
        if not 0 <= self.leased_cards <= self.usable_cards:
            raise ValueError(f"leased_cards {self.leased_cards} must be between 0 and usable_cards {self.usable_cards}")

    @property
    def measurement_cards(self) -> int:
        """The usable cards tests can run on, busy ones included: those not in ``leased_cards``."""
        return self.usable_cards - self.leased_cards

    @classmethod
    def unknown(cls) -> MeasurementCapacity:
        return cls(0, 0, known=False)


@dataclass(frozen=True)
class LeaseCharge:
    """What a lease's cards are for and who pays for them: the blackboard records every lease with its ``kind``, a tool
    job's ``tool``, and the ``branch`` its card time is charged to (the holder's own branch, or the branch that submitted
    a tool's job). ``interruptible`` means the holder can give the card back when a measurement queues."""

    kind: LeaseKind
    branch: str
    tool: str = ""
    interruptible: bool = False


@dataclass(frozen=True)
class BranchLease:
    """What a branch's sandbox holds from ``RealToolbox.lease_branch_sandbox`` until ``release_branch_sandbox``.

    ``gpu_ids`` are absolute card ids, the ones ``HIP_VISIBLE_DEVICES`` names in ``env``. ``root`` is the lease's own
    working directory below the toolbox's session directory; it stays after the release. ``env`` is the session image's
    environment as a test gets it, with every credential and GPU mask taken out and ``HIP_VISIBLE_DEVICES`` set to the
    leased cards. ``remaining_cards`` is how many cards tests can still run on with this lease held
    (:attr:`MeasurementCapacity.measurement_cards`).
    """

    lease_id: str
    branch_id: str
    gpu_ids: tuple[int, ...]
    root: Path
    env: Mapping[str, str] = field(repr=False)
    remaining_cards: int


@dataclass(frozen=True)
class SpecialistGrant:
    """What a specialist's CLI needs to reach the campaign's MCP service: the address, and the token with the name of
    the environment variable it travels in (the token never goes into a configuration file)."""

    url: str
    token_env: str
    token: str = field(repr=False)
    #: Hands over a ``beat()`` the service calls every minute or so while a call of this token is in progress.
    heartbeat_sink: Callable[[Callable[[], None]], None] = field(default=lambda _beat: None, repr=False, compare=False)


class SpecialistTokens(Protocol):
    """Issues and takes back the MCP tokens of the branches' specialists; the specialist runtime calls it.

    The token belongs to the branch: a second ``issue`` for a branch whose token is live returns the same grant, so a specialist restarted after it was lost keeps its token. ``revoke`` ends the branch's
    token for good; after it, the next ``issue`` makes a new one. Neither is a coroutine: both are local and quick.
    """

    def issue(self, branch: str) -> SpecialistGrant: ...

    def revoke(self, branch: str) -> None: ...


class Toolbox(Protocol):
    """The toolbox's external interface; the real one and the fake implement it."""

    async def submit_test(self, request: TestRequest) -> str:
        """Accept ``request`` and return its ``request_id``; the result is written to the blackboard later.

        Acceptance is synchronous: when this returns, the request is in the toolbox's submit log and in the queue and
        the blackboard holds its request row. Raises :class:`RequestRejected` when a check of acceptance refuses it and
        :class:`Backpressure` when the branch's queue is full (nothing is written in either case).
        """

    async def cancel(self, request_id: str) -> CancelOutcome:
        """Take back a test that has not finished; the toolbox writes the withdrawal. Idempotent.

        A finished test stays as it is (:attr:`CancelOutcome.FINISHED`); an unknown id raises
        :class:`UnknownTestRequest`.
        """

    async def queue_state(self) -> QueueState: ...

    async def progress(self, request_id: str) -> TestProgress | None:
        """How far a queued or running test has got; ``None`` when the toolbox is not queueing or running it."""

    async def measurement_capacity(self) -> MeasurementCapacity:
        """The cards this toolbox can still measure on; read-only, see :class:`MeasurementCapacity`."""

    async def put_attachment(self, attachment_id: str, kind: Literal["file", "dir"], data: bytes) -> AttachmentRef:
        """Store ``data`` in the session's blob store and return the reference a repro ``TestRequest`` carries.

        ``dir`` data is a tar archive of the directory. Content-addressed, so the same bytes twice give the same
        reference. Raises :class:`RequestRejected` (``attachment_too_large``, ``attachment_unreadable``,
        ``attachments_unsupported``) and stores nothing when the data is refused.
        """

    async def put_kernel_artifact(
        self, kind: KernelKind, target: str | None, env: str, data: bytes, rows_only: bool = False
    ) -> KernelArtifact:
        """Store the tuned table ``data`` in the session's blob store and return the artifact a delta carries.

        ``env`` is the variable the service reads the table's path from (``metadata["load"]``, ``via`` ``env_file``);
        ``target`` is the operator or shape the table serves, the merge slot of the artifact. The reference is minted
        from the content, ``kernel/<kind>/<target>/<sha256><ext>``, so the same table put twice, by any branch, gives
        the same artifact. A variable loads one table of one target: the first target put for it binds it. ``target``
        ``None`` is the target ``env`` is bound to (the artifact's ``target`` names it); a variable bound to none is
        refused, since nothing says which target to bind it to.
        ``rows_only`` (an aiter table variable only) says ``data`` is just the tuned rows, which the test reads over the
        image's default table for the variable, a shape in both taken from the rows (``metadata["load"]["rows_only"]``).
        Raises
        :class:`RequestRejected` (``kernel_artifact_invalid``, ``kernel_variable_taken``, ``target_required``,
        ``attachments_unsupported``) and stores nothing when the table is refused.
        """


__all__ = [
    "RejectionCode",
    "Backpressure",
    "BranchLease",
    "LeaseCharge",
    "BuildState",
    "BranchSlots",
    "BuildStatus",
    "CancelOutcome",
    "MeasurementCapacity",
    "QueueState",
    "RequestRejected",
    "SpecialistGrant",
    "SpecialistTokens",
    "TestProgress",
    "TestWithdrawn",
    "Toolbox",
    "ToolboxError",
    "UnknownTestRequest",
    "WorkloadKind",
]
