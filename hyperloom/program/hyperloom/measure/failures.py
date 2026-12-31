# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Split a failed test into infrastructure, candidate and unclear failures.

The local backend reads a failed test's logs and decides here (``measure.local_outcome``); the runner signs that verdict
and the host takes it as signed, so a log is classified once, where it was written. A reason found in the logs is the
cause's kind followed by the line that states it (``<kind>: <line>``): a specialist in a sandbox cannot open the test's
logs, so the reason is where it reads that line. The classes drive different follow-ups in the tool layer:

* ``infra``: nothing about the candidate was learned; retry in a fresh sandbox, write no negative result;
* ``candidate``: the log carries a known failure signature or an error the candidate's own code raises on every run
  (:data:`CANDIDATE_CODE_ERROR`), the server or the suite refused its own command line, it did not become ready
  within its boot limit, or it stayed up and reports it could not prepare the model (``server_model_failed``, when no
  signature in the logs names another cause); record a negative result;
* ``unclear``: non-zero with no known signature, a stalled server, a boot a GPU fault ended (the card's or the
  candidate's: ``server_gpu_fault``), or a timeout; rerun once in a fresh sandbox. The
  reason still names what the log says (a refused evaluation request, a Python exception) when it says anything. A
  profile's server that stalled with its profile window open is no candidate's doing: :data:`PROFILER_HUNG`, ``infra``;
  nor is one that left the window's close unanswered while its replay client failed: :data:`PROFILER_STOP_TIMED_OUT`,
  ``infra``;
  nor is one that died with it open and left no failure a candidate is known to cause: :data:`PROFILER_DIED`, ``infra``;
  nor one that refused to open it: :data:`PROFILE_REFUSED`, ``infra``.

A refused instruction sheet or a rejected result bundle is none of these. It is a program error (or a tampered result),
so it gets no failure class at all: calling it ``candidate`` would write a false negative, and calling it ``unclear`` or
``infra`` would retry something that cannot succeed.
"""

from __future__ import annotations

import errno
import re
from dataclasses import dataclass
from enum import Enum

from inference_suite.contracts import FailedStep

from hyperloom.common.failure_signature import (
    EVAL_RUNTIME_FAILURE,
    HIP_KERNEL_MISSING,
    HIP_RUNTIME_ERROR,
    HOST_GPUS_UNAVAILABLE,
    IMPORT_ERROR,
    RESOURCE_CONSTRAINT,
    SERVE_FLAG,
    FailureSignature,
    classify_failure,
    framework_unimportable_line,
)
from hyperloom.contracts.measurement import FailureClass
from hyperloom.measure import log_causes
from hyperloom.measure.archive import ARCHIVE_FAILED
from hyperloom.measure.boot_watch import HUNG_BEFORE_READY
from hyperloom.rounds.round_stops import (
    AGENTX_EARLY_STOP_ERROR_CLASS,
    AGENTX_EARLY_STOP_RETURNCODE,
    STOPPED_BY_RETURNCODE,
)
from hyperloom.measure.returncodes import (
    HOSTED_INFRA_FAILURE_RC,
    HOSTED_RESULT_REJECTED_RC,
    HOSTED_RUNNER_UNAVAILABLE_RC,
    HOSTED_SPEC_REJECTED_RC,
    SERVER_BOOT_TIMEOUT_RC,
)

#: Only the tail of a log is read, so a runner and a local backend holding the same log in different amounts decide
#: alike. Failure signatures sit at the end of a log, where the process died.
LOG_TAIL_CHARS = 128 * 1024
#: A line longer than this keeps its first and last halves. The signature rules backtrack quadratically on a long run
#: of text without whitespace (a progress bar redrawn with carriage returns is one such line), so one unbounded line
#: could stall a runner or the tool layer for minutes.
LOG_LINE_CHARS = 2000

#: A process outside the test held one of the test's cards, so nothing the test showed is the candidate's: an
#: infrastructure failure whose retry waits for the cards to free and may run on the same node, which is neither
#: reported nor quarantined (``hyperloom.measure.runner.card_watch``).
FOREIGN_PROCESS_ON_CARD = "foreign_process_on_card"

#: The runner's view of the machine refused it the kernel's list for its cards (a container shown only some GPUs), so the
#: card guard cannot look, and the guard enforces and refuses such a result (``hyperloom.measure.runner.card_watch``). A
#: fresh sandbox of the same platform is refused the same way, so it is not retried: it stops the line like any other
#: program error until the platform shows the runner its cards or the guard is set to record it.
CARDS_UNOBSERVABLE = "cards_unobservable"

#: A write failed because the disk or the user's quota was full (``ENOSPC``, ``EDQUOT``), in the runner or in the server
#: (a Triton cache under the sandbox's work directory, say). A candidate's patch cannot fill a shared volume, and the next
#: sandbox may find room, so nothing about the candidate was learned: retried like any infrastructure failure. The reason
#: is ``disk_full: <the log's line>``; a runner that failed this way reports it as its ``error_class``.
DISK_FULL = "disk_full"
_DISK_FULL_ERRNOS = frozenset({errno.ENOSPC, errno.EDQUOT})

#: The candidate's framework files were compiled against one version of the framework and the sandbox's interpreter has
#: another installed (``hyperloom.measure.farm.FrameworkVersionMismatch``): laying them would mix two releases in one
#: package, so the runner refuses the test before it lays anything. The candidate is not to blame, and every sandbox of
#: the same image has the same version: an infrastructure failure that is not retried
#: (``hyperloom.toolbox.attempts``) and not held against the node.
FRAMEWORK_VERSION_MISMATCH = "framework_version_mismatch"

#: No sandbox started within the runner's start timeout (``hyperloom.measure.hosted``): the platform short of sandboxes,
#: or on a local host every card held by a process outside the toolbox. Retried like any infrastructure failure.
RUNNER_START_TIMEOUT = "runner_start_timeout"

#: A listed result file whose every copy out of the sandbox received another byte count than the signed manifest lists
#: (``hyperloom.measure.hosted_copy``); the detail names the path and both sizes. The platform's file API ended the
#: transfer early, so neither the candidate nor the node is to blame: ``hyperloom.toolbox.attempts`` retries
#: it in a new sandbox after a wait and does not hold it against the node. A download whose sizes all match and then
#: fails verification stays a refused result.
RESULT_DOWNLOAD_INCOMPLETE = "result_download_incomplete"

#: The runner process exited without writing ``status.json`` (it died importing, say): the host stops waiting at once
#: instead of polling until the test's timeout. Retried like any infrastructure failure.
RUNNER_EXITED = "runner_exited"

#: The files a test that succeeded left add up to more than its result may carry (``hyperloom.measure.runner.inventory``;
#: a failed test's largest files are left out instead, ``runner.trace_fit``), so the runner signs no result and nothing
#: about the candidate was learned. A fresh sandbox runs the same test and writes the same output: an infrastructure
#: failure that is not retried (``hyperloom.toolbox.attempts``) and not held against the node.
OUTPUT_TOO_LARGE = "output_too_large"
#: A rocprofv3 kernel trace was cut short before ``<pid>_agent_info.csv`` was written, so no dispatch table was kept.
PROFILE_TRACE_CUT = "profile_trace_cut"
#: The output holds a link, a special file or a name the result bundle owns (``hyperloom.measure.runner.inventory``),
#: so the runner signs no result of it: a program error.
UNSAFE_OUTPUT = "unsafe_output"
#: The runner raised an error it has no class for; its message names where. A defect of the runner: a program error.
RUNNER_ERROR = "runner_error"

#: The server's scheduler watchdog fired while a rank was still building an aiter JIT module (a tuned table named
#: kernel instances the image's prebuilt module lacks, so aiter rebuilt it at the first prefill). Nothing about the
#: candidate's speed was learned, so it is an infrastructure failure, but a fresh sandbox rebuilds the same module: the
#: attempts retry it once only (``hyperloom.toolbox.attempts``). The reason is ``jit_build_timeout: <the
#: watchdog's line>``.
JIT_BUILD_TIMEOUT = "jit_build_timeout"
#: A ``git`` fetch the benchmark client runs for its own dependencies timed out; the reason is ``<this>: <the line>``.
GIT_FETCH_TIMEOUT = "git_fetch_timeout"
#: The Hugging Face Hub refused a download of the benchmark client (its trace dataset, say) for the rate limit of the
#: address the sandbox reaches it from, after the client's own retries; the reason is ``<this>: <the line>``. No candidate
#: causes it and the node has no part in it (``hyperloom.toolbox.attempts`` does not report it against one).
HUB_RATE_LIMITED = "hub_rate_limited"
#: A Hugging Face cache (the ``datasets`` lock of the evaluation's dataset, say) refused the test with ``[Errno 13]
#: Permission denied``; the reason is ``<this>: <the path refused>``. The cache is a volume every sandbox of the platform
#: mounts alike, so no candidate causes it and a fresh sandbox meets it again: ``hyperloom.toolbox.attempts``
#: ends the test with it at once and does not hold it against the node. A runner that could not link the datasets of an
#: unwritable ``datasets`` cache (``hyperloom.measure.runner.datasets_cache``) reports it as its ``error_class``.
HF_CACHE_PERMISSION = "hf_cache_permission"
#: The test's own timeout passed while its attempt waited for a slot of the sandbox pool or for room in the grant's
#: quota, before any sandbox was made (``hyperloom.measure.sandboxes.AcquireTimedOut``); the reason is ``<this>: <what it
#: waited for and what held it>``. Nothing ran, so no node and no candidate is to blame, and a retry would wait on the same
#: sandboxes: ``hyperloom.toolbox.attempts`` ends the test with it.
SANDBOX_ACQUIRE_TIMEOUT = "sandbox_acquire_timeout"

#: A warmup request of an AgentX replay was refused as longer than the context the server serves, so the replay aborted
#: before profiling; the reason is ``<this>: <the client's warmup abort line>``. The candidate served a shorter context
#: than the corpus needs (a smaller ``--max-model-len``, say), and every rerun replays the same requests: decisive.
AGENTX_CONTEXT_OVERFLOW = "agentx_context_overflow"

#: A Python traceback through a file the test's patch laid (:attr:`FailureEvidence.patched_sources`) ended on an error
#: that code raises on every run: a name, type or attribute it gets wrong, a syntax error, an assertion it fails, or
#: code the compiler it is handed to refuses (TorchDynamo's ``Unsupported``, a Triton kernel that does not compile or
#: fails its ``static_assert``). A fresh sandbox only repeats it, so it is the candidate's failure and is not rerun. The
#: reason is ``<this>: <the exception's line>``. Any other exception, or one raised through no patched file, stays
#: unclear.
CANDIDATE_CODE_ERROR = "candidate_code_error"
_CODE_ERRORS = frozenset(
    {
        "NameError",
        "UnboundLocalError",
        "TypeError",
        "AttributeError",
        "SyntaxError",
        "IndentationError",
        "AssertionError",
        "Unsupported",
        "CompilationError",
        "CompileTimeAssertionFailure",
    }
)

#: The server died in the memory-snapshot dump SGLang's CUDA-graph profile runs after the capture
#: (``torch.cuda.memory._dump_snapshot``; on a ROCm PyTorch ``RuntimeError: stoi`` from its addr2line symbolizer). Only a
#: profile's ``--enable-profile-cuda-graph`` runs that dump, and it fails on what the image's PyTorch makes of the stacks it
#: recorded, so it says nothing of the candidate, whose measurement runs without it: an infrastructure failure, which every
#: sandbox of the image repeats (``hyperloom.toolbox.attempts`` ends the test with it at once). The reason is
#: ``<this>: <the exception the dump raised>``.
PROFILER_SNAPSHOT_FAILED = "profiler_snapshot_failed"

#: The server of a profile round went silent while the round's profile window was open, and the round ended it for that
#: silence (``FailedStep.SERVER_STALLED``). The profiler hung the server: on an image whose kernel tracer hangs the
#: framework, every sandbox of that image hangs the same way at the same point, and the candidate, whose measurement runs
#: without the profiler, is not what failed. An infrastructure failure every sandbox repeats
#: (``hyperloom.toolbox.attempts`` ends the test with it at once). The reason is ``<this>: <the server log's
#: last line>`` when the log has one. A stall before the window opened, or after it closed, stays ``server_stalled``, and
#: so does one whose only sign is an unanswered ``/start_profile``: the window sends it whatever the server is doing.
#: Under ruppell, which records the start-up as well, a server not ready in time is the profiler's too.
PROFILER_HUNG = "profiler_hung"

#: The replay client of a profile round failed (``FailedStep.CLIENT_FAILED``) while the window's closing
#: ``/stop_profile`` went unanswered for its whole wait, and the logs name no failure a candidate is known to cause
#: (``round_marks._stop_timed_out_under_the_client`` has the rule). The server was busy with its trace for longer than
#: the replay bears, which a host short of memory does to it and the next sandbox may not meet: an infrastructure
#: failure ``hyperloom.toolbox.attempts`` retries once, in a fresh sandbox. The reason is ``<this>: <the request that
#: timed out>``.
PROFILER_STOP_TIMED_OUT = "profiler_stop_timed_out"

#: The server of a profile round died while the round's profile window was open (``FailedStep.SERVER_DIED``), and its
#: logs name no failure a candidate is known to cause. The profiler killed the server: an image whose activity tracer
#: crashes a worker on live serving steps crashes it in every sandbox of that image, and the candidate, whose measurement
#: runs without the profiler, is not what failed. An infrastructure failure a fresh sandbox likely repeats, though not
#: when the fault was the first sandbox's (``hyperloom.toolbox.attempts`` retries it once, in a fresh sandbox). The
#: reason is ``<this>: <the round's failure detail>`` when the round gave one. A death before the window opened stays with the logs, and so does one
#: after it closed: after a closing ``/stop_profile`` the server answered, or, for a window that closed before the
#: round's ``finished`` mark, after that close (``round_marks.died_in_profile_window``).
PROFILER_DIED = "profiler_died"

#: The server of a profile round answered its ``/start_profile`` with an error status, and the round ended there
#: (``FailedStep.PROFILE_REFUSED``): the image's server will not profile as the round asks, which is no candidate's
#: doing, and every sandbox of the image refuses it the same way (``hyperloom.toolbox.attempts`` ends the
#: test with it at once). The reason is ``<this>: <the refused request and the status>``.
PROFILE_REFUSED = FailedStep.PROFILE_REFUSED.value

#: The runner could not start: the signing key, the cards it found held, or what its sandbox was given.
RUNNER_START_FAILED = "runner_start_failed"
#: No instruction sheet arrived before the runner stopped waiting for one.
NO_SPEC = "no_spec"
#: The runner refused the instruction sheet (hash mismatch, incompatible version).
SPEC_REJECTED = "spec_rejected"
#: What the sheet asks for is not what the sandbox holds (an interpreter, a compiled-code directory).
PREFLIGHT_MISMATCH = "preflight_mismatch"
#: The node's GPUs changed for the worse across the test (fewer visible, new uncorrectable ECC errors).
NODE_FAULT = "node_fault"
#: The hosted backend lost the test's sandbox.
RUNNER_LOST = "runner_lost"
#: The platform made a test's sandbox and it failed before it ran (``SandboxCreateFailed``); the reason carries the
#: platform's message.
SANDBOX_CREATE_FAILED = "sandbox_create_failed"
#: The hosted backend could not read the result a runner signed.
RESULT_READ_FAILED = "result_read_failed"
#: The result bundle failed verification.
RESULT_REJECTED = "result_rejected"

#: ``error_class`` values a runner, the hosted backend or the platform reports that are not about the candidate.
INFRA_ERROR_CLASSES: frozenset[str] = frozenset(
    {
        RUNNER_START_FAILED,
        RUNNER_START_TIMEOUT,
        SANDBOX_ACQUIRE_TIMEOUT,
        RUNNER_LOST,
        PREFLIGHT_MISMATCH,
        FOREIGN_PROCESS_ON_CARD,
        DISK_FULL,
        FRAMEWORK_VERSION_MISMATCH,
        HF_CACHE_PERMISSION,
        NODE_FAULT,
        NO_SPEC,
        SANDBOX_CREATE_FAILED,
        RESULT_READ_FAILED,
        RESULT_DOWNLOAD_INCOMPLETE,
        ARCHIVE_FAILED,
        # The test went silent before its server was ready (``boot_watch``): a hang a new sandbox does not repeat.
        HUNG_BEFORE_READY,
        RUNNER_EXITED,
        OUTPUT_TOO_LARGE,
        PROFILE_TRACE_CUT,
    }
)
#: ``error_class`` values that mean the framework or the result is wrong, not the measurement or the candidate.
PROGRAM_ERROR_CLASSES: frozenset[str] = frozenset(
    {SPEC_REJECTED, RESULT_REJECTED, CARDS_UNOBSERVABLE, UNSAFE_OUTPUT, RUNNER_ERROR}
)

#: The test ran past its own timeout: unclear, since a hung server and a test longer than its timeout end alike.
#: ``hyperloom.toolbox.attempts`` does not rerun a sweep that ends so.
TEST_TIMEOUT_REASON = "timeout"
#: The server could not bind its port. The launcher picks a free port and releases it before the server binds, so
#: another process can take it in between; the candidate has no say in that, and a fresh sandbox does not repeat it.
PORT_IN_USE_REASON = "port_in_use"
#: The server did not report ready within the boot limit (``hyperloom.measure.boot_watch``).
SERVER_BOOT_TIMEOUT_REASON = "server_boot_timeout"
#: The server went quiet while serving (``FailedStep.SERVER_STALLED``): a hang or a slow candidate end alike.
SERVER_STALLED_REASON = "server_stalled"
#: A GPU fault ended the server's boot (``FailedStep.SERVER_GPU_FAULT``): a faulty card and a candidate's kernel end
#: alike, and only a rerun on another node tells them apart. The reason is ``<this>: <the round's failure detail>``,
#: which quotes the line that reports the fault.
SERVER_GPU_FAULT_REASON = FailedStep.SERVER_GPU_FAULT.value
#: The server stayed up and reports it could not prepare the candidate's model (``FailedStep.SERVER_MODEL_FAILED``).
SERVER_MODEL_FAILED_REASON = FailedStep.SERVER_MODEL_FAILED.value
#: The serving interpreter could not report its framework (``FailedStep.FRAMEWORK_VERSION_UNKNOWN``) in a test that
#: changed nothing of the framework: the image or the sandbox's environment cannot serve it, whatever the candidate.
FRAMEWORK_UNIMPORTABLE_REASON = "framework_unimportable"
#: The steps inference_suite names a round failed at that are not about the candidate, or that name the cause better
#: than any line of a log that holds only the symptom. Every other step leaves the verdict to the logs.
_FAILED_STEP_VERDICTS: dict[FailedStep, tuple[FailureClass, str]] = {
    # The suite parses the argv before the server starts, so no server log holds the refusal.
    FailedStep.FLAG_UNKNOWN: (FailureClass.CANDIDATE, SERVE_FLAG),
    # The candidate's layer sets or removes a setting the golden launch owns; refused before the server starts.
    FailedStep.GOLDEN_OWNED_TOUCHED: (FailureClass.CANDIDATE, SERVE_FLAG),
    # The composed launch no longer serves a flag the operator pinned; refused before the server starts.
    FailedStep.PINNED_ARG_CHANGED: (FailureClass.CANDIDATE, FailedStep.PINNED_ARG_CHANGED.value),
    FailedStep.PORT_IN_USE: (FailureClass.INFRA, PORT_IN_USE_REASON),
    FailedStep.GPUS_UNAVAILABLE: (FailureClass.INFRA, HOST_GPUS_UNAVAILABLE),
    FailedStep.SERVER_SILENT_BEFORE_READY: (FailureClass.INFRA, HUNG_BEFORE_READY),
    FailedStep.TEARDOWN_INCOMPLETE: (FailureClass.INFRA, FailedStep.TEARDOWN_INCOMPLETE.value),
    FailedStep.SERVER_GPU_FAULT: (FailureClass.UNCLEAR, SERVER_GPU_FAULT_REASON),
    FailedStep.SERVER_STALLED: (FailureClass.UNCLEAR, SERVER_STALLED_REASON),
    FailedStep.PROFILE_REFUSED: (FailureClass.INFRA, PROFILE_REFUSED),
}
#: The steps whose reason quotes the report's ``failure_detail``, as ``<reason>: <detail>``.
_DETAILED_STEPS = frozenset(
    {
        FailedStep.FLAG_UNKNOWN,
        FailedStep.GOLDEN_OWNED_TOUCHED,
        FailedStep.PINNED_ARG_CHANGED,
        FailedStep.SERVER_GPU_FAULT,
        FailedStep.PROFILE_REFUSED,
    }
)
#: The two causes an unclear failure names when its log carries them; the reason is ``<prefix>: <the log's line>``.
#: A failure the log only calls a crashed evaluation names the refused request too, when the log carries one.
LM_EVAL_BAD_REQUEST_REASON = "lm_eval_http_400"
PYTHON_EXCEPTION_REASON = "python_exception"
NO_KNOWN_SIGNATURE_REASON = "no_known_signature"
#: The server died at start because the card holds less than the launch asked for (Mamba cache blocks, KV cache memory);
#: the reason is ``<this>: <the log's line>``. A fresh sandbox of the same card meets it again.
ENGINE_CAPACITY_REASON = "engine_capacity"
#: The kinds of the shared signature table whose reason also quotes the log line that states them, with the reader of it.
_QUOTED_KINDS = {
    SERVE_FLAG: log_causes.argparse_error,
    IMPORT_ERROR: log_causes.import_error,
    HIP_KERNEL_MISSING: log_causes.missing_hip_kernel,
    HIP_RUNTIME_ERROR: log_causes.hip_error,
}
#: The causes that decide a test on their own once the warmup or the accuracy round states one: the server crashed or
#: refused to serve, or its evaluation failed. Measuring what is left would only boot a server that cannot serve; any
#: other end (a port taken, an unnamed log, a stalled server) keeps the rounds after it, since a later round's logs can
#: still name the cause. The names are the part of a reason before its ``: <the log's line>``.
_DECISIVE_REASONS = frozenset(
    {
        HIP_RUNTIME_ERROR,
        IMPORT_ERROR,
        SERVE_FLAG,
        EVAL_RUNTIME_FAILURE,
        ENGINE_CAPACITY_REASON,
        LM_EVAL_BAD_REQUEST_REASON,
        PYTHON_EXCEPTION_REASON,
        SERVER_BOOT_TIMEOUT_REASON,
        SERVER_GPU_FAULT_REASON,
        AGENTX_CONTEXT_OVERFLOW,
        CANDIDATE_CODE_ERROR,
        FailedStep.PINNED_ARG_CHANGED.value,
    }
)
_PORT_IN_USE = re.compile(r"address already in use|\[Errno 98\]", re.IGNORECASE)

_INFRA_RETURNCODES = {
    HOSTED_RUNNER_UNAVAILABLE_RC: "runner_unavailable",
    HOSTED_INFRA_FAILURE_RC: "infra_failure",
}
_PROGRAM_ERROR_RETURNCODES = {
    HOSTED_SPEC_REJECTED_RC: SPEC_REJECTED,
    HOSTED_RESULT_REJECTED_RC: RESULT_REJECTED,
}


class Disposition(str, Enum):
    """What kind of end a test had, which decides whether a failure class applies at all."""

    SUCCEEDED = "succeeded"
    FAILED = "failed"
    PROGRAM_ERROR = "program_error"
    STOPPED = "stopped"


@dataclass(frozen=True)
class FailureClassification:
    """The verdict on one test end; ``failure_class`` is set exactly when ``disposition`` is ``FAILED``."""

    disposition: Disposition
    failure_class: FailureClass | None = None
    failure_reason: str | None = None

    def __post_init__(self) -> None:
        if (self.disposition is Disposition.FAILED) != (self.failure_class is not None):
            raise ValueError("a failure class is set exactly when the test failed")
        if self.disposition is not Disposition.SUCCEEDED and not self.failure_reason:
            raise ValueError("every end that is not a success names its reason")
        if self.disposition is Disposition.SUCCEEDED and self.failure_reason is not None:
            raise ValueError("a success has no failure reason")


@dataclass(frozen=True)
class StepFailure:
    """The step a failed round's ``report.json`` names, and its ``failure_detail`` (``""`` when it gave none)."""

    step: FailedStep
    detail: str = ""
    #: ``None`` unless the round's profile window says what failed it (``round_marks.profile_stall``): the last line
    #: of the log of a server that stalled with the window open, ``""`` when it has none, or the ``/stop_profile`` that
    #: timed out under a client that failed.
    profile_stall: str | None = None
    #: Whether the round died while its profile window was open.
    profile_death: bool = False


@dataclass(frozen=True)
class FailureEvidence:
    """What a failed test left to read, consulted only when neither its error class nor its return code decides it.

    ``logs`` are the texts a known failure signature may be found in (stdout and stderr tails, the tails of
    ``server.log`` and of the benchmark's stderr); ``client_logs`` are the benchmark client's own output, read only for
    the infrastructure cause it states (a Hub download refused) and for the server's refusal of a warmup request it
    quotes (:data:`AGENTX_CONTEXT_OVERFLOW`), never for a candidate's signature, since a client that failed on its own
    says nothing of the server; ``detail`` is what the caller observed of a boot timeout, which the
    return code alone does not say; ``step_failure`` is the step the failed round's ``report.json`` names, with its
    detail, which inference_suite records in place of the return code it exits with; ``unrun`` is ``<error_class>:
    <message>`` of a failed round refused before it ran, which left no log: the only account of it there is;
    ``framework_changed`` is whether the test put a rebuilt framework on its server's import path
    (:attr:`~hyperloom.measure.socket.TestCall.framework_changed`); ``patched_sources`` are the Python files it laid
    there (:attr:`~hyperloom.measure.socket.TestCall.patched_sources`).
    """

    logs: tuple[str, ...] = ()
    client_logs: tuple[str, ...] = ()
    detail: str = ""
    step_failure: StepFailure | None = None
    unrun: str = ""
    framework_changed: bool = False
    patched_sources: frozenset[str] = frozenset()
    traced_boot: bool = False  # whether the profiler recorded the server's start-up


def classify_test_failure(
    *,
    returncode: int,
    timed_out: bool = False,
    error_class: str | None = None,
    evidence: FailureEvidence = FailureEvidence(),
) -> FailureClassification:
    """Classify how one test ended; ``error_class`` is what the runner's ``status.json`` or the hosted backend
    reports."""
    if error_class is not None:
        return _from_error_class(error_class)
    if returncode in _PROGRAM_ERROR_RETURNCODES:
        return FailureClassification(Disposition.PROGRAM_ERROR, failure_reason=_PROGRAM_ERROR_RETURNCODES[returncode])
    if returncode in STOPPED_BY_RETURNCODE:
        return FailureClassification(Disposition.STOPPED, failure_reason=STOPPED_BY_RETURNCODE[returncode].error_class)
    if returncode in _INFRA_RETURNCODES:
        return _infra(_INFRA_RETURNCODES[returncode])
    if returncode == AGENTX_EARLY_STOP_RETURNCODE:
        # The AgentX checkpoint's ruling on the candidate, never retried; the ruling itself is in the round's slot.
        return _candidate(AGENTX_EARLY_STOP_ERROR_CLASS)
    if timed_out:
        return _unclear(TEST_TIMEOUT_REASON)
    if returncode == 0:
        return FailureClassification(Disposition.SUCCEEDED)
    parts = [_bounded(part) for part in evidence.logs if part]
    text = "\n".join(parts)
    client_text = "\n".join(map(_bounded, evidence.client_logs))
    refused = log_causes.hub_rate_limited("\n".join([text, client_text]))
    if refused:
        # Before the signatures: the client that was refused may then fail to load a tokenizer, which reads as one.
        return _infra(f"{HUB_RATE_LIMITED}: {refused}")
    reported = evidence.step_failure
    step = reported.step if reported else None
    by_step = _from_step(reported, evidence.framework_changed) if reported else None
    if by_step is not None:
        return by_step
    overflow = log_causes.warmup_context_overflow(client_text)
    if overflow:
        return _candidate(f"{AGENTX_CONTEXT_OVERFLOW}: {overflow}")
    named = _named_or_profilers_failure(text, parts, reported, evidence.patched_sources)
    if named is not None:
        return named
    if returncode == SERVER_BOOT_TIMEOUT_RC or step is FailedStep.SERVER_BOOT_TIMEOUT:
        detail = evidence.detail
        if evidence.traced_boot:
            return _infra(f"{PROFILER_HUNG}: {detail}")
        return _candidate(f"{SERVER_BOOT_TIMEOUT_REASON}: {detail}" if detail else SERVER_BOOT_TIMEOUT_REASON)
    return _from_unnamed_logs(text, evidence.unrun, reported)


def decides_test(verdict: FailureClassification) -> bool:
    """Whether ``verdict`` names a cause that settles the test, so the rounds that are left need not run."""
    reason = verdict.failure_reason or ""
    return verdict.disposition is Disposition.FAILED and reason.split(":", 1)[0] in _DECISIVE_REASONS


def is_disk_full(exc: BaseException) -> bool:
    """Whether ``exc`` is a write the file system refused for want of room (:data:`DISK_FULL`)."""
    return isinstance(exc, OSError) and exc.errno in _DISK_FULL_ERRNOS


def _from_error_class(error_class: str) -> FailureClassification:
    if error_class in INFRA_ERROR_CLASSES:
        return _infra(error_class)
    if error_class in PROGRAM_ERROR_CLASSES:
        return FailureClassification(Disposition.PROGRAM_ERROR, failure_reason=error_class)
    if error_class == AGENTX_EARLY_STOP_ERROR_CLASS:
        return _candidate(AGENTX_EARLY_STOP_ERROR_CLASS)
    # A class nobody handles is a framework defect. Calling it a candidate failure would write a false negative and
    # calling it infra would retry it forever, so it stops the line like any other program error.
    return FailureClassification(Disposition.PROGRAM_ERROR, failure_reason=f"unknown_error_class:{error_class}")


def _from_step(reported: StepFailure, framework_changed: bool) -> FailureClassification | None:
    """The verdict the step a round failed at gives by itself; ``None`` leaves it to the logs."""
    if reported.step is FailedStep.FRAMEWORK_VERSION_UNKNOWN:
        return _framework_unimportable(reported.detail.strip(), framework_changed)
    if reported.step is FailedStep.SERVER_STALLED and reported.profile_stall is not None:
        line = reported.profile_stall
        return _infra(f"{PROFILER_HUNG}: {line}" if line else PROFILER_HUNG)
    if reported.step not in _FAILED_STEP_VERDICTS:
        return None
    failure_class, reason = _FAILED_STEP_VERDICTS[reported.step]
    if reported.step in _DETAILED_STEPS and reported.detail.strip():
        reason = f"{reason}: {log_causes.one_line(reported.detail)}"
    return FailureClassification(Disposition.FAILED, failure_class, reason)


def _framework_unimportable(detail: str, changed: bool) -> FailureClassification | None:
    """The probe found no framework or its import raised: the rebuilt framework broke the import when the test laid one,
    else the image's own install cannot be imported. Any other probe failure says neither and is left to the logs."""
    unimportable = framework_unimportable_line(detail)
    if unimportable is None:
        return None
    line = log_causes.one_line(unimportable)
    if changed:
        return _candidate(f"{IMPORT_ERROR}: {line}")
    return _infra(f"{FRAMEWORK_UNIMPORTABLE_REASON}: {line}")


def _named_by_logs(
    text: str, parts: list[str], patched: frozenset[str], *, eval_failed: bool = False
) -> FailureClassification | None:
    """The verdict a log gives by itself: a port taken, a known signature, a refused command line, an error of the
    candidate's code, a profile's snapshot dump that failed; else ``None``.

    ``text`` is the logs ``parts`` joined. ``patched`` are the Python files the test's patch laid. ``eval_failed`` is a
    round report's ``eval_failed``, which states what the ``run_eval failed`` line of the signature table states: the
    evaluation itself ended the test.
    """
    if _PORT_IN_USE.search(text):
        return _infra(PORT_IN_USE_REASON)
    full = log_causes.disk_full(text)
    if full:
        # Before the signatures: a full disk breaks whatever was writing, and the traceback it leaves can match one.
        return _infra(f"{DISK_FULL}: {full}")
    refused_cache = _hf_cache_refusal(parts)
    if refused_cache:
        # Before the signatures: the evaluation that could not take the lock dies on it with a Python exception.
        return _infra(f"{HF_CACHE_PERMISSION}: {refused_cache}")
    stalled_fetch = log_causes.git_fetch_timeout(text)
    if stalled_fetch:
        return _infra(f"{GIT_FETCH_TIMEOUT}: {stalled_fetch}")
    hang = log_causes.jit_build_timeout(text)
    if hang:
        return _infra(f"{JIT_BUILD_TIMEOUT}: {hang}")
    signature = classify_failure(text)
    if signature.kind == RESOURCE_CONSTRAINT:
        capacity = log_causes.engine_capacity(text)
        if capacity:
            return _candidate(f"{ENGINE_CAPACITY_REASON}: {capacity}")
    if eval_failed and not signature.is_actionable:
        signature = FailureSignature(kind=EVAL_RUNTIME_FAILURE)
    if signature.kind == EVAL_RUNTIME_FAILURE:
        refusal = log_causes.bad_request(text)
        if refusal:
            return _candidate(f"{LM_EVAL_BAD_REQUEST_REASON}: {refusal}")
    if signature.is_actionable:
        # The signature names the kind; the line of the log that states it names the flag or the module.
        reader = _QUOTED_KINDS.get(signature.kind)
        cause = reader(text) if reader else None
        return _candidate(f"{signature.kind}: {cause}" if cause else signature.kind)
    flag_error = log_causes.argparse_error(text)
    if flag_error:
        return _candidate(f"{SERVE_FLAG}: {flag_error}")
    code_error = _candidate_code_error(parts, patched)
    if code_error:
        return _candidate(f"{CANDIDATE_CODE_ERROR}: {code_error}")
    # After the signatures: a failure a candidate is known to cause stays the candidate's even in a profile's log.
    snapshot = log_causes.profiler_snapshot_failure(text)
    if snapshot:
        return _infra(f"{PROFILER_SNAPSHOT_FAILED}: {snapshot}")
    return None


def _named_or_profilers_failure(
    text: str, parts: list[str], reported: StepFailure | None, patched: frozenset[str]
) -> FailureClassification | None:
    """The verdict the logs give by themselves (:func:`_named_by_logs`); else the profiler's failure the round's window
    states: :data:`PROFILER_STOP_TIMED_OUT` for a round whose client failed while the window's close timed out,
    :data:`PROFILER_DIED` for a round that died with its profile window open; else ``None``. Both come after the
    signatures, as the snapshot dump does: a failure a candidate is known to cause stays the candidate's even when the
    profiler was running."""
    eval_failed = reported is not None and reported.step is FailedStep.EVAL_FAILED
    named = _named_by_logs(text, parts, patched, eval_failed=eval_failed)
    if named is not None or reported is None:
        return named
    if reported.step is FailedStep.CLIENT_FAILED and reported.profile_stall is not None:
        return _infra(f"{PROFILER_STOP_TIMED_OUT}: {reported.profile_stall}")
    if not reported.profile_death:
        return None
    detail = log_causes.one_line(reported.detail)
    return _infra(f"{PROFILER_DIED}: {detail}" if detail else PROFILER_DIED)


def _candidate_code_error(parts: list[str], patched: frozenset[str]) -> str | None:
    """The line of the last :data:`CANDIDATE_CODE_ERROR` in ``parts``, else ``None``. Every traceback counts, not only
    a log's last: a worker's error is followed by the traceback of the process that saw the worker die."""
    if not patched:
        return None
    found = None
    for part in parts:
        for traceback in log_causes.python_tracebacks(part):
            if traceback.exception in _CODE_ERRORS and any(_laid_by(file, patched) for file in traceback.files):
                found = traceback.line
    return found


def _laid_by(file: str, patched: frozenset[str]) -> bool:
    """Whether a traceback's ``file`` is one of the ``patched`` files: their paths below the import path end it."""
    return any(file.endswith(f"/{source}") for source in patched)


def _hf_cache_refusal(parts: list[str]) -> str | None:
    """The Hugging Face cache path whose refusal ended the test, else ``None``.

    The refusal must be the error a log ended on (:func:`log_causes.terminal_error`): ``huggingface_hub`` logs a refusal
    of a read-only cache and carries on, and a refusal survived is no cause. When another log ended on a failure a
    candidate is known to cause (a failed import, say), that failure is the cause and the refusal is not.
    """
    endings = [ending for ending in map(log_causes.terminal_error, parts) if ending]
    refused = [path for path in (log_causes.hf_cache_permission(e) for e in endings) if path]
    if not refused or any(classify_failure(e).is_actionable for e in endings):
        return None
    return refused[-1]


def _from_unnamed_logs(text: str, unrun: str, reported: StepFailure | None) -> FailureClassification:
    """A failure no signature in the logs names. A server that stayed up and reports it could not prepare the model it
    was given (``server_model_failed``, a program it cannot compile, say) failed on the candidate, and the reason quotes
    the server's error. Anything else is unclear, named by what the runner recorded of a round that never ran, else by
    the line of the log that says what happened when there is one."""
    if reported is not None and reported.step is FailedStep.SERVER_MODEL_FAILED:
        detail = log_causes.one_line(reported.detail)
        return _candidate(f"{SERVER_MODEL_FAILED_REASON}: {detail}" if detail else SERVER_MODEL_FAILED_REASON)
    if unrun:
        return _unclear(" ".join(unrun.split())[:LOG_LINE_CHARS])
    for reason, cause in (
        (LM_EVAL_BAD_REQUEST_REASON, log_causes.bad_request(text)),
        (PYTHON_EXCEPTION_REASON, log_causes.python_exception(text)),
    ):
        if cause:
            return _unclear(f"{reason}: {cause}")
    return _unclear(NO_KNOWN_SIGNATURE_REASON)


def _bounded(log: str) -> str:
    """The tail of ``log`` with every over-long line shortened, so classification time is bounded."""
    half = LOG_LINE_CHARS // 2
    lines = (
        line if len(line) <= LOG_LINE_CHARS else f"{line[:half]} ... {line[-half:]}"
        for line in log[-LOG_TAIL_CHARS:].split("\n")
    )
    return "\n".join(lines)


def _infra(reason: str) -> FailureClassification:
    return FailureClassification(Disposition.FAILED, FailureClass.INFRA, reason)


def _candidate(reason: str) -> FailureClassification:
    return FailureClassification(Disposition.FAILED, FailureClass.CANDIDATE, reason)


def _unclear(reason: str) -> FailureClassification:
    return FailureClassification(Disposition.FAILED, FailureClass.UNCLEAR, reason)
