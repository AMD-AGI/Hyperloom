# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The error classes a failed round is named with, and the class each inference_suite failed step is recorded under.

The executors that produce a failure and the report that reads it back share these names from here, so a class is
spelled once.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

from inference_suite.contracts import FailedStep

from hyperloom.common.failure_signature import ARGV_INVALID, HOST_GPUS_UNAVAILABLE, SERVE_FLAG

# The error class of a round that exited nonzero and left no usable measurement behind.
ROUND_NONZERO_INVALID_MEASUREMENT: str = "round_nonzero_invalid_measurement"
SERVER_INIT_DEAD: str = "server_init_dead"
SERVER_DIED: str = FailedStep.SERVER_DIED.value
# A server that was serving until vLLM's engine gave up waiting on one model step (``RPC call to <method> timed out``
# from its multiproc executor); a worker stalled mid-step rather than the boot failing.
ENGINE_EXECUTE_TIMEOUT: str = "engine_execute_timeout"
ENGINE_EXECUTE_TIMEOUT_HINT: str = (
    "hint: the server was serving when one model step outran VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS (300s unless the "
    "launch sets it) and vLLM shut the engine down; the 'No available shared memory broadcast block' lines before it "
    "are the workers stalling. The same launch stalls the same way: raise VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS only when "
    "the step is genuinely that slow, otherwise find what the step waits on."
)
DETOKENIZER_STALL: str = "detokenizer_stall"
BENCHMARK_REPORT_MISSING: str = "benchmark_report_missing"
YAML_BUILD_ERROR: str = "yaml_build_error"
# The error class of a server that died at start because the card holds less than the launch settings ask for.
ENGINE_CAPACITY: str = "engine_capacity"

# The class each inference_suite failed step is recorded under. A step that replaces a
# failure Hyperloom names independently of the runner keeps that class, so readers of the
# ledgers see one class per cause; a new step is its own.
# The steps the run's own stops are reported at are mapped in ``round_stops``.
FAILED_STEP_ERROR_CLASSES: Mapping[FailedStep, str] = {
    FailedStep.CONFIG_INVALID: YAML_BUILD_ERROR,
    FailedStep.BASE_DIGEST_MISMATCH: FailedStep.BASE_DIGEST_MISMATCH.value,
    FailedStep.FRAMEWORK_VERSION_TOO_OLD: FailedStep.FRAMEWORK_VERSION_TOO_OLD.value,
    FailedStep.FRAMEWORK_VERSION_UNKNOWN: FailedStep.FRAMEWORK_VERSION_UNKNOWN.value,
    FailedStep.REUSE_NOT_OWNED: FailedStep.REUSE_NOT_OWNED.value,
    FailedStep.EVAL_CONTEXT_TOO_SHORT: FailedStep.EVAL_CONTEXT_TOO_SHORT.value,
    FailedStep.STAGING_MISSING: FailedStep.STAGING_MISSING.value,
    FailedStep.SOURCE_FILES_CHANGED: FailedStep.SOURCE_FILES_CHANGED.value,
    FailedStep.FLAG_UNKNOWN: ARGV_INVALID,
    FailedStep.GOLDEN_OWNED_TOUCHED: SERVE_FLAG,
    FailedStep.PINNED_ARG_CHANGED: FailedStep.PINNED_ARG_CHANGED.value,
    FailedStep.PORT_IN_USE: FailedStep.PORT_IN_USE.value,
    FailedStep.GPUS_UNAVAILABLE: HOST_GPUS_UNAVAILABLE,
    FailedStep.SERVER_EXITED_BEFORE_READY: SERVER_INIT_DEAD,
    FailedStep.SERVER_MODEL_FAILED: FailedStep.SERVER_MODEL_FAILED.value,
    FailedStep.SERVER_GPU_FAULT: FailedStep.SERVER_GPU_FAULT.value,
    FailedStep.SERVER_SILENT_BEFORE_READY: FailedStep.SERVER_SILENT_BEFORE_READY.value,
    FailedStep.SERVER_BOOT_TIMEOUT: FailedStep.SERVER_BOOT_TIMEOUT.value,
    FailedStep.SERVER_STALLED: DETOKENIZER_STALL,
    FailedStep.SERVER_DIED: SERVER_DIED,
    FailedStep.CLIENT_FAILED: FailedStep.CLIENT_FAILED.value,
    FailedStep.CLIENT_OUTPUT_MISSING: BENCHMARK_REPORT_MISSING,
    FailedStep.EVAL_FAILED: FailedStep.EVAL_FAILED.value,
    FailedStep.PROFILE_REFUSED: FailedStep.PROFILE_REFUSED.value,
    FailedStep.ROUND_TIMEOUT: FailedStep.ROUND_TIMEOUT.value,
    FailedStep.TEARDOWN_INCOMPLETE: FailedStep.TEARDOWN_INCOMPLETE.value,
}

# What vLLM's multiproc executor raises when its workers return nothing for one call within the timeout.
_EXECUTE_RPC_TIMEOUT_RE = re.compile(r"RPC call to \w+ timed out")


def server_death_class(detail: str) -> str:
    """The class of a server that died after it was ready, as the death excerpt in ``detail`` names it."""
    return ENGINE_EXECUTE_TIMEOUT if _EXECUTE_RPC_TIMEOUT_RE.search(detail) else SERVER_DIED


def with_failure_hint(error_class: str, error: str) -> str:
    """``error``, followed by what a failure of ``error_class`` needs said that its excerpt does not say."""
    return f"{error}\n{ENGINE_EXECUTE_TIMEOUT_HINT}" if error_class == ENGINE_EXECUTE_TIMEOUT else error
