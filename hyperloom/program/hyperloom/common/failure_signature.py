# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Enablement failure-signature classifier."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Pattern

from hyperloom.common.outside_facts import (
    ARGPARSE_INVALID_CHOICE,
    ARGPARSE_UNRECOGNIZED_ARGUMENTS_RE,
    HIP_ERROR_PREFIX,
    HIP_NO_BINARY_FOR_GPU,
    HIP_NO_KERNEL_IMAGE,
    HIP_UNDEFINED_SYMBOL,
    HSA_STATUS_ERROR,
    PY_IMPORT_ERROR,
    PY_MODULE_NOT_FOUND_ERROR,
    TRANSFORMERS_DOES_NOT_RECOGNIZE,
    TRANSFORMERS_UNKNOWN_ARCHITECTURE,
    spaced,
)

#: Where an exception names itself on its own line: not inside a word, after a dot, or in parentheses, which is how a
#: logger quotes an error it caught and carried on from (``init failed (ImportError: ...)``).
EXCEPTION_NAME_START = r"(?<![\w.(])"
_EXCEPTION_START = EXCEPTION_NAME_START + r"(?:[A-Za-z_]\w*\.)*"


# --- Failure kinds ---------------------------------------------------------

MISSING_MODEL_ARCH = "missing_model_arch"
UNSUPPORTED_DTYPE = "unsupported_dtype"
HIP_KERNEL_MISSING = "hip_kernel_missing"
# A HIP or HSA call that failed while the program ran: a kernel faulted on an out-of-bounds address (the ROCr queue abort
# with an ``HSA_STATUS_ERROR_*`` status, or HIP's own abort for a memory fault), a graph capture was invalidated, a
# launch failed. The kernel was there and ran, so there is nothing to build; the line the log prints names the fault.
# Distinct from HIP_KERNEL_MISSING, whose evidence is a binary or a symbol that is absent.
HIP_RUNTIME_ERROR = "hip_runtime_error"
IMPORT_ERROR = "import_error"
SHAPE_MISMATCH = "shape_mismatch"
MISSING_WEIGHT = "missing_weight"
NOT_IMPLEMENTED = "not_implemented"
CAPABILITY_DISABLED = "capability_disabled"
TOKENIZER_ERROR = "tokenizer_error"
SERVE_FLAG = "serve_flag"
# Resource constraints (OOM, TP/GPU count) are NOT code acquisition targets.
RESOURCE_CONSTRAINT = "resource_constraint"
# A kernel asking the hardware for more of a fixed per-launch resource than it
# has -- shared memory, registers. Distinct from RESOURCE_CONSTRAINT, which says
# the host lacks what the run asked for and no source change will help: this one
# is a kernel's own launch configuration, and the tool that reports it names the
# fix ("reducing block sizes or num_stages may help").
KERNEL_RESOURCE_LIMIT = "kernel_resource_limit"
# Accuracy-eval triggers: a booting baseline whose accuracy is below the
# floor, an eval cut short because generation never terminated, and a crashed eval run.
ACCURACY_BELOW_FLOOR = "accuracy_below_floor"
EVAL_GENERATION_PATHOLOGY = "eval_generation_pathology"
EVAL_RUNTIME_FAILURE = "eval_runtime_failure"
UNKNOWN = "unknown"
# Two refusals of a round that also end a session, so the round library names its error classes and the session its
# stop reasons with them: an argv the installed CLI parser refuses, and a host with fewer idle GPUs than the round
# needs (another workload holds them, or they are not there).
ARGV_INVALID = "server_argv_invalid"
HOST_GPUS_UNAVAILABLE = "host_gpus_unavailable"

#: A vLLM start-time capacity error: the card holds less than the launch asked for (Mamba cache blocks, KV cache memory).
ENGINE_CAPACITY_LINE = re.compile(
    r"max_num_seqs \(\d+\) exceeds available \w+ cache blocks"
    r"|KV cache is needed, which is larger than the available KV cache memory"
    r"|No available memory for the cache blocks"
    r"|is larger than the maximum number of tokens that can be stored in KV cache"
)

#: What HIP prints before it aborts a process for a GPU memory fault.
GPU_MEMORY_FAULT_LINE = re.compile(r"Memory access fault by GPU node")

# --- Result model ----------------------------------------------------------


@dataclass(frozen=True)
class FailureSignature:
    """Which failure a launch/import/build log shows: the kind of its first matching rule and the log from that match.

    ``kind`` places the failure on the bring-up ladder and names a measurement's failure; ``raw_excerpt`` anchors the
    ladder's excerpt and is shown to the enablement specialist, who reads the rest from the log itself.
    """

    kind: str
    raw_excerpt: str = ""

    @property
    def is_actionable(self) -> bool:
        """True when the signature is anything other than :data:`UNKNOWN`."""
        return self.kind != UNKNOWN


# --- Rule table ------------------------------------------------------------


@dataclass(frozen=True)
class _Rule:
    """One classification rule: the kind it names and the patterns that witness it."""

    kind: str
    patterns: tuple[Pattern[str], ...]


#: A fast path the framework reports switching off; also scanned on successful runs.
CAPABILITY_DISABLED_PATTERNS: tuple[Pattern[str], ...] = (
    re.compile(r"([A-Za-z_][A-Za-z0-9_]*_supported)\s*\(\s*\)\s*(?:returned|is|==)?\s*False"),
    re.compile(r"falling back to (?:the\s+)?(?:naive|slow|reference) (?:path|implementation)"),
    re.compile(r"disabled on (?:ROCm|HIP|AMD)"),
)

_RULES: tuple[_Rule, ...] = (
    _Rule(
        kind=MISSING_MODEL_ARCH,
        patterns=(
            re.compile(r"[Mm]odel architecture[s]?\s+['\"]?([A-Za-z0-9_]+)['\"]?\s+(?:is|are)?\s*not\s+supported"),
            re.compile(r"[Uu]nsupported\s+model\s+architecture[:\s]+['\"]?([A-Za-z0-9_]+)"),
            re.compile(r"[Aa]rchitectures?\s+\[?['\"]([A-Za-z0-9_]+)['\"].*?not\s+(?:yet\s+)?supported"),
            # Transformers/HF: a checkpoint whose ``model_type`` predates the installed transformers (or vLLM's
            # ModelConfig validation wrapping it).
            re.compile(
                r"model type\s+[`'\"]?([A-Za-z0-9_]+)[`'\"]?\s+but\s+" + spaced(TRANSFORMERS_DOES_NOT_RECOGNIZE)
            ),
            re.compile(spaced(TRANSFORMERS_UNKNOWN_ARCHITECTURE)),
            re.compile(r"[Tt]he\s+checkpoint\s+.*?model\s+type\s+[`'\"]?([A-Za-z0-9_]+)[`'\"]?"),
        ),
    ),
    _Rule(
        # The eval was cut short because generation never terminated, so the ~0 score says nothing about answer
        # quality.
        kind=EVAL_GENERATION_PATHOLOGY,
        patterns=(re.compile(r"eval_generation_pathology"),),
    ),
    _Rule(
        # A booting baseline whose accuracy is below the floor.
        kind=ACCURACY_BELOW_FLOOR,
        patterns=(
            re.compile(r"accuracy\s+.*?(?:did not meet|below)\s+.*?floor"),
            re.compile(r"baseline[_ ]accuracy[_ ]below[_ ]floor"),
        ),
    ),
    _Rule(
        # A kernel over the device's per-launch budget. Ordered ahead of both
        # neighbours it would otherwise be swallowed by: the HIP rules match
        # any ``hipError`` token, and ``hipErrorLaunchOutOfResources`` carries
        # exactly this text; the resource-constraint rule means the host is too
        # small and marks the gap as needing no code, while this is a launch
        # configuration in the source the enablement is editing. Rules are
        # evaluated in list order.
        kind=KERNEL_RESOURCE_LIMIT,
        patterns=(
            re.compile(r"out of resource:\s*(shared memory|registers)"),
            # Anchored to the launch that reported it. ``Required: n, Hardware
            # limit: n`` on its own is how any capacity diagnostic words itself
            # -- "insufficient GPUs for tensor parallel", a KV cache larger than
            # the device -- and this rule precedes the resource-constraint one
            # and asks for code acquisition, so the bare pair sent a host that is
            # simply too small off to rebuild source that was never wrong. That
            # distinction is the whole reason this rule exists.
            re.compile(r"(?:out of resource|OutOfResources)[^\n]*?Hardware limit:\s*(\d+)"),
            re.compile(r"hipErrorLaunchOutOfResources"),
            re.compile(r"[Rr]educing block sizes or `?num_stages`?"),
            re.compile(r"uses too much shared data"),
        ),
    ),
    _Rule(
        kind=HIP_KERNEL_MISSING,
        patterns=(
            re.compile(HIP_NO_KERNEL_IMAGE),
            re.compile(HIP_NO_BINARY_FOR_GPU),
            re.compile(HIP_UNDEFINED_SYMBOL + r":\s*([A-Za-z0-9_:]+)"),
        ),
    ),
    _Rule(
        # Every other ``hipError`` token (hipErrorIllegalAddress, hipErrorStreamCaptureInvalidated, ...) reports a call
        # that failed, not a kernel that is absent. A failed HSA call is the same: the ROCr runtime's queue
        # abort (``Callback: Queue 0x... aborting with error : HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION``) is a GPU
        # fault while a kernel ran, so the kernel was there.
        kind=HIP_RUNTIME_ERROR,
        patterns=(
            re.compile(HIP_ERROR_PREFIX + r"[A-Za-z]*"),
            re.compile(r"(" + HSA_STATUS_ERROR + r"[A-Z_]*)"),
            GPU_MEMORY_FAULT_LINE,
        ),
    ),
    _Rule(
        kind=UNSUPPORTED_DTYPE,
        patterns=(
            re.compile(r"not implemented for\s+['\"]?([A-Za-z0-9_]+)['\"]?"),
            re.compile(r"\b(fp8|bfloat16|bf16|float8|e4m3|e5m2|int4|fp4)\b[^\n]*?(?:unsupported|not\s+supported)"),
            re.compile(r"(?:dtype|data type)\s+['\"]?([A-Za-z0-9_]+)['\"]?\s+(?:is\s+)?not\s+supported"),
        ),
    ),
    _Rule(
        kind=SHAPE_MISMATCH,
        patterns=(
            re.compile(r"shape\s+['\"]?\[?[\d,\s]+\]?['\"]?\s+(?:is\s+)?invalid for input of size"),
            re.compile(r"size mismatch"),
            re.compile(r"mat1 and mat2 shapes cannot be multiplied"),
            re.compile(r"[Ee]xpected .*? but got .*? \(size"),
            # torch .narrow()/.slice() bounds error from weight loaders on shard-width mismatch.
            re.compile(r"start\s*\(\s*\d+\s*\)\s*\+\s*length\s*\(\s*\d+\s*\)\s*exceeds dimension size"),
        ),
    ),
    _Rule(
        # Model params mismatch the checkpoint's tensors; the strict weight-init check refuses to boot.
        kind=MISSING_WEIGHT,
        patterns=(
            re.compile(r"(?:were|was)\s+not\s+initialized\s+from\s+(?:the\s+)?checkpoint"),
            re.compile(r"not\s+initialized\s+from\s+checkpoint"),
            re.compile(r"[Mm]issing\s+key\(?s?\)?\s+in\s+state_dict"),
            re.compile(r"[Uu]nexpected\s+key\(?s?\)?\s+in\s+state_dict"),
            re.compile(r"[Ee]rror\(s\)\s+in\s+loading\s+state_dict"),
            re.compile(r"KeyError:\s*['\"]([\w.]+\.(?:weight|bias))['\"]"),
        ),
    ),
    _Rule(
        kind=NOT_IMPLEMENTED,
        patterns=(re.compile(r"NotImplementedError:?\s*(.*)"),),
    ),
    _Rule(
        kind=CAPABILITY_DISABLED,
        patterns=CAPABILITY_DISABLED_PATTERNS,
    ),
    _Rule(
        # Resource constraints: OOM, insufficient GPU count, TP requirements.
        kind=RESOURCE_CONSTRAINT,
        patterns=(
            re.compile(r"[Oo]ut\s+of\s+memory"),
            re.compile(r"no\s+GPU\s+memory\s+(?:for|left\s+for)\s+the\s+KV\s+[Cc]ache", re.IGNORECASE),
            re.compile(r"[Cc]annot\s+allocate\s+(?:memory|cuda|hip)"),
            ENGINE_CAPACITY_LINE,
            re.compile(r"[Oo]ut[Oo]f[Mm]emory[Ee]rror"),
            re.compile(r"requires?\s+(?:at\s+least\s+)?(\d+)\s+GPU[s]?"),
            re.compile(r"[Tt]ensor\s+[Pp]arallel\s+[Ss]ize\s+.*?(\d+).*?GPU"),
            re.compile(r"available\s+GPU\s+count\s+\((\d+)\)\s+(?:is\s+)?less\s+than"),
        ),
    ),
    _Rule(
        kind=TOKENIZER_ERROR,
        patterns=(
            re.compile(
                r"[Tt]okenizer(?:\s+mode)?\s+['\"]?([A-Za-z0-9_]+)['\"]?\s+(?:is\s+)?not\s+(?:supported|found|recognized)"
            ),
            re.compile(r"[Uu]nknown\s+tokenizer\s+(?:class|type|backend):\s*['\"]?([A-Za-z0-9_]+)"),
            re.compile(r"[Ff]ailed\s+to\s+(?:load|initialize)\s+tokenizer"),
            re.compile(r"[Cc]annot\s+(?:load|find|locate)\s+tokenizer"),
            re.compile(r"--tokenizer-mode\s+([A-Za-z0-9_]+)\s+(?:is\s+)?not\s+supported"),
        ),
    ),
    _Rule(
        kind=SERVE_FLAG,
        patterns=(
            re.compile(ARGPARSE_UNRECOGNIZED_ARGUMENTS_RE + r":\s*(-+[A-Za-z0-9_-]+)"),
            re.compile(r"error:\s+argument\s+(-+[A-Za-z0-9_-]+)"),
            re.compile(spaced(ARGPARSE_INVALID_CHOICE) + r".*?for.*?argument\s+(-+[A-Za-z0-9_-]+)"),
            re.compile(r"([A-Za-z][A-Za-z0-9_-]+):\s+error:\s+unrecognized"),
        ),
    ),
    _Rule(
        kind=IMPORT_ERROR,
        patterns=(
            re.compile(
                _EXCEPTION_START + PY_MODULE_NOT_FOUND_ERROR + r":\s*No module named\s+['\"]([A-Za-z0-9_.]+)['\"]"
            ),
            re.compile(
                _EXCEPTION_START + PY_IMPORT_ERROR + r":\s*(?:cannot import name\s+['\"]?([A-Za-z0-9_]+)['\"]?)?"
            ),
        ),
    ),
    _Rule(
        # LAST rule: a generic eval-run crash.
        kind=EVAL_RUNTIME_FAILURE,
        patterns=(
            re.compile(r"run_eval failed with exit code"),
            re.compile(r"ERROR: run_eval failed"),
            re.compile(r"accuracy eval (?:failed|crashed|did not run)"),
        ),
    ),
)


#: How many characters of the log from the match on an excerpt keeps.
_EXCERPT_CHARS = 200


def _excerpt(text: str) -> str:
    """``text`` cut to :data:`_EXCERPT_CHARS` and collapsed onto one line."""
    return re.sub(r"\s+", " ", text[:_EXCERPT_CHARS]).strip()


def classify_failure(log_text: str) -> FailureSignature:
    """Classify a launch/import/build failure: the first rule of :data:`_RULES`, in order, that any pattern matches."""
    text = log_text or ""
    if not text.strip():
        return FailureSignature(kind=UNKNOWN)
    for rule in _RULES:
        for pattern in rule.patterns:
            match = pattern.search(text)
            if match is not None:
                return FailureSignature(kind=rule.kind, raw_excerpt=_excerpt(text[match.start() :]))
    return FailureSignature(kind=UNKNOWN, raw_excerpt=_excerpt(text[-_EXCERPT_CHARS:]))


# --- Refused command line --------------------------------------------------

#: ``<prog>: error: <message>``, the one shape argparse prints a refused command line in, with the messages argparse
#: itself defines (``argparse.py``).
_ARGPARSE_REFUSAL = re.compile(
    r": error: (?:ambiguous option|" + ARGPARSE_UNRECOGNIZED_ARGUMENTS_RE + r"|the following arguments are required"
    r"|argument \S+:|expected (?:one|at most one|at least one|\d+) arguments?|"
    + ARGPARSE_INVALID_CHOICE
    + r"|invalid \w+ value|ignored explicit argument|one of the arguments)"
)
#: A compiler's ``file.c:3:1: error: ...`` shares the ``: error:`` with argparse and names a source location first.
_COMPILER_DIAGNOSTIC = re.compile(r":\d+(?::\d+)?: error:")


def argparse_refusal(text: str) -> str | None:
    """The last line in which a server's argument parser refused its own command line (an ambiguous or unknown flag)."""
    for line in reversed(text.splitlines()):
        if _ARGPARSE_REFUSAL.search(line) and not _COMPILER_DIAGNOSTIC.search(line):
            return line.strip()
    return None


def is_engine_capacity_error(text: str) -> bool:
    """Whether ``text`` carries a vLLM start-time capacity error."""
    return ENGINE_CAPACITY_LINE.search(text) is not None


#: The exception a failed import raised, ``ImportError: message`` or ``ModuleNotFoundError: message`` after an optional
#: log prefix. A server that skips a model whose imports fail logs ``Ignore import error when loading <module>: ...``
#: and carries on; that line is not an exception and does not match.
IMPORT_FAILURE_LINE = re.compile(
    _EXCEPTION_START + r"(?:" + PY_IMPORT_ERROR + "|" + PY_MODULE_NOT_FOUND_ERROR + r"):\s*\S"
)
#: What inference_suite's framework probe says when the serving interpreter finds no package of the framework at all
#: (``framework_probe.probe_install``). The probe says it as the whole detail, so it is taken only at the end of the
#: detail, never from a line inside it.
_PROBE_CANNOT_IMPORT = re.compile(r"\scannot import [A-Za-z_][\w.]*\s*\Z")


def framework_unimportable_line(detail: str) -> str | None:
    """What a failed framework probe's ``detail`` says of an import of the framework that cannot succeed: the probe's
    own ``cannot import <package>`` answer, else the last ``ImportError``/``ModuleNotFoundError`` line; ``None`` when
    the probe failed otherwise (it ran too long, could not start, or read no version), which says nothing of the
    install."""
    if _PROBE_CANNOT_IMPORT.search(detail):
        return detail.strip()
    for line in reversed(detail.splitlines()):
        if IMPORT_FAILURE_LINE.search(line):
            return line
    return None


__all__ = [
    "ACCURACY_BELOW_FLOOR",
    "ARGV_INVALID",
    "CAPABILITY_DISABLED",
    "EVAL_GENERATION_PATHOLOGY",
    "ENGINE_CAPACITY_LINE",
    "EVAL_RUNTIME_FAILURE",
    "EXCEPTION_NAME_START",
    "HIP_KERNEL_MISSING",
    "HIP_RUNTIME_ERROR",
    "HOST_GPUS_UNAVAILABLE",
    "IMPORT_ERROR",
    "IMPORT_FAILURE_LINE",
    "MISSING_MODEL_ARCH",
    "MISSING_WEIGHT",
    "NOT_IMPLEMENTED",
    "KERNEL_RESOURCE_LIMIT",
    "RESOURCE_CONSTRAINT",
    "SERVE_FLAG",
    "SHAPE_MISMATCH",
    "TOKENIZER_ERROR",
    "UNKNOWN",
    "UNSUPPORTED_DTYPE",
    "FailureSignature",
    "GPU_MEMORY_FAULT_LINE",
    "argparse_refusal",
    "classify_failure",
    "framework_unimportable_line",
    "is_engine_capacity_error",
]
