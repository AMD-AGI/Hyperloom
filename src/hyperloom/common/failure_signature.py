# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Enablement failure-signature classifier."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from typing import Any, Callable, Pattern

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
# with an ``HSA_STATUS_ERROR_*`` status), a graph capture was invalidated, a launch failed. The kernel was there and ran, so there is nothing to build; the line the log prints names
# the fault. Distinct from HIP_KERNEL_MISSING, whose evidence is a binary or a symbol that is absent.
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
# Accuracy-eval triggers (values match hyperloom.rounds.accuracy_gate EVAL_KIND_*): a booting baseline whose accuracy is below the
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
#: vLLM refusing to start on a card with less free memory than the launch's utilization asks for. Another process holding
#: the card reads the same as the launch's own utilization, so the line names neither as the cause.
DEVICE_MEMORY_SHORTFALL_LINE = re.compile(r"Free memory on device .* is less than desired GPU memory utilization")

# --- Result model ----------------------------------------------------------


@dataclass(frozen=True)
class FailureSignature:
    """Structured classification of a launch/import/build failure."""

    kind: str
    offending_file: str = ""
    offending_symbol: str = ""
    raw_excerpt: str = ""
    confidence: float = 0.0
    bridge_layer: str = ""
    secondary_kinds: tuple[str, ...] = ()

    @property
    def is_actionable(self) -> bool:
        """True when the signature is anything other than :data:`UNKNOWN`."""
        return self.kind != UNKNOWN

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain dict for JSON output."""
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "FailureSignature":
        """Rehydrate :meth:`to_dict`'s output after it crossed the task table as JSON.

        JSON hands ``secondary_kinds`` back as a list. A payload without the
        verdict fails as the dataclass does, naming the missing ``kind``.
        """
        signature = cls(**raw)
        return replace(signature, secondary_kinds=tuple(signature.secondary_kinds))


# --- Rule table ------------------------------------------------------------


@dataclass(frozen=True)
class _Rule:
    """One classification rule: patterns + how to extract the offending symbol."""

    kind: str
    bridge_layer: str
    patterns: tuple[Pattern[str], ...]
    confidence: float
    symbol_from: Callable[[re.Match[str]], str] | None = None


def _grp(match: re.Match[str]) -> str:
    """Return the first non-empty capture group of a match, else ``""``."""
    for g in match.groups():
        if g:
            return g.strip()
    return ""


#: A fast path the framework reports switching off; also scanned on successful runs.
CAPABILITY_DISABLED_PATTERNS: tuple[Pattern[str], ...] = (
    re.compile(r"([A-Za-z_][A-Za-z0-9_]*_supported)\s*\(\s*\)\s*(?:returned|is|==)?\s*False"),
    re.compile(r"falling back to (?:the\s+)?(?:naive|slow|reference) (?:path|implementation)"),
    re.compile(r"disabled on (?:ROCm|HIP|AMD)"),
)

_RULES: tuple[_Rule, ...] = (
    _Rule(
        kind=MISSING_MODEL_ARCH,
        bridge_layer="framework",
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
        confidence=0.95,
        symbol_from=_grp,
    ),
    _Rule(
        # The eval was cut short because generation never terminated, so the ~0 score says nothing about answer
        # quality.
        kind=EVAL_GENERATION_PATHOLOGY,
        bridge_layer="",
        patterns=(re.compile(r"eval_generation_pathology"),),
        confidence=0.95,
    ),
    _Rule(
        # A booting baseline whose accuracy is below the floor.
        kind=ACCURACY_BELOW_FLOOR,
        bridge_layer="",
        patterns=(
            re.compile(r"accuracy\s+.*?(?:did not meet|below)\s+.*?floor"),
            re.compile(r"baseline[_ ]accuracy[_ ]below[_ ]floor"),
        ),
        confidence=0.9,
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
        bridge_layer="rocm_hip",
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
        confidence=0.9,
        symbol_from=_grp,
    ),
    _Rule(
        kind=HIP_KERNEL_MISSING,
        bridge_layer="rocm_hip",
        patterns=(
            re.compile(HIP_NO_KERNEL_IMAGE),
            re.compile(HIP_NO_BINARY_FOR_GPU),
            re.compile(HIP_UNDEFINED_SYMBOL + r":\s*([A-Za-z0-9_:]+)"),
        ),
        confidence=0.85,
        symbol_from=_grp,
    ),
    _Rule(
        # Every other ``hipError`` token (hipErrorIllegalAddress, hipErrorStreamCaptureInvalidated, ...) reports a call
        # that failed, not a kernel that is absent. It shares the ``rocm_hip`` bridge layer with ``hip_kernel_missing``,
        # so the ladder and the enablement rung route both alike. A failed HSA call is the same: the ROCr runtime's queue
        # abort (``Callback: Queue 0x... aborting with error : HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION``) is a GPU
        # fault while a kernel ran, so the kernel was there.
        kind=HIP_RUNTIME_ERROR,
        bridge_layer="rocm_hip",
        patterns=(
            re.compile(HIP_ERROR_PREFIX + r"[A-Za-z]*"),
            re.compile(r"(" + HSA_STATUS_ERROR + r"[A-Z_]*)"),
        ),
        confidence=0.85,
        symbol_from=_grp,
    ),
    _Rule(
        kind=UNSUPPORTED_DTYPE,
        bridge_layer="framework",
        patterns=(
            re.compile(r"not implemented for\s+['\"]?([A-Za-z0-9_]+)['\"]?"),
            re.compile(r"\b(fp8|bfloat16|bf16|float8|e4m3|e5m2|int4|fp4)\b[^\n]*?(?:unsupported|not\s+supported)"),
            re.compile(r"(?:dtype|data type)\s+['\"]?([A-Za-z0-9_]+)['\"]?\s+(?:is\s+)?not\s+supported"),
        ),
        confidence=0.8,
        symbol_from=_grp,
    ),
    _Rule(
        kind=SHAPE_MISMATCH,
        bridge_layer="framework",
        patterns=(
            re.compile(r"shape\s+['\"]?\[?[\d,\s]+\]?['\"]?\s+(?:is\s+)?invalid for input of size"),
            re.compile(r"size mismatch"),
            re.compile(r"mat1 and mat2 shapes cannot be multiplied"),
            re.compile(r"[Ee]xpected .*? but got .*? \(size"),
            # torch .narrow()/.slice() bounds error from weight loaders on shard-width mismatch.
            re.compile(r"start\s*\(\s*\d+\s*\)\s*\+\s*length\s*\(\s*\d+\s*\)\s*exceeds dimension size"),
        ),
        confidence=0.7,
    ),
    _Rule(
        # Model params mismatch the checkpoint's tensors; the strict weight-init check refuses to boot.
        kind=MISSING_WEIGHT,
        bridge_layer="framework",
        patterns=(
            re.compile(r"(?:were|was)\s+not\s+initialized\s+from\s+(?:the\s+)?checkpoint"),
            re.compile(r"not\s+initialized\s+from\s+checkpoint"),
            re.compile(r"[Mm]issing\s+key\(?s?\)?\s+in\s+state_dict"),
            re.compile(r"[Uu]nexpected\s+key\(?s?\)?\s+in\s+state_dict"),
            re.compile(r"[Ee]rror\(s\)\s+in\s+loading\s+state_dict"),
            re.compile(r"KeyError:\s*['\"]([\w.]+\.(?:weight|bias))['\"]"),
        ),
        confidence=0.72,
        symbol_from=_grp,
    ),
    _Rule(
        kind=NOT_IMPLEMENTED,
        bridge_layer="framework",
        patterns=(re.compile(r"NotImplementedError:?\s*(.*)"),),
        confidence=0.75,
        symbol_from=_grp,
    ),
    _Rule(
        kind=CAPABILITY_DISABLED,
        bridge_layer="framework",
        patterns=CAPABILITY_DISABLED_PATTERNS,
        confidence=0.6,
        symbol_from=_grp,
    ),
    _Rule(
        # Resource constraints: OOM, insufficient GPU count, TP requirements. bridge_layer="" means no bridge repo is
        # searched and the gap needs no code acquisition — do not try to patch for these.
        kind=RESOURCE_CONSTRAINT,
        bridge_layer="",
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
        confidence=0.88,
        symbol_from=_grp,
    ),
    _Rule(
        kind=TOKENIZER_ERROR,
        bridge_layer="framework",
        patterns=(
            re.compile(
                r"[Tt]okenizer(?:\s+mode)?\s+['\"]?([A-Za-z0-9_]+)['\"]?\s+(?:is\s+)?not\s+(?:supported|found|recognized)"
            ),
            re.compile(r"[Uu]nknown\s+tokenizer\s+(?:class|type|backend):\s*['\"]?([A-Za-z0-9_]+)"),
            re.compile(r"[Ff]ailed\s+to\s+(?:load|initialize)\s+tokenizer"),
            re.compile(r"[Cc]annot\s+(?:load|find|locate)\s+tokenizer"),
            re.compile(r"--tokenizer-mode\s+([A-Za-z0-9_]+)\s+(?:is\s+)?not\s+supported"),
        ),
        confidence=0.75,
        symbol_from=_grp,
    ),
    _Rule(
        kind=SERVE_FLAG,
        bridge_layer="framework",
        patterns=(
            re.compile(ARGPARSE_UNRECOGNIZED_ARGUMENTS_RE + r":\s*(-+[A-Za-z0-9_-]+)"),
            re.compile(r"error:\s+argument\s+(-+[A-Za-z0-9_-]+)"),
            re.compile(spaced(ARGPARSE_INVALID_CHOICE) + r".*?for.*?argument\s+(-+[A-Za-z0-9_-]+)"),
            re.compile(r"([A-Za-z][A-Za-z0-9_-]+):\s+error:\s+unrecognized"),
        ),
        confidence=0.70,
        symbol_from=_grp,
    ),
    _Rule(
        kind=IMPORT_ERROR,
        bridge_layer="build",
        patterns=(
            re.compile(
                _EXCEPTION_START + PY_MODULE_NOT_FOUND_ERROR + r":\s*No module named\s+['\"]([A-Za-z0-9_.]+)['\"]"
            ),
            re.compile(
                _EXCEPTION_START + PY_IMPORT_ERROR + r":\s*(?:cannot import name\s+['\"]?([A-Za-z0-9_]+)['\"]?)?"
            ),
        ),
        confidence=0.7,
        symbol_from=_grp,
    ),
    _Rule(
        # LAST rule: a generic eval-run crash.
        kind=EVAL_RUNTIME_FAILURE,
        bridge_layer="",
        patterns=(
            re.compile(r"run_eval failed with exit code"),
            re.compile(r"ERROR: run_eval failed"),
            re.compile(r"accuracy eval (?:failed|crashed|did not run)"),
        ),
        confidence=0.6,
    ),
)


_TB_FRAME = re.compile(r'File "([^"]+)", line \d+, in (\S+)')
_INLINE_PATH = re.compile(r"([/\w.\-]+\.(?:py|cpp|cc|cu|hip|h|hpp|cuh))(?::\d+)?")


def _extract_offending_file(text: str, *, near: int | None = None) -> str:
    """Return the most relevant source file from a traceback / build log."""
    if near is not None:
        for finder in (_TB_FRAME, _INLINE_PATH):
            before = [m for m in finder.finditer(text) if m.start() <= near]
            if before:
                nearest = max(before, key=lambda m: m.start())
                return nearest.group(1).strip()
    frames = _TB_FRAME.findall(text)
    if frames:
        return frames[-1][0].strip()
    paths = _INLINE_PATH.findall(text)
    if paths:
        return paths[-1].strip()
    return ""


def _excerpt_for(match: re.Match[str], text: str, span: int = 200) -> str:
    """Return a trimmed one-line-ish excerpt around a regex match."""
    start = match.start()
    raw = text[start : start + span]
    return re.sub(r"\s+", " ", raw).strip()


@dataclass(frozen=True)
class _RuleHit:
    """One rule that matched, with the match used to extract its symbol/excerpt."""

    rule: _Rule
    match: re.Match[str]


def _collect_hits(text: str) -> list[_RuleHit]:
    """Return the first matching pattern per rule, in :data:`_RULES` order."""
    hits: list[_RuleHit] = []
    for rule in _RULES:
        for pat in rule.patterns:
            m = pat.search(text)
            if m is not None:
                hits.append(_RuleHit(rule=rule, match=m))
                break
    return hits


def classify_failure(log_text: str) -> FailureSignature:
    """Classify a launch/import/build failure into a :class:`FailureSignature`."""
    text = log_text or ""
    if not text.strip():
        return FailureSignature(kind=UNKNOWN)

    hits = _collect_hits(text)
    if not hits:
        return FailureSignature(
            kind=UNKNOWN,
            offending_file=_extract_offending_file(text),
            raw_excerpt=re.sub(r"\s+", " ", text[-200:]).strip(),
            confidence=0.0,
        )

    primary = hits[0]
    secondary = tuple(h.rule.kind for h in hits[1:])

    symbol = ""
    if primary.rule.symbol_from is not None:
        symbol = primary.rule.symbol_from(primary.match)

    confidence = min(1.0, primary.rule.confidence + 0.02 * len(secondary))

    return FailureSignature(
        kind=primary.rule.kind,
        offending_file=_extract_offending_file(text, near=primary.match.start()),
        offending_symbol=symbol,
        raw_excerpt=_excerpt_for(primary.match, text),
        confidence=confidence,
        bridge_layer=primary.rule.bridge_layer,
        secondary_kinds=secondary,
    )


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


# --- Request model ---------------------------------------------------------


# --- Runnable gate ---------------------------------------------------------


def runnable_decision(
    *,
    served: bool,
    correctness_ok: bool | None,
) -> tuple[bool, str]:
    """Decide whether an enablement patch made the combo *run*.

    ``served`` is the workload's own measurement: a benchmark only reports one
    after the client completed requests against the server, so it observes the
    serving directly rather than inferring it. A log scan cannot: it answers
    how far a boot climbed and where it stopped, which is the separate question
    ladder arithmetic over two observations exists for.

    Args:
        served: Whether the attempt produced a usable measurement.
        correctness_ok: Minimal-correctness result; ``None`` if not evaluated.

    Returns:
        tuple[bool, str]: ``(runs, reason)``.
    """
    if not served:
        return False, "the workload measured nothing, so the server never served"
    if correctness_ok is False:
        return False, "the server served but the minimal correctness check failed"
    return True, "the server serves" + ("" if correctness_ok is None else " and passes minimal correctness")


# Evidence that a dtype/capability miss is backed by a *compiled* op rather than pure-Python guard logic: a native
# symbol, an .so/kernel/op reference, or a named compiled backend.
_NATIVE_EVIDENCE_RE = re.compile(
    HIP_UNDEFINED_SYMBOL + r"|\.so\b|_C\b|aiter|sgl[_-]?kernel|hip[a-z]*kernel|"
    r"\bkernel\b|custom[_ ]?op|torch\.ops|extension module|"
    r"\bfp4\b|\bfp8\b|marlin|cutlass",
    re.IGNORECASE,
)


def is_targeted_build_candidate(
    signature: FailureSignature,
    launch_log: str = "",
) -> bool:
    """Whether a residual gap is a *compiled* component miss."""
    if signature.bridge_layer in ("build", "rocm_hip"):
        return True
    if signature.kind == HIP_KERNEL_MISSING:
        return True
    if signature.kind == UNSUPPORTED_DTYPE:
        evidence = f"{signature.offending_symbol or ''}\n{signature.raw_excerpt or ''}\n{launch_log or ''}"
        return bool(_NATIVE_EVIDENCE_RE.search(evidence))
    return False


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
    "DEVICE_MEMORY_SHORTFALL_LINE",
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
    "argparse_refusal",
    "classify_failure",
    "framework_unimportable_line",
    "is_engine_capacity_error",
    "is_targeted_build_candidate",
    "runnable_decision",
]
