# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a failed test's logs say went wrong, in the log's own words.

The signature table of :mod:`hyperloom.common.failure_signature` knows the failures an enablement run acts on. A
measurement also meets failures it does not know: the server refuses its own command line, the evaluation client is
answered ``400``, a worker dies on a Python exception, and the infrastructure causes a retry depends on. Each of them
names its cause in one line of the server log or of the benchmark's stderr, and each reader here returns that line. The
reason a test fails with quotes it after the cause's kind, since a specialist in a sandbox cannot open the log itself. A
failure the signature table does know (an import that failed, a refused flag, a HIP fault) quotes its line the same way.

Every reader takes the joined log text and returns the last line that names the cause, shortened to one bounded line, or
``None``. The file readers at the end (:func:`failure_logs`, :func:`client_logs`) give that text: the tails of the logs a
failed round left, and the last refusal of an evaluation request wherever it sits in the scanned part of a log.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING

from inference_suite import WARMUP_ERROR_PREFIX
from inference_suite.contracts import RunLayout

from hyperloom.common.failure_signature import (
    ENGINE_CAPACITY_LINE,
    EXCEPTION_NAME_START,
    GPU_MEMORY_FAULT_LINE,
    IMPORT_FAILURE_LINE,
    argparse_refusal,
)
from hyperloom.common.outside_facts import (
    AIPERF_CONTEXT_OVERFLOW,
    HIP_ERROR_PREFIX,
    HIP_NO_BINARY_FOR_GPU,
    HIP_NO_KERNEL_IMAGE,
    HIP_UNDEFINED_SYMBOL,
    HSA_STATUS_ERROR,
    HUB_RATE_LIMITED,
    TORCH_MEMORY_SNAPSHOT_FRAME,
)

if TYPE_CHECKING:
    from hyperloom.rounds.grid.grid_base import VariantResult

#: A cause line longer than this is cut, so a reason stays one readable line.
CAUSE_CHARS = 300

_CONTROL = re.compile(r"[\x00-\x1f\x7f]+")

#: A ``400`` the server answered or the evaluation client reported: the access-log line, an ``aiohttp``/``requests``
#: error, or the JSON body the server sent back.
_BAD_REQUEST = re.compile(
    r"\b400 Bad Request|HTTPError: 400|ClientResponseError: 400|\b400 Client Error|BadRequestError"
    r'|"code"\s*:\s*400\b|[Ss]tatus(?: code)?[:=]\s*400\b|HTTP/1\.[01]"\s+400\b'
)
#: The lm_eval client's own report of a refused request carries the server's message, which names the cause.
_REFUSAL_MESSAGE = re.compile(r"API request failed|[\"']message[\"']\s*:")

#: What a missing compiled kernel prints: an extension that references a symbol nothing defines, or a GPU binary built for
#: another device. Nothing else a HIP call reports belongs here, nor a failed HSA call: the ROCr queue abort that names an
#: ``HSA_STATUS_ERROR_*`` status is a kernel that ran and faulted.
_MISSING_KERNEL = re.compile("|".join((HIP_UNDEFINED_SYMBOL, HIP_NO_KERNEL_IMAGE, HIP_NO_BINARY_FOR_GPU)))
#: A write the file system refused for want of room: ``ENOSPC`` (errno 28) or ``EDQUOT`` (errno 122), as Python and the C
#: library print them.
_DISK_FULL = re.compile(r"\[Errno (?:28|122)\]|No space left on device|Disk quota exceeded", re.IGNORECASE)
_WATCHDOG_TIMEOUT = re.compile(r"watchdog timeout", re.IGNORECASE)
#: A ``git`` command the benchmark client ran to fetch its own dependencies (a per-test ``submodule update`` of
#: the replay client) that timed out: ``subprocess.TimeoutExpired: Command ['git', ...] timed out after N seconds``.
_GIT_FETCH_TIMEOUT = re.compile(r"TimeoutExpired: Command \[['\"]git['\"],.*\] timed out after")
_HUB_RATE_LIMITED = re.compile(HUB_RATE_LIMITED)
_CONTEXT_OVERFLOW = re.compile(AIPERF_CONTEXT_OVERFLOW)
#: A frame of aiter's JIT build in a stack dumped at the watchdog: py-spy writes ``build_module (aiter/jit/core.py:N)``, a
#: Python traceback ``File ".../aiter/jit/core.py", line N, in build_module``.
_JIT_BUILD_FRAME = re.compile(r"\bbuild_module\b.*\baiter[/.]jit[/.]core\b|\baiter[/.]jit[/.]core\b.*\bbuild_module\b")
#: The exception a file the process may not open (``EACCES``) raised, as Python prints it: ``PermissionError: [Errno 13]
#: Permission denied: '<path>'``. A logger that reports the same refusal and carries on (``huggingface_hub``'s "Could not
#: cache non-existence of file. Will ignore error and continue. Error: [Errno 13] ...") names no ``OSError`` and does not
#: match.
_PERMISSION_DENIED = re.compile(
    r"(?<![\w.])(?:[A-Za-z_]\w*\.)*(?:PermissionError|OSError|IOError):\s*"
    r"\[Errno 13\] Permission denied: (['\"])(?P<path>[^'\"]+)\1"
)
#: A path in the Hugging Face Hub cache's own layout, under a repository's directory ``models--<org>--<name>`` (or
#: ``datasets--``, ``spaces--``), its blobs and snapshots and its lock in ``.locks``, wherever ``HF_HUB_CACHE`` puts it.
_HUB_CACHE_ENTRY = re.compile(r"/(?:models|datasets|spaces)--[^/]+(?:/|$)")
#: The locks ``datasets`` takes beside a prepared dataset's directory, ``<dataset>/<config>/<version>/<hash>``, while it
#: prepares it (``<hash>_builder.lock``) and while it writes its info (``<hash>_info.lock``); ``<dataset>`` is
#: ``<org>___<name>`` for a Hub repository, the bare name for one without an organisation or a packaged builder.
_DATASETS_BUILD_LOCK = re.compile(r"/[^/]+/[^/]+/\d+\.\d+\.\d+/[0-9a-f]{16,}_(?:builder|info)\.lock$")
#: The exception a failed HIP call raised (``torch.AcceleratorError: HIP error: an illegal memory access was
#: encountered``, ``RuntimeError: HIP runtime error: operation failed ...``), which states the fault in words. The
#: ``HIP warning:`` a stream prints for the same fault is not it.
_HIP_EXCEPTION = re.compile(r"\bHIP (?:runtime )?error: ")
#: The name of the failed call, on its own line when the exception text was cut (``Search for `hipErrorIllegalAddress'``).
_HIP_ERROR_TOKEN = re.compile(HIP_ERROR_PREFIX + r"[A-Za-z]+")
#: The ROCr runtime's report of a GPU fault in a running kernel, which kills the process before Python raises anything:
#: ``:0:rocdevice.cpp :N: ... Callback: Queue 0x... aborting with error : HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION: ...``.
_HSA_STATUS_TOKEN = re.compile(HSA_STATUS_ERROR + r"[A-Z_]*")

#: ``SomeError: message`` after an optional log prefix, or a bare ``SomeError`` on a line of its own.
_EXCEPTION_WITH_MESSAGE = re.compile(
    EXCEPTION_NAME_START + r"((?:[A-Za-z_]\w*\.)*(?:[A-Z]\w*)?(?:Error|Exception)):\s*\S"
)
_EXCEPTION_ALONE = re.compile(r"^\s*(?:[A-Za-z_]\w*\.)*(?:[A-Z]\w*)?(?:Error|Exception)\s*$")
#: A frame of the allocator's memory-snapshot dump SGLang's CUDA-graph profile runs after the capture.
_SNAPSHOT_FRAME = re.compile(TORCH_MEMORY_SNAPSHOT_FRAME)
#: The line a Python traceback opens with. What precedes it on its line (a worker's ``(EngineCore_DP0 pid=7)``, a
#: logger's prefix) precedes every line of that traceback when it precedes the next line, which tells them from the
#: lines another process wrote between; a logged exception whose frames follow on bare lines has none.
_TRACEBACK_HEAD = "Traceback (most recent call last):"
_FRAME = re.compile(r'\s+File "([^"]+)", line \d+')
#: The line a traceback ends on: the exception's dotted name, then ``: <message>`` or nothing.
_RAISED = re.compile(r"(?:[A-Za-z_]\w*\.)*([A-Za-z_]\w*)(?::\s|:?$)")
#: Where TorchDynamo's message lists the frames of the code it was compiling when it gave up.
_USER_CODE = "from user code:"


def one_line(text: str) -> str:
    """``text`` as one line of at most :data:`CAUSE_CHARS` characters."""
    flat = _CONTROL.sub(" ", text).strip()
    return flat if len(flat) <= CAUSE_CHARS else flat[: CAUSE_CHARS - 3] + "..."


def _last(text: str, matches: Callable[[str], object]) -> str | None:
    """The last line of ``text`` that ``matches``, as the log holds it."""
    return next((line for line in reversed(text.splitlines()) if matches(line)), None)


def _last_matching(text: str, matches: Callable[[str], object]) -> str | None:
    """The last line of ``text`` that ``matches``, as one bounded line."""
    line = _last(text, matches)
    return None if line is None else one_line(line)


def _states_exception(line: str) -> bool:
    """Whether ``line`` is ``SomeError: message`` (after an optional log prefix) or a bare ``SomeError``."""
    return bool(_EXCEPTION_WITH_MESSAGE.search(line) or _EXCEPTION_ALONE.match(line))


def last_line(text: str) -> str:
    """The last non-blank line of ``text`` as one bounded line; ``""`` when there is none."""
    return _last_matching(text, str.strip) or ""


def argparse_error(text: str) -> str | None:
    """The command-line error a server printed when it refused its own arguments (an ambiguous or unknown flag)."""
    refusal = argparse_refusal(text)
    return one_line(refusal) if refusal else None


def bad_request(text: str) -> str | None:
    """The ``400`` an evaluation request was answered with; the line that carries the server's message when there is one."""
    lines = [line for line in text.splitlines() if _BAD_REQUEST.search(line)]
    with_message = [line for line in lines if _REFUSAL_MESSAGE.search(line)]
    chosen = (with_message or lines or [None])[-1]
    return None if chosen is None else one_line(chosen)


def import_error(text: str) -> str | None:
    """The ``ImportError``/``ModuleNotFoundError`` line a failed import ended the server with."""
    return _last_matching(text, IMPORT_FAILURE_LINE.search)


def engine_capacity(text: str) -> str | None:
    """The line that says the card holds less than the launch asked for (Mamba cache blocks, KV cache memory)."""
    return _last_matching(text, ENGINE_CAPACITY_LINE.search)


def python_exception(text: str) -> str | None:
    """The last ``SomeError: message`` line of a traceback or of a logged exception."""
    return _last_matching(text, _states_exception)


def profiler_snapshot_failure(text: str) -> str | None:
    """The exception a traceback through the profiler's memory-snapshot dump ended on: the first unindented line after a
    frame of the dump, when that line is an exception (``RuntimeError: stoi``); ``None`` when no such traceback is in
    ``text``. Lines of another process written into the traceback leave it unread rather than misread."""
    lines = text.splitlines()
    found = None
    for index, line in enumerate(lines):
        if not _SNAPSHOT_FRAME.search(line):
            continue
        for after in lines[index + 1 :]:
            if not after.strip() or after[:1].isspace():
                continue
            if _states_exception(after):
                found = one_line(after)
            break
    return found


@dataclass(frozen=True)
class PythonTraceback:
    """One traceback of a log: the files of its frames, outermost first, then those of the code TorchDynamo was
    compiling when the exception's message lists them (``from user code:``); the exception's name without its module
    (``Unsupported`` for ``torch._dynamo.exc.Unsupported``); and the line it ended on."""

    files: tuple[str, ...]
    exception: str
    line: str


def python_tracebacks(text: str) -> list[PythonTraceback]:
    """Every traceback of ``text`` that ends on an exception, in the order they were written. A traceback ends at the
    first of its lines that is neither a frame nor indented under one; one that ends on anything else (``During handling
    of the above exception``, a line of another process with no prefix to tell it apart) is left out."""
    lines = text.splitlines()
    found = []
    for index, line in enumerate(lines):
        prefix, head, _ = line.partition(_TRACEBACK_HEAD)
        ended = _traceback_after(prefix, lines, index + 1) if head else None
        if ended is not None:
            found.append(ended)
    return found


def _traceback_after(prefix: str, lines: list[str], start: int) -> PythonTraceback | None:
    if start < len(lines) and not lines[start].startswith(prefix):
        prefix = ""
    own = (line[len(prefix) :] for line in islice(lines, start, None) if line.startswith(prefix))
    files: list[str] = []
    for body in own:
        frame = _FRAME.match(body)
        if frame:
            files.append(frame.group(1))
        elif body.strip() and not body[:1].isspace():
            raised = _RAISED.match(body)
            if raised is None or not files:
                return None
            return PythonTraceback((*files, *_user_code_files(own)), raised.group(1), one_line(body))
    return None


def _user_code_files(message: Iterator[str]) -> tuple[str, ...]:
    """The files of the frames an exception's indented message lists after ``from user code:``."""
    listed = False
    files = []
    for body in message:
        frame = _FRAME.match(body)
        if listed and frame:
            files.append(frame.group(1))
        elif body.strip() == _USER_CODE:
            listed = True
        elif body.strip() and not body[:1].isspace():
            break
    return tuple(files)


def git_fetch_timeout(text: str) -> str | None:
    """The line that says a ``git`` command of the benchmark's own set-up timed out, a stall of the network or of the
    remote that no candidate can cause."""
    return _last_matching(text, _GIT_FETCH_TIMEOUT.search)


def disk_full(text: str) -> str | None:
    """The line that says a write failed because the disk or the quota was full."""
    return _last_matching(text, _DISK_FULL.search)


def missing_hip_kernel(text: str) -> str | None:
    """The line that says a compiled kernel or a symbol of it is absent (an undefined symbol, no image for this GPU)."""
    return _last_matching(text, _MISSING_KERNEL.search)


def hip_error(text: str) -> str | None:
    """The line that states a HIP or HSA call failed at run time: the exception that carries the fault's words, else the
    line that names the failed call, the HSA status the runtime aborted the queue with or the memory fault it aborted
    the process for."""
    named = (_HIP_ERROR_TOKEN, _HSA_STATUS_TOKEN, GPU_MEMORY_FAULT_LINE)
    return _last_matching(text, _HIP_EXCEPTION.search) or _last_matching(
        text, lambda line: any(pattern.search(line) for pattern in named)
    )


def jit_build_timeout(text: str) -> str | None:
    """The watchdog's line when a server's scheduler watchdog fired while a stack it dumped was still in aiter's JIT build
    (a module rebuilt at the first prefill, past the watchdog); ``None`` when either is missing."""
    if not _JIT_BUILD_FRAME.search(text):
        return None
    return _last_matching(text, _WATCHDOG_TIMEOUT.search)


def hub_rate_limited(text: str) -> str | None:
    """The line that says the Hugging Face Hub refused a download for the rate limit, once the client's retries were spent:
    a limit of the egress address, which no candidate can cause."""
    return _last_matching(text, _HUB_RATE_LIMITED.search)


def warmup_context_overflow(text: str) -> str | None:
    """The line of the AgentX client's warmup abort whose request the server refused as longer than the context it
    serves. Only the error the patched client logs after :data:`WARMUP_ERROR_PREFIX` is read: the server's refusal, not
    any line that mentions a context length."""

    def refused(line: str) -> bool:
        _, prefix, error = line.partition(WARMUP_ERROR_PREFIX)
        return bool(prefix) and bool(_CONTEXT_OVERFLOW.search(error))

    return _last_matching(text, refused)


def terminal_error(text: str) -> str | None:
    """The last exception line of ``text`` (:func:`python_exception`'s line, uncut): the error a log ended on, the final line
    of its last traceback when nothing failed after it."""
    return _last(text, _states_exception)


def hf_cache_permission(line: str) -> str | None:
    """The path of a Hugging Face cache whose refusal (``PermissionError: [Errno 13] Permission denied``) ``line``
    raised: a path with ``huggingface`` in it, one in the Hub cache's layout, or a lock ``datasets`` takes for a dataset it
    prepares. The cache is shared by every sandbox that mounts it, so no candidate causes the refusal; any other path
    refused stays what it was.

    Each is known by its own shape, never by ``HF_HOME`` and its kin: the process that reads the log is not always the one
    that ran the test, and a variable naming a broad directory would take a candidate's own files for the cache.
    ``line`` is one log's :func:`terminal_error`: a refusal the process logged and survived is not what ended it.
    """
    for found in reversed(list(_PERMISSION_DENIED.finditer(line))):
        path = found.group("path")
        if "huggingface" in path.lower() or _HUB_CACHE_ENTRY.search(path) or _is_datasets_lock(path):
            return one_line(path)
    return None


def _is_datasets_lock(path: str) -> bool:
    """Whether ``path`` is a lock ``datasets`` takes for a dataset it prepares, whatever ``HF_DATASETS_CACHE`` calls the
    cache: the one in the cache directory, named after the dataset's directory below it with every ``/`` turned into ``_``
    (``<cache>/_<cache with _>_openai___gsm8k_main_0.0.0_<hash>.lock``), or one beside that directory
    (``<cache>/openai___gsm8k/main/0.0.0/<hash>_builder.lock``, ``..._info.lock``)."""
    directory, _, name = path.rpartition("/")
    root_lock = bool(directory) and name.endswith(".lock") and name.startswith(directory.replace("/", "_") + "_")
    return root_lock or bool(_DATASETS_BUILD_LOCK.search(path))


# --- the logs a failed round left -----------------------------------------------------------------------------------

#: How much of the end of a log is read.
LOG_TAIL_CHARS = 64 * 1024
#: How far back a log is searched for the refusal of an evaluation request, in blocks that overlap by a line's length.
_MIB = 1 << 20
REFUSAL_SCAN_CHARS = 16 * _MIB
_REFUSAL_BLOCK_CHARS = _MIB
_REFUSAL_BLOCK_OVERLAP_CHARS = 4096
_UTF8 = "utf-8"


def log_tail(path: str | None) -> str:
    """The last ``LOG_TAIL_CHARS`` of the log at ``path``; ``""`` for none or one that cannot be read."""
    if not path:
        return ""
    try:
        with open(path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            handle.seek(max(0, handle.tell() - LOG_TAIL_CHARS))
            return handle.read().decode(_UTF8, errors="replace")
    except OSError:
        return ""


def last_refusal(path: Path) -> str:
    """The last refusal of an evaluation request the log at ``path`` holds wherever it is in the log, else ``""``.

    The evaluation client prints a refusal when it happens and, once its retries are spent, one traceback for each
    request that gave up, thousands of them: the tail of the log is those tracebacks and the refusal sits far above.
    """
    try:
        with open(path, "rb") as handle:
            end = handle.seek(0, os.SEEK_END)
            floor = max(0, end - REFUSAL_SCAN_CHARS)
            while end > floor:
                start = max(floor, end - _REFUSAL_BLOCK_CHARS)
                handle.seek(start)
                block = handle.read(end - start).decode(_UTF8, errors="replace")
                # The block starts mid-line unless it starts the file; the overlap of the next block holds that line whole.
                found = bad_request(block if start == 0 else block.partition("\n")[2])
                if found:
                    return found
                end = start + _REFUSAL_BLOCK_OVERLAP_CHARS if start > floor else floor
    except OSError:
        return ""
    return ""


def failure_logs(failing: Iterable[VariantResult]) -> list[str]:
    """The tails of the server log and of the client's and the evaluation's stderr of every result with a failed round.

    The launcher's pipe seldom holds the cause: the server prints a refused flag or a crash into ``server.log``, and the
    client or the evaluation prints a refused request into its own stderr in the round's run_dir.
    """
    logs: list[str] = []
    for result in failing:
        if result.server_log_path:
            logs.append(log_tail(result.server_log_path))
        if result.workspace:
            layout = RunLayout(Path(result.workspace))
            stderr_logs = [layout.client_stderr, layout.eval_stderr]
            logs.extend(log_tail(str(path)) for path in stderr_logs)
            logs.extend(last_refusal(path) for path in stderr_logs)
    return logs


def client_logs(failing: Iterable[VariantResult]) -> list[str]:
    """The tails of the AgentX replay client's own log in the run_dir of every result with a failed round.

    The round's report names only the client's exit code; what the client was refused is in this log alone.
    """
    return [
        log_tail(str(RunLayout(Path(result.workspace)).agentx_client_log)) for result in failing if result.workspace
    ]
