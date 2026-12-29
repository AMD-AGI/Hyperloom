# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a server's log says aiter built while it ran: the hit counter and the compile time of a test.

aiter prints ``start build <path>`` and ``finish build <path>, cost <seconds>s`` for every module or library it compiles
and nothing for one it finds already built, so a test that found its modules in the cache has no build lines. Ranks of
one server build the same module at the same time (one compiles, the others wait for its lock), so the compile time is
the longest cost seen for each module, summed over modules; the count is of distinct modules.

SGLang's monokernel plugin builds its FlyDSL launches before the server is ready and says how long that took, warm or cold
(``monokernel <name> on <arch>: widths <widths> built in <seconds> s``): those seconds join the compile time, the longest
for each monokernel, so a test that found its launches in FlyDSL's cache shows it. They are no module aiter built and
leave the count alone.

The compile time is not a phase of the test: aiter builds while the server captures its graphs, so a phase would count
those seconds twice.
"""

from __future__ import annotations

import posixpath
import re
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO

from inference_suite.contracts.layout import SERVER_LOG

__all__ = ["COMPILED_REGISTRY_MARKER", "BuildLog", "scan_builds", "server_logs"]

_MAX_LOG_BYTES = 256 * 1024**2
#: The longest line read; no build line comes near it, so a longer one is skipped whole, read in pieces of this size.
_MAX_LINE_BYTES = 1024**2
_MAX_LOGS = 64
_NAME = r"(?:\[([A-Za-z0-9_.-]+)\]|(\S+?))"
_START = re.compile(rf"start build {_NAME}(?:\s|$)")
_FINISH = re.compile(rf"finish build {_NAME},? cost:? (\d+(?:\.\d+)?)s")
#: aiter reports a failed build as one log record that opens and closes with its tag: ``failed jit build [<name>]`` and a
#: run of down arrows, the traceback with the compiler's output, then the tag again with up arrows.
_FAILED_OPEN = re.compile(r"failed jit build \[([A-Za-z0-9_.-]+)\]\u2193")
_FAILED_CLOSE = re.compile(r"failed jit build \[([A-Za-z0-9_.-]+)\]\u2191")
_MONOKERNEL = re.compile(r"monokernel (\S+) on \S+: widths .* built in (\d+(?:\.\d+)?) s\b")
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_UNPRINTABLE = re.compile(r"[^\x20-\x7e]")
#: A clang diagnostic (``file:line:column: error: message``) and, for a failed code generator, the exception it ends with.
_DIAGNOSTIC = re.compile(r"(?P<file>\S+\.\w+):(?P<line>\d+)(?::\d+)?: (?:fatal )?error: (?P<message>.+)")
#: aiter's error for a kernel a tuned table names and the module it loaded lacks: ``<op> kernel '<name>' is not present
#: in the compiled registry`` (``csrc/ck_gemm_*/gemm_*.cu``), raised from the module ``module_<op>``.
COMPILED_REGISTRY_MARKER = "is not present in the compiled registry"
_REGISTRY_MISS = re.compile(r"\b(\w+) kernel '([^']+)' " + re.escape(COMPILED_REGISTRY_MARKER))
_MODULE_PREFIX = "module_"
_EXCEPTION = re.compile(r"^\s*(?:[\w.]+\.)?\w*(?:Error|Exception)\b: .+")
_MAX_DIAGNOSTICS = 3
_MAX_RECORD_LINES = 5000
_MAX_EXCERPT_LINE = 240


@dataclass(frozen=True)
class BuildLog:
    """The modules aiter built in a test, and the seconds each took, as the longest the log says."""

    seconds: dict[str, float]
    started: frozenset[str]
    #: The modules whose build failed, each with what the compiler said: ``file:line: message`` of its first errors.
    failed: Mapping[str, str] = field(default_factory=dict)
    #: The modules a tuned table asked for a kernel they lack, each with the first such kernel the log names.
    missing_kernels: Mapping[str, str] = field(default_factory=dict)
    #: The seconds the monokernel plugin took to build each monokernel's FlyDSL launches, as the longest the log says.
    monokernels: Mapping[str, float] = field(default_factory=dict)

    @property
    def builds_seen(self) -> int:
        return len(self.started | set(self.seconds))

    @property
    def compile_seconds(self) -> float:
        return sum(self.seconds.values()) + sum(self.monokernels.values())


def server_logs(root: Path) -> list[Path]:
    """The server logs below ``root`` (one per run of each round), in a stable order and no more than a test can have."""
    found = sorted(path for path in Path(root).rglob(SERVER_LOG) if path.is_file() and not path.is_symlink())
    return found[:_MAX_LOGS]


def scan_builds(logs: Iterable[Path]) -> BuildLog:
    """Read the build lines of ``logs``, line by line, each log up to 256 MiB."""
    found = _Found()
    for log in logs:
        try:
            with open(log, "rb") as handle:
                _scan(handle, found)
        except OSError:
            continue
    return BuildLog(found.seconds, frozenset(found.started), found.failed, found.missing, found.monokernels)


@dataclass
class _Found:
    """What the logs read so far said, by the fields of :class:`BuildLog`."""

    seconds: dict[str, float] = field(default_factory=dict)
    started: set[str] = field(default_factory=set)
    failed: dict[str, str] = field(default_factory=dict)
    missing: dict[str, str] = field(default_factory=dict)
    monokernels: dict[str, float] = field(default_factory=dict)


def _scan(handle: BinaryIO, found: _Found) -> None:
    """Read the lines of ``handle``. A failed-build record still open where the reading stops (the log was cut inside
    it) names its module with what it said so far: its opening tag already says the build failed."""
    record: _FailedBuild | None = None
    for line in _lines(handle):
        if record is not None:
            if record.take(line):
                found.failed.setdefault(record.module, record.excerpt())
                record = None
            continue
        if COMPILED_REGISTRY_MARKER in line:
            for op, kernel in _REGISTRY_MISS.findall(line):
                found.missing.setdefault(f"{_MODULE_PREFIX}{op}", kernel)
        built = _MONOKERNEL.search(line) if "monokernel" in line else None
        if built:
            name = built.group(1)
            found.monokernels[name] = max(found.monokernels.get(name, 0.0), float(built.group(2)))
        if "build" not in line:
            continue
        opened = _FAILED_OPEN.search(_ANSI.sub("", line))
        if opened:
            record = _FailedBuild(opened.group(1))
            continue
        begun = _START.search(line)
        if begun:
            found.started.add(_module(begun))
        done = _FINISH.search(line)
        if done:
            name = _module(done)
            found.seconds[name] = max(found.seconds.get(name, 0.0), float(done.group(3)))
    if record is not None:
        found.failed.setdefault(record.module, record.excerpt())


def _lines(handle: BinaryIO) -> Iterator[str]:
    """The lines of ``handle`` up to the budget, which bounds what is read whether or not the log breaks its lines.

    A line longer than :data:`_MAX_LINE_BYTES`, or cut by the budget, is skipped whole: matched piece by piece, a build
    line cut at a piece boundary would name a module by half its name, or lose its record.
    """
    budget = _MAX_LOG_BYTES
    skipping = False
    while budget > 0:
        size = min(budget, _MAX_LINE_BYTES)
        raw = handle.readline(size)
        if not raw:
            return
        budget -= len(raw)
        ended = raw.endswith(b"\n")
        if skipping or (len(raw) == size and not ended):
            skipping = not ended
            continue
        yield raw.decode("utf-8", errors="replace")


class _FailedBuild:
    """One failed-build record being read: what the compiler said, until the record closes."""

    def __init__(self, module: str) -> None:
        self.module = module
        self._said: list[str] = []
        self._lines = 0

    def take(self, raw: str) -> bool:
        """Read a line of the record; ``True`` once the record is over (its closing tag, or more lines than a build says)."""
        line = _ANSI.sub("", raw)
        self._lines += 1
        found = _DIAGNOSTIC.search(line)
        if found and len(self._said) < _MAX_DIAGNOSTICS:
            self._said.append(f"{_short(found['file'])}:{found['line']}: {found['message']}")
        elif _EXCEPTION.match(line) and len(self._said) < _MAX_DIAGNOSTICS:
            self._said.append(line.strip())
        closed = _FAILED_CLOSE.search(line)
        return bool(closed and closed.group(1) == self.module) or self._lines >= _MAX_RECORD_LINES

    def excerpt(self) -> str:
        said = "; ".join(_UNPRINTABLE.sub(" ", text)[:_MAX_EXCERPT_LINE] for text in self._said)
        return said or "the build failed and the log holds no compiler message"


def _short(path: str) -> str:
    """The last two components of a file the compiler named: its directory is the sandbox's, the rest says which file."""
    return posixpath.join(*Path(path).parts[-2:])


def _module(match: re.Match[str]) -> str:
    """The module's name: the bracketed ``md_name`` aiter's builder prints, or the last directory of a cpp_itfs path."""
    return match.group(1) or Path(match.group(2)).name
