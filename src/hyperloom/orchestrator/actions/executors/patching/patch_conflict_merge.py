# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Merge a patch whose context an already-kept patch has moved, in scratch: the tree is read and never written.

Controller lanes run in parallel from one pinned base commit, so two lanes that
touch the same file each ship a diff written against that same base.
Integration applies them one at a time and commits every KEEP, which leaves the
second lane's diff stale by the time its turn comes: ``git apply`` refuses it
and a measured speedup is dropped.

Observed in the Kimi-K3 session of 2026-09-13, where ``flydsl_moe_stage2``
(1.1727x micro) was lost because ``flydsl_moe_stage1`` landed first
(``error: patch failed: aiter/ops/flydsl/moe_kernels.py:14``). The two patches
touched disjoint functions and defined disjoint module-level symbols; they
collided only because each inserted its own sweep helpers at the same anchor.

A stale diff is merged file by file. The base of a file is the blob the diff's
``index`` line names, read from the repository; theirs is the diff applied to
the bases; ours is the file as it stands. ``git merge-file`` settles pure line
drift. What it leaves conflicted is resolved in two escalating steps: keeping
both sides of every conflict region whose merge base is empty, which is what
two independent insertions at one anchor look like; and a resolver for the
regions where the lanes genuinely edited the same lines. Anything those two
steps reconstruct must still contain every line either side added, or the merge
is refused. A file whose blob the repository lacks has the file as it stands
for a base, so the diff has to apply to it as written.

The outcome is a change with both images of each file in scratch, for the
caller to place, or a refusal. Nothing here decides a KEEP. The E2E gate
downstream still measures and still reverts, so a bad merge costs what a
dropped patch already costs -- the patch does not land -- and can never produce
an unmeasured KEEP.
"""

from __future__ import annotations

import ast
import logging
import re
import shutil
import stat
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from hyperloom_common.git_safety import scratch_git
from hyperloom_common.patch_apply import (
    STRIP_LEVELS,
    Change,
    ChangedFile,
    Refusal,
    Refused,
    compute_change,
    stage_named_files,
)
from hyperloom_common.unified_diff import base_blobs, parse_unified_diff, strip_path_components

log = logging.getLogger(__name__)

STRATEGY_STRICT = "strict"
STRATEGY_THREE_WAY = "three_way"
STRATEGY_UNION = "union_disjoint"
STRATEGY_LLM = "llm"

_LLM_TIMEOUT_S = 120.0
_LLM_CONNECT_TIMEOUT_S = 15.0
_LLM_MAX_TOKENS = 8000
#: Lines of unconflicted source shown either side of a region, for context.
_CONTEXT_LINES = 40

_OURS, _BASE, _THEIRS = "ours", "base", "theirs"

_MARKER_RE = re.compile(r"^(<<<<<<< |\|\|\|\|\|\|\||=======$|>>>>>>> )", re.MULTILINE)
_CONFLICT_RE = re.compile(
    r"^<<<<<<< [^\n]*\n(?P<ours>.*?)^\|\|\|\|\|\|\|[^\n]*\n(?P<base>.*?)^=======\n(?P<theirs>.*?)^>>>>>>> [^\n]*\n",
    re.DOTALL | re.MULTILINE,
)

_RESOLVER_SYSTEM = """You resolve one conflicted region of a git merge between two independently measured GPU kernel optimizations.

Both sides were benchmarked and both must survive. This is a union of two optimizations, never a choice between them.

The region is given with three sections: `ours`, the merge `base` both sides started from, and `theirs`. The lines shown either side of it are context; they are not yours to change.

Rules:
1. Reply with the lines that replace the region, and nothing else: no prose, no code fences, no conflict markers.
2. Keep every behavioral change from both sides. Where the sides insert independent definitions at the same anchor, keep both; where they rewrote one line, compose their effects instead of choosing a winner.
3. Reproduce each side's added lines verbatim wherever composing them allows it. A resolution that paraphrases a benchmarked line away is discarded unread.
4. Never leave two definitions of one name. If both sides define a helper identically, keep one copy; if they define it differently, reconcile them into a single definition that satisfies both call sites.
5. Indent as the region does. The reply is spliced in exactly where the markers are."""


def _note(steps: Sequence[str]) -> str:
    return " (" + "; ".join(steps) + ")" if steps else ""


@dataclass(frozen=True)
class Merged:
    """A patch merged onto the tree: the change that lands it, each file with the image it has and the one it gets.

    ``strategy`` is the furthest step any file needed and ``steps`` what was done, for the round's record.
    """

    change: Change
    strategy: str
    steps: tuple[str, ...] = ()

    def note(self) -> str:
        """The steps taken, as a suffix for the integration result's reason."""
        return _note(self.steps)


@dataclass(frozen=True)
class MergeRefused:
    """A patch that could not be reconciled with the tree: why, after which steps."""

    error: str
    steps: tuple[str, ...] = ()

    def note(self) -> str:
        """The steps taken and the refusal they ended in, as a suffix for the strict apply's error."""
        return _note((*self.steps, self.error))


@dataclass(frozen=True)
class MergeLabels:
    """How the resolver is told what the two sides of a merge are.

    Attributes:
        ours_label: The optimization already landed.
        theirs_label: The optimization being landed now.
        intent: What the incoming patch optimizes.
    """

    ours_label: str
    theirs_label: str
    intent: str


@dataclass(frozen=True)
class ConflictQuery:
    """One conflicted region, its surrounding source and the merge it belongs to."""

    relative_path: str
    region: str
    context_before: str
    context_after: str
    labels: MergeLabels


class ConflictResolver(Protocol):
    """Resolves one conflicted region."""

    async def __call__(self, query: ConflictQuery) -> str | None:
        """Return the lines that replace ``query.region``, or ``None`` to decline."""


@dataclass(frozen=True)
class LandingContext:
    """What a patch is landed alongside, named for the resolver and held to by the merge.

    Attributes:
        operator_id: The incoming operator.
        landed_operator_ids: Operators already committed.
        landed_patches: Their diffs. Every line they added must survive a merge.
        intent: What the incoming patch optimizes.
        resolver: Resolves a region both sides rewrote; without one such a region refuses the merge.
    """

    operator_id: str = ""
    landed_operator_ids: Sequence[str] = ()
    landed_patches: Sequence[Path] = ()
    intent: str = ""
    resolver: ConflictResolver | None = None


#: Reads the blob an ``index`` line names, by its full or abbreviated id; ``None`` when the repository has no such blob.
BaseReader = Callable[[str], bytes | None]


@dataclass(frozen=True)
class _MergedFile:
    """One file both the tree and the patch hold: the copy of it as it stands, and its merge in scratch."""

    path: str
    standing: Path
    merged: Path


def _first_line(text: str) -> str:
    for line in (text or "").splitlines():
        if line.strip():
            return line.strip()
    return ""


def _added_lines(patch_text: str) -> set[str]:
    """The distinctive lines a diff adds, whitespace-normalized.

    Blank and near-blank additions carry no identity, so they cannot witness
    that a side survived a merge.
    """
    bodies = (" ".join(line.split()) for change in parse_unified_diff(patch_text) for line in change.added)
    return {body for body in bodies if len(body) >= 4}


def _lines(files: Sequence[Path]) -> set[str]:
    """Every non-blank line of ``files``, whitespace-normalized."""
    return {
        " ".join(line.split())
        for file in files
        for line in file.read_text(encoding="utf-8", errors="replace").splitlines()
        if line.strip()
    }


def _dropped_additions(
    text: str, landed_patches: Sequence[Path], held: Sequence[Path], carried: Sequence[Path]
) -> list[str]:
    """Lines either side added that the files ``carried`` after the merge lack: the first side that lost any, sorted.

    The incoming side is every line ``text`` adds; the landed side is what a landed patch added and the files
    ``held`` before the merge. Set-based on purpose: two lanes that inserted byte-identical boilerplate are correctly
    merged by keeping one copy, and that copy witnesses both sides.
    """
    after, before = _lines(carried), _lines(held)
    lost = sorted(_added_lines(text) - after)
    for landed in landed_patches:
        if lost:
            break
        added = _added_lines(landed.read_text(encoding="utf-8", errors="replace"))
        lost = sorted((added & before) - after)
    return lost


def _module_level_names(text: str) -> list[str]:
    """Names a Python source binds at module level, duplicates included."""
    names: list[str] = []
    for node in ast.parse(text).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.append(node.name)
        elif isinstance(node, ast.Assign):
            names.extend(target.id for target in node.targets if isinstance(target, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.append(node.target.id)
    return names


def _tally(names: Sequence[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for name in names:
        counts[name] = counts.get(name, 0) + 1
    return counts


def _union_disjoint(text: str) -> tuple[str, int, int]:
    """Keep both sides of every conflict region whose merge base is empty.

    Returns the rewritten text, the count of regions unioned and the count left
    for the resolver. A non-empty base means both lanes changed the same lines,
    which is not a mechanical call.
    """
    unioned = 0
    overlapping = 0

    def replace(match: re.Match[str]) -> str:
        nonlocal unioned, overlapping
        if match.group(_BASE).strip():
            overlapping += 1
            return match.group(0)
        unioned += 1
        ours, theirs = match.group(_OURS), match.group(_THEIRS)
        separator = "" if ours.endswith("\n\n") or not theirs.strip() else "\n"
        return f"{ours}{separator}{theirs}"

    return _CONFLICT_RE.sub(replace, text), unioned, overlapping


def _reject_reason(relative: str, resolved: str, standing: str) -> str:
    """Why this resolution is not a merge of the file that read ``standing``, or ``""`` if it is one."""
    if _MARKER_RE.search(resolved):
        return f"{relative}: conflict markers survived"
    if not resolved.strip():
        return f"{relative}: resolution is empty"
    if not relative.endswith(".py"):
        return ""
    try:
        merged_names = _module_level_names(resolved)
    except SyntaxError as error:
        return f"{relative}: merged source does not parse ({error.msg}, line {error.lineno})"
    try:
        before = _tally(_module_level_names(standing))
    except SyntaxError:
        before = {}
    shadowed = sorted(name for name, count in _tally(merged_names).items() if count > 1 and count > before.get(name, 0))
    return f"{relative}: merge redefines module-level {', '.join(shadowed)}" if shadowed else ""


def _resolver_backend() -> str:
    """The agent backend a resolver would call, or ``""`` when none can.

    A resolver is one completion request, not an agent session, so it follows
    the credentials through :func:`preferred_agent_backend` whichever agent CLI
    the roles run on, the DeepSeek Harness included. An OpenAI-only box has to
    reach Codex here, or every overlapping-region lane on that box falls back to
    the dropped patch this module exists to stop.
    """
    from hyperloom_common.llm.llm_config import (
        AGENT_BACKEND_CODEX,
        anthropic_transport_ready,
        openai_agent_credentialed,
        preferred_agent_backend,
    )

    backend = preferred_agent_backend()
    if backend == AGENT_BACKEND_CODEX:
        return backend if openai_agent_credentialed() else ""
    return backend if anthropic_transport_ready() else ""


def _blank_trimmed(lines: list[str]) -> list[str]:
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return lines


def _strip_code_fence(text: str) -> str | None:
    """Unwrap a fenced reply, for a model that ignores the no-fences rule.

    Only blank lines are trimmed. The reply is spliced in where the markers
    were, so the indentation of its first line of source is part of the answer.
    """
    lines = _blank_trimmed((text or "").splitlines())
    if lines and lines[0].lstrip().startswith("```"):
        closing = next(
            (index for index in range(len(lines) - 1, 0, -1) if lines[index].lstrip().startswith("```")),
            len(lines),
        )
        lines = _blank_trimmed(lines[1:closing])
    return "\n".join(lines) + "\n" if lines else None


def _resolver_prompt(query: ConflictQuery) -> str:
    """The one region, its two labels and its surrounding source."""
    return (
        f"File: {query.relative_path}\n"
        f"`ours` is the optimization already landed: {query.labels.ours_label}\n"
        f"`theirs` is the optimization being landed now: {query.labels.theirs_label}\n"
        f"{query.labels.intent}\n\n"
        f"Lines before the region:\n```\n{query.context_before}\n```\n\n"
        f"Conflicted region:\n```\n{query.region}```\n\n"
        f"Lines after the region:\n```\n{query.context_after}\n```"
    )


def deployment_resolver() -> ConflictResolver | None:
    """A resolver on whichever backend this deployment runs, or ``None``."""
    from hyperloom_common.llm.llm_config import AGENT_BACKEND_CLAUDE, AGENT_BACKEND_CODEX

    backend = _resolver_backend()
    if backend == AGENT_BACKEND_CODEX:
        return _codex_resolver()
    if backend == AGENT_BACKEND_CLAUDE:
        return _anthropic_resolver()
    return None


def _anthropic_resolver() -> ConflictResolver:
    async def resolve(query: ConflictQuery) -> str | None:
        from hyperloom_common.llm.llm_config import (
            AnthropicCompletionRequest,
            aanthropic_completion,
            build_http_timeout,
            resolve_forge_llm_model,
        )

        prompt = _resolver_prompt(query)
        result = await aanthropic_completion(
            request=AnthropicCompletionRequest(
                model=resolve_forge_llm_model("claude"),
                messages=[{"role": "user", "content": prompt}],
                max_tokens=_LLM_MAX_TOKENS,
                system=_RESOLVER_SYSTEM,
                timeout=build_http_timeout(connect=_LLM_CONNECT_TIMEOUT_S, read=_LLM_TIMEOUT_S),
                timeout_s=_LLM_TIMEOUT_S,
            ),
            component="forge",
            operation="patch_conflict_merge",
        )
        return _strip_code_fence(result.text or "")

    return resolve


def _codex_resolver() -> ConflictResolver:
    async def resolve(query: ConflictQuery) -> str | None:
        from hyperloom_common.llm.llm_config import (
            achat_completion,
            apply_reasoning_effort,
            build_http_timeout,
            get_async_openai_client,
            resolve_forge_llm_model,
        )
        from hyperloom.orchestrator.roles.base import build_chat_messages

        prompt = _resolver_prompt(query)
        params: dict[str, object] = {
            "model": resolve_forge_llm_model("codex"),
            "messages": build_chat_messages(_RESOLVER_SYSTEM, prompt),
            "max_completion_tokens": _LLM_MAX_TOKENS,
        }
        apply_reasoning_effort(params)
        client = get_async_openai_client(
            timeout=build_http_timeout(connect=_LLM_CONNECT_TIMEOUT_S, read=_LLM_TIMEOUT_S),
        )
        result = await achat_completion(client, component="forge", operation="patch_conflict_merge", **params)
        return _strip_code_fence(result.text or "")

    return resolve


def _indent_of(line: str) -> str:
    return line[: len(line) - len(line.lstrip())]


def _restored_first_indent(region: str, reply: str) -> str:
    """Give the reply's first line the indent the region's first line had.

    A model reproduces the rest of a region at the file's own indentation but
    starts line one at the column the ``<<<<<<<`` it replaces began at. Only
    that line is touched, and only to lengthen an indent the region's own first
    line already starts with, so a correctly indented reply is returned as-is.
    """
    body = [line for line in region.splitlines() if line.strip() and not _MARKER_RE.match(line)]
    wanted = _indent_of(body[0]) if body else ""
    if not wanted or not reply.strip():
        return reply
    present = _indent_of(reply.splitlines()[0])
    return wanted[len(present) :] + reply if wanted.startswith(present) else reply


async def _resolve_regions(
    text: str,
    *,
    relative: str,
    resolver: ConflictResolver,
    labels: MergeLabels,
) -> tuple[str, str]:
    """Splice a resolution into every conflict region. Returns (text, error).

    One call per region, carrying the surrounding source as context. Sending
    the whole file instead would ask the model to reproduce thousands of
    unconflicted lines to decide a handful, which no generation budget covers
    and which puts every one of those lines at risk of being rewritten.
    """
    pieces: list[str] = []
    cursor = 0
    for match in _CONFLICT_RE.finditer(text):
        proposed = await resolver(
            ConflictQuery(
                relative_path=relative,
                region=match.group(0),
                context_before="\n".join(text[: match.start()].splitlines()[-_CONTEXT_LINES:]),
                context_after="\n".join(text[match.end() :].splitlines()[:_CONTEXT_LINES]),
                labels=labels,
            )
        )
        if not proposed:
            return "", f"{relative}: resolver returned nothing"
        spliced = _restored_first_indent(match.group(0), proposed)
        pieces.append(text[cursor : match.start()])
        pieces.append(spliced if spliced.endswith("\n") else spliced + "\n")
        cursor = match.end()
    pieces.append(text[cursor:])
    return "".join(pieces), ""


async def _resolve_conflicts(
    conflicted: Sequence[_MergedFile],
    *,
    resolver: ConflictResolver | None,
    labels: MergeLabels,
    steps: list[str],
) -> tuple[str, str]:
    """Rewrite every conflicted file in scratch as its resolution. Returns (strategy, error)."""
    strategy = STRATEGY_UNION
    for file in conflicted:
        relative = file.path
        marked = file.merged.read_text(encoding="utf-8", errors="replace")
        standing = file.standing.read_text(encoding="utf-8", errors="replace")
        resolved, unioned, overlapping = _union_disjoint(marked)
        if unioned:
            steps.append(f"{relative}: kept both sides of {unioned} disjoint insertion(s)")
        unresolved = bool(overlapping) or bool(_MARKER_RE.search(resolved))
        # A union that leaves one name defined twice -- both lanes shipped their
        # own copy of a helper -- is not a merge either, and it is exactly what
        # the resolver's fourth rule exists to reconcile. Hand it the marked
        # file rather than ending the ladder on a rejection.
        rejection = "" if unresolved else _reject_reason(relative, resolved, standing)
        if unresolved or rejection:
            if resolver is None:
                return strategy, rejection or f"{relative}: {overlapping} overlapping region(s), no resolver available"
            if rejection:
                steps.append(f"{relative}: union rejected ({rejection}), asking the resolver")
            try:
                resolved, error = await _resolve_regions(
                    marked if rejection else resolved,
                    relative=relative,
                    resolver=resolver,
                    labels=labels,
                )
            # The resolver is an injected callable reaching a network and an
            # optional SDK; its failures share no base class, and one of them
            # costs this patch its merge and nothing else.
            except Exception as failure:  # isolation boundary: one lane patch's conflict resolution
                log.warning("conflict resolver failed for %s: %s", relative, failure, exc_info=True)
                return strategy, f"{relative}: resolver call failed ({failure!r})"
            if error:
                return strategy, error
            strategy = STRATEGY_LLM
            rejection = _reject_reason(relative, resolved, standing)

        if rejection:
            return strategy, rejection
        file.merged.write_text(resolved, encoding="utf-8")
    return strategy, ""


@dataclass(frozen=True)
class _Sides:
    """A patch laid out for merging: the files it names as they stand, and what it changes in their bases."""

    ours: Path
    theirs: Change


def _sides(tree: Path, text: str, scratch: Path, read_base: BaseReader) -> _Sides | MergeRefused:
    """Stage the files the patch names as they stand, their bases, and the patch applied to the bases.

    The patch is read at the first strip level at which the tree holds every file it names a blob for.
    """
    try:
        blobs = base_blobs(text)
    except ValueError as unreadable:
        return MergeRefused(f"unreadable patch: {unreadable}")
    if not blobs:
        return MergeRefused("no merge base: the patch names no blob for a file it rewrites")
    for level in STRIP_LEVELS:
        ours = scratch / f"p{level}"
        refused = stage_named_files(tree, text, level, ours)
        if refused is None and all((ours / strip_path_components(path, level)).is_file() for path in blobs):
            break
        if refused is not None and refused.reason is not Refusal.DOES_NOT_APPLY:
            return MergeRefused(f"{refused.reason.value}: {refused.detail}")
    else:
        return MergeRefused("no strip level at which the tree holds every file the patch rewrites")

    base = scratch / _BASE
    shutil.copytree(ours, base)
    held = 0
    for path, blob in blobs.items():
        content = read_base(blob)
        if content is not None:
            (base / strip_path_components(path, level)).write_bytes(content)
            held += 1
    if not held:
        return MergeRefused("no merge base: the repository holds none of the blobs the patch names")
    theirs = compute_change(base, text, scratch / _THEIRS)
    if isinstance(theirs, Refused):
        return MergeRefused(f"the patch does not apply to its base: {_first_line(theirs.detail)}")
    if theirs.level != level:
        return MergeRefused(
            f"the patch applies to its base at -p{theirs.level}, and names the tree's files at -p{level}"
        )
    return _Sides(ours, theirs)


class _NotMergeable(Exception):
    """A file both sides changed that git cannot merge; the message says why."""


def _same_file(one: Path, other: Path) -> bool:
    executable = [bool(path.stat().st_mode & stat.S_IXUSR) for path in (one, other)]
    return executable[0] == executable[1] and one.read_bytes() == other.read_bytes()


def _merge_file(file: _MergedFile, base: Path, theirs: Path) -> int:
    """Leave at ``file.merged`` the merge of the standing file with what the patch made of ``base``, with the
    permissions the patch gives it. Returns the number of regions left conflicted, each marked with its base.

    Raises:
        _NotMergeable: Git does not merge such a file, a binary one for example; the message is what it said.
    """
    file.merged.parent.mkdir(parents=True, exist_ok=True)
    if base.read_bytes() == file.standing.read_bytes():
        shutil.copyfile(theirs, file.merged)
        conflicts = 0
    else:
        shutil.copyfile(file.standing, file.merged)
        # Git rewrites the first file in place, byte for byte: output read through a pipe is decoded as text.
        labels = ("-L", _OURS, "-L", _BASE, "-L", _THEIRS)
        done = scratch_git(
            file.merged.parent, "merge-file", "--diff3", *labels, file.merged.name, str(base), str(theirs)
        )
        conflicts = done.returncode
        if not 0 <= conflicts < 128:
            raise _NotMergeable(f"{file.path}: {_first_line(done.stderr) or 'git merge-file failed'}")
    file.merged.chmod(stat.S_IMODE(theirs.stat().st_mode))
    return conflicts


@dataclass(frozen=True)
class _Merges:
    """The files of a patch merged one by one: those it creates or removes whole, those it rewrites merged with
    the file as it stands, and which of these git left conflicted."""

    whole: tuple[ChangedFile, ...]
    merged: tuple[_MergedFile, ...]
    conflicted: tuple[_MergedFile, ...]


def _merge_files(sides: _Sides, into: Path) -> _Merges | MergeRefused:
    whole: list[ChangedFile] = []
    merged: list[_MergedFile] = []
    conflicted: list[_MergedFile] = []
    for changed in sides.theirs.files:
        standing = sides.ours / changed.path
        if changed.pre is None or changed.post is None:
            whole.append(ChangedFile(changed.path, standing if changed.post is None else None, changed.post))
            continue
        file = _MergedFile(changed.path, standing, into / changed.path)
        try:
            if _merge_file(file, changed.pre, changed.post):
                conflicted.append(file)
        except _NotMergeable as why:
            return MergeRefused(str(why))
        merged.append(file)
    return _Merges(tuple(whole), tuple(merged), tuple(conflicted))


async def merge_onto(
    tree: Path,
    text: str,
    scratch: Path,
    *,
    read_base: BaseReader,
    context: LandingContext = LandingContext(),
) -> Merged | MergeRefused:
    """Merge the patch ``text``, which no longer applies to ``tree`` as written, onto the files as they stand.

    Args:
        tree: The tree the patch is for, carrying every KEEP so far. It is read, never written.
        text: The diff, written against the base its ``index`` lines name; decoded as for
            :func:`hyperloom_common.patch_apply.compute_change`.
        scratch: A directory of this call's own, empty or not there yet. The images of the change stay in it.
        read_base: Reads a blob from the repository that tracks ``tree``.
        context: The incoming operator, what already landed beside it, and who resolves a region both rewrote.

    Returns:
        The change that lands the patch, or why there is none.

    Raises:
        GitUnavailable: Git could not be started, or did not answer in time.
        OSError: The tree or a landed patch could not be read, or scratch written.
    """
    sides = _sides(tree, text, scratch, read_base)
    if isinstance(sides, MergeRefused):
        return sides
    merges = _merge_files(sides, scratch / "merged")
    if isinstance(merges, MergeRefused):
        return merges

    steps: list[str] = []
    strategy = STRATEGY_THREE_WAY
    if not merges.conflicted:
        # Not put through the added-line check below: git merged the hunks
        # itself, and it cannot drop a side without marking a conflict. That
        # check exists for the two steps that reconstruct a file instead.
        steps.append("three-way merge absorbed the drift")
    else:
        steps.append(f"three-way left conflicts in {', '.join(file.path for file in merges.conflicted)}")
        strategy, error = await _resolve_conflicts(
            merges.conflicted,
            resolver=context.resolver,
            labels=MergeLabels(
                ours_label=", ".join(context.landed_operator_ids) or "previously kept patches",
                theirs_label=context.operator_id or "the incoming patch",
                intent=context.intent,
            ),
            steps=steps,
        )
        if error:
            return MergeRefused(error, tuple(steps))
        held = [file.standing for file in merges.merged]
        carried = [file.merged for file in merges.merged] + [file.post for file in merges.whole if file.post]
        lost = _dropped_additions(text, context.landed_patches, held, carried)
        if lost:
            return MergeRefused(f"merge dropped {len(lost)} added line(s), first: {lost[0][:80]}", tuple(steps))
        if strategy == STRATEGY_LLM:
            steps.append("resolver merged the overlapping region(s)")

    rewritten = [
        ChangedFile(file.path, file.standing, file.merged)
        for file in merges.merged
        if not _same_file(file.standing, file.merged)
    ]
    files = sorted([*merges.whole, *rewritten], key=lambda file: file.path)
    return Merged(Change(sides.theirs.level, tuple(files)), strategy, tuple(steps))


__all__ = [
    "STRATEGY_LLM",
    "STRATEGY_STRICT",
    "STRATEGY_THREE_WAY",
    "STRATEGY_UNION",
    "BaseReader",
    "ConflictQuery",
    "ConflictResolver",
    "LandingContext",
    "MergeLabels",
    "MergeRefused",
    "Merged",
    "deployment_resolver",
    "merge_onto",
]
