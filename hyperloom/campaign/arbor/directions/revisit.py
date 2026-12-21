# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The revisit phase: the NOT MEASURED iterations' changes, measured once more after the map has closed every direction,
while the time left still fits an iteration.

A NOT MEASURED iteration's change leaves the tree at once (arbor/execute/kept.py), noted in ``<session>/invalids.json``:
no GPU time goes to measuring it again while the map still has directions open. When every direction is closed:

1. **Arm** (``arm``, from the master's ``before_pass``). The oldest noted change not yet revisited, when the time left
   fits one more iteration (``time_fits``: the time budget less what is spent, against ``component.estimate``; under a
   host or a rolling job the master has already checked its own deadline). A PROBE's change, one that holds nothing,
   and one whose diff no longer applies to the kept tree (``git apply --check``) are closed with why and passed over.
   ``<session>/revisit.json`` names the change for the next iteration. The diff is the one the note kept in the
   session (``kept.PATCHES``), so it is there after the container that made the commit is gone; a note without one
   (an older session's) is read from its commit.
2. **Hold the round** (``hold``, from ``directions.advance``). An exhausted map with a revisit armed does not close its
   round: the iteration runs.
3. **Apply** (``apply``, in the iteration before the agent's turn). The change goes back into the workspace and the
   editable trees, uncommitted, and the agent's prompt starts with ``brief``: measure this change as it is.
4. **Close** (``close``, the driver after the pass). The entry's ``revisit`` records the iteration and its verdict. A
   revisit that is not measured either is not revisited again.

Each change is revisited at most once. With none left, or no time for one, the round ends as it did before.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

from arbor.execute import kept as _kept
from arbor.execute import trees as _trees
from arbor.execute.kept import INVALIDS
from arbor.execute.workspace import run_in

#: The decision booked for an entry whose revisit did not happen.
_NOT_REVISITED = "not revisited"

FILE = "revisit.json"
ATTEMPTS = 2  # passes that may start on one armed revisit before it is closed unmeasured


def _invalids(session_dir) -> list[dict]:
    try:
        doc = json.loads((Path(session_dir) / INVALIDS).read_text())
    except (OSError, ValueError):
        return []
    return [e for e in doc if isinstance(e, dict)] if isinstance(doc, list) else []


def _save_invalids(session_dir, doc: list[dict]) -> None:
    part = Path(session_dir) / f".{INVALIDS}.tmp"
    part.write_text(json.dumps(doc, indent=1) + "\n")
    part.replace(Path(session_dir) / INVALIDS)


def pending(session_dir) -> list[dict]:
    """The noted changes not yet revisited: the NOT MEASURED ones first, oldest first; then the reverted ones whose
    one reading settled nothing (``inconclusive``), the best first reading first."""
    waiting = [e for e in _invalids(session_dir) if e.get("revisit") is None]
    unmeasured = sorted((e for e in waiting if not e.get("inconclusive")), key=lambda e: e.get("iteration") or 0)
    unsettled = sorted(
        (e for e in waiting if e.get("inconclusive")),
        key=lambda e: (-float((e["inconclusive"] or {}).get("delta_pct") or 0.0), e.get("iteration") or 0),
    )
    return unmeasured + unsettled


def armed(session_dir, iteration: int | None = None) -> dict | None:
    """The armed revisit, or only the one armed for ``iteration``."""
    try:
        doc = json.loads((Path(session_dir) / FILE).read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(doc, dict) or (iteration is not None and doc.get("iteration") != iteration):
        return None
    return doc


def _write(session_dir, doc: dict) -> None:
    part = Path(session_dir) / f".{FILE}.tmp"
    part.write_text(json.dumps(doc, indent=1) + "\n")
    part.replace(Path(session_dir) / FILE)


def _close_entry(session_dir, of: int, outcome: dict, also: int | None = None) -> None:
    """Record ``outcome`` as the revisit of iteration ``of``; ``also``, a revisit's own iteration noted NOT MEASURED,
    is closed as not to be revisited."""
    doc = _invalids(session_dir)
    for e in doc:
        if e.get("iteration") == of:
            e["revisit"] = outcome
        elif also is not None and e.get("iteration") == also and e.get("revisit") is None:
            e["revisit"] = {"decision": _NOT_REVISITED, "reason": f"the revisit of iteration {of}, not measured"}
    _save_invalids(session_dir, doc)


def time_fits(state, time_budget_min: float | None, start_time: float, now: float | None = None) -> tuple[bool, str]:
    """Whether one more iteration fits the time budget: what is left against the next iteration's estimate."""
    from arbor import component

    if not time_budget_min:
        return True, "no time budget"
    now = time.time() if now is None else now
    est, basis = component.estimate(state.lessons, component.ITERATION_KIND)  # a revisit is an ordinary one
    left = time_budget_min * 60.0 - (now - start_time)
    line = f"{left / 60:.0f} min left, the next iteration est {est / 60:.0f} min ({basis})"
    return left >= est, line


@dataclass(frozen=True)
class Where:
    """Where a session's kept tree is, for whoever reads a change of it or applies one: the container, the
    campaign's config, and the session's folder."""

    container: str
    config: dict
    session_dir: object


def _patch(where: Where, entry: dict, repo: str, sha: str) -> bytes:
    """The change ``entry`` made in ``repo``: the patch its note kept in the session, else its commit's own
    (``kept.change_patch``; RuntimeError when the commit cannot be read). Bytes, never text: a decode turns a lone
    carriage return into a line break and stops at a byte that is not UTF-8, and ``git apply`` then refuses the patch
    as corrupt."""
    saved = (entry.get("patches") or {}).get(repo)
    if saved:
        try:
            return (Path(where.session_dir) / saved).read_bytes()
        except OSError:
            pass
    return _kept.change_patch(where.container, repo, sha, where.config)


def _patches(where: Where, entry: dict) -> list[tuple[str, bytes]]:
    """``[(repo, patch)]`` for the entry's commits that still change something: the workspace's and each tree's."""
    config = where.config
    out = []
    if entry.get("workspace"):
        out.append((config.get("workspace_root", ""), entry["workspace"]))
    known = set(_trees.paths(config))
    out += [(t, sha) for t, sha in (entry.get("trees") or {}).items() if t in known]
    return [(repo, p) for repo, sha in out if (p := _patch(where, entry, repo, sha)).strip()]


def _why(said: str, limit: int = 300) -> str:
    """What ``git apply`` said, its errors first: the lines after them only repeat the patch."""
    errors = [line for line in said.splitlines() if line.startswith(("error:", "fatal:"))]
    return ("\n".join(errors) if errors else said.strip())[:limit]


def _apply(container: str, repo: str, patch: bytes, check: bool) -> str | None:
    """None when ``patch`` applies to ``repo``'s working tree (and was applied unless ``check``), else why not."""
    r = run_in(
        container,
        ["git", "apply", "--whitespace=nowarn", *(["--check"] if check else []), "-"],
        workdir=repo,
        input=patch,
        capture_output=True,
    )
    if r.returncode == 0:
        return None
    return _why((r.stderr or r.stdout or b"").decode("utf-8", errors="replace")) or f"exit {r.returncode}"


def _map_exhausted(session_dir) -> bool:
    from arbor import directions

    doc, err = directions.load(session_dir)
    return (
        bool(doc)
        and not err
        and not directions.is_lane(doc)
        and doc.get("phase") == "active"
        and directions.exhausted(doc)
    )


def never_closes(session_dir) -> bool:
    """True when no map round of this session will close and bring the revisit: it has no map, its map is a lane (a
    host's or a master's share of one, which is handed back or ends the session), or it stopped mapping."""
    from arbor import directions

    doc, err = directions.load(session_dir)
    return not doc or bool(err) or directions.is_lane(doc) or doc.get("phase") == "unmapped"


def left(session_dir, limit: int = 20) -> list[dict]:
    """What the queue still holds, for whoever takes the session on (the exit record, a worker's report): each
    change's iteration and text, and why it waits (``not_measured``, or ``inconclusive``: one reading close
    under the bar)."""
    return [
        {
            "iteration": e.get("iteration"),
            "change": str(e.get("change") or "")[:200],
            "why": "inconclusive" if e.get("inconclusive") else "not_measured",
        }
        for e in pending(session_dir)[:limit]
    ]


def _again_or_closed(session_dir: Path, old: dict, iteration: int, state) -> dict | None:
    """An armed revisit the last pass did not close: it is this iteration's again, for another pass up to
    ``ATTEMPTS`` (it is returned); else it is closed from what the session recorded for it, and its file goes."""
    if old.get("iteration") == iteration and old.get("attempts", 1) < ATTEMPTS:
        old["attempts"] = old.get("attempts", 1) + 1
        _write(session_dir, old)
        return old
    row = next((l for l in reversed(state.lessons or []) if l.get("iteration") == old.get("iteration")), None)
    _close_entry(
        session_dir,
        old["of"],
        {
            "iteration": old.get("iteration"),
            "decision": (row or {}).get("decision") or "not finished",
            "reason": (row or {}).get("reason") or "the pass did not finish",
        },
        also=old.get("iteration"),
    )
    (session_dir / FILE).unlink(missing_ok=True)
    return None


def _passed_over(where: Where, entry: dict) -> str | None:
    """Why a waiting change is not measured again, or None when it can be: a probe's; one whose commit cannot be
    read or holds no change; one that does not apply to the kept tree (checked, nothing is written)."""
    if entry.get("intent") == "PROBE":
        return "a probe's change, not measured against a bar"
    try:
        patches = _patches(where, entry)
    except RuntimeError as exc:
        return f"its commit is not readable: {exc}"
    if not patches:
        return "its commits hold no change"
    for repo, patch in patches:
        problem = _apply(where.container, repo, patch, check=True)
        if problem:
            return f"it does not apply to the kept tree in {repo}: {problem}"
    return None


def arm(where: Where, iteration: int, state, time_ok: bool, last: bool = False) -> dict | None:
    """Arm a revisit for ``iteration`` when the map has closed every direction and ``time_ok``; the armed revisit, or
    None. An armed one the last pass did not close is closed first, from what the session recorded for it, or kept
    for another pass up to ``ATTEMPTS``.

    ``where``: the session's container, config and folder. ``last``: the iterations that still fit (the deadline,
    the budget, the iteration limit) are no more than the changes that wait. In a session whose map never closes a
    round (``never_closes``) that is when they are measured again: nothing else would bring them, and the run would
    end with them unmeasured."""
    container, config, session_dir = where.container, where.config, Path(where.session_dir)
    old = armed(session_dir)
    if old:
        again = _again_or_closed(session_dir, old, iteration, state)
        if again:
            return again
    tail = last and never_closes(session_dir)
    if not time_ok or not container or not config.get("workspace_root") or not (tail or _map_exhausted(session_dir)):
        return None
    for entry in pending(session_dir):
        why = _passed_over(Where(container, config, session_dir), entry)
        if why:
            _close_entry(session_dir, entry["iteration"], {"decision": _NOT_REVISITED, "reason": why})
            print(f"[arbor] revisit: iteration {entry['iteration']}'s change passed over: {why}")
            continue
        doc = {
            "iteration": iteration,
            "of": entry["iteration"],
            "change": entry.get("change", ""),
            "intent": entry.get("intent", "B"),
            "reason": entry.get("reason", ""),
            "attempts": 1,
            # No map round holds this one (``hold``): it is the iteration's from the start.
            "accepted": bool(tail),
            "ts": time.time(),
            **({"inconclusive": entry["inconclusive"]} if entry.get("inconclusive") else {}),
        }
        _write(session_dir, doc)
        return doc
    return None


def hold(session_dir, iteration: int) -> bool:
    """For ``directions.advance``: True when a revisit is armed for ``iteration``, which then runs before the round
    closes; marks it accepted."""
    doc = armed(session_dir, iteration)
    if not doc:
        return False
    if not doc.get("accepted"):
        doc["accepted"] = True
        _write(session_dir, doc)
    return True


def brief(doc: dict, trees: list[str]) -> str:
    """The text the agent's prompt starts with on a revisit."""
    from arbor.measure import intents

    intent = intents.resolve(doc.get("intent")).name
    where = "the workspace" + (f" and in {', '.join(trees)}" if trees else "")
    first = doc.get("inconclusive") or {}
    was = (
        f"Iteration {doc['of']} read {first.get('delta_pct', 0):+.2f}% against the kept tree, close under the bar: "
        f"one sample that settled nothing. This is its second sample, and the two readings' mean decides. "
        if first
        else f"Iteration {doc['of']} was NOT MEASURED ({doc.get('reason') or 'no reason recorded'}). "
    )
    return (
        "## This iteration is a revisit\n\n"
        f"{was}Its change, "
        f'"{doc.get("change", "")}", left the tree then, and it is measured again now: the map has closed every '
        f"direction, or the run's last iterations have come. The change is applied again, uncommitted, in {where}.\n\n"
        f"- Measure it as it is, as iteration {doc['of']} would have been measured. Write no other change.\n"
        "- If it was not measured because of the change itself (it does not build, or the server does not start "
        "with it), fix only that, and say so.\n"
        f"- End with `DONE: revisit of iteration {doc['of']}: {doc.get('change', '')}` and `INTENT: {intent}`, "
        f"the intent iteration {doc['of']} declared.\n"
    )


def apply(container: str, config: dict, session_dir, iteration: int) -> str | None:
    """Put the armed change back into the trees for ``iteration``; its brief, or None when none is armed and held.
    RuntimeError when it no longer applies: the entry is closed, the trees cleaned."""
    doc = armed(session_dir, iteration)
    if not doc or not doc.get("accepted"):
        return None
    entry = next((e for e in _invalids(session_dir) if e.get("iteration") == doc["of"]), None)
    if entry is None:
        (Path(session_dir) / FILE).unlink(missing_ok=True)
        return None
    patches = _patches(Where(container, config, session_dir), entry)
    for repo, patch in patches:
        problem = _apply(container, repo, patch, check=False)
        if problem:
            for r, _ in patches:
                _trees._git(container, r, "checkout", "--", ".", check=False)
                _trees._git(container, r, "clean", "-fdq", check=False)
            _close_entry(
                session_dir,
                doc["of"],
                {
                    "iteration": iteration,
                    "decision": _NOT_REVISITED,
                    "reason": f"it did not apply in {repo}: {problem}",
                },
            )
            (Path(session_dir) / FILE).unlink(missing_ok=True)
            raise RuntimeError(f"iteration {doc['of']}'s change did not apply in {repo}: {problem}")
    # The change's own libraries went when it was taken back (arbor/execute/builds.py): what stands in their place
    # is removed, so the change is measured on libraries built from it.
    from arbor.execute import builds as _builds

    _builds.again(container, config, session_dir, doc["of"])
    workspace = config.get("workspace_root", "")
    return brief(doc, [r for r, _ in patches if r != workspace])


def close(session_dir, iteration: int, result: dict) -> dict | None:
    """After the pass: the revisit's verdict on its entry; the outcome, or None when this was no revisit."""
    doc = armed(session_dir, iteration)
    if not doc or not doc.get("accepted"):
        return None
    outcome = {
        "iteration": iteration,
        "decision": result.get("decision"),
        "metric": result.get("metric"),
        "reason": str(result.get("reason") or "")[:300],
    }
    _close_entry(session_dir, doc["of"], outcome, also=iteration)
    (Path(session_dir) / FILE).unlink(missing_ok=True)
    # A kernel lane's rewrite may have joined the sub-floor bundle on this iteration's first sample: its entry
    # follows the second (arbor/stretch/). Bookkeeping, after the verdict: it never raises.
    from arbor import stretch

    stretch.second_sample(session_dir, doc["of"], outcome)
    return outcome
