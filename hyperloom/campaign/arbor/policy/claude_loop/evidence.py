# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Claude_loop: what the harness reads of a change: what it touched, a per-GPU metric, files outside the tree.

A part of ``arbor.policy.claude_loop``, which gives every name here back; import from there.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from arbor import component

from arbor.policy.claude_loop.values import (
    _AGENT,
    _BENCH_OUTPUT_FILE,
    _DIFF,
    _HEAD,
    _HEAD_CONFIG,
    _KIB,
    _NAME_ONLY,
    _PARENT,
    _REPLACE,
    _RESET,
    _SHOW,
    _UTF8,
)

# The entry's logger, by its name: the same one as before the module was a package.
_logger = logging.getLogger("arbor.policy.claude_loop")


def _settings_pair(container: str, workspace: str, config: dict) -> tuple[dict, dict]:
    """The arm's settings before and after its commit (knobs.settings): arbor/config.json
    at HEAD~1 and HEAD over the campaign config. A file absent at HEAD~1 (re-seeded
    after a revert) reads as the campaign's own."""
    from arbor.measure import knobs
    from arbor.execute.workspace import config_at

    return (
        knobs.settings(config, config_at(container, workspace, _PARENT)),
        knobs.settings(config, config_at(container, workspace, _HEAD)),
    )


# Paths a read-only PROBE may touch. Anything here is incapable of changing
# serving behaviour, so the server run buys nothing and is skipped.
# `arbor/config.json` is written by the HARNESS on every iteration, not by the
# agent. Counting it as a non-inert path would force every probe through a full
# server+bench cycle, making a read-only probe cost exactly as much
# as a real change.
READONLY_PROBE_PREFIXES = ("eval/", "knowledge/", "ledger.jsonl", "arbor/")


def _served_change(container: str, workspace: str, config: dict, trees_changed) -> str | None:
    """What this iteration's commit changed of what the server runs, against the kept tree it was made on
    (``HEAD~1``): a served file (``landed_pathspec``: not the harness's ``arbor/config.json``, not the agent's
    scratch), another editable tree, or the live server flags or env (``arbor/config.json``'s ``server_flags`` and
    ``server_env``, which the server reads). None when nothing did. A reading that fails counts as a change: a bench
    too many costs time, a bench too few a measurement."""
    from arbor.execute.workspace import config_at, git as _git, landed_pathspec

    if trees_changed:
        return f"the editable tree(s) {', '.join(sorted(trees_changed))}"
    try:
        files = [
            p
            for p in _git(
                container, workspace, _DIFF, _NAME_ONLY, _PARENT, _HEAD, "--", *landed_pathspec(config)
            ).splitlines()
            if p.strip()
        ]
    except RuntimeError as exc:
        return f"unknown ({exc})"
    if files:
        return f"{len(files)} served file(s): {', '.join(files[:5])}"
    before, after = config_at(container, workspace, _PARENT), config_at(container, workspace, _HEAD)
    if before is None or after is None:
        return "unknown (arbor/config.json is not committed on both sides)"
    for key in ("server_flags", "server_env"):
        if before.get(key) != after.get(key):
            return f"the live {key}"
    return None


#: How close a booked value must be to a client's per-GPU figure, or to the GPU count times it, to be read as one.
PER_GPU_TOLERANCE = 0.05
#: A client report larger than this is not read for its GPU count (aiperf's per-request exports).
PER_GPU_REPORT_MAX_BYTES = 20 * _KIB * _KIB


def _gpus_and_per_gpu(doc, depth: int = 0) -> tuple[int, list[float]] | None:
    """A client report's GPU count (``num_gpus``) and the values of its ``per_gpu`` block, wherever they sit in it;
    None when it has not both."""
    if depth > 6 or not isinstance(doc, dict):
        return None
    n = doc.get("num_gpus")
    per = None
    stack = [doc]
    while stack and per is None:
        node = stack.pop()
        for k, v in node.items():
            if k == "per_gpu" and isinstance(v, dict):
                per = [float(x) for x in v.values() if isinstance(x, (int, float)) and not isinstance(x, bool)]
                break
            if isinstance(v, dict):
                stack.append(v)
    if isinstance(n, int) and not isinstance(n, bool) and per:
        return n, per
    for v in doc.values():
        found = _gpus_and_per_gpu(v, depth + 1) if isinstance(v, dict) else None
        if found:
            return found
    return None


def _per_gpu_mismatch(objective: dict | None, metric_key: str, bench_output: dict, iter_dir) -> str | None:
    """A per-GPU metric booked as the server's total: the pack's unit is per GPU (``tok/s/GPU``), a client report of
    the iteration gives ``num_gpus`` above 1 and a ``per_gpu`` block, and the booked value is that count times one of
    its values rather than the value itself. The reason, or None. A ratio between two arms is right either way; every
    absolute number reported from the session is not, nor a comparison with another run's."""
    unit = str((objective or {}).get("unit") or "")
    if "/gpu" not in unit.lower().replace(" ", ""):
        return None
    booked = bench_output.get(metric_key)
    if not isinstance(booked, (int, float)) or isinstance(booked, bool) or booked <= 0:
        return None
    root = Path(iter_dir)
    for path in sorted(root.rglob("*.json")):
        try:
            if path.name == _BENCH_OUTPUT_FILE or path.stat().st_size > PER_GPU_REPORT_MAX_BYTES:
                continue
            found = _gpus_and_per_gpu(json.loads(path.read_text(encoding=_UTF8, errors=_REPLACE)))
        except (OSError, ValueError):
            continue
        if not found or found[0] <= 1:
            continue
        n, per = found
        if any(v > 0 and abs(booked - v) <= PER_GPU_TOLERANCE * v for v in per):
            return None
        for v in per:
            if v > 0 and abs(booked - n * v) <= PER_GPU_TOLERANCE * n * v:
                return (
                    f"the booked {metric_key} {booked:.1f} is the server's total, not per GPU: the client's "
                    f"report ({path.relative_to(root)}) gives {n} GPUs and {v:.1f} per GPU, and the pack's unit "
                    f"is {unit}"
                )
    return None


OUT_OF_TREE_ARTIFACT_DIRS = ("eval", "knowledge")
MAX_OUT_OF_TREE_ARTIFACTS = 25


def _out_of_tree_artifacts(pack_dir, since_ts: float) -> list[tuple[Path, int]]:
    """Files written under the pack's eval/ and knowledge/ dirs this iteration.

    These live on SHARED STORAGE, outside the container's git workspace, so they
    never appear in the diff the critic reviews.

    Why: a probe whose whole deliverable is an instrument (an evaluator, a sweep,
    its ledger findings) leaves nothing in the workspace diff, so the critic
    would revert it as a diff that does not implement its claim. Listing these
    files makes such a probe visible to the critic.
    """
    found: list[tuple[Path, int]] = []
    for sub in OUT_OF_TREE_ARTIFACT_DIRS:
        d = Path(pack_dir) / sub
        if not d.is_dir():
            continue
        for p in sorted(d.rglob("*")):
            if "__pycache__" in p.parts or p.suffix == ".pyc":
                continue
            try:
                if not p.is_file():
                    continue
                st = p.stat()
            except OSError:
                continue
            if st.st_mtime >= since_ts:
                found.append((p, st.st_size))
    return found[:MAX_OUT_OF_TREE_ARTIFACTS]


def _render_out_of_tree_block(artifacts, pack_dir) -> str:
    """Critic-facing summary of out-of-tree artifacts, with a head of each file."""
    if not artifacts:
        return ""
    lines = []
    for p, size in artifacts:
        try:
            rel = p.relative_to(Path(pack_dir))
        except ValueError:
            rel = p
        lines.append(f"- `{rel}` ({size} bytes)")
        if p.suffix in (".py", ".json", ".md", ".txt"):
            try:
                head = p.read_text(errors=_REPLACE)[:1200]
            except OSError:
                continue
            lines.append(f"\n```\n{head}\n```\n")
    return (
        "### Out-of-tree artifacts written this iteration\n\n"
        "These files are part of the deliverable. They live in the pack "
        "directory on shared storage, NOT in the git workspace, so they are "
        "absent from the diff below BY DESIGN — evaluators and knowledge notes "
        "belong here. Do not treat their absence from the diff as evidence the "
        "work was not done.\n\n" + "\n".join(lines) + "\n\n"
    )


def _archive_out_of_tree(artifacts, pack_dir, iter_dir) -> int:
    """Copy this iteration's out-of-tree artifacts into iter_N/artifacts/.

    The pack dir is mutable and shared; the per-iteration copy is what makes an
    instrument auditable after the fact. Never raises -- this is bookkeeping.
    """
    n = 0
    dest_root = Path(iter_dir) / "artifacts"
    for p, _ in artifacts:
        try:
            rel = p.relative_to(Path(pack_dir))
        except ValueError:
            rel = Path(p.name)
        dest = dest_root / rel
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(p.read_bytes())
            n += 1
        except OSError:
            continue
    return n


def _probe_is_readonly(paths: list[str]) -> bool:
    """True when every changed path is inert with respect to the served model."""
    if not paths:
        return False
    return all(any(p.startswith(pre) or f"/{pre}" in p for pre in READONLY_PROBE_PREFIXES) for p in paths)


def _aiter_table_problems(container: str, workspace: str, session_dir=None, iter_dir=None) -> list[str]:
    """What is wrong with the tuned AITER tables the last commit serves (:mod:`arbor.measure.aiter_tables`), checked
    only when the iteration touched ``arbor/config.json`` or a CSV, in the workspace or in an editable tree it
    committed (a table edited in place in AITER's tree); ``[]`` otherwise, or when nothing can be read. The editable
    trees' baselines (``<session>/trees.json``) say which tables are AITER's own."""
    from arbor.execute import trees as _trees
    from arbor.execute.workspace import git as _git
    from arbor.measure import aiter_tables

    try:
        changed = _git(container, workspace, _DIFF, _NAME_ONLY, _PARENT, _HEAD).split()
        for tree, sha in (_trees.committed(iter_dir) if iter_dir else {}).items():
            try:
                changed += _trees._git(container, tree, _DIFF, _NAME_ONLY, f"{sha}~1", sha).split()
            except RuntimeError:
                continue
        if not any(p == "arbor/config.json" or p.endswith(".csv") for p in changed):
            return []
        config = json.loads(_git(container, workspace, _SHOW, _HEAD_CONFIG))
    except (RuntimeError, ValueError):
        return []
    env = config.get("server_env") if isinstance(config, dict) else None
    bases = _trees.baselines(session_dir) if session_dir else {}
    return aiter_tables.problems(container, env if isinstance(env, dict) else {}, workdir=workspace, bases=bases)


def _golden_changes(config: dict, container: str, workspace: str) -> list[str]:
    """In component mode, what the last commit changed in the keys the host's golden acceptance owns (``golden_al``
    in its base launch record, :func:`arbor.base_launch.golden_changes`); ``[]`` outside component mode, without a
    record or a golden layer, or when either side cannot be read."""
    if not component.is_component(config):
        return []
    from arbor import base_launch

    given = base_launch.block(config)
    if not given:
        return []
    try:
        record = base_launch.load(given.get("path", ""))
    except ValueError:
        return []
    from arbor.execute.workspace import git as _git

    try:
        before = json.loads(_git(container, workspace, _SHOW, "HEAD~1:arbor/config.json"))
        after = json.loads(_git(container, workspace, _SHOW, _HEAD_CONFIG))
    except (RuntimeError, ValueError):
        return []
    if not isinstance(before, dict) or not isinstance(after, dict):
        return []
    return base_launch.golden_changes(record, before, after)


def _weight_precision_changes(container: str, workspace: str) -> list[str]:
    """What the last commit changed in the weights' precision through ``arbor/config.json``'s server flags
    (:mod:`arbor.measure.precision`); ``[]`` when nothing, or when the file is new or unreadable on either side."""
    from arbor.execute.workspace import git as _git
    from arbor.measure import precision

    try:
        before = json.loads(_git(container, workspace, _SHOW, "HEAD~1:arbor/config.json"))
        after = json.loads(_git(container, workspace, _SHOW, _HEAD_CONFIG))
    except (RuntimeError, ValueError):
        return []
    if not isinstance(before, dict) or not isinstance(after, dict):
        return []
    return precision.changes(str(before.get("server_flags") or ""), str(after.get("server_flags") or ""))


def _turn_start(container: str, workspace: str, config: dict) -> dict[str, str]:
    """Where the workspace and each editable tree stand before the agent's turn: ``{repository: commit}``, without
    the ones that cannot be read."""
    from arbor.execute import trees as _trees
    from arbor.execute.workspace import git

    heads: dict[str, str] = {}
    if not container or not workspace:
        return heads
    for repo in (workspace, *_trees.paths(config)):
        try:
            heads[repo] = git(container, repo, "rev-parse", _HEAD).strip()
        except RuntimeError:
            continue
    return heads


def _fold_agent_commits(container: str, start: dict[str, str]) -> list[str]:
    """The repositories in which the agent's turn committed by itself, each put back to where the turn started with
    the turn's whole change left staged (``git reset --soft``). The agent is told to leave its edits uncommitted;
    one that commits anyway left nothing for the harness to see: the iteration was booked as having changed nothing
    and its change was never measured. Folded, the harness's ``iter-N`` commit holds the change like any other, so
    everything that reads an iteration by that commit (its diff, its revert, its note for the revisit, the kept
    tree's walk) sees it, and history keeps one commit an iteration."""
    from arbor.execute.workspace import git

    folded = []
    for repo, commit_before in start.items():
        try:
            if git(container, repo, "rev-parse", _HEAD).strip() == commit_before:
                continue
            git(container, repo, _RESET, "--soft", commit_before)
            folded.append(repo)
        except RuntimeError as exc:
            print(
                f"[arbor] the agent committed in {repo} and its commits could not be folded back: {exc}",
                file=sys.stderr,
                flush=True,
            )
    return folded


#: Beside the graph updates' own bound on the heartbeat: the loop's steps from an update to the next phase's mark.
GRAPHS_MARGIN_S = 300


def _update_graphs(campaign, container: str, when: str) -> None:
    """Bring a pack's code graphs (its ``graphs:``) up to date, so the agent's next queries see the tree as it is.
    Nothing for a pack without them. A failure is logged and costs the iteration nothing: the graphs are a tool."""
    graphs = getattr(campaign.pack, "graphs", None)
    if not graphs or not container:
        return
    try:
        from arbor.execute.workspace import graphs_bound, update_graphs

        # The heartbeat's: no phase of its own; the agent's, with the updates' bound and the steps up to the next
        # mark, so a host's watchdog does not read it by what is left of the turn's deadline.
        component.phase(_AGENT, graphs_bound(graphs) + GRAPHS_MARGIN_S)
        update_graphs(container, graphs)
    except Exception as exc:  # a tool's upkeep never decides an iteration
        _logger.debug("the graphs were not updated", exc_info=True)
        print(f"[arbor] graphify {when}: {exc}", file=sys.stderr, flush=True)


def _matched_metrics(measurement: dict) -> list[str]:
    """The per-request metrics the gate reads beside the primary: the second axis and the band guards'."""
    from arbor.measure import matched

    keys = [measurement.get("secondary_metric")] + [
        g.get("metric") for g in measurement.get("guards") or [] if "band_pct" in g
    ]
    return [k for k in dict.fromkeys(keys) if k in matched.METRICS]


def _matched_readings(state, session_dir_p: Path, iter_dir, bench_output: dict, measurement: dict) -> dict | None:
    """The candidate's per-request guard metrics on the requests it and the kept tree's run both completed
    (arbor/measure/matched.py), each with the raw readings beside them (``raw``, ``raw_kept``); None when nothing is
    matched (no such metric, no bench, or the pack's ``matched_requests: false``). Never raises: records that cannot be
    read leave the raw reading to decide, and say why."""
    if bench_output.get("status") != "ok" or measurement.get("matched_requests") is False:
        return None
    metrics = _matched_metrics(measurement)
    if not metrics:
        return None
    ref = state.request_ref or {}
    from arbor.measure import matched

    moved = _bar_moved_since(state.lessons, ref)
    if not ref.get("dir"):
        out = {m: {"used": False, "why": "the kept tree's run left no per-request records"} for m in metrics}
    elif moved:
        out = {
            m: {
                "used": False,
                "why": f"the bar moved since the kept tree's run ({moved}): its records may be "
                f"another node's or another tree's",
            }
            for m in metrics
        }
    else:
        try:
            out = matched.compare(metrics, matched.read(iter_dir), matched.read(Path(session_dir_p) / ref["dir"]))
        except Exception as e:  # evidence for a guard, never a crash of the gate
            _logger.debug("the per-request records were not read", exc_info=True)
            out = {m: {"used": False, "why": f"per-request records unreadable: {str(e)[:160]}"} for m in metrics}
    for m, row in out.items():
        row["raw"], row["raw_kept"] = bench_output.get(m), (ref.get("readings") or {}).get(m)
    return out


#: Rows after which the kept tree's records no longer stand for the bar: one that sets it on another reading (a rolling
#: chunk's node, a round end's A/B) and a KEEP taken back (``retracts``), which changes the tree.
_BAR_ROWS = ("BASELINE", "REBASELINE", "ROUND_AB")


def _bar_moved_since(lessons: list, ref: dict) -> str:
    """The row, if any, that moved the bar after the kept tree's records were taken (``ref["row"]``, the lesson count
    then): its decision, or "a retraction"; "" when none did."""
    for row in (lessons or [])[int((ref or {}).get("row") or 0) :]:
        if isinstance(row, dict) and row.get("retracts"):
            return "a retraction"
        if isinstance(row, dict) and row.get("decision") in _BAR_ROWS:
            return str(row["decision"])
    return ""


def _request_ref(run_dir, bench_output: dict, measurement: dict, rows: int) -> dict:
    """The kept tree's per-request reference (``state.request_ref``): ``run_dir``, an iteration's directory or the root
    baseline's, by its name in the session, when its bench left per-request records, with its raw readings of the
    matched metrics and ``rows``, the session's lesson count when it was taken; ``{}`` when it left none, so a later
    candidate is never matched against an older tree's run."""
    from arbor.measure import matched

    metrics = _matched_metrics(measurement)
    if not metrics or not matched.find(run_dir):
        return {}
    return {
        "dir": Path(run_dir).name,
        "row": int(rows),
        "readings": {
            m: bench_output[m]
            for m in metrics
            if isinstance(bench_output.get(m), (int, float)) and not isinstance(bench_output.get(m), bool)
        },
    }
