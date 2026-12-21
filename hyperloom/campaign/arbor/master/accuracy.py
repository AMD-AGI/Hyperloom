# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Master: the root's accuracy, and the log a root that was never served leaves.

A part of ``arbor.master``, which gives every name here back; import from there.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from arbor import component
from arbor.state import CampaignState

from arbor.master.layout import _MINUTE_S
from arbor.master.clock import _bound

# The entry's logger, by its name: the same one as before the module was a package.
_logger = logging.getLogger("arbor.master")


#: The log of a root that did not serve for its baseline, kept in ``root_baseline/``: the next start of the server
#: writes over the server's own.
UNSERVED_LOG = "server_did_not_serve.log"
#: When this process started: a kept log older than that is an earlier start's.
_PROCESS_STARTED = time.time()


def _keep_unserved_log(cfg: dict, out: Path) -> None:
    """Keep what the server said of a root that did not serve; never raises."""
    try:
        from arbor.policy import claude_loop

        tail = claude_loop._server_log_tail(cfg, cfg.get("docker_container", ""), 2000)
        out.mkdir(parents=True, exist_ok=True)
        (out / UNSERVED_LOG).write_text(tail or "(the server wrote no log)\n")
        print(f"[arbor] Root baseline: the server's log is kept in {out / UNSERVED_LOG}")
    except Exception as exc:  # the baseline is not measured either way
        _logger.debug("the log of a root that did not serve was not kept", exc_info=True)
        print(f"[arbor] Root baseline: the server's log could not be kept ({str(exc)[:160]})")


def _root_unserved(session_dir: Path) -> bool:
    """Whether this start's try to serve the root for its baseline failed (its kept log is this process's). The
    root's accuracy run would start the same tree again at once and wait the whole server phase a second time."""
    try:
        return any(
            log.stat().st_mtime >= _PROCESS_STARTED for log in (Path(session_dir) / "root_baseline").rglob(UNSERVED_LOG)
        )
    except OSError:
        return False


def _not_the_kept_tree(config: dict, session_dir: Path) -> str | None:
    """Why the workspace is not the tree the session keeps right now, or None when it is (or when that cannot be
    told: no kept record, no container). A start finds a change there when the run before it ended inside an
    iteration; the first pass puts the kept tree back, after this point."""
    from arbor.execute import kept as _kept
    from arbor.execute.workspace import has_changes

    container, workspace = config.get("docker_container", ""), config.get("workspace_root", "")
    doc = _kept.load(session_dir)
    if not doc or not container or not workspace:
        return None
    try:
        pairs = [(workspace, doc["workspace"]), *((t, sha) for t, sha in (doc.get("trees") or {}).items())]
        for repo, sha in pairs:
            if has_changes(container, repo):
                return f"{repo} has uncommitted changes"
            if not _kept._same_tree(container, repo, sha):
                return f"{repo} is not at the kept commit {str(sha)[:12]}"
    except Exception as exc:  # a tree that cannot be read is not measured as the kept one
        _logger.debug("the trees could not be set against the kept ones", exc_info=True)
        return f"the trees could not be read ({str(exc)[:160]})"
    return None


def _say_kept_reference(off: str | None, iteration: int, changed_from: str | None) -> None:
    """For a session taken over with no full GSM8K score on record: say why the tree it keeps is not measured in
    this start (``off``: why the workspace is not that tree), or what is about to be measured."""
    if off:
        print(
            f"[arbor] Accuracy reference: not measured in this start: {off}, so the workspace is not the "
            f"tree this session keeps; the next start measures it, and until then KEEPs are held to "
            f"GSM8K_MIN"
        )
        return
    took = (
        f"it was last run in {changed_from} mode, where no KEEP is held to the full set"
        if changed_from
        else "its root was never measured"
    )
    print(
        f"[arbor] Accuracy reference: this session has run {iteration} iterations and has no full "
        f"GSM8K score on record ({took}). Serving the tree it keeps for the full set, once: its KEEPs are "
        f"held to that score less the tolerance from here. It already holds what the session kept, so it "
        f"says nothing about the changes kept before"
    )


def _root_server():
    """How the root's accuracy check starts, waits for and stops its server: the loop's own helpers."""
    from arbor.measure import accuracy
    from arbor.policy import claude_loop

    return accuracy.Server(
        healthy=claude_loop._wait_healthy,
        # Its start says what it is for: given as the bare function, its line in the session's server starts had
        # no name, on a node, where every other wait had one.
        start=lambda cfg: (claude_loop._starting("root_accuracy"), claude_loop._start_server(cfg))[1],
        stop=lambda cfg: claude_loop._stop_server(cfg, cfg.get("docker_container", ""), cfg.get("gpu_ids")),
    )


def _root_accuracy(campaign, state_path: Path, comp, changed_from: str | None = None) -> None:
    """Component mode: the root's full GSM8K, once, before iteration 1 (arbor/measure/accuracy.py).

    A host gives no baseline record, and its own eval of the root reads on another scale, so
    without this the accuracy gate could hold a numerics change only to the pack's GSM8K_MIN.
    The boot and the eval are the run's time, within the deadline; the result goes into
    iteration 1's row of session.json too.
    """
    from arbor.measure import accuracy

    state = CampaignState.load(state_path)
    # A session whose root was never measured, taken over where every KEEP is held to the full set
    # (``accuracy.takes_kept_reference``): the tree it keeps is measured once, as the root would have been.
    kept = accuracy.takes_kept_reference(campaign.config, state.policy, state.iteration)
    as_kept = {"kept": True} if kept else {}
    # A job whose hand-off time leaves no room does not skip it for the campaign: no iteration fits either, the run
    # hands off, and the host's next job measures it. Skipping for good is for a campaign that is ending.
    bound, name = _bound(comp, state_path.parent)
    left = None if bound is None else bound - time.time()
    if (
        name == component.HANDOFF
        and left < accuracy.ROOT_NEED_S + component.DEADLINE_MARGIN_S
        and not accuracy.root_skip(campaign.config, state.policy, state.iteration, None, **as_kept)
    ):
        print(
            f"[arbor] Root accuracy: not measured in this job: {max(0.0, left) / _MINUTE_S:.0f} min left before its "
            f"hand-off time, under the {accuracy.ROOT_NEED_S // _MINUTE_S} min it needs; the next job measures it"
        )
        return
    now = time.time()
    why = accuracy.root_skip(
        campaign.config,
        state.policy,
        state.iteration,
        None if comp.deadline is None else comp.deadline - now,
        **as_kept,
    )
    if why:
        if state.policy.accuracy_gate:
            print(f"[arbor] Root accuracy: not measured: {why}")
        return
    kept_at = None
    if kept:
        # The kept record is loaded here, twice, in the frame it always was: only what is said has moved.
        off = _not_the_kept_tree(campaign.config, state_path.parent)
        if off:
            _say_kept_reference(off, state.iteration, changed_from)
            return
        from arbor.execute import kept as _kept_point

        kept_at = {
            "commit": (_kept_point.load(state_path.parent) or {}).get("workspace", ""),
            "iteration": state.iteration,
        }
        _say_kept_reference(None, state.iteration, changed_from)
    if _root_unserved(state_path.parent):
        print(
            "[arbor] Root accuracy: not measured in this start: the root did not serve for its baseline a moment "
            f"ago (root_baseline/{UNSERVED_LOG}), and the same tree would be waited for again; the next start "
            "measures it"
        )
        return
    if not kept:
        print("[arbor] Root accuracy: serving the root for the full GSM8K, once: the accuracy gate's golden score")
    rec = accuracy.measure_root(campaign.config, _root_server(), **({"kept": kept_at} if kept_at is not None else {}))
    if rec.get("score") is None:
        print(f"[arbor] Root accuracy: not measured ({rec.get('error')}): GSM8K_MIN stays the floor")
    else:
        print(f"[arbor] Root accuracy: {rec['score']} on {rec['n']} questions in {rec['seconds']:.0f} s")
    state = CampaignState.load(state_path)
    state.iteration_notes["root_accuracy"] = {k: rec.get(k) for k in ("score", "n", "seconds", "error")}
    state.save(state_path)
