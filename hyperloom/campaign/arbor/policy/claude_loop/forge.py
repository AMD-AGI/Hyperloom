# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Claude_loop: a kernel lane's forge before the proposing turn.

A part of ``arbor.policy.claude_loop``, which gives every name here back; import from there.
"""

from __future__ import annotations

import logging
import sys
import traceback
from pathlib import Path
from arbor import checkpoints, component
from arbor import outcome as oc

from arbor.policy.claude_loop.values import _AGENT, _MINUTE_S, _MINUTE_WHOLE_S, _STUCK
from arbor.policy.claude_loop.bounds import _bound_says

# The entry's logger, by its name: the same one as before the module was a package.
_logger = logging.getLogger("arbor.policy.claude_loop")


_FORGE_FAILED = "failed"
_FORGE_DONE = "done"
_FORGE_SKIPPED = "skipped"


#: A forge's bound when neither its config nor the phase gives one, in seconds.
FORGE_BOUND_S = 120 * _MINUTE_S


def _forge_step(campaign, state, config: dict, session_dir: Path, iteration: int, map_doc: dict | None) -> dict | None:
    """A kernel lane's forge, before the agent's turn. None when this iteration has none: the forge is off, the map
    is no kernel lane, or its next item is not a forged stage.

    At S2 and S3 the harness runs the forge once (arbor/forge.py), on the campaign's first card, which is free:
    the iteration's start stopped what the last one served. It is bounded by the forge's own time and by what the
    agent's phase leaves (its cap, a host's time bound). ``{"block": ...}`` is
    what the turn is told it left. ``{"symptom", "why"}``: it left nothing to judge, and the iteration ends with no
    turn. At S4 the turn is told where the forged kernel is. The row carries ``forge`` either way: the item, and
    ``done``, ``failed``, ``timeout``, ``stuck``, or ``skipped`` with why, in which case the agent does the stage as
    it does without a forge: the forge cannot run where the campaign's work runs, the lane's S1 left it nothing to
    start from, or its forges of this item left nothing to judge (arbor/stages/ ``forge_item``). A result a
    forge pinned that no attempt has judged is read (``pinned``: the iteration it is from), and nothing is forged
    again. A turn whose forge was skipped is told so, and why (``block``, with no ``forged``)."""
    try:
        from arbor import forge
        from arbor import stages as _stages
    except ImportError:
        return None
    try:
        item, skip = _stages.forge_item(campaign, state, map_doc)
        if item is None:
            wired = _stages.next_item(map_doc) if _stages.forge_lane(campaign, state, map_doc) else None
            if (wired or {}).get("stage") != _stages.WIRED_STAGE:
                return None
            # A stage the agent did itself has no forged kernel, whatever an older forge of the item left: the turn
            # is told of the forge's kernel only for an item that passed on the forge's report.
            blocks = [
                forge.prompt_block(rec)
                for rec in (
                    forge.record(session_dir, d["id"])
                    for d in map_doc.get("directions") or []
                    if d.get("stage") in _stages.FORGED_STAGES
                    and d.get("status") == _FORGE_DONE
                    and _stages.forged_pass(session_dir, d["id"])
                )
                if rec
            ]
            return {"block": "\n\n".join(blocks)} if blocks else None
        stage = str(item.get("stage") or "")
        task = None if skip else _stages.forge_task((map_doc or {}).get("directions"), session_dir)
        # Where the forge cannot run, the agent does the stage as it does without one, and the row says why.
        # A task no forge can start from (arbor/forge.py ``startable``) is a forge skipped, not a forge that failed:
        # it would fail in seconds, every time.
        # A rewrite whose forge directory a fork carried from its parent is the agent's too, and ``forge_item`` has
        # said so above (arbor/stages/ ``forge_carried``).
        startable = getattr(forge, "startable", None)
        skip = (
            skip
            or (
                startable(config, session_dir, task)
                if startable
                else "the lane's S1 left no artifact for the forge to start from"
                if task is None
                else None
            )
            or getattr(forge, "usable", lambda _c: None)(config)
        )
        if skip:
            state.iteration_notes["forge"] = {"item": item["id"], "status": _FORGE_SKIPPED, "why": skip}
            print(
                f"[arbor] forge: skipped for {item['id']}: {skip}. The agent does the stage",
                file=sys.stderr,
                flush=True,
            )
            # The turn is told: its prompt's lane says nothing of a forge, and it would look for one.
            return {
                "block": f"## No forge for {item['id']} ({stage})\n\nA forge does this lane's S2 and S3, and none "
                f"ran for this stage: {skip}. The stage is yours, as in a lane without a forge: write "
                f"the kernel, measure it, and declare the stage with your own numbers and artifacts."
            }
        # A result a forge pinned and no attempt has judged (the turn after it failed): read, not forged again.
        pinned = _stages.forge_pinned(session_dir, item["id"])
        if pinned:
            state.iteration_notes["forge"] = {
                "item": item["id"],
                "status": _FORGE_DONE,
                "pinned": pinned.get("iteration"),
                **{k: pinned[k] for k in ("report", "sha256") if pinned.get(k)},
            }
            print(
                f"[arbor] forge: {item['id']}: the result pinned at iteration {pinned.get('iteration')} has no "
                f"verdict yet; this turn reads it",
                file=sys.stderr,
                flush=True,
            )
            return {"block": forge.prompt_block(pinned), "forged": True}
        cards = component.gpu_list(config.get("gpu_ids")) or [0]
        own = getattr(forge, "settings", None)
        minutes = ((own(config) or {}).get("minutes") if own else None) or 0
        mine = float(minutes) * _MINUTE_S if minutes and minutes > 0 else FORGE_BOUND_S
        # The forge runs inside the agent's phase: its own time, within the phase's (its cap, a host's time bound).
        left = component.phase_seconds(config, _AGENT)
        if left is not None and left <= 0:
            return None  # no time is left before a host's bound: the turn says so, as it always did
        bound_s = mine if left is None else min(mine, left)
        host = component.bound_name(config, _AGENT) if left is not None and left < mine else None
        # A call that will only read its rewrite's earlier result needs no time of its own.
        will_read = getattr(forge, "reads", None)
        reads = bool(will_read and will_read(config, session_dir, item))
        # What the forge got, what it asked for, what its command is told, and which bound took the rest. The log
        # said "up to N min" and no more: a forge started with a third of its time read like any other.
        tells = getattr(forge, "command_minutes", None)
        told = tells(bound_s) if tells else max(1, int(bound_s // _MINUTE_WHOLE_S))
        least = 0.0
        if not reads:
            try:
                least = float(getattr(forge, "least_minutes", lambda _c: 0.0)(config))
            except Exception:  # a least that cannot be read holds no forge back
                _logger.debug("the forge's least time was not read", exc_info=True)
                least = 0.0
        minutes_note = {
            "asked": round(mine / _MINUTE_S, 1),
            "given": round(bound_s / _MINUTE_S, 1),
            "told": told,
            **({"bound": host} if host else {}),
            **({"least": least} if least else {}),
        }
        if least and told < least and host:
            # Under its least a forge does nothing and its stage loses an attempt: a campaign told 28 minutes kept
            # them all to finalize and ran no iteration. The check that this iteration fits could not hold it:
            # it is made before the last turn's stage is judged, so the iteration after a stage passes or fails
            # is taken for an ordinary one, and turns out to be a forge's here. It waits for the next job. Booked
            # as the host's bound cutting the phase, which holds every counter: no attempt is spent, no forge ran.
            later = "It waits for the next job" if host == component.HANDOFF else "Nothing starts it before then"
            why = (
                f"{item['id']}: the forge is not started: {_bound_says(host)} leaves it "
                f"{bound_s / _MINUTE_WHOLE_S:.0f} min, so its command would be told {told} min, and a forge starts with "
                f"{least:g} or more (`forge.least_minutes`). {later}, and its stage spends no attempt"
            )
            state.iteration_notes["forge"] = {
                "item": item["id"],
                "status": "waits",
                "why": why,
                "minutes": minutes_note,
            }
            print(f"[arbor] forge: {why}", file=sys.stderr, flush=True)
            return {"bound": host, "seconds": bound_s, "why": why}
        capped = left is not None and left < mine and not host  # the agent phase's own cap took the rest
        if least and told < least and capped:
            # That cap is every job's, so waiting buys nothing: no forge of this campaign can start, and the agent
            # does the stage, as where the forge cannot run. A start refuses the config that says so
            # (arbor/forge.py ``_cap_refusals``); a cap that is only known here still must not start a forge that
            # does nothing, or a profiled one that would run static-only every time.
            skip = (
                f"the agent phase's cap leaves a forge {bound_s / _MINUTE_WHOLE_S:.0f} min, so its command would be told "
                f"{told} min, and a forge starts with {least:g} or more (`forge.least_minutes`): it could "
                f"start in no job of this campaign"
            )
            state.iteration_notes["forge"] = {
                "item": item["id"],
                "status": _FORGE_SKIPPED,
                "why": skip,
                "minutes": minutes_note,
            }
            print(
                f"[arbor] forge: skipped for {item['id']}: {skip}. The agent does the stage",
                file=sys.stderr,
                flush=True,
            )
            return {
                "block": f"## No forge for {item['id']} ({stage})\n\nA forge does this lane's S2 and S3, and none "
                f"ran for this stage: {skip}. The stage is yours, as in a lane without a forge: write "
                f"the kernel, measure it, and declare the stage with your own numbers and artifacts."
            }
        print(
            f"[arbor] forge: {item['id']} ({stage}) on card {cards[0]}: {bound_s / _MINUTE_WHOLE_S:.0f} min of the "
            f"{mine / _MINUTE_WHOLE_S:.0f} that `forge.minutes` asks"
            + (
                f" ({_bound_says(host)} takes the rest)"
                if host
                else " (the agent phase's cap takes the rest)"
                if capped
                else ""
            )
            + f"; its command is told {told} min",
            file=sys.stderr,
            flush=True,
        )
        component.phase(_AGENT, bound_s)  # the heartbeat's: the forge, and when it would be stuck
        # The forge is told the plan's gate for the item (the map's entry has none): it reports in the gate's terms.
        plan = _stages.plan_items(session_dir, map_doc)
        spec = plan.get(item["id"]) or {}
        given = {
            **item,
            **{k: spec[k] for k in ("gate", "stop", "attempts") if spec.get(k) is not None},
            "forge_task": task,
        }
        # And the rewrite's first SNR bar, from the pinned plan: a later attempt of S3 took S2's from a memo in the
        # forge's workspace, which a turn or the forge's own agent can alter. The plan is pinned.
        carried = _stages.rewrite_snr_db(plan)
        if carried is not None:
            given["rewrite_snr_db"] = carried
        # A group's turn (arbor/stretch/): the wave forges the group's other rewrites ahead, a card each, and
        # each of their turns then reads its pinned result.
        from arbor import stretch as _stretch

        # A call that will only read its rewrite's earlier result takes no wave along: a wave is a forge's hours,
        # and a read's row says a read. The group's next turn that forges starts the wave.
        peers = (
            []
            if reads
            else _stretch.wave_peers(campaign, state, session_dir, map_doc, config)[: max(0, len(cards) - 1)]
        )
        wave, wave_cost = {}, {}
        if peers:
            print(
                f"[arbor] forge: a wave with {', '.join(p['id'] for p in peers)}, a card each",
                file=sys.stderr,
                flush=True,
            )
            results = forge.run_wave(
                forge.Pass(config, session_dir, iteration), [given, *peers], cards=cards, bound_s=bound_s
            )
            got = results.get(item["id"]) or {"status": _FORGE_FAILED, "why": "the wave gave no result for it"}
            wave = {p["id"]: (results.get(p["id"]) or {}).get("status") or _FORGE_FAILED for p in peers}
            # What a peer's forge cost is this iteration's: its own turn only reads, and may read twice.
            wave_cost = {
                p["id"]: results[p["id"]]["cost"]
                for p in peers
                if isinstance((results.get(p["id"]) or {}).get("cost"), dict)
            }
            held = next((pid for pid, said in wave.items() if said == _STUCK), None)
            if held and got.get("status") != _STUCK:  # a forge of the wave keeps its card: the run ends for it
                got = {**got, "status": _STUCK, "why": f"the wave's forge of {held} did not stop and holds its card"}
        else:
            got = forge.run(forge.Pass(config, session_dir, iteration), given, card=cards[0], bound_s=bound_s)
    except Exception as exc:  # noqa: BLE001 - a forge that could not be run left nothing to judge
        # A forge runs an agent of its own, which is given a credential: recorded only through the redaction.
        _logger.debug("the forge could not be run: %s", checkpoints.redact(traceback.format_exc()))
        got = {"status": _FORGE_FAILED, "why": f"the forge could not be run: {exc}"}
        item = item if "item" in locals() and item else {"id": "?"}
        host, bound_s, wave, wave_cost = None, 0.0, {}, {}
        minutes_note = minutes_note if "minutes_note" in locals() else {}
    status = got.get("status")
    state.iteration_notes["forge"] = {
        "item": item["id"],
        "status": status,
        **({"minutes": minutes_note} if minutes_note else {}),
        **{k: got[k] for k in ("seconds", "report", "sha256", "cost") if got.get(k) is not None},
        **({"read": True} if got.get("read") is True else {}),
        **({"wave": wave} if wave else {}),
        **({"wave_cost": wave_cost} if wave_cost else {}),
    }
    print(
        f"[arbor] forge: {item['id']}: {status}" + (f" ({got['why']})" if got.get("why") else ""),
        file=sys.stderr,
        flush=True,
    )
    if status == _FORGE_DONE:
        return {"block": forge.prompt_block(forge.record(session_dir, item["id"]) or got), "forged": True}
    symptom = {"timeout": oc.FORGE_TIMEOUT, "stuck": oc.FORGE_STUCK}.get(status, oc.FORGE_FAILED)
    said = {
        oc.FORGE_TIMEOUT: "the forge ran past its bound and was stopped",
        oc.FORGE_STUCK: "the forge did not stop and still holds its card",
        oc.FORGE_FAILED: "the forge left nothing to judge",
    }[symptom]
    out = {"symptom": symptom, "why": f"{item['id']}: {got.get('why') or said}"}
    if symptom == oc.FORGE_TIMEOUT and host:
        out.update(bound=host, seconds=bound_s)  # a host's time bound cut it, not the forge's own time
    return out
