# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""An iteration's bench runs alone.

While a bench runs, the campaign's own agent may have work on the node's other cards: a microbenchmark, a kernel
tuner, an eval it sent to the background. They share memory bandwidth, PCIe and CPUs with the server, so the reading
is lower than the tree's, by an amount that differs from one iteration to the next, and it is held to a bar that was
measured alone (the root's screens and a round end's readings run with no agent turn).

A turn's end already stops what the turn started (arbor/execute/turns.py). This is what is left after that:

- **Before the bench** (``before``): the campaign's own processes in its container, beside the server it measures,
  are stopped with SIGTERM, never SIGKILL. One that does not stop, with a card outside the lease in use, means the
  bench does not start: the iteration is NOT MEASURED before any bench time is spent (the cause ``bench_shared``).
- **While the harness waits for a detached bench** (``during``): the same reading, about once a minute. A process
  of the campaign's that appeared, with a card outside the lease in use, stops the bench, and its reading is not
  booked.
- **Another tenant's** work on the node's other cards cannot be stopped and is not the campaign's doing: the reading
  is booked, and the row says which cards held how much (``company``).

"The campaign's own" is every process in the campaign's container that was not there when the session's first
iteration began (``note_base``), but for the server's tree, the bench's, and their ancestors. Per-process use of a
card is not read: a card outside the lease that holds memory is "in use", and whose it is follows from whether a
process of the campaign's is there.

Under a host nothing here runs: the node's other cards are the host's, and what a turn started on the host is
stopped by its tag when the turn ends. On the leased cards nothing changes: memory held there before a server
starts is ``node_busy``, as before.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from arbor.execute import turns

log = logging.getLogger(__name__)

#: ``<session>/company.json``: the container's processes when the session's first iteration there began.
FILE = "company.json"
#: A card holding more than this many GB is in use (the reading is in whole GB, and an idle card reads 0 or 1).
IDLE_GB = 1
#: How often the wait for a detached bench reads the node.
POLL_S = 60.0


def _container_id(container: str) -> str:
    from arbor.execute import trees

    return trees._container_id(container)


def _load(session_dir) -> dict:
    try:
        doc = json.loads((Path(session_dir) / FILE).read_text())
    except (OSError, ValueError):
        return {}
    return doc if isinstance(doc, dict) else {}


def note_base(session_dir, container: str | None) -> bool:
    """Record what the container holds before any turn of this session ran in it: once per container (a resume in a
    new one records anew). True when a record for this container exists after the call. Never raises."""
    if not container:
        return False
    try:
        cid = _container_id(container)
        if _load(session_dir).get("container") == cid:
            return True
        listing = turns.container_procs(container)
        if listing is None:
            return False
        part = Path(session_dir) / f".{FILE}.tmp"
        part.write_text(
            json.dumps(
                {"container": cid, "ts": time.time(), "procs": sorted([pid, start] for pid, start in listing)}, indent=1
            )
            + "\n"
        )
        part.replace(Path(session_dir) / FILE)
        return True
    except Exception:  # without a base nothing is taken for the campaign's
        log.debug("what the container held at the start could not be recorded", exc_info=True)
        return False


def _base(session_dir, container: str) -> set[tuple[int, str]] | None:
    doc = _load(session_dir)
    try:
        if doc.get("container") != _container_id(container):
            return None
        return {(int(pid), str(start)) for pid, start in doc.get("procs") or []}
    except Exception:  # a record that does not read is no record: nothing is taken for the campaign's
        log.debug("the record of what the container held could not be read", exc_info=True)
        return None


def own(session_dir, container: str | None) -> dict[int, tuple[int, str]] | None:
    """The campaign's own processes in its container beside the server it measures and the bench: ``{pid: (parent,
    command)}``. None when it cannot be told: no container, no listing, or no record of what was there before."""
    if not container:
        return None
    base = _base(session_dir, container)
    listing = turns.container_procs(container)
    if base is None or listing is None:
        return None
    new = turns._new(base, listing)
    spared = turns.server_tree(new, turns.SERVER_PATTERN) | turns.server_tree(new, turns.BENCH_PATTERN)
    # A wrapper that started the server, or the bench, is theirs too: its end could take them with it.
    for pid in list(spared):
        parent = new.get(pid, (0, ""))[0]
        while parent in new and parent not in spared:
            spared.add(parent)
            parent = new[parent][0]
    return {pid: v for pid, v in new.items() if pid not in spared}


def _stop(session_dir, container: str, found: dict[int, tuple[int, str]], grace: float = 30.0, clock=None) -> list[int]:
    """SIGTERM to ``found``'s roots, then to what is left after ``grace`` seconds; never SIGKILL. The pids still
    running. ``clock``: what has ``time()`` and ``sleep()``, the time module unless given (a test's moves on at
    once)."""
    clock = clock or time
    roots = sorted(p for p, (ppid, _) in found.items() if ppid not in found)
    turns._docker(container, ["kill", "-TERM", *map(str, roots)])
    deadline = clock.time() + grace

    def left() -> list[int]:
        now = own(session_dir, container) or {}
        return sorted(p for p in now if p in found)

    while clock.time() < deadline and left():
        clock.sleep(1)
    alive = left()
    if alive:
        turns._docker(container, ["kill", "-TERM", *map(str, alive)])
        clock.sleep(min(grace, 5))
        alive = left()
    return alive


def others(config: dict) -> dict[int, int]:
    """The node's cards outside the campaign's lease that are in use: ``{card: GB held}``. ``{}`` when all are idle,
    when the campaign leases no cards by number, or when the cards cannot be read."""
    from arbor import component
    from arbor.execute import watch

    leased = set(component.gpu_list(config.get("gpu_ids")) or [])
    if not leased:
        return {}
    try:
        used = watch.gpu_vram_used(None)
    except Exception:  # cards that cannot be read are not said to be in use
        log.debug("the node's cards could not be read", exc_info=True)
        return {}
    return {card: gb for card, gb in sorted(used.items()) if card not in leased and gb > IDLE_GB}


def _said(found: dict[int, tuple[int, str]], pids) -> list[str]:
    return [f"{pid} {found[pid][1][:80]}".strip() for pid in sorted(pids) if pid in found]


def _cards(held: dict[int, int]) -> str:
    return ", ".join(f"card {card} holds {gb} GB" for card, gb in held.items())


def before(config: dict, session_dir, container: str | None, grace: float = 30.0, clock=None) -> dict:
    """Before a bench starts: stop the campaign's own processes beside the server, and say what is left.

    ``{}`` when nothing is to be said. ``shared``: why the bench must not start (a process of the campaign's did not
    stop, and a card outside the lease is in use). ``note``: what goes on the row as ``company`` when the reading is
    booked anyway (another tenant on the node's other cards). ``stopped`` and ``left``: the campaign's own, as
    ``<pid> <command>``. ``clock``: the stop's (``_stop``). Never raises."""
    try:
        found = own(session_dir, container)
        if found is None:
            return {}
        out: dict = {}
        alive: list[int] = []
        if found:
            alive = _stop(session_dir, container, found, grace, clock)
            out["stopped"] = _said(found, [p for p in found if p not in alive])
            if alive:
                out["left"] = _said(found, alive)
        held = others(config)
        if alive and held:
            out["shared"] = (
                f"{len(alive)} of the campaign's own processes did not stop before the bench "
                f"({'; '.join(out['left'][:4])}), and {_cards(held)}: the bench does not start"
            )
        elif held:
            out["note"] = {"when": "before", "cards": {str(card): gb for card, gb in held.items()}}
        return out
    except Exception as exc:  # a bench is not held back by a reading that failed
        log.debug("the reading before a bench failed", exc_info=True)
        return {"error": str(exc)[:200]}


def during(config: dict, session_dir, container: str | None, at_start: dict | None = None) -> dict:
    """While the harness waits for a detached bench: ``shared`` when a process of the campaign's has appeared and a
    card outside the lease is in use; ``note`` when a card outside the lease came into use with none of the
    campaign's there (another tenant). ``at_start``: ``before``'s note, so cards already said are not said again.
    ``{}`` otherwise. Never raises."""
    try:
        found = own(session_dir, container)
        if found is None:
            return {}
        held = others(config)
        if found and held:
            return {
                "shared": (
                    f"{len(found)} of the campaign's own processes ran during the bench "
                    f"({'; '.join(_said(found, found)[:4])}), and {_cards(held)}: the reading is not "
                    f"booked"
                ),
                "own": _said(found, found),
            }
        known = set(((at_start or {}).get("cards") or {}))
        fresh = {str(card): gb for card, gb in held.items() if str(card) not in known}
        return {"note": {"when": "during", "cards": fresh}} if fresh else {}
    except Exception as exc:  # the wait for a bench goes on without a reading that failed
        log.debug("the reading during a bench failed", exc_info=True)
        return {"error": str(exc)[:200]}
