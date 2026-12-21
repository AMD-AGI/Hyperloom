# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Non-blocking watchers — poll a condition, tail logs, wake up when done.

Never block. Always stay active. Use these instead of sleep loops.

## Rules for cron watchers

A WatchGuard cron is Arbor infrastructure. It MUST NOT be deleted manually.
The cron runs until the condition is met, then self-terminates by writing
DONE to the guard file. The orchestrator reads the guard to know when to proceed.

Wrong:  CronDelete(id)              # never do this on a WatchGuard cron
Right:  WatchGuard.is_done(dir)     # check if the condition was met
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import time
from pathlib import Path

log = logging.getLogger(__name__)

#: How long a status read (a log's tail, the cards' memory) may take before it is given up.
CALL_S = 120
#: The tool a server's health is asked with from the host side.
_CURL = "curl"
#: The tools a status read starts by name and could not start on this host, each said once a process.
_SAID_MISSING: set[str] = set()


def _missing(tool: str, error: OSError, then: str) -> None:
    """Say, once a process, that ``tool`` cannot be started on this host, in the error's own words (it is not
    there, or it may not be run), and what ``then`` goes unread.

    A host side need not have the node's tools: a release may ship ``amd-smi`` alone, and a host side run in a
    container of its own has neither the card tools nor, in a slim image, ``curl``. A read that cannot be made
    is no reading; it is never an error that ends the run."""
    if tool not in _SAID_MISSING:
        _SAID_MISSING.add(tool)
        why = error.strerror or type(error).__name__
        print(f"[arbor] WARNING: {tool} cannot be started on this host ({why}): {then}")


def start_warnings(config: dict) -> list[str]:
    """What a start can say of the tools the host side starts by name: a campaign that serves (its config names a
    port) asks its server's health with ``curl`` from here."""
    if config.get("port") and shutil.which(_CURL) is None:
        return [
            f"`{_CURL}` cannot be started on this host (none that can be run is on its PATH): the harness asks "
            "a server's health with it from here, and without it no server is seen as healthy"
        ]
    return []


# ── Status snapshot ──────────────────────────────────────────────────────────


def tail_log(log_path: str, container: str | None = None, n: int = 8) -> str:
    """Last N lines of a log file, from host or inside a container."""
    if container:
        try:
            r = subprocess.run(
                ["docker", "exec", container, "tail", f"-{n}", log_path],
                capture_output=True,
                text=True,
                timeout=CALL_S,
            )
        except subprocess.TimeoutExpired:
            return "(the log could not be read in time)"
        return r.stdout.strip() or "(empty)"
    p = Path(log_path)
    if not p.exists():
        return "(log not found)"
    lines = p.read_text().splitlines()
    return "\n".join(lines[-n:])


def check_http(url: str, timeout: int = 3) -> bool:
    """True if the URL responds 200."""
    try:
        r = subprocess.run(
            [_CURL, "-sf", "--max-time", str(timeout), url],
            capture_output=True,
            timeout=timeout + 10,
        )
    except subprocess.TimeoutExpired:
        return False
    except OSError as exc:  # curl cannot be started: nothing was asked, which is not a server that answered no
        _missing(_CURL, exc, "a server's health cannot be asked from here, and every such probe reads as not healthy")
        return False
    return r.returncode == 0


def _gpu_ids(value) -> list[int] | None:
    """``gpu_ids`` as a list of ints, from "0,1,2,3" or [0, 1, 2, 3] (a config may write either), as
    component.gpu_list reads it; None for none. A string reached the membership test below as it
    was, ``int in str`` would raise, and the server stop after a gate would crash the iteration."""
    if value is None:
        return None
    items = value if isinstance(value, (list, tuple, set)) else str(value).split(",")
    ids = [int(g) for g in items if str(g).strip()]
    return ids or None


def _mask(env, *names: str) -> list[int] | None | bool:
    """The first of ``names`` set in ``env``, as a list of card numbers; None when none is set; False when it holds
    something else (a UUID), which no number maps to."""
    for name in names:
        value = str(env.get(name) or "").strip()
        if value:
            items = [x.strip() for x in value.split(",") if x.strip()]
            return [int(x) for x in items] if all(x.isdigit() for x in items) else False
    return None


def physical_gpu_ids(gpu_ids, env=None) -> list[int] | None:
    """``gpu_ids`` as rocm-smi numbers the node's cards (``GPU[n]``), under the device masks in ``env`` (this
    process's environment by default), which a host sets for the server; None when they cannot be mapped.

    rocm-smi lists every card of the node whatever the masks. A process sees the cards ROCR_VISIBLE_DEVICES leaves,
    numbered from 0, and HIP_VISIBLE_DEVICES (or CUDA_VISIBLE_DEVICES) picks among those. A host may give its lease
    either way: as the cards' own numbers (they are among the cards the masks leave, and stay as they are), or as the
    process's device numbers, from 0, which are mapped (Hyperloom's: ROCR_VISIBLE_DEVICES=2,3 with ids 0,1 is cards
    2 and 3). Read as card numbers, a second lease on a node would read the first's cards, busy with its bench,
    and book its candidates NOT MEASURED. Without masks the ids are the cards'."""
    ids = _gpu_ids(gpu_ids)
    if ids is None:
        return None
    import os

    env = os.environ if env is None else env
    outer = _mask(env, "ROCR_VISIBLE_DEVICES")
    inner = _mask(env, "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")
    if outer is None and inner is None:
        return ids
    if outer is False or inner is False:
        return None
    visible = outer if inner is None else (inner if outer is None else [outer[i] for i in inner if 0 <= i < len(outer)])
    if all(i in visible for i in ids):
        return ids
    if all(0 <= i < len(visible) for i in ids):
        return [visible[i] for i in ids]
    return None


def _card_number(raw) -> int | None:
    """``raw`` as a card or node number, or None: the strictness ``host_platform._smi`` applies, so that a
    fraction or a bool is not read here as the card it truncates to while the record counts it unread."""
    try:
        if isinstance(raw, bool):
            return None
        number = int(raw)
        return number if float(raw) == number else None
    except (TypeError, ValueError, OverflowError):
        return None


#: ``amd-smi list`` read once per process. A node repartitioned under a running campaign renumbers its
#: cards, and this keeps the order it first read; so does the record beside it, and a campaign measured
#: across a repartition has lost more than its card numbers.
_ROCR_ORDER: list[int] | None | bool = False


def rocr_card_order(*, run=None) -> list[int] | None:
    """The card ``amd-smi`` number for each ROCR device number, by position; None when it cannot be read.

    A device number and a card number are not the same number. The ROCm runtime numbers the GPU nodes of the
    kernel's compute topology in NODE order, and ``amd-smi`` numbers the cards in PCI order, and the two orders
    are not the same: on the MI355X this was written against, ROCR device 0 is the card ``amd-smi`` calls 3, and
    six of the eight cards have a device number that is not their card number.

    That is not a curiosity. A campaign's ``gpu_ids`` are DEVICE numbers -- they are what the server is given as
    ``ROCR_VISIBLE_DEVICES`` (``frameworks/base.device_env``) -- so anything that reads a card by that number
    reads the wrong card unless the two happen to agree. The power sampler watching an idle card while the
    server ran on another was this, and so is a declared cap held against a card the campaign is not on.

    ``amd-smi list`` answers in one call: each row has the card's ``gpu`` number and the ``node_id`` of its node
    in the topology, and sorting the rows by ``node_id`` puts them in the order the runtime numbers them.
    """
    global _ROCR_ORDER
    if _ROCR_ORDER is not False and run is None:
        return _ROCR_ORDER
    runner = run or subprocess.run
    order: list[int] | None = None
    try:
        r = runner(["amd-smi", "list", "--json"], capture_output=True, text=True, timeout=CALL_S)
        rows = json.loads(r.stdout)
        seen = [(_card_number(row["node_id"]), _card_number(row["gpu"])) for row in rows]
        if any(n is None or g is None for n, g in seen):
            seen = []  # a number that is not one names no node and no card
        # A node number twice, or a card twice, is a listing this cannot order: better no answer than a
        # confident wrong one, since every caller falls back to the number as given.
        if seen and len({n for n, _ in seen}) == len(seen) and len({g for _, g in seen}) == len(seen):
            order = [gpu for _, gpu in sorted(seen)]
    except Exception:  # no amd-smi, a timeout, a release that prints something else
        log.debug("the cards' order was not read from amd-smi", exc_info=True)
        order = None
    if run is None:
        _ROCR_ORDER = order
    return order


def campaign_cards(gpu_ids, env=None, *, run=None) -> list[int] | None:
    """``gpu_ids`` as ``amd-smi`` numbers the cards, through the device masks AND the ROCR device order.

    ``physical_gpu_ids`` resolves a lease through the masks and stops there, which leaves a DEVICE number
    standing where a CARD number is wanted. This carries it the last step, through ``rocr_card_order``.

    Where the order cannot be read the answer is ``physical_gpu_ids``'s, which is what every caller did before:
    no reading is worse than today's, and a node whose two orders agree is unaffected either way.
    """
    through_masks = physical_gpu_ids(gpu_ids, env)
    if through_masks is None:
        return None
    order = rocr_card_order(run=run)
    if order is None:
        return through_masks
    try:
        return [order[d] for d in through_masks]
    except IndexError:
        return None  # a device number no card answers to is not a card to read


def gpu_vram_used(gpu_ids: list[int] | str | None = None) -> dict[int, int]:
    """GPU VRAM used in GB, keyed by GPU index; ``gpu_ids`` in either form a config writes."""
    gpu_ids = _gpu_ids(gpu_ids)
    try:
        r = subprocess.run(["rocm-smi", "--showmeminfo", "vram"], capture_output=True, text=True, timeout=CALL_S)
    except subprocess.TimeoutExpired:
        # A reading that cannot be taken is no reading, as when the tool is missing. One that hangs is worth a line:
        # it is what a wedged card looks like.
        print(f"[arbor] WARNING: rocm-smi did not answer in {CALL_S} s: the cards' memory was not read")
        return {}
    except OSError as exc:
        # rocm-smi cannot be started on this host: no reading, as the cards' order is none where amd-smi is
        # missing. The stop of a server then goes on without waiting for the cards' memory.
        _missing("rocm-smi", exc, "the cards' memory is not read, and a stopped server's memory is not waited for")
        return {}
    used: dict[int, int] = {}
    current_gpu = None
    for line in r.stdout.splitlines():
        if "GPU[" in line and "Device Name" not in line:
            try:
                current_gpu = int(line.split("[")[1].split("]")[0])
            except (IndexError, ValueError):  # a line that names no card
                pass
        if "Used Memory" in line and current_gpu is not None:
            if gpu_ids is None or current_gpu in gpu_ids:
                try:
                    used[current_gpu] = int(line.split(":")[-1].strip()) // (1024**3)
                except ValueError:  # a line whose memory is no number
                    pass
    return used


def report(
    health_url: str,
    log_path: str,
    container: str | None = None,
    gpu_ids: list[int] | None = None,
    log_lines: int = 8,
) -> str:
    """Single status snapshot — paste into a 60s cron watcher prompt."""
    ready = check_http(health_url)
    log = tail_log(log_path, container=container, n=log_lines)
    vram = gpu_vram_used(gpu_ids)
    vram_str = "  ".join(f"GPU{i}:{gb}GB" for i, gb in sorted(vram.items())) if vram else "N/A"

    lines = [
        f"{'✓ READY' if ready else '⧗ waiting'}  {health_url}",
        f"VRAM: {vram_str}",
        f"--- log tail ({log_path}) ---",
        log,
    ]
    return "\n".join(lines)


# ── WatchGuard — protected cron state ────────────────────────────────────────


class WatchGuard:
    """Tracks an active watcher cron. The cron MUST NOT be deleted externally.

    Lifecycle:
        guard = WatchGuard.start(session_dir, cron_id, label)
        # cron runs every minute, calls report(), writes DONE when ready
        if WatchGuard.is_done(session_dir):
            result = WatchGuard.result(session_dir)
    """

    GUARD_FILE = "watch_guard.json"
    DONE_FILE = "watch_done.json"

    @classmethod
    def start(cls, session_dir: str | Path, cron_id: str, label: str) -> None:
        """Record that a watcher cron is active. Call immediately after CronCreate."""
        p = Path(session_dir) / cls.GUARD_FILE
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps(
                {
                    "cron_id": cron_id,
                    "label": label,
                    "started_at": time.time(),
                },
                indent=2,
            )
        )

    @classmethod
    def is_active(cls, session_dir: str | Path) -> bool:
        """True if a watcher cron is registered and not yet done."""
        guard = Path(session_dir) / cls.GUARD_FILE
        done = Path(session_dir) / cls.DONE_FILE
        return guard.exists() and not done.exists()

    @classmethod
    def is_done(cls, session_dir: str | Path) -> bool:
        """True if the watcher marked the condition as met."""
        return (Path(session_dir) / cls.DONE_FILE).exists()

    @classmethod
    def complete(cls, session_dir: str | Path, result: dict) -> None:
        """Called by the cron when the condition is met. Writes DONE and unregisters guard."""
        p = Path(session_dir)
        (p / cls.DONE_FILE).write_text(json.dumps({**result, "completed_at": time.time()}, indent=2))
        guard = p / cls.GUARD_FILE
        if guard.exists():
            guard.unlink()

    @classmethod
    def result(cls, session_dir: str | Path) -> dict:
        """Read the result written by the cron at completion."""
        p = Path(session_dir) / cls.DONE_FILE
        return json.loads(p.read_text()) if p.exists() else {}

    @classmethod
    def guard_info(cls, session_dir: str | Path) -> dict:
        """Return the guard metadata (cron_id, label, started_at)."""
        p = Path(session_dir) / cls.GUARD_FILE
        return json.loads(p.read_text()) if p.exists() else {}

    @classmethod
    def assert_no_active_guard(cls, session_dir: str | Path) -> None:
        """Raise if a watcher is still active. Call before proceeding past a wait point."""
        if cls.is_active(session_dir):
            info = cls.guard_info(session_dir)
            raise RuntimeError(
                f"WatchGuard active: '{info.get('label')}' (cron {info.get('cron_id')}) "
                f"is still running. Do NOT delete this cron. "
                f"Wait for WatchGuard.is_done() before proceeding."
            )
