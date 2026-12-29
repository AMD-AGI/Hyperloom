# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Component mode: the heartbeat file and its thread, which also watches a phase's deadline.

A part of ``arbor.component`` (``arbor/component.py``), which gives every name here back; import from there.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from arbor.interface import HEARTBEAT_SCHEMA
from arbor.version import provenance

from arbor.component_parts.names import HEARTBEAT_FILE, HEARTBEAT_S, PHASE_GRACE_S, WATCH_S
from arbor.component_parts.config import _write_json, iso


class Heartbeat:
    """``<session>/heartbeat.json``, in both modes (arbor.host 2.4): that the run lives, what it is doing, and when
    what it is doing is stuck.

    - ``ts`` and ``epoch``: rewritten every ``interval`` seconds by a daemon thread, which says only that the
      process lives. MB declares a stall when nothing it watches changes for 30 minutes; an agent turn can be quiet
      longer.
    - ``phase``, ``phase_started``, ``phase_deadline`` and ``loop_epoch``: written by the loop at each phase
      boundary (``mark``). The deadline is the phase's cap plus PHASE_GRACE_S, None for a phase with no cap: past it
      the phase is stuck, not slow. ``loop_epoch`` moves only when the loop marks a phase, never with the thread.
    - **The phase watchdog**: the thread looks every ``watch_s`` seconds. Once the phase runs past its
      deadline, it writes the phase ``stuck`` and calls ``on_stuck`` once with what the phase was (``stuck``: the
      run ends).
    """

    def __init__(self, session_dir, interval: float = HEARTBEAT_S, on_stuck=None, watch_s: float = WATCH_S):
        self.path = Path(session_dir) / HEARTBEAT_FILE
        self.interval = interval
        self.watch_s = watch_s
        self.on_stuck = on_stuck
        now = round(time.time(), 1)
        self.doc: dict = {
            "iteration": None,
            "phase": "start",
            "phase_started": now,
            "phase_deadline": None,
            "loop_epoch": now,
        }
        # Re-entrant: the SIGTERM handler sets the phase on the thread that may hold it.
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._stuck = False

    def write(self) -> None:
        with self._lock:
            now = time.time()
            doc = {
                "schema": HEARTBEAT_SCHEMA,
                "ts": iso(now),
                "epoch": round(now, 1),
                "pid": os.getpid(),
                **self.doc,
                "arbor": provenance(),
            }
            try:
                _write_json(self.path, doc)
            except OSError:
                pass  # a heartbeat is a signal, never a failure

    def set(self, **fields) -> None:
        """``fields`` on the heartbeat; the phase's start and deadline stay."""
        with self._lock:
            self.doc.update(fields)
            self.write()

    def mark(self, name: str, cap_s: float | None = None, **fields) -> None:
        """The loop enters phase ``name``, which its own cut-off ends within ``cap_s`` seconds (None: no cap): the
        phase's start, its deadline (the cap plus PHASE_GRACE_S) and the loop's own time, written at once."""
        with self._lock:
            now = time.time()
            deadline = None if cap_s is None else round(now + max(0.0, float(cap_s)) + PHASE_GRACE_S, 1)
            self.doc.update(
                fields, phase=name, phase_started=round(now, 1), phase_deadline=deadline, loop_epoch=round(now, 1)
            )
            self.write()

    def check(self, now: float | None = None) -> bool:
        """The watchdog's look: True when the phase has run past its deadline, which it acts on once."""
        with self._lock:
            deadline = self.doc.get("phase_deadline")
            now = time.time() if now is None else now
            if self._stuck or deadline is None or now <= deadline:
                return False
            self._stuck = True
            was = dict(self.doc)
            self.doc.update(phase="stuck", reason=f"the {was.get('phase')} phase ran past its deadline")
            self.write()
        if self.on_stuck is not None:
            self.on_stuck(was)
        return True

    def start(self) -> "Heartbeat":
        self.write()

        def beat():
            last = time.monotonic()
            while not self._stop.wait(min(self.interval, self.watch_s)):
                if time.monotonic() - last >= self.interval:
                    self.write()
                    last = time.monotonic()
                self.check()

        self._thread = threading.Thread(target=beat, name="arbor-heartbeat", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
