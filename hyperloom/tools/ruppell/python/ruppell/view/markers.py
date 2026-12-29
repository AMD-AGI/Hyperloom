# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Markers: notes on the timeline, kept with the run in RUN/view/markers.json.

A marker is a point or a range of time with a label and a note. It spans every
rank, or one process, or one of that process's tracks. Everyone who opens the
run with `ruppell view` reads and writes the same file, so a marker one person
places is there for the next. `ruppell index` leaves the file alone.

The file holds absolute times (the trace's clock, in ns), so a marker survives a
re-index that moves the run's origin. The API speaks ns from the origin, as every
other endpoint does.

A write takes a lock file beside the markers (created exclusively, which NFS
honours), reads the file again, applies its one change and replaces the file
whole, so two viewers adding at once both keep their marker. Each marker carries
a revision: an edit or a delete names the revision it started from, and is
refused when someone saved in between (409, with the marker as it is now). When
RUN/view cannot be written, markers live in this viewer's memory until it stops,
and the API says so.
"""

from __future__ import annotations

import datetime
import getpass
import json
import logging
import math
import os
import threading
import time
from typing import Callable, Dict, Optional

log = logging.getLogger(__name__)

USER = "user"
PROC = "proc"
TRACK = "track"
NOTE = "note"
LINKS = "links"
POINT = "point"
WANT_OBJECT = "a JSON object"

FORMAT = "ruppell.markers/1"
FILE = "markers.json"
MAX_MARKERS = 10000
MAX_LABEL = 200
MAX_NOTE = 20000
LOCK_STALE_S = 30.0  # a lock older than this was left by a viewer that died mid-write
LOCK_WAIT_S = 10.0
AUTHORS = (USER, "agent")
EDITABLE = ("kind", "t0", "t1", PROC, TRACK, "label", NOTE, LINKS)
ORDER = (
    "id",
    "rev",
    "author",
    "by",
    "edited_by",
    "kind",
    "start_ns",
    "end_ns",
    PROC,
    TRACK,
    "label",
    NOTE,
    LINKS,
    "created",
    "updated",
)


class MarkerError(ValueError):
    """A request the store refuses. `status` is its HTTP code; `current`, for a
    conflict, the marker as it is now (on the wire)."""

    def __init__(self, msg: str, status: int = 400, current: Optional[dict] = None):
        super().__init__(msg)
        self.status = status
        self.current = current


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def who() -> str:
    """Whose markers these are: RUPPELL_VIEW_USER, else the login running the viewer."""
    try:
        return os.environ.get("RUPPELL_VIEW_USER") or getpass.getuser()
    except Exception:  # no login name (a container without a passwd entry)
        log.debug("no login name", exc_info=True)
        return USER


def _time(name: str, v) -> int:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or abs(v) > 1e17:
        raise MarkerError(f"{name}: a time in ns from the run's origin")
    return int(round(v))


def _check_span(m: dict) -> None:
    """A marker is a point or a range, and a range ends at or after it starts. A point ends where it starts."""
    if m.get("kind") not in (POINT, "range"):
        raise MarkerError("kind: point or range")
    if "start_ns" not in m:
        raise MarkerError("t0: required")
    if m["kind"] == POINT:
        m["end_ns"] = m["start_ns"]
    elif m.get("end_ns") is None or m["end_ns"] < m["start_ns"]:
        raise MarkerError("t1: a range ends at or after it starts")


def _check_text(m: dict) -> None:
    """A marker's label, kept without the white space around it, and its note are text of a length."""
    label = m.get("label")
    if not isinstance(label, str) or not label.strip() or len(label.strip()) > MAX_LABEL:
        raise MarkerError(f"label: 1 to {MAX_LABEL} characters")
    m["label"] = label.strip()
    if "note" in m and (not isinstance(m["note"], str) or len(m["note"]) > MAX_NOTE):
        raise MarkerError(f"note: text, at most {MAX_NOTE} characters")


class Markers:
    def __init__(self, view_dir: str, origin_ns: int, tracks: Dict[str, int], user: Optional[str] = None):
        """`tracks`: each process directory of the run, with its number of tracks."""
        self.path = os.path.join(view_dir, FILE)
        self.lock_path = self.path + ".lock"
        self.origin = int(origin_ns)
        self.tracks = dict(tracks)
        self.who = user or who()
        self._lock = threading.Lock()
        self.memory: Optional[dict] = None  # the markers, when the run directory cannot be written
        self.unsaved: Optional[str] = None  # why not

    # -- the file -------------------------------------------------------------------------------
    @staticmethod
    def _empty() -> dict:
        return {"format": FORMAT, "version": 0, "next_id": 1, "markers": []}

    def _read(self) -> dict:
        if self.memory is not None:
            return self.memory
        try:
            with open(self.path) as f:
                doc = json.load(f)
        except FileNotFoundError:
            return self._empty()
        except (OSError, ValueError) as e:
            raise MarkerError(f"{self.path}: cannot be read ({e}); it is left as it is", 500)
        if not isinstance(doc, dict) or doc.get("format") != FORMAT or not isinstance(doc.get("markers"), list):
            raise MarkerError(f"{self.path}: not a {FORMAT} file; it is left as it is", 500)
        return doc

    def _write(self, doc: dict) -> None:
        tmp = f"{self.path}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            with open(tmp, "w") as f:
                json.dump(doc, f, indent=1)
                f.write("\n")
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.path)
        except OSError:
            try:
                os.unlink(tmp)
            except OSError:
                pass  # never created, or not removable: the write's own error is the one raised
            raise

    def _acquire(self) -> None:
        t = time.time()
        while True:
            try:
                fd = os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            except FileExistsError:
                try:
                    if time.time() - os.path.getmtime(self.lock_path) > LOCK_STALE_S:
                        os.unlink(self.lock_path)
                        continue
                except FileNotFoundError:
                    continue
                if time.time() - t > LOCK_WAIT_S:
                    raise MarkerError(f"{self.lock_path}: another viewer is writing; try again", 503)
                time.sleep(0.02)
                continue
            try:
                os.write(fd, f"{os.getpid()} {self.who}\n".encode())
            finally:
                os.close(fd)
            return

    def _release(self) -> None:
        try:
            os.unlink(self.lock_path)
        except OSError:
            pass  # another viewer broke it as stale, or will

    def _to_memory(self, e: OSError, doc: Optional[dict] = None) -> None:
        if doc is None:
            try:
                doc = self._read()
            except MarkerError:
                doc = self._empty()
        self.memory = doc
        self.unsaved = (
            f"{os.path.dirname(self.path)} cannot be written ({e.strerror or e}): markers last until this viewer stops"
        )

    def _change(self, fn: Callable[[dict], object]):
        """fn(markers as they are now) -> result, under the lock, then saved. Returns (result, version)."""
        with self._lock:
            if self.memory is None:
                try:
                    self._acquire()
                except OSError as e:  # a read-only run directory: no lock file can be made
                    self._to_memory(e)
            if self.memory is not None:
                res = fn(self.memory)
                self.memory["version"] = int(self.memory.get("version", 0)) + 1
                return res, self.memory["version"]
            try:
                doc = self._read()
                res = fn(doc)
                doc["version"] = int(doc.get("version", 0)) + 1
                try:
                    self._write(doc)
                except OSError as e:
                    self._to_memory(e, doc)
                return res, doc["version"]
            finally:
                self._release()

    # -- markers --------------------------------------------------------------------------------
    def _wire(self, m: dict) -> dict:
        w = {k: v for k, v in m.items() if k not in ("start_ns", "end_ns")}
        w["t0"], w["t1"] = m["start_ns"] - self.origin, m["end_ns"] - self.origin
        return w

    def _take(self, m: dict, req: dict) -> None:
        """Put the request's fields into the marker m: a time from the run's origin, a field given as null taken out."""
        for k in EDITABLE:
            if k not in req:
                continue
            v = req[k]
            if k == "t0":
                m["start_ns"] = self.origin + _time(k, v)
            elif k == "t1":
                if v is None:
                    m.pop("end_ns", None)
                else:
                    m["end_ns"] = self.origin + _time(k, v)
            elif v is None and k in (PROC, TRACK, NOTE, LINKS):
                m.pop(k, None)
            else:
                m[k] = v

    def _check_place(self, m: dict) -> None:
        """A marker's process, track and links are ones this run has."""
        if "proc" in m and m["proc"] not in self.tracks:
            raise MarkerError(f"proc: no process {m['proc']!r} in this run")
        if "track" in m:
            t = m["track"]
            if "proc" not in m:
                raise MarkerError("track: a track belongs to a process: give proc too")
            if isinstance(t, bool) or not isinstance(t, int) or not 0 <= t < self.tracks[m["proc"]]:
                raise MarkerError(f"track: 0 to {self.tracks[m['proc']] - 1} for {m['proc']}")
        if "links" in m:
            ln = m["links"]
            if not isinstance(ln, dict) or set(ln) - {"step", "kernel", "answer"} or len(json.dumps(ln)) > 2000:
                raise MarkerError("links: an object with step, kernel or answer, at most 2000 characters as JSON")

    def _apply(self, m: dict, req: dict) -> dict:
        """The marker m with the request's fields, checked whole. Returns a new dict."""
        if not isinstance(req, dict):
            raise MarkerError(WANT_OBJECT)
        unknown = set(req) - set(EDITABLE)
        if unknown:
            raise MarkerError(f"unknown fields: {', '.join(sorted(unknown))}; a marker has {', '.join(EDITABLE)}")
        m = dict(m)
        self._take(m, req)
        _check_span(m)
        _check_text(m)
        self._check_place(m)
        return {k: m[k] for k in ORDER if k in m}

    @staticmethod
    def _find(doc: dict, mid) -> dict:
        for m in doc["markers"]:
            if m["id"] == mid:
                return m
        raise MarkerError(f"no marker {mid}", 404)

    def _check_rev(self, m: dict, rev) -> None:
        if rev is not None and rev != m["rev"]:
            raise MarkerError(
                f"marker {m['id']} was saved by someone else since revision {rev}: it is at revision {m['rev']}",
                409,
                self._wire(m),
            )

    def list(self, since: Optional[int] = None) -> dict:
        with self._lock:
            doc = self._read()
        out = {"version": int(doc.get("version", 0)), "saved": self.memory is None, "who": self.who}
        if self.unsaved:
            out["unsaved"] = self.unsaved
        if since is not None and since == out["version"]:
            out["unchanged"] = True
        else:
            out["markers"] = [self._wire(m) for m in doc["markers"]]
        return out

    @staticmethod
    def _request(req, author: str) -> dict:
        if author not in AUTHORS:
            raise MarkerError(f"author: one of {', '.join(AUTHORS)}")
        if not isinstance(req, dict):
            raise MarkerError(WANT_OBJECT)
        req = dict(req)
        if "kind" not in req:
            req["kind"] = "range" if req.get("t1") not in (None, req.get("t0")) else POINT
        return req

    def check(self, req: dict, author: str = "agent", user: Optional[str] = None) -> dict:
        """A marker from the request's fields, checked as add() checks it, but not saved: the agent's
        proposals, which become markers only when someone keeps them. On the wire, without an id."""
        req = self._request(req, author)
        now = _now()
        m = self._apply(
            {"id": 0, "rev": 0, "author": author, "by": user or self.who, "created": now, "updated": now}, req
        )
        w = self._wire(m)
        del w["id"], w["rev"]
        return w

    def add(self, req: dict, author: str = USER, user: Optional[str] = None) -> dict:
        """A new marker from the request's fields; kind defaults to a range when t1 differs from t0."""
        req = self._request(req, author)

        def fn(doc):
            if len(doc["markers"]) >= MAX_MARKERS:
                raise MarkerError(f"this run has {MAX_MARKERS} markers already", 409)
            now = _now()
            m = self._apply(
                {
                    "id": int(doc.get("next_id", 1)),
                    "rev": 1,
                    "author": author,
                    "by": user or self.who,
                    "created": now,
                    "updated": now,
                },
                req,
            )
            doc["next_id"] = m["id"] + 1
            doc["markers"].append(m)
            return m

        m, version = self._change(fn)
        return {"marker": self._wire(m), "version": version}

    def update(self, mid: int, req: dict, user: Optional[str] = None) -> dict:
        """Change the request's fields of marker mid; `rev` in the request guards against a lost update."""
        if not isinstance(req, dict):
            raise MarkerError(WANT_OBJECT)
        req = dict(req)
        rev = req.pop("rev", None)

        def fn(doc):
            old = self._find(doc, mid)
            self._check_rev(old, rev)
            m = self._apply(old, req)
            m["rev"], m["updated"] = old["rev"] + 1, _now()
            editor = user or self.who
            if editor != m["by"]:
                m["edited_by"] = editor
            m = {k: m[k] for k in ORDER if k in m}
            doc["markers"][doc["markers"].index(old)] = m
            return m

        m, version = self._change(fn)
        return {"marker": self._wire(m), "version": version}

    def remove(self, mid: int, rev: Optional[int] = None) -> dict:
        def fn(doc):
            m = self._find(doc, mid)
            self._check_rev(m, rev)
            doc["markers"].remove(m)

        _, version = self._change(fn)
        return {"removed": mid, "version": version}
