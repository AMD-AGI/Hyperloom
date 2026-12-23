# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""`ruppell view RUN`: the viewer's server.

Serves the UI (static/) and a small JSON API over the bundle `ruppell index`
wrote, memory-mapped:

    GET  /api/index                         processes, tracks, dictionaries, the step table, findings (summary)
    GET  /api/tile?p=&t=&t0=&t1=&px=        one track's slices for a time range: raw slices when
                                            few enough, else per-pixel buckets (native.bucketize)
    GET  /api/slice?p=&k=k|a|o|r|c&i=       one slice's details (kernel, API call, CPU op, range, copy)
    GET  /api/peers?p=&i=                   a kernel's counterparts on the other ranks
    GET  /api/findings?id=                  one finding with every occurrence
    GET  /api/events?p=&t=&t0=&t1=&q=&sort=&limit=
                                            one track's events in a range, filtered by name, as rows
    GET  /api/rankstep?step=                one step on every rank, aligned at its begin marker
    GET  /api/run                           the run's facts, checks, what was recorded, stragglers
    GET  /api/compare                       this run against the --compare run, by kind of step and batch
    POST /api/analysis                      tables for a selection (time range or steps), by
                                            category, module, kernel or aten op, per process
    POST /api/stats                         birdeye's tables for a selection (time range, steps, ranks)
    GET  /api/markers?since=                the run's markers (markers.py): notes on the timeline in
                                            RUN/view/markers.json, shared by everyone who opens the run
    POST /api/markers                       add one; PATCH /api/markers/ID (with its rev) changes one;
                                            DELETE /api/markers/ID?rev= removes one
    GET  /api/agent                         whether the agent is on (--agent; agent.py), its model
    POST /api/agent                         a question: the answer as server-sent events
    POST /api/agent/screenshot              the page's picture of the timeline, which the agent asked for
    POST /api/agent/forget                  drop a conversation
    POST /api/agent/keep, /api/agent/dismiss    the person's answer to a marker the agent proposed: kept, it is
                                            a marker in the run for everyone (the agent's); dismissed, it is gone

Times cross the wire as integers in ns relative to the run's first kernel
(index.json's origin_ns); absolute ns do not survive JSON doubles. Runs on
the node that holds the run; reach it with `ssh -L PORT:localhost:PORT`.
A write (the markers) must be JSON, and from this viewer's own page when the
browser names an Origin: a page on another site cannot write through it.
"""

from __future__ import annotations

import dataclasses
import gzip
import json
import os
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, Optional
from urllib.parse import parse_qs, urlparse

import numpy as np

from ruppell.view import native
from ruppell.view.index import VERSION
from ruppell.view.agent import AgentError
from ruppell.view.markers import MarkerError, Markers
from ruppell.view.server_base import Proc, _plain
from ruppell.view.server_compare import Compare
from ruppell.view.server_details import Details
from ruppell.view.server_events import Events
from ruppell.view.server_wire import Wire

#: the folder `ruppell index` writes in a run's directory, and the index's file in it
VIEW_DIR, INDEX_FILE = "view", "index.json"
#: the content type of every answer of the API, and of a write to it
JSON_TYPE = "application/json"
#: what a path that is not served is answered with
NOT_FOUND = "not found"
#: the agent's endpoint, and the beginning of the paths under it
AGENT_API = "/api/agent"
#: a request body's limit is said in MiB
MIB_BITS = 20

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
#: The content type of a static file, by its extension: a fixed table, so that no header's value is made from
#: the request's path (a guess from the file's name was).
STATIC_TYPES = {
    ".html": "text/html",
    ".js": "text/javascript",
    ".css": "text/css",
    ".json": JSON_TYPE,
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".map": JSON_TYPE,
}


class Run(Wire, Compare, Details, Events):
    """One indexed run, as the API reads it. Its parts: the index on the wire (server_wire.py); the
    comparison with a second run, on the tables for a selection (server_compare.py, server_tables.py); one
    slice's details (server_details.py); a track's events and a step across ranks, on the tiles
    (server_events.py, server_tiles.py)."""

    def __init__(self, run_dir: str):
        self.run_dir = run_dir
        self.dir = os.path.join(run_dir, VIEW_DIR)
        with open(os.path.join(self.dir, INDEX_FILE)) as f:
            self.index = json.load(f)
        self.procs: Dict[str, Proc] = {
            p["dir"]: Proc(os.path.join(self.dir, p["dir"])) for p in self.index["processes"]
        }
        self.endmax: Dict[tuple, np.ndarray] = {}
        # every time on the wire is relative to the run's first kernel: absolute ns
        # (~1.8e18) do not survive JSON's doubles
        T0 = self.T0 = int(self.index["t0"])
        self.index["origin_ns"], self.index["t0"], self.index["t1"] = T0, 0, int(self.index["t1"]) - T0
        for s in self.index["steps"]:
            s["start"] -= T0
        for f in self.index.get("findings") or []:
            for o in f["occurrences"]:
                if "start" in o:
                    o["start"] -= T0
        for p in self.procs.values():
            p.meta["t0"] -= T0
            p.meta["t1"] -= T0
            for s in p.meta["steps"]:
                s["start"] -= T0
                s["end"] -= T0
            # kernel time per stream, for the UI to fold minor streams (indexes before it was stored)
            gpu = [t for t in p.meta["tracks"] if t["kind"] == "gpu"]
            if gpu and any("ns" not in t for t in gpu):
                d = np.asarray(p.cols["k_end"]).astype(np.int64) - np.asarray(p.cols["k_start"]).astype(np.int64)
                cs = np.r_[0, np.cumsum(d)]
                for t in gpu:
                    t["ns"] = int(cs[t["hi"]] - cs[t["lo"]])
        self.step_row = {s["step"]: s for s in self.index["steps"]}
        self._index_body = None
        self._bk = None
        self._bk_lock = threading.Lock()
        self.other = None  # a second run for Compare (ruppell view RUN --compare OTHER)
        self._cmp = None
        self.markers = Markers(self.dir, T0, {d: len(p.meta["tracks"]) for d, p in self.procs.items()})

    @property
    def label(self) -> str:
        return os.path.basename(os.path.abspath(self.run_dir).rstrip("/\\"))

    def finding(self, fid: str) -> dict:
        for f in self.index.get("findings") or []:
            if f["id"] == fid:
                return f
        raise KeyError(fid)

    def run_facts(self) -> dict:
        return {
            **(self.index.get("facts") or {}),
            "stats": self.index.get("stats"),
            "native": native.native(),
            "stats_error": self.index.get("stats_error"),
            "built_s": self.index.get("built_s"),
            "version": self.index.get("version"),
            "steps": len(self.index["steps"]),
        }


class Handler(BaseHTTPRequestHandler):
    run: Run = None
    agent = None  # agent.Agent, with --agent
    agent_off = "start the viewer with --agent to ask questions about the run"

    def log_message(self, fmt, *args):
        pass

    def _send(self, code: int, body: bytes, ctype: str = JSON_TYPE, gz: bytes = None):
        # over an ssh tunnel the bytes are the cost: JSON compresses 5-10x
        if gz is None and len(body) > 4096 and "gzip" in (self.headers.get("Accept-Encoding") or ""):
            gz = gzip.compress(body, 4)
        self.send_response(code)
        if gz is not None and "gzip" in (self.headers.get("Accept-Encoding") or ""):
            body = gz
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store" if ctype == JSON_TYPE else "max-age=60")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=HTTPStatus.OK):
        self._send(code, json.dumps(obj, separators=(",", ":"), default=_plain).encode())

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path == "/api/index":
                body, gz = self.run.index_body()
                self._send(HTTPStatus.OK, body, gz=gz)
            elif u.path == "/api/tile":
                self._json(
                    self.run.tile(q["p"], int(q["t"]), int(q["t0"]), int(q["t1"]), max(1, min(int(q["px"]), 8192)))
                )
            elif u.path == "/api/slice":
                self._json(self.run.slice(q["p"], q["k"], int(q["i"])))
            elif u.path == "/api/peers":
                self._json(self.run.peers(q["p"], int(q["i"])))
            elif u.path == "/api/findings":
                self._json(self.run.finding(q["id"]))
            elif u.path == "/api/events":
                self._json(
                    self.run.events(
                        q["p"],
                        int(q["t"]),
                        int(q["t0"]),
                        int(q["t1"]),
                        q=q.get("q", ""),
                        sort=q.get("sort", "start"),
                        limit=max(1, min(int(q.get("limit", 500)), 5000)),
                    )
                )
            elif u.path == "/api/rankstep":
                self._json(self.run.rankstep(int(q["step"])))
            elif u.path == "/api/run":
                self._json(self.run.run_facts())
            elif u.path == "/api/markers":
                self._json(self.run.markers.list(int(q["since"]) if "since" in q else None))
            elif u.path == AGENT_API:
                self._json(self.agent.status() if self.agent else {"enabled": False, "reason": self.agent_off})
            elif u.path == "/api/compare":
                self._compare()
            else:
                self._static(u)
        except MarkerError as e:
            self._marker_error(e)
        except (KeyError, ValueError, IndexError) as e:
            self._json({"error": f"{type(e).__name__}: {e}"}, HTTPStatus.BAD_REQUEST)

    def _compare(self):
        """/api/compare: this run against the second one, worked out at the first request for it."""
        r = self.run
        if r.other is None:
            self._json({"error": "no second run: start the viewer with --compare OTHER_RUN (indexed too)"})
        else:
            if r._cmp is None:
                r._cmp = r.compare_with(r.other)
            self._json(r._cmp)

    def _static(self, u):
        """A file of the page, for the path of the request's URL ``u``: one inside static/, or a 404."""
        path = "index.html" if u.path in ("/", "") else u.path.lstrip("/")
        fp = os.path.normpath(os.path.join(STATIC, path))
        # inside STATIC, not beside it: a directory whose name only begins like it is outside
        if not fp.startswith(STATIC + os.sep) or not os.path.isfile(fp):
            self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
            return
        with open(fp, "rb") as f:
            self._send(
                HTTPStatus.OK, f.read(), STATIC_TYPES.get(os.path.splitext(fp)[1].lower(), "application/octet-stream")
            )

    def _marker_error(self, e: MarkerError):
        body = {"error": str(e)}
        if e.current is not None:
            body["marker"] = e.current
        self._json(body, e.status)

    def _guard(self) -> None:
        """A write must be JSON (so a browser asks before sending one from another site), and its
        Origin, when the browser names one, this server."""
        origin = self.headers.get("Origin")
        if origin and urlparse(origin).netloc != (self.headers.get("Host") or ""):
            raise MarkerError(f"a write from {origin}: only this viewer's own page writes", 403)
        if self.command != "DELETE" and not (self.headers.get("Content-Type") or "").startswith(JSON_TYPE):
            raise MarkerError("a write takes Content-Type: application/json", 415)

    def _body(self, limit: int = 1 << MIB_BITS):
        n = int(self.headers.get("Content-Length") or 0)
        if n > limit:
            raise MarkerError(f"a request body of at most {limit >> MIB_BITS} MiB", 413)
        return json.loads(self.rfile.read(n) or b"{}")

    def _agent(self, path: str):
        """/api/agent...: a question answered as server-sent events, or the page's picture."""
        if self.agent is None:
            return self._json({"error": self.agent_off}, HTTPStatus.NOT_FOUND)
        self._guard()
        req = self._body(8 << MIB_BITS)
        if path == "/api/agent/screenshot":
            return self._json(self.agent.put_screenshot(req.get("id"), req.get("png"), req.get("note")))
        if path == "/api/agent/forget":
            self.agent.forget(str(req.get("conversation")))
            return self._json({"ok": True})
        if path == "/api/agent/keep":
            return self._json(self.agent.keep(req.get("conversation"), req.get("id")))
        if path == "/api/agent/dismiss":
            return self._json(self.agent.dismiss(req.get("conversation"), req.get("id")))
        if path != AGENT_API:
            return self._json({"error": NOT_FOUND}, HTTPStatus.NOT_FOUND)
        conv, blocks = self.agent.begin(req)
        try:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
        except OSError:
            self.agent.forget(conv.id)
            return None

        def emit(event: str, data: dict):
            self.wfile.write(f"event: {event}\ndata: {json.dumps(data, default=_plain)}\n\n".encode())
            self.wfile.flush()

        self.agent.answer(conv, blocks, emit)
        return None

    @staticmethod
    def _marker_id(path: str) -> int:
        tail = path[len("/api/markers/") :]
        if not path.startswith("/api/markers/") or not tail.isdigit():
            raise MarkerError(NOT_FOUND, HTTPStatus.NOT_FOUND)
        return int(tail)

    def do_POST(self):
        u = urlparse(self.path)
        try:
            if u.path == "/api/markers":
                self._guard()
                self._json(self.run.markers.add(self._body()))
                return
            if u.path.startswith(AGENT_API):
                self._agent(u.path)
                return
            req = self._body()
            if u.path == "/api/analysis":
                self._json(self.run.analysis(req))
            elif u.path == "/api/stats":
                self._json(self.run.stats(req))
            else:
                self._json({"error": NOT_FOUND}, HTTPStatus.NOT_FOUND)
        except MarkerError as e:
            self._marker_error(e)
        except AgentError as e:
            self._json({"error": str(e)}, e.status)
        except (KeyError, ValueError, IndexError) as e:
            self._json({"error": f"{type(e).__name__}: {e}"}, HTTPStatus.BAD_REQUEST)

    def do_PATCH(self):
        try:
            mid = self._marker_id(urlparse(self.path).path)
            self._guard()
            self._json(self.run.markers.update(mid, self._body()))
        except MarkerError as e:
            self._marker_error(e)
        except (KeyError, ValueError, IndexError) as e:
            self._json({"error": f"{type(e).__name__}: {e}"}, HTTPStatus.BAD_REQUEST)

    def do_DELETE(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            mid = self._marker_id(u.path)
            self._guard()
            self._json(self.run.markers.remove(mid, int(q["rev"]) if "rev" in q else None))
        except MarkerError as e:
            self._marker_error(e)
        except (KeyError, ValueError, IndexError) as e:
            self._json({"error": f"{type(e).__name__}: {e}"}, HTTPStatus.BAD_REQUEST)


def _check(run_dir: str) -> None:
    if not os.path.exists(os.path.join(run_dir, VIEW_DIR, INDEX_FILE)):
        raise SystemExit(f"{run_dir}: no view index; run `python -m ruppell index {run_dir}` first")
    with open(os.path.join(run_dir, VIEW_DIR, INDEX_FILE)) as f:
        version = json.load(f).get("version")
    if version != VERSION:
        raise SystemExit(
            f"{run_dir}: view index version {version}; this viewer reads version {VERSION}: "
            f"run `python -m ruppell index {run_dir}` again"
        )


@dataclasses.dataclass(frozen=True)
class ServeAsked:
    """What serve() may be asked beside the run, the port and the host: its keywords, each with the default it
    had. ``compare``: a second indexed run, for the Compare tab; ``agent``: answer questions about the run;
    ``agent_model``: the agent's model, where it is not the default one."""

    compare: Optional[str] = None
    agent: bool = False
    agent_model: Optional[str] = None


def serve(run_dir: str, port: int = 9100, host: str = "127.0.0.1", **asked) -> None:
    compare, agent, agent_model = dataclasses.astuple(ServeAsked(**asked))
    _check(run_dir)
    if compare:
        _check(compare)
    client = None
    if agent:
        from ruppell.view.agent import make_client

        client, why = make_client()
        if client is None:
            raise SystemExit(f"ruppell view --agent: {why}")
    t = time.time()
    Handler.run = Run(run_dir)
    if compare:
        Handler.run.other = Run(compare)
    if agent:
        from ruppell.view.agent import MODEL, Agent

        Handler.agent = Agent(Handler.run, client, agent_model or MODEL)
        st = Handler.agent.status()
        print(
            f"[view] the agent is on: {Handler.agent.model}, through {st['backend']}; questions, what they attach "
            f"and what the agent reads from the run (kernel names, module paths, timings) go to {st['sends_to']}",
            flush=True,
        )
    Handler.run.index_body()
    # the first click on a kernel asks for its peers and its launch: have the step order and the API
    # calls' correlation order ready by then (sorting 10^8 API calls takes tens of seconds)
    threading.Thread(
        target=lambda: [(p.step_kernels(-1), p.api_by_corr(0)) for p in Handler.run.procs.values()], daemon=True
    ).start()
    srv = ThreadingHTTPServer((host, port), Handler)
    print(
        f"[view] {run_dir}: {len(Handler.run.procs)} processes, {len(Handler.run.index['steps'])} steps, "
        f"native={native.native()} ({time.time() - t:.1f} s); http://{host}:{port}/",
        flush=True,
    )
    srv.serve_forever()
