# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""HTTP + Server-Sent Events front of the watcher. Read-only; binds to loopback by default.

Endpoints (all GET unless noted):

* ``/api/snapshot``: the full view at the current clock, streams included.
* ``/api/stream``: SSE. ``hello`` first, then ``items`` (stream deltas), ``view`` (views without
  streams, when something changed) and ``reset`` (a replay scrub moved back; refetch the snapshot).
* ``/api/artifacts``: the artifact index (replay: released by mtime).
* ``/api/artifact?path=&mode=&offset=&limit=``: one artifact's typed payload.
* ``/api/diff?a=&b=``: side-by-side diff of two text artifacts.
* ``/api/conversation?call_id=``: prompt/reply of one judge call, by its number in the judge's log.
* ``POST /api/replay?t=&speed=&paused=``: move the replay clock.

The Host header must name a loopback address or the bound address (not a wildcard one, which no client names), so a
page on another origin can't reach the server through DNS rebinding, and a POST that carries an Origin header must
carry one of those hosts too, so a page on another origin can't move the replay clock. Neither check is
authentication, and there is none: a bind beyond loopback is announced and warned about at start-up.
"""

from __future__ import annotations

import contextlib
import ipaddress
import json
import logging
import time
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from hyperloom_multibranch.inspector import artifacts
from hyperloom_multibranch.inspector.watcher import Watcher, WatchOptions

log = logging.getLogger(__name__)

_LOOPBACK = {"localhost", "127.0.0.1", "::1", "[::1]"}
_SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "X-Frame-Options": "DENY",
    "Content-Security-Policy": "default-src 'self'; script-src 'self'; "
    "style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'",
}
_HEARTBEAT_SEC = 15.0
_ENCODING = "utf-8"


class InspectorServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address: tuple[str, int], watcher: Watcher) -> None:
        self.watcher = watcher
        # No client names a wildcard address, so a wildcard bind serves loopback names: the port-forward case.
        self.allowed_hosts = _LOOPBACK if _is_wildcard(address[0]) else _LOOPBACK | {address[0]}
        self.closing = False
        super().__init__(address, Handler)


class Handler(BaseHTTPRequestHandler):
    server: InspectorServer
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        log.debug("inspector: %s", fmt % args)

    # ----- plumbing ------------------------------------------------------------------------------------------

    def _names_allowed_host(self, authority: str) -> bool:
        """Whether *authority* (``host`` or ``host:port``) names a loopback address or the bound host."""
        authority = authority.strip()
        name = authority.rsplit(":", 1)[0] if not authority.startswith("[") else authority.split("]")[0] + "]"
        return name in self.server.allowed_hosts

    def _host_ok(self) -> bool:
        return self._names_allowed_host(self.headers.get("Host") or "")

    def _origin_ok(self) -> bool:
        """Whether the request carries no Origin (curl, a same-origin request an older browser sends bare) or one that
        is ``http`` on an allowed host, any port. ``Origin: null`` (a sandboxed page) is not."""
        origin = self.headers.get("Origin")
        if origin is None:
            return True
        parts = urlsplit(origin)
        return parts.scheme == "http" and self._names_allowed_host(parts.netloc)

    def _send(self, status: int, body: bytes, ctype: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in {"Cache-Control": "no-store", **_SECURITY_HEADERS}.items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, data: Any, status: int = HTTPStatus.OK) -> None:
        self._send(status, json.dumps(data, default=str).encode(_ENCODING), "application/json; charset=utf-8")

    def _error(self, status: int, message: str) -> None:
        self._json({"error": message}, status)

    def _query(self) -> dict[str, str]:
        return {k: v[-1] for k, v in parse_qs(urlsplit(self.path).query).items()}

    # ----- routing -------------------------------------------------------------------------------------------

    def do_GET(self) -> None:
        if not self._host_ok():
            return self._error(HTTPStatus.FORBIDDEN, "host not allowed")
        route = urlsplit(self.path).path
        q = self._query()
        w = self.server.watcher
        try:
            if route == "/api/snapshot":
                return self._json(w.snapshot())
            if route == "/api/stream":
                return self._stream()
            if route == "/api/artifacts":
                return self._json({"artifacts": w.artifacts_at()})
            if route == "/api/artifact":
                return self._json(self._artifact(q))
            if route == "/api/diff":
                return self._json(artifacts.diff(w.session_dir, q.get("a", ""), q.get("b", "")))
            if route == "/api/conversation":
                rec = w.conversation(q.get("call_id", ""))
                return (
                    self._json(rec)
                    if rec is not None
                    else self._error(HTTPStatus.NOT_FOUND, "no conversation recorded")
                )
            return self._error(HTTPStatus.NOT_FOUND, "not found")
        except PermissionError:
            return self._error(HTTPStatus.FORBIDDEN, "path not allowed")
        except FileNotFoundError:
            return self._error(HTTPStatus.NOT_FOUND, "no such file")
        except ValueError as exc:
            return self._error(HTTPStatus.BAD_REQUEST, str(exc))

    def do_POST(self) -> None:
        if not self._host_ok():
            return self._error(HTTPStatus.FORBIDDEN, "host not allowed")
        if not self._origin_ok():
            return self._error(HTTPStatus.FORBIDDEN, "origin not allowed")
        route = urlsplit(self.path).path
        if route != "/api/replay":
            return self._error(HTTPStatus.NOT_FOUND, "not found")
        clock = self.server.watcher.clock
        if not clock.replay:
            return self._error(HTTPStatus.CONFLICT, "not in replay mode")
        q = self._query()
        try:
            t = float(q["t"]) if q.get("t") else None
            speed = float(q["speed"]) if q.get("speed") else None
        except ValueError:
            return self._error(HTTPStatus.BAD_REQUEST, "t and speed must be numbers")
        paused = {"1": True, "true": True, "0": False, "false": False}.get(q.get("paused", "").lower())
        with self.server.watcher.lock:
            clock.seek(t, speed=speed, paused=paused)
        return self._json(clock.info())

    def _artifact(self, q: dict[str, str]) -> dict:
        try:
            offset = int(q["offset"]) if q.get("offset") else None
            limit = int(q.get("limit") or 500)
        except ValueError as exc:
            raise ValueError("offset and limit must be integers") from exc
        return artifacts.view(
            self.server.watcher.session_dir, q.get("path", ""), q.get("mode") or None, offset, max(1, min(limit, 5000))
        )

    def _stream(self) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        for k, v in _SECURITY_HEADERS.items():
            self.send_header(k, v)
        self.end_headers()
        self.close_connection = True
        w = self.server.watcher
        cursors: dict[str, int] = {}
        snap = w.snapshot(include_streams=False)
        cursors.update(snap["released"])
        version, last_beat = snap["version"], time.monotonic()
        try:
            self._event("hello", {"clock": snap["clock"], "released": cursors})
            while not self.server.closing:
                time.sleep(w.poll_sec)
                delta = w.delta(cursors)
                if delta.get("reset"):
                    self._event("reset", delta)
                    return
                sent = False
                if delta["items"]:
                    self._event("items", delta)
                    sent = True
                if delta["version"] != version or w.clock.replay:
                    version = delta["version"]
                    self._event("view", w.snapshot(include_streams=False))
                    sent = True
                if sent:
                    last_beat = time.monotonic()
                elif time.monotonic() - last_beat > _HEARTBEAT_SEC:
                    self.wfile.write(b": keep-alive\n\n")
                    self.wfile.flush()
                    last_beat = time.monotonic()
        except (BrokenPipeError, ConnectionResetError):
            return

    def _event(self, name: str, data: Any) -> None:
        self.wfile.write(f"event: {name}\ndata: {json.dumps(data, default=str)}\n\n".encode(_ENCODING))
        self.wfile.flush()


def _is_wildcard(host: str) -> bool:
    try:
        return ipaddress.ip_address(host.strip("[]")).is_unspecified
    except ValueError:
        return host == ""


def _is_loopback(host: str) -> bool:
    try:
        return host == "localhost" or ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def _announce(host: str, port: int, session_dir: Path, mode: str) -> None:
    """Print where the Inspector listens; beyond loopback, warn that it has no authentication."""
    if _is_wildcard(host):
        listening = (
            f"listening on all interfaces, port {port}; reach it through a port-forward at "
            f"http://localhost:{port}/api/snapshot"
        )
        exposure = (
            f"The Inspector listens on all interfaces, port {port}, and has no authentication. It serves a request "
            "whose Host header names a loopback address, as a port-forward's does, and so serves this session's "
            "prompts, logs and artifacts to any client on the network that sends `Host: localhost`: the Host check "
            "guards against DNS rebinding and is not authentication."
        )
    else:
        listening = f"http://{host}:{port}/api/snapshot"
        exposure = (
            f"The Inspector is bound to {host}:{port} and has no authentication: anyone who can reach that address can "
            "read this session's prompts, logs and artifacts."
        )
    print(f"Hyperloom Inspector ({mode}): {listening} for {session_dir}", flush=True)
    if not _is_loopback(host):
        log.warning("%s Unless that is intended, bind 127.0.0.1 and reach it with `kubectl port-forward`.", exposure)


@dataclass(frozen=True)
class ServeOptions:
    """What :func:`serve` listens on (*host*, *port*), and how the watcher reads the session (*watch*)."""

    host: str = "127.0.0.1"
    port: int = 8765
    watch: WatchOptions = field(default_factory=WatchOptions)


def serve(session_dir: Path, options: ServeOptions | None = None) -> None:
    """Run the Inspector until interrupted."""
    options = options or ServeOptions()
    watcher = Watcher(Path(session_dir), options.watch)
    watcher.start()
    httpd = InspectorServer((options.host, options.port), watcher)
    _announce(options.host, httpd.server_address[1], session_dir, "replay" if options.watch.replay else "live")
    try:
        with contextlib.suppress(KeyboardInterrupt):  # Ctrl-C is how the Inspector is stopped
            httpd.serve_forever(poll_interval=0.5)
    finally:
        httpd.closing = True
        watcher.stop()
        httpd.server_close()
