# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import http.client
import json
import logging
import subprocess
import threading
import time
from pathlib import Path
from urllib.parse import quote

import pytest

from hyperloom_multibranch.inspector import server as server_mod
from hyperloom_multibranch.inspector import watcher as watcher_mod
from hyperloom_multibranch.inspector.server import InspectorServer, ServeOptions
from hyperloom_multibranch.inspector.tests.conftest import FAKE_KEY, copy_of
from hyperloom_multibranch.inspector.tests.test_watcher import record_scheduler
from hyperloom_multibranch.inspector.watcher import Watcher, WatchOptions
from hyperloom_multibranch.scheduling.layout import SessionLayout

LOG = "MB-logs/branch.log"
CONFIGS = ("MB-toolbox/a/launch.yaml", "MB-toolbox/b/launch.yaml")
TRACE = "MB-toolbox/a/rank0.pt.trace.json.gz"


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def session_dir(ran_session, tmp_path) -> Path:
    """The run, with a secret in a decision's reason, a log and the ``.env`` beside it, and files to view and diff."""
    session = copy_of(ran_session, tmp_path)
    decisions = SessionLayout(session).decisions
    last = json.loads(decisions.read_text(encoding="utf-8").splitlines()[-1])
    with decisions.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({**last, "reason": f"key {FAKE_KEY}"}) + "\n")
    _write(session / LOG, f"Error: model refused\nANTHROPIC_API_KEY={FAKE_KEY}\n")
    _write(session / ".env", f"ANTHROPIC_API_KEY={FAKE_KEY}\n")
    _write(session / CONFIGS[0], "tp: 4\nenv:\n  A: '1'\n")
    _write(session / CONFIGS[1], "tp: 4\nenv:\n  A: '2'\n")
    _write(session / TRACE, "\x1f\x8b fake")
    return session


def _decision_times(session: Path) -> list[float]:
    """The distinct times the session recorded decisions at, in order: several decisions can share one."""
    rows = SessionLayout(session).decisions.read_text(encoding="utf-8").splitlines()
    return sorted({json.loads(row)["at"] for row in rows})


def _start(session_dir, replay=False, host="127.0.0.1"):
    watcher = Watcher(session_dir, WatchOptions(replay=replay, poll_sec=0.05))
    watcher.poll()
    httpd = InspectorServer((host, 0), watcher)
    threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    return httpd


def _stop(httpd):
    httpd.closing = True
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture
def server(session_dir):
    httpd = _start(session_dir)
    yield httpd
    _stop(httpd)


@pytest.fixture
def replay_server(session_dir):
    httpd = _start(session_dir, replay=True)
    yield httpd
    _stop(httpd)


@pytest.fixture(autouse=True)
def modern_root(tmp_path, monkeypatch):
    """Where the page's build lives for this test; empty unless a test writes one, whatever the tree holds."""
    root = tmp_path / "modern"
    monkeypatch.setattr(server_mod, "_modern_root", lambda: root)
    return root


def _build_modern(root):
    (root / "assets").mkdir(parents=True)
    (root / "index.html").write_text(
        '<!doctype html><title>modern</title><script type="module" src="./assets/index-Ab_1.js">'
    )
    (root / "assets" / "index-Ab_1.js").write_text("console.log(1)")
    (root / "assets" / "logo-x9.svg").write_text("<svg/>")
    (root / "assets" / "index-Ab_1.js.map").write_text("{}")
    (root / "secret.js").write_text("no")


def _get(httpd, path, method="GET", host=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=5)
    conn.request(method, path, headers={"Host": host or f"127.0.0.1:{httpd.server_address[1]}", **(headers or {})})
    resp = conn.getresponse()
    body = resp.read()
    conn.close()
    return resp.status, body, resp


def test_snapshot_is_served_redacted(server):
    status, body, resp = _get(server, "/api/snapshot")
    assert status == 200
    assert resp.getheader("X-Content-Type-Options") == "nosniff"
    snap = json.loads(body)
    assert snap["tests"] and snap["streams"]["decision"] and snap["run"]["manifest"]["session_id"]
    assert FAKE_KEY.encode() not in body


@pytest.mark.parametrize("path", ["../../etc/passwd", ".env", "/etc/passwd", "MB-logs/../.env"])
def test_artifact_path_jail(server, path):
    status, body, _ = _get(server, "/api/artifact?path=" + quote(path))
    assert status in (403, 404)
    assert FAKE_KEY.encode() not in body


@pytest.fixture
def archived(session_dir):
    """A session package an earlier release zipped into ``archive``, a secret stored in it uncompressed."""
    import zipfile

    (session_dir / "archive").mkdir()
    with zipfile.ZipFile(session_dir / "archive" / "package.zip", "w", compression=zipfile.ZIP_STORED) as z:
        z.writestr(".env", f"ANTHROPIC_API_KEY={FAKE_KEY}\n")
    return session_dir


@pytest.mark.parametrize(
    "query",
    ["/api/artifact?path=archive/package.zip", f"/api/diff?a=archive/package.zip&b={LOG}"],
)
def test_an_archive_is_listed_but_its_bytes_are_never_served(archived, query):
    httpd = _start(archived)
    try:
        status, body, _ = _get(httpd, query)
        listed = json.loads(_get(httpd, "/api/artifacts")[1])["artifacts"]
    finally:
        _stop(httpd)
    assert FAKE_KEY.encode() not in body
    assert status != 200 or json.loads(body)["mode"] == "meta"
    assert [a["type"] for a in listed if a["path"] == "archive/package.zip"] == ["binary"]


def test_foreign_host_header_is_refused(server):
    status, _, _ = _get(server, "/api/snapshot", host="evil.example:8765")
    assert status == 403


def test_log_artifact_is_redacted_and_followable(server):
    status, body, _ = _get(server, f"/api/artifact?path={LOG}")
    assert status == 200
    rec = json.loads(body)
    assert "model refused" in rec["text"] and FAKE_KEY not in rec["text"]
    status, body, _ = _get(server, f"/api/artifact?path={LOG}&offset={rec['end']}")
    assert json.loads(body)["text"] == ""


def test_trace_is_metadata_only(server):
    rec = json.loads(_get(server, f"/api/artifact?path={TRACE}")[1])
    assert rec["mode"] == "meta" and "text" not in rec


def test_config_diff(server):
    a, b = CONFIGS
    rec = json.loads(_get(server, f"/api/diff?a={quote(a)}&b={quote(b)}")[1])
    assert ["replace", 3, "  A: '1'", 3, "  A: '2'"] in rec["rows"]


def test_artifact_index_and_conversation(server):
    paths = {a["path"] for a in json.loads(_get(server, "/api/artifacts")[1])["artifacts"]}
    assert "MB-manifest.json" in paths and ".env" not in paths
    conv = json.loads(_get(server, "/api/conversation?call_id=0")[1])
    assert conv["call_id"] == 0 and conv["prompt"]
    assert _get(server, "/api/conversation?call_id=999")[0] == 404
    assert _get(server, "/api/conversation?call_id=nope")[0] == 400
    assert _get(server, "/api/conversation?call_id=")[0] == 400


def test_replay_control_only_in_replay(server, replay_server, session_dir):
    assert _get(server, "/api/replay?t=1", method="POST")[0] == 409
    first = _decision_times(session_dir)[0]
    status, body, _ = _get(replay_server, f"/api/replay?t={first}&paused=1", method="POST")
    assert status == 200 and json.loads(body)["now"] == first
    snap = json.loads(_get(replay_server, "/api/snapshot")[1])
    assert {d["at"] for d in snap["streams"]["decision"]} == {first}


@pytest.mark.parametrize(
    ("origin", "status"),
    [
        ("http://evil.example", 403),
        ("null", 403),
        ("https://localhost:8765", 403),
        ("http://localhost:3000", 200),
        (None, 200),
    ],
)
def test_replay_control_refuses_a_page_of_another_origin(replay_server, origin, status):
    headers = {"Origin": origin} if origin else {}
    assert _get(replay_server, "/api/replay?t=1&paused=1", method="POST", headers=headers)[0] == status


@pytest.mark.parametrize(("host", "warned"), [("127.0.0.1", False), ("0.0.0.0", True)])
def test_a_bind_beyond_loopback_is_announced_and_warned_about(session_dir, monkeypatch, capsys, caplog, host, warned):
    monkeypatch.setattr(InspectorServer, "serve_forever", lambda self, poll_interval=0.5: None)
    server_mod.serve(session_dir, ServeOptions(host=host, port=0))
    started = capsys.readouterr().out
    warnings = " ".join(r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)
    assert ("all interfaces" in started) == warned
    assert ("port-forward" in started and "http://localhost:" in started) == warned
    assert ("no authentication" in warnings and "Host: localhost" in warnings) == warned


def test_a_wildcard_bind_serves_loopback_host_names_only(session_dir):
    httpd = _start(session_dir, host="0.0.0.0")
    try:
        statuses = {host: _get(httpd, "/api/snapshot", host=host)[0] for host in ("localhost", "192.0.2.10", "0.0.0.0")}
    finally:
        _stop(httpd)
    assert statuses == {"localhost": 200, "192.0.2.10": 403, "0.0.0.0": 403}


def _subscribe(httpd):
    """A connection to the server's event stream and a function that reads its next event."""
    conn = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=5)
    conn.request("GET", "/api/stream", headers={"Host": "localhost"})
    resp = conn.getresponse()
    assert resp.getheader("Content-Type") == "text/event-stream"

    def next_event():
        name = None
        while True:
            line = resp.fp.readline().decode().rstrip("\n")
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                return name, json.loads(line[6:])

    return conn, next_event


def test_sse_sends_hello_then_items_then_reset(replay_server, session_dir):
    times = _decision_times(session_dir)
    _get(replay_server, f"/api/replay?t={times[0]}&paused=1", method="POST")
    conn, next_event = _subscribe(replay_server)

    assert next_event()[0] == "hello"
    _get(replay_server, f"/api/replay?t={times[1]}", method="POST")
    seen = {}
    while "items" not in seen:
        name, data = next_event()
        seen[name] = data
    assert {d["at"] for d in seen["items"]["items"]["decision"]} == {times[1]}
    _get(replay_server, f"/api/replay?t={times[0] - 1}", method="POST")
    while (event := next_event())[0] != "reset":
        pass
    conn.close()


def test_serve_never_puts_its_files_in_the_session(session_dir, monkeypatch):
    monkeypatch.setattr(InspectorServer, "serve_forever", lambda self, poll_interval=0.5: None)
    before = sorted(p for p in session_dir.rglob("*"))
    server_mod.serve(session_dir, ServeOptions(port=0))
    assert sorted(p for p in session_dir.rglob("*")) == before


def test_a_scheduler_that_ends_reaches_the_page_though_no_file_of_the_session_changes(session_dir, monkeypatch):
    monkeypatch.setattr(watcher_mod, "_METRIC_EVERY_SEC", float("inf"))
    scheduler = subprocess.Popen(["sleep", "60"])
    record_scheduler(session_dir, scheduler.pid, time.time())
    httpd = _start(session_dir)
    try:
        assert json.loads(_get(httpd, "/api/snapshot")[1])["run"]["ended_at"] is None
        conn, next_event = _subscribe(httpd)
        assert next_event()[0] == "hello"
        scheduler.kill()
        scheduler.wait()
        httpd.watcher.poll()
        name, view = next_event()
        conn.close()
    finally:
        scheduler.kill()
        _stop(httpd)
    assert name == "view" and view["run"]["scheduler"]["state"] == "ended" and view["run"]["ended_at"] is not None


@pytest.mark.parametrize("route", ["/", "/index.html"])
def test_the_build_is_served_at_root(server, modern_root, route):
    _build_modern(modern_root)
    status, body, resp = _get(server, route)
    assert status == 200
    assert resp.getheader("Content-Type").startswith("text/html")
    assert b"<title>modern</title>" in body
    # Scripts run only from files (the CSP has no 'unsafe-inline' for scripts).
    assert "script-src 'self';" in resp.getheader("Content-Security-Policy")


def test_without_a_build_root_says_how_to_build_it(server):
    status, body, resp = _get(server, "/")
    assert status == 503
    assert resp.getheader("Content-Type").startswith("text/plain")
    assert b"npm run build" in body
    # An install pip built without Node has no frontend/ to build in, and neither has an sdist built that way: only
    # a source checkout with Node, or the release, brings the UI back.
    assert b"install it again from a source checkout" in body and b"sdist" in body
    assert _get(server, "/assets/index-Ab_1.js")[0] == 404


def test_build_assets_are_served_immutable(server, modern_root):
    _build_modern(modern_root)
    status, body, resp = _get(server, "/assets/index-Ab_1.js")
    assert (status, body) == (200, b"console.log(1)")
    assert resp.getheader("Content-Type").startswith("text/javascript")
    assert "immutable" in resp.getheader("Cache-Control")
    assert resp.getheader("X-Content-Type-Options") == "nosniff"
    status, _, resp = _get(server, "/assets/logo-x9.svg")
    assert (status, resp.getheader("Content-Type")) == (200, "image/svg+xml")


@pytest.mark.parametrize(
    "route",
    [
        "/assets/missing.js",
        "/assets/index-Ab_1.js.map",
        "/assets/../secret.js",
        "/assets/%2e%2e/secret.js",
        "/assets/sub/index-Ab_1.js",
        "/assets/.hidden.js",
        "/assets/index.html",
        "/secret.js",
        "/modern/index.html",
        "/static/modern/assets/index-Ab_1.js",
        "/app.js",
        "/index.py",
        "/../server.py",
    ],
)
def test_only_files_of_the_build_are_served(server, modern_root, route):
    _build_modern(modern_root)
    assert _get(server, route)[0] == 404


def test_favicon_is_empty_not_missing(server):
    status, body, _ = _get(server, "/favicon.ico")
    assert (status, body) == (204, b"")


def test_the_build_is_found_in_the_installed_package(monkeypatch):
    monkeypatch.undo()
    assert server_mod._modern_root().parent.name == "static"
    assert Path(str(server_mod._modern_root())).parent.parent == Path(server_mod.__file__).parent
