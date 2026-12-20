# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Arbor's own Experience KB records end to end, with the copy of Hyperloom-KB Arbor carries: a stubbed campaign's
start adds the end callback when the global KB's URL and token are set, and the callback, run as it is, collects the
campaign into the global KB. The global KB here is a stand-in that answers the requests a collection makes; with it
down, the campaign is unaffected and its records wait in the spool for the next collection."""

from __future__ import annotations

import hashlib
import json
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import yaml

from arbor import triggers
from arbor.collect.kb import service
from arbor.measure import scope as _scope
from arbor.tests.test_iteration_safety import Turn, run, stub, world
from arbor.tests.test_kb import NEEDS_COPY

pytestmark = NEEDS_COPY
TOKEN = "stand-in-token"
METRIC = "total_throughput_per_gpu"
IDENTITY = "inference:test:mi355x:vllm:bf16:m:c1:tp1:tput"


class StandIn(ThreadingHTTPServer):
    """A global KB as a collection sees one: it checks the token, keeps the files and records it is sent, and answers a
    record it already holds as unchanged."""

    def __init__(self, port: int = 0) -> None:
        super().__init__(("127.0.0.1", port), _Requests)
        self.files: dict[str, bytes] = {}
        self.records: dict[str, dict] = {}
        self.schemas: set[str] = set()
        self.refused = 0
        threading.Thread(target=self.serve_forever, daemon=True).start()

    def stop(self) -> None:
        self.shutdown()
        self.server_close()


class _Requests(BaseHTTPRequestHandler):
    server: StandIn

    def log_message(self, *_args) -> None:
        pass

    def _answer(self, status: int, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _body(self) -> bytes:
        return self.rfile.read(int(self.headers.get("Content-Length") or 0))

    def _authorized(self) -> bool:
        if self.headers.get("Authorization") == f"Bearer {TOKEN}":
            return True
        self.server.refused += 1
        self._answer(401, {"error": "unauthorized"})
        return False

    def do_POST(self) -> None:
        if not self._authorized():
            return
        if self.path != "/v1/files/missing":
            self._answer(404, {"error": self.path})
            return
        refs = json.loads(self._body())["files"]
        self._answer(200, {"missing": [ref["sha256"] for ref in refs if ref["sha256"] not in self.server.files]})

    def do_PUT(self) -> None:
        if not self._authorized():
            return
        body = self._body()
        if self.path.startswith("/v1/files/"):
            sha256 = self.path.rsplit("/", 1)[1]
            if hashlib.sha256(body).hexdigest() != sha256:
                self._answer(400, {"error": f"the bytes sent as {sha256} hash otherwise"})
                return
            self.server.files[sha256] = body
            self._answer(200, {"sha256": sha256, "bytes": len(body)})
            return
        if not self.path.startswith("/v1/experiences/"):
            self._answer(404, {"error": self.path})
            return
        sent = json.loads(body)
        experience = sent["experience"]
        missing = [ref for ref in _file_refs(experience) if ref not in self.server.files]
        if missing:
            self._answer(422, {"error": f"files not sent first: {missing}"})
            return
        if "declaration" in sent:
            self.server.schemas.add(experience["schema_ref"])
        status = "unchanged" if self.server.records.get(experience["id"]) == experience else "created"
        self.server.records[experience["id"]] = experience
        self._answer(200, {"status": status, "experience_id": experience["id"]})


def _file_refs(value) -> list[str]:
    """The sha256 of every file a record names."""
    if isinstance(value, dict):
        if {"sha256", "bytes"} <= value.keys():
            return [value["sha256"]]
        return [ref for item in value.values() for ref in _file_refs(item)]
    if isinstance(value, list):
        return [ref for item in value for ref in _file_refs(item)]
    return []


@pytest.fixture()
def global_kb(monkeypatch):
    """The stand-in, named by the two variables a start reads; stopped after the test."""
    kb = StandIn()
    monkeypatch.setattr(service, "DEFAULT_ON", True)
    monkeypatch.setenv(service.GLOBAL[0], f"http://127.0.0.1:{kb.server_port}")
    monkeypatch.setenv(service.GLOBAL[1], TOKEN)
    yield kb
    kb.stop()


def _campaign(tmp_path, monkeypatch, **config) -> tuple[Path, list, dict]:
    """A stubbed two-iteration campaign (a KEEP, then a REVERT) that arbor-v1 takes (an objective it declares, an
    identity with the GPU, its count and the precision, an image digest): its session, and the KB callback its end
    started."""
    cfg, session, ws = world(tmp_path)
    cfg.write_text(json.dumps({**json.loads(cfg.read_text()), "identity": IDENTITY, "gpu_ids": "0", **config}))
    pack = cfg.parent.parent / "packs" / "serve-pack" / "pack.yaml"
    doc = yaml.safe_load(pack.read_text())
    doc["objective"].update(metric=METRIC, unit="tok/s/GPU")
    pack.write_text(yaml.dump(doc))
    ends: list = []
    monkeypatch.setattr(triggers, "SPAWN", lambda argv, **kw: ends.append((argv, kw["env"]))
                        if kw["env"]["ARBOR_EVENT"] == "end" else None)
    stub(monkeypatch, ws, session, [Turn(edit="x = 2", bench={METRIC: 150.0}), Turn(edit="x = 3", bench={METRIC: 90.0})])
    monkeypatch.setattr(_scope, "image_of", lambda config, runner=None: "sha256:" + "a" * 64)
    assert run(cfg, 2) == 0
    [(argv, env)] = [(a, e) for a, e in ends if "arbor.collect kb" in " ".join(a)]
    return session, argv, env


def _collect(argv, env, home: Path) -> None:
    """Run the end callback as the campaign's end ran it; ``home`` holds Hyperloom-KB's spool."""
    subprocess.run(argv, env={**env, "HOME": str(home)}, check=True, timeout=600)


def _collected(session: Path) -> dict:
    return json.loads((session / "collector" / "kb" / "summary.json").read_text())["collect"]


def test_a_campaign_is_collected_into_the_global_kb_and_collecting_again_changes_nothing(global_kb, tmp_path,
                                                                                        monkeypatch):
    session, argv, env = _campaign(tmp_path, monkeypatch)

    _collect(argv, env, tmp_path / "home")
    first = _collected(session)
    _collect(argv, env, tmp_path / "home")
    again = _collected(session)

    assert TOKEN not in " ".join(argv), "the callback names the token's variable, never the token"
    assert (session / service.LOG).is_file()
    assert first["status"] == "collected" and first["counts"]["by_status"] == {"created": 2}, first
    assert again["counts"]["by_status"] == {"unchanged": 2}, again
    assert len(global_kb.records) == 2 and global_kb.refused == 0 and len(global_kb.schemas) == 1
    assert all(ref in global_kb.files for record in global_kb.records.values() for ref in _file_refs(record))


def test_with_the_global_kb_down_the_campaign_is_unaffected_and_the_next_collection_sends_it(global_kb, tmp_path,
                                                                                             monkeypatch):
    session, argv, env = _campaign(tmp_path, monkeypatch)
    port = global_kb.server_port
    global_kb.stop()

    _collect(argv, env, tmp_path / "home")

    spool = tmp_path / "home" / ".cache" / "hyperloom" / "kb-spool"
    assert _collected(session)["status"] == "spooled"
    assert len(list(spool.glob("spool-*.json"))) == 2, "both records wait on disk"

    back = StandIn(port)
    try:
        _collect(argv, env, tmp_path / "home")
        assert len(back.records) == 2 and not list(spool.glob("spool-*.json")), "the next collection sends them"
        assert _collected(session)["counts"]["by_status"] == {"unchanged": 2}
    finally:
        back.stop()
