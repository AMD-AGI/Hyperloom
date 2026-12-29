# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The agentx pack's smoke check: three questions, two right answers needed (P1)."""

from __future__ import annotations

import json
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "packs" / "agentx" / "validator" / "correctness.sh"


def _serve(replies: dict[str, str]):
    """A chat endpoint that answers each question with ``replies[<its first words>]``."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            question = body["messages"][0]["content"]
            reply = next(v for k, v in replies.items() if question.startswith(k))
            out = json.dumps({"choices": [{"message": {"content": reply}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def _run(tmp_path, port: int) -> dict:
    out = tmp_path / "correctness.json"
    env = {"PATH": "/usr/bin:/bin", "PORT": str(port), "MODEL_PATH": "/models/m", "CORRECTNESS_OUTPUT": str(out)}
    subprocess.run(["bash", str(SCRIPT)], env=env, check=True, capture_output=True, timeout=60)
    return json.loads(out.read_text())


@pytest.mark.parametrize(
    "replies, passed, right",
    [
        ({"What is 17": "42", "What is 9": "63", "What is 144": "Answer: 12"}, True, 3),
        (
            {
                "What is 17": "]<]minimax[>[<tool_call>",
                "What is 9": "]<]minimax[>[<tool_call>\n2 + 4 = 4",
                "What is 144": "4",
            },
            False,
            0,
        ),
        ({"What is 17": "]<]minimax[>[<tool_call>\n42", "What is 9": "9 * 7 = 63", "What is 144": "1 2"}, True, 2),
    ],
)
def test_a_garbled_model_fails_and_one_glitch_does_not(tmp_path, replies, passed, right):
    server = _serve(replies)
    try:
        result = _run(tmp_path, server.server_port)
    finally:
        server.shutdown()
    assert result["passed"] is passed and result["right"] == right
    assert [a["want"] for a in result["answers"]] == [42, 63, 12]
    assert ("error" in result) is (not passed)


def test_a_server_that_does_not_answer_fails(tmp_path):
    result = _run(tmp_path, 9)  # nothing listens there
    assert result["passed"] is False and "unreachable" in result["error"]
