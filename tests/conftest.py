# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What the front door's tests share: a stand-in for ``inference_suite resolve``, and a card that needs no machine."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from hyperloom.frontdoor import bench, card, launch


@pytest.fixture
def suite(monkeypatch):
    """Stands in for ``python -m inference_suite resolve``, which reads recipe sources over the network.

    It answers a query as the suite's default table does: a base launch with ``state["args"]`` and ``state["env"]``
    and the tensor-parallel size the query gave, or 1. ``state["fail"]`` makes it refuse with those words. ``calls``
    holds the argv of each run, and ``queries`` what each was asked. The machine's card is ``testcard``, 8 of them.
    """
    held = SimpleNamespace(calls=[], queries=[], state={"fail": None, "args": ["--base-flag", "1"], "env": {"BASE": "1"}})

    def run(argv, environ):
        held.calls.append(list(argv))
        if held.state["fail"]:
            return subprocess.CompletedProcess(argv, 2, "", held.state["fail"])
        asked = json.loads(Path(argv[argv.index("--query") + 1]).read_text())
        held.queries.append(asked)
        tp = asked["tp"] or 1
        record = {
            "schema": launch.SCHEMA,
            "source": {"kind": "user_file" if "--user-file" in argv else "default_table"},
            "framework": asked["framework"],
            "entrypoint": list(launch.ENTRYPOINTS[asked["framework"]]),
            "model": {"id": asked["model_id"], "path": None},
            "topology": {"tp": tp, "ep": 1},
            "args": [*held.state["args"], launch.TP_FLAG[asked["framework"]], str(tp)],
            "env": dict(held.state["env"]),
            "golden_al": None,
            "runner_owned": {"args": ["--host", "--port", "--model", "--served-model-name"], "env": ["CUDA_VISIBLE_DEVICES"]},
        }
        Path(argv[argv.index("--out") + 1]).write_text(json.dumps(record))
        return subprocess.CompletedProcess(argv, 0, "sha256:0\n", "")

    monkeypatch.setattr(launch, "run_suite", run)
    # The stand-in's base launch is not a whole one, so the suite's own digest of it is stood in for too.
    monkeypatch.setattr(bench, "base_digest", lambda document: "sha256:" + "0" * 64)
    monkeypatch.setattr(card, "read", lambda: card.Card(label="testcard", gfx="gfx950", memory_mib=1000, count=8))
    return held
