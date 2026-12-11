# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What the tests of a run share that is no fixture: the stand-in engine's code, a command line, and where a
run's session is.

The stand-in is a package named as the engine's, whose ``launch`` records what it was given, writes what the test
asks of its end (``STAND_IN_OUTCOME``), and exits with the code the test asks (``STAND_IN_CODE``).
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

STAND_IN = '''
import json, os, sys
from pathlib import Path

argv = sys.argv[1:]
assert argv[0] == "launch" and argv[1] == "--config", argv
config = json.loads(Path(argv[2]).read_text())
session = Path(config["session_root"])
session.mkdir(parents=True, exist_ok=True)
seen = {"argv": argv, "config": config, "ARBOR_ROOT": os.environ.get("ARBOR_ROOT"),
        "PYTHONPATH": os.environ.get("PYTHONPATH", ""),
        "git": {k: v for k, v in os.environ.items() if k.startswith("GIT_")},
        "starts": len(list(session.glob("seen-*.json"))) + 1}
(session / f"seen-{seen['starts']}.json").write_text(json.dumps(seen))
print("stand-in engine: started", flush=True)
outcome = os.environ.get("STAND_IN_OUTCOME", "finished")
if outcome != "none":
    (session / "exit.json").write_text(json.dumps({"schema": "arbor.exit/1", "outcome": outcome, "reason": "test"}))
print("stand-in engine: ended", file=sys.stderr, flush=True)
sys.exit(int(os.environ.get("STAND_IN_CODE", "0")))
'''


def argv(served, *more):
    """A command line of ``hyperloom optimize`` that serves the tree ``served``."""
    return ["--model", "/models/my-model", "--framework", "vllm", "--framework-path", str(served),
            "--server-args", "--max-num-seqs 256", *more]  # fmt: skip


def the_engine() -> Path | None:
    """The real engine's checkout, when this machine has one: the one named, else the tree's own."""
    given = os.environ.get("HYPERLOOM_TEST_ENGINE_ROOT", "").strip()
    for root in (Path(given) if given else None, ROOT / "arbor"):
        if root is not None and (root / "arbor" / "__main__.py").is_file():
            return root
    return None


def session_of(tmp_path) -> Path:
    """The one session a run made in the test's workspace."""
    (found,) = (tmp_path / "workspace" / "my-model").iterdir()
    return found
