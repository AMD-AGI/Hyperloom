# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What the tests of a run share that is no fixture: the stand-in engine's code, a command line, and where a
run's session is.

The stand-in is a package named as the engine's, whose ``launch`` records what it was given, writes what the test
asks of its end (``STAND_IN_OUTCOME``), and exits with the code the test asks (``STAND_IN_CODE``). Its ``restore``
records what it was given and whether the served tree was a repository then, and exits with ``STAND_IN_RESTORE_CODE``.
With ``STAND_IN_NOTHING`` its campaign measures nothing: its session record holds no baseline.
With ``STAND_IN_LAYS_IN`` its ``launch`` lays a tree in at its start, as the engine does for a campaign that was
handed over. With ``STAND_IN_KEPT`` its campaign keeps a launch: the flags it began with and those words, as the engine
records a kept launch, with a baseline and one kept change in its session record.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

STAND_IN = '''
import json, os, sys
from pathlib import Path

argv = sys.argv[1:]
assert argv[0] in ("launch", "restore") and argv[1] == "--config", argv
config = json.loads(Path(argv[2]).read_text())
session = Path(config["session_root"])
session.mkdir(parents=True, exist_ok=True)
if argv[0] == "restore":
    tree = Path(config["workspace_root"])
    code = int(os.environ.get("STAND_IN_RESTORE_CODE", "0"))
    done = {"argv": argv, "repository": (tree / ".git").is_dir(), "owed": sorted(p.name for p in (tree / ".git").glob("hyperloom-*")),
            "launches": len(list(session.glob("seen-*.json"))), "git": {k: v for k, v in os.environ.items() if k.startswith("GIT_")}}
    (session / f"restore-{len(list(session.glob('restore-*.json'))) + 1}.json").write_text(json.dumps(done))
    if code == 0:
        (tree / "laid_in.py").write_text("# what the campaign kept" + chr(10))
    print("stand-in engine: restore " + ("refused" if code else "laid the checkpoint in"), flush=True)
    sys.exit(code)
seen = {"argv": argv, "config": config, "ARBOR_ROOT": os.environ.get("ARBOR_ROOT"),
        "PYTHONPATH": os.environ.get("PYTHONPATH", ""),
        "git": {k: v for k, v in os.environ.items() if k.startswith("GIT_")},
        "host": {k: os.environ.get(k) for k in ("ROCM_PATH", "VLLM_ROCM_USE_AITER", "PYTHON")},
        "path_first": os.environ.get("PATH", "").split(os.pathsep)[0],
        "starts": len(list(session.glob("seen-*.json"))) + 1}
(session / f"seen-{seen['starts']}.json").write_text(json.dumps(seen))
print("stand-in engine: started", flush=True)
# An engine that lays a hand-over's tree in at its start: the tree moves to another commit, and it says so.
if os.environ.get("STAND_IN_LAYS_IN"):
    import subprocess
    tree = Path(config["workspace_root"])
    (tree / "laid_in.py").write_text("# what the campaign kept" + chr(10))
    for step in (["add", "-A"], ["commit", "-q", "-m", "the campaign's tree"]):
        subprocess.run(["git", "-C", str(tree), *step], check=True)
    print("stand-in engine: restored the hand-over's tree", flush=True)
# A campaign that kept a launch: the words of STAND_IN_KEPT added to the flags it began with.
if os.environ.get("STAND_IN_KEPT"):
    kept = {"server_flags": (config.get("server_flags", "") + " " + os.environ["STAND_IN_KEPT"]).strip(),
            "server_env": config.get("server_env", {})}
    (session / "workspace_config.json").write_text(json.dumps({"workspace_config": kept}))
    # And its records say so, as the engine's do: a baseline and one kept change, a tenth faster.
    rows = [{"iteration": "0", "decision": "BASELINE", "metric": "1000.0", "change": "baseline measurement"},
            {"iteration": "1", "decision": "KEEP", "metric": "1100.0", "change": "m-kept — added " + os.environ["STAND_IN_KEPT"]}]
    (session / "session.json").write_text(json.dumps({"baseline": 1000.0, "best_metric": 1100.0, "iteration": 1, "lessons": rows}))
# A campaign whose every measurement failed: the engine's record of its session holds no baseline.
if os.environ.get("STAND_IN_NOTHING"):
    (session / "session.json").write_text(json.dumps({"lessons": []}))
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
