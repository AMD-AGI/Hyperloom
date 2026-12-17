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

Three more commands stand for what a flow's merge asks of the engine. The engine does not have them yet: their
names, their options and the records they leave are the ones it is to be built to, and they follow it.

- ``export --config C``: the kept tree of a finished campaign as something that travels. It records that it was
  asked and at which commit, leaves its own ``export.json`` in the session, and exits with
  ``STAND_IN_EXPORT_CODE``.
- ``lay --config C --from SESSION``: a start laid before a campaign begins: the tree is put back on its first
  commit, and a commit of that session's kept tree is made on it; with the word ``installed`` for the session,
  the tree is left on its first commit. The session's ``start.json``
  names the laid commit and its tree. It exits with ``STAND_IN_LAY_CODE``; a tree that is no repository is
  refused (2).
- ``merge --config C --onto SESSION --add SESSION [--start SESSION]``: one addition merged onto a base, in the
  session ``C`` names. ``STAND_IN_MERGE`` says what became of the addition, in the engine's words (``MERGES``),
  and the session is left as a campaign's at its end: the kept launch, the kept commit, a checkpoint, an export
  of its own, where it began (``start.json``), and the outcome in ``merge.json``; with a baseline and a row
  when the two trees were measured (``kept``, ``dropped``). ``STAND_IN_MERGE_CODE`` is its exit when it is not
  0: 2 refused, 3 a tree that could not be put back, 73 another process holds the session, 75 cut at its
  deadline; nothing of an end is written then. A named session with no export is refused (2).
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

#: What ``STAND_IN_MERGE`` may say became of a merge's addition: kept; dropped, as not ahead of the base; a
#: conflict in the trees or the settings; unmeasured, the comparison judged nothing; not integrated, the engine
#: declined it before anything was merged; nothing to add, its campaign kept nothing.
MERGES = ("kept", "dropped", "conflict", "unmeasured", "not_integrated", "nothing_to_add")

STAND_IN = """
import json, os, subprocess, sys
from pathlib import Path

argv = sys.argv[1:]
assert argv[0] in ("launch", "restore", "export", "lay", "merge") and argv[1] == "--config", argv
config = json.loads(Path(argv[2]).read_text())
session = Path(config["session_root"])
session.mkdir(parents=True, exist_ok=True)


def git(*words):
    return subprocess.run(["git", "-C", config["workspace_root"], *words], capture_output=True, text=True).stdout.strip()


def named(flag):
    return argv[argv.index(flag) + 1] if flag in argv else None


def record(stem, done):
    (session / f"{stem}-{len(list(session.glob(stem + '-*.json'))) + 1}.json").write_text(json.dumps(done))


def kept_launch(of, otherwise):
    try:
        return json.loads((Path(of) / "workspace_config.json").read_text())["workspace_config"]
    except (OSError, ValueError, KeyError):
        return otherwise


if argv[0] == "export":
    code = int(os.environ.get("STAND_IN_EXPORT_CODE", "0"))
    record("export", {"argv": argv, "head": git("rev-parse", "HEAD"), "launches": len(list(session.glob("seen-*.json")))})
    if code == 0:
        (session / "export.json").write_text(json.dumps({"head": git("rev-parse", "HEAD")}))
    print("stand-in engine: export " + ("refused" if code else "written"), flush=True)
    sys.exit(code)
if argv[0] == "lay":
    code = int(os.environ.get("STAND_IN_LAY_CODE", "0"))
    tree, start = Path(config["workspace_root"]), named("--from")
    start = None if start == "installed" else start  # the word, for the tree as installed
    done = {"argv": argv, "repository": (tree / ".git").is_dir(), "from": start,
            "launches": len(list(session.glob("seen-*.json")))}
    code = code or (0 if done["repository"] else 2)
    if code == 0:
        git("reset", "-q", "--hard", git("rev-list", "--max-parents=0", "HEAD").split()[-1])
        git("clean", "-qfd")
        if start:
            (tree / "laid_from.py").write_text("# the kept tree of the session a campaign starts from" + chr(10))
            git("add", "-A")
            git("commit", "-q", "-m", "the start's kept tree")
        done["head"] = git("rev-parse", "HEAD")
        (session / "start.json").write_text(json.dumps({"head": done["head"], "tree": git("rev-parse", "HEAD^{tree}")}))
    record("lay", done)
    print("stand-in engine: lay " + ("refused" if code else "laid " + (start or "the tree as installed")), flush=True)
    sys.exit(code)
if argv[0] == "merge":
    code = int(os.environ.get("STAND_IN_MERGE_CODE", "0"))
    became = os.environ.get("STAND_IN_MERGE", "kept")
    tree, onto, add, start = Path(config["workspace_root"]), named("--onto"), named("--add"), named("--start")
    record("merge", {"argv": argv, "config": config, "repository": (tree / ".git").is_dir(), "onto": onto, "add": add,
                     "start": start, "git": {k: v for k, v in os.environ.items() if k.startswith("GIT_")}})
    bare = [s for s in (onto, add, start) if s and not (Path(s) / "export.json").is_file()]
    if bare and code == 0:
        code = 2
        print("stand-in engine: merge refused: no export in " + ", ".join(bare), flush=True)
    if code != 0:
        print(f"stand-in engine: merge exited {code}", flush=True)
        sys.exit(code)
    began = {"server_flags": config.get("server_flags", ""), "server_env": config.get("server_env", {})}
    base, kept = kept_launch(onto, began), kept_launch(onto, began)
    rows = [{"iteration": "0", "decision": "BASELINE", "metric": "1000.0", "change": "the base, before the addition"}]
    outcome = {"onto": onto, "add": add, "start": start, "outcome": became, "reason": "", "ab": None}
    (session / "start.json").write_text(json.dumps({"head": git("rev-parse", "HEAD"), "tree": git("rev-parse", "HEAD^{tree}")}))
    if became == "kept":
        # The addition's own words: what its campaign added to the flags it began with, on top of the base's.
        try:
            before = json.loads((Path(add) / "seen-1.json").read_text())["config"].get("server_flags", "")
        except (OSError, ValueError, KeyError):
            before = ""
        own = kept_launch(add, began).get("server_flags", "")
        own = own[len(before):] if own.startswith(before) else own
        kept = {**base, "server_flags": (base.get("server_flags", "") + " " + own.strip()).strip()}
        (tree / "merged.py").write_text("# what the addition kept" + chr(10))
        git("add", "-A")
        git("commit", "-q", "-m", "the merged tree")
        rows.append({"iteration": "1", "decision": "KEEP", "metric": "1100.0", "change": "merge — the addition"})
        outcome["ab"] = {"base": 1000.0, "candidate": 1100.0, "gain_pct": 10.0, "pairs": 3, "floor_pct": 2.0}
    elif became == "dropped":
        rows.append({"iteration": "1", "decision": "REVERT", "metric": "1000.0", "change": "merge — the addition"})
        outcome.update(reason="the candidate is not ahead of the base in every pair",
                       ab={"base": 1000.0, "candidate": 1000.0, "gain_pct": 0.0, "pairs": 3, "floor_pct": 2.0})
    elif became == "conflict":
        outcome.update(reason="the addition's change does not merge", paths=["engine/model.py"], keys=["--max-num-seqs"])
    elif became == "not_integrated":
        outcome.update(reason="both campaigns changed the package", package="a-package")
    measured = became in ("kept", "dropped")
    (session / "workspace_config.json").write_text(json.dumps({"workspace_config": kept}))
    (session / "kept.json").write_text(json.dumps({"workspace": git("rev-parse", "HEAD")}))
    (session / "session.json").write_text(json.dumps(
        {"baseline": 1000.0, "best_metric": 1100.0 if became == "kept" else 1000.0, "iteration": len(rows) - 1,
         "lessons": rows} if measured else {"lessons": []}))
    (session / "checkpoints").mkdir(exist_ok=True)
    (session / "checkpoints" / "LATEST").write_text("merge" + chr(10))
    (session / "merge.json").write_text(json.dumps({**outcome, "head": git("rev-parse", "HEAD")}))
    (session / "export.json").write_text(json.dumps({"head": git("rev-parse", "HEAD")}))
    (session / "exit.json").write_text(json.dumps({"schema": "arbor.exit/1", "outcome": "finished", "reason": "test"}))
    print("stand-in engine: merge ended: " + became, flush=True)
    sys.exit(0)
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
"""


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
