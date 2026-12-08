#!/usr/bin/env python3
"""A stand-in for the rgpu command line with the behaviour the training transport relies on, its calls logged to
$RGPU_HOME/calls.jsonl with the owner they ran as. FAKE_RGPU_EXIT sets the exit code a waited run ends with; a number
in $RGPU_HOME/release-fails is how many releases fail before one succeeds."""

import json
import os
import sys
from pathlib import Path

home = Path(os.environ["RGPU_HOME"])
(home / "sessions").mkdir(parents=True, exist_ok=True)
args = sys.argv[1:]
with open(home / "calls.jsonl", "a") as log:
    log.write(json.dumps({"args": args, "owner": os.environ.get("CLAUDE_CODE_SESSION_ID", "")}) + "\n")


def session(sid, state):
    (home / "sessions" / f"{sid}.json").write_text(json.dumps({"id": sid, "state": state, "node": "fabric-7"}))


command = args[0]
if command == "alloc":
    session("do-test", "pending")
    print(f"do-test: pending on {args[1]} (job 1)")
elif command == "wait" and args[1].startswith("do-"):
    session(args[1], "ready")
elif (
    command == "run"
    and int(os.environ.get("FAKE_RGPU_BUSY", "0"))
    > len([line for line in (home / "calls.jsonl").read_text().splitlines() if '"run"' in line]) - 1
):
    print(
        "rgpu: primus-hyperloom/hyperloom is in use by running run(s) r1 and the code changed (3 item(s)).",
        file=sys.stderr,
    )
    sys.exit(1)
elif command == "run":
    run_id = "r1128-000001-abcd"
    nodes = int(args[args.index("--nodes") + 1]) if "--nodes" in args else 1
    command_line = args[args.index("--") + 1 :]
    for node in range(nodes):
        # rgpu's layout: node 0's outputs in out/, and after a multi-node run every node's in nodes/<k>/out/
        outs = [home / "runs" / run_id / "out"] if node == 0 else []
        outs += [home / "runs" / run_id / "nodes" / str(node) / "out"] if nodes > 1 else []
        for out in outs:
            out.mkdir(parents=True, exist_ok=True)
            result = {"command": command_line, "src": args[args.index("--src") + 1], "node": node}
            (out / "result.json").write_text(json.dumps(result))
    print(run_id)
elif command == "wait":
    sys.exit(int(os.environ.get("FAKE_RGPU_EXIT", "0")))
elif command == "kill":
    pass
elif command == "release":
    failing = home / "release-fails"
    left = int(failing.read_text()) if failing.exists() else 0
    if left:
        failing.write_text(str(left - 1))
        sys.exit(1)
    session(args[1], "ended")
