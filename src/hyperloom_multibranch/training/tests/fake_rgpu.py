#!/usr/bin/env python3
"""A stand-in for the rgpu command line with the behaviour the training transport relies on, its calls logged to
$RGPU_HOME/calls.jsonl with the owner they ran as. FAKE_RGPU_EXIT sets the exit code a waited run ends with; a number
in $RGPU_HOME/release-fails is how many releases fail before one succeeds. With FAKE_RGPU_EXEC set, a run executes its
command in its source tree on every node in turn, as rgpu would on each (RGPU_OUT, NNODES, NODE_RANK), and the waited
run ends with the last failing node's exit code; FAKE_RGPU_FAIL_HOST names a host whose node smoke check fails."""

import json
import os
import subprocess
import sys
from pathlib import Path

home = Path(os.environ["RGPU_HOME"])
(home / "sessions").mkdir(parents=True, exist_ok=True)
args = sys.argv[1:]
with open(home / "calls.jsonl", "a") as log:
    log.write(json.dumps({"args": args, "owner": os.environ.get("CLAUDE_CODE_SESSION_ID", "")}) + "\n")


def session(sid, state, nodes=None, exclude=()):
    path = home / "sessions" / f"{sid}.json"
    record = json.loads(path.read_text()) if path.exists() else {"id": sid, "node": "fabric-7", "created": 100.0}
    if nodes:
        # The cluster's hosts fabric-7, fabric-8, ...: the first ones the allocation does not exclude.
        free = (f"fabric-{7 + k}" for k in range(64) if f"fabric-{7 + k}" not in exclude)
        record["nodes"] = [next(free) for _ in range(nodes)]
        record["node"] = record["nodes"][0]
    if state == "ready":
        record["ready_at"] = 160.0
    record["state"] = state
    # Written whole, as rgpu's own records are: a reader never sees a half-written file.
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(record))
    tmp.replace(path)


command = args[0]
if command == "alloc" and os.environ.get("FAKE_RGPU_ALLOC_FAILS"):
    print(os.environ["FAKE_RGPU_ALLOC_FAILS"], file=sys.stderr)
    sys.exit(1)
elif command == "alloc":
    # Each allocation is a session of its own: a release still running for the last one never ends the next.
    earlier = len([line for line in (home / "calls.jsonl").read_text().splitlines() if '"alloc"' in line]) - 1
    sid = "do-test" if earlier == 0 else f"do-test{earlier + 1}"
    exclude = args[args.index("--exclude") + 1].split(",") if "--exclude" in args else ()
    session(sid, "pending", int(args[args.index("--nodes") + 1]) if "--nodes" in args else 1, exclude)
    print(f"{sid}: pending on {args[1]} (job 1)")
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
    held = json.loads((home / "sessions" / f"{args[args.index('-s') + 1]}.json").read_text())
    hosts = held.get("nodes") or [f"fabric-{7 + k}" for k in range(nodes)]
    if os.environ.get("FAKE_RGPU_EXEC"):
        runs = sorted((home / "runs").glob("r*")) if (home / "runs").is_dir() else []
        run_id = f"r1128-{len(runs) + 1:06d}-abcd"
    exit_code = 0
    for node in range(nodes):
        # rgpu's layout: node 0's outputs in out/, and after a multi-node run node k's (k > 0) in nodes/<k>/out/
        out = home / "runs" / run_id / ("out" if node == 0 else f"nodes/{node}/out")
        out.mkdir(parents=True, exist_ok=True)
        if os.environ.get("FAKE_RGPU_EXEC"):
            env = {
                **os.environ,
                "RGPU_OUT": str(out),
                "NNODES": str(nodes),
                "NODE_RANK": str(node),
                "FAKE_HOST": hosts[node],
            }
            code = subprocess.run(command_line, cwd=args[args.index("--src") + 1], env=env, check=False).returncode
            exit_code = code or exit_code
            continue
        result = {"command": command_line, "src": args[args.index("--src") + 1], "node": node}
        (out / "result.json").write_text(json.dumps(result))
    (home / "runs" / run_id / "exit_code").write_text(str(exit_code))
    print(run_id)
elif command == "wait":
    recorded = home / "runs" / args[1] / "exit_code"
    if os.environ.get("FAKE_RGPU_EXEC") and recorded.exists():
        sys.exit(int(recorded.read_text()))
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
