#!/bin/bash
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
# gray-parrot's device service at a program's exit, on a ROCm GPU: graph_probe (a HIP program linking ruppell's marker
# library, as native programs that mark their steps do) under RUPPELL_DEVICE_COUNTERS=activity must exit cleanly and
# leave records ruppell reads: a meta.json, every step, device readings. Before 0.12.1 it died of SIGSEGV at exit,
# the HSA runtime shut down while the sampler still read (docs/limitations.md).
#
#   bash tests/gp/device_exit_check.sh BUILD_DIR [STEPS]      (BUILD_DIR: runtime/build.sh's, with graph_probe)
#
# Exit 0 when it holds, 1 when it does not (the program's log's tail printed), 2 on a usage error.
set -uo pipefail
B=${1:-}
N=${2:-20}
[ -n "$B" ] && [ -x "$B/graph_probe" ] || { echo "usage: device_exit_check.sh BUILD_DIR [STEPS] (no graph_probe in '$B')"; exit 2; }
R=$(cd "$(dirname "$0")/../.." && pwd)
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
RUPPELL_DEVICE_COUNTERS=activity PYTHONPATH="$R/python${PYTHONPATH:+:$PYTHONPATH}" \
    timeout -k 10 300 python3 -m ruppell run --build "$B" --out "$out/run" -- "$B/graph_probe" "$N" < /dev/null > "$out/log" 2>&1
rc=$?
PYTHONPATH="$R/python${PYTHONPATH:+:$PYTHONPATH}" python3 - "$out/run" "$rc" "$N" <<'PY'
import json, os, sys

from ruppell.engine import Analysis, Proc, process_dirs

run, rc, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
fails = [] if rc == 0 else [f"exit status {rc}" + (" (SIGSEGV)" if rc in (139, 245) else "")]
try:
    pds = [d for d in process_dirs(run) if os.path.exists(os.path.join(d, "meta.json"))]
except Exception as e:  # noqa: BLE001  (no records at all)
    pds, fails = [], fails + [f"no records: {e}"]
if not pds:
    fails.append("no process wrote meta.json")
for d in pds:
    m = json.load(open(os.path.join(d, "meta.json"))).get("counters") or {}
    dev = m.get("device") if isinstance(m.get("device"), dict) else {}
    a = Analysis(Proc(d))
    steps = len(a.step_list)
    if not dev.get("samples"):
        fails.append(f"{os.path.basename(d)}: no device readings ({dev.get('refused') or 'none'})")
    if steps < n:
        fails.append(f"{os.path.basename(d)}: {steps} steps, want {n}")
    print(f"{os.path.basename(d)}: exit status {rc}, {len(a.proc.d)} dispatches, {steps} steps, "
          f"{dev.get('samples')} device readings at {dev.get('rate_hz')} Hz")
print("device exit check:", ("FAIL: " + "; ".join(fails)) if fails else "ok")
sys.exit(1 if fails else 0)
PY
st=$?
[ $st -ne 0 ] && { echo "--- the program's log, last lines:"; tail -15 "$out/log"; }
exit $st
