#!/bin/bash
# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# A workflow driven by Snakemake: run it, look at it, or give a round its go-ahead.
#
#   flow.sh run    <spec> [poll seconds]       drive the workflow; start it again to resume
#   flow.sh status <spec>                      how far it is, and what runs now
#   flow.sh go     <spec> <round> <who and why...>
#
# run exits 0 when the workflow is done, 3 when it waits for a go-ahead, 4 when another driver holds the workdir,
# and Snakemake's own code otherwise.
# Needs `snakemake` on PATH. PYTHON names the interpreter (default python3), and HYPERLOOM_WORKFLOW_PLANNER the
# planner: a module name, or the path of a .py file.
set -u
flow() {
  local here root spec w py width poll rc lock
  here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  root="$(cd "$here/../../.." && pwd)"               # the tree: the steps are run as `python -m hyperloom.workflow.steps`
  py="${PYTHON:-python3}"
  export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
  [ $# -ge 2 ] || { sed -n 5,14p "${BASH_SOURCE[0]}"; return 2; }
  spec="$(realpath "$2")"
  w="$("$py" -m hyperloom.workflow.steps --spec "$spec" workdir)" || return 2
  case "$1" in
    status)
      "$py" -m hyperloom.workflow status "$spec"
      ;;
    go)
      [ $# -ge 4 ] || { echo "go: a round, then who and why" >&2; return 2; }
      "$py" -m hyperloom.workflow go "$spec" "$3" "${@:4}"
      ;;
    run)
      command -v snakemake > /dev/null || { echo "snakemake is not on PATH" >&2; return 2; }
      poll="${3:-30}"
      mkdir -p "$w/.sm"
      # One driver a workdir, and the same lock as the built-in driver takes. Snakemake inherits it and its steps
      # do not, so the kernel drops it when the driver dies, and a resume needs no cleanup. Snakemake's own lock
      # does not go away with it, hence the --unlock, safe behind this one.
      lock="$("$py" -m hyperloom.workflow.steps --spec "$spec" lock)" || return 2
      mkdir -p "$(dirname "$lock")"
      exec 9>> "$lock"
      flock -n 9 || { echo "another driver holds $w (the lock is $lock)" >&2; return 4; }
      width="$("$py" -c 'import sys; from hyperloom.workflow import steps; print(max(1, len(steps.load(sys.argv[1]).spec.get("nodes") or ())))' "$spec")" || return 2
      # A new run of a driver gives every node its launches again (a node is out after failed launches in a row).
      "$py" -m hyperloom.workflow.steps --spec "$spec" resumed || return 2
      snakemake --snakefile "$here/Snakefile" --directory "$w/.sm" --config spec="$spec" poll="$poll" \
        --unlock > /dev/null 2>&1
      # --rerun-incomplete: a step the last driver did not see end is run again (it launches nothing twice).
      # --rerun-triggers input: an edited Snakefile or a newer file never reruns a booked block.
      snakemake --snakefile "$here/Snakefile" --directory "$w/.sm" --config spec="$spec" poll="$poll" \
        --cores "$width" --rerun-incomplete --rerun-triggers input
      rc=$?
      if [ $rc -ne 0 ] && [ -f "$w/WAITING" ]; then
        cat "$w/WAITING"
        return 3
      fi
      return $rc
      ;;
    *)
      sed -n 5,14p "${BASH_SOURCE[0]}"; return 2
      ;;
  esac
}
flow "$@"
