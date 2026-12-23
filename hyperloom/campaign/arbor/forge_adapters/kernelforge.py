#!/usr/bin/env python3
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Run the published KernelForge on one forge task, and write the report Arbor reads (arbor/forge.py).

It runs where the campaign's work runs, with no Arbor beside it: the standard library only.

    python3 kernelforge.py --task DIR --workspace DIR --item FILE --report FILE --minutes N

- ``--task``: what the lane's reference stage left. The kernel file (``*_kernel.py``, or the one Python file that is
  not the driver or the graph harness), ``driver.py``, and when present ``graph_harness.py`` and ``program.md``:
  KernelForge's own task files. ``program.md`` names the backend the kernel is to be written in, on a line
  ``**Backend**: triton`` (as KernelForge's own examples do): it is passed on as ``--kernel-backend``. KernelForge
  infers a backend from the kernel file's text alone, and a kernel file that is the chain served now (calls into
  the framework, no kernel language in it) gives it nothing to infer from. ``FORGE_KERNEL_BACKEND`` in the
  environment wins: its value is passed on as ``--kernel-backend`` in the task's place (lower-cased, as the task's
  name is), since not every KernelForge reads the variable itself.
- ``--workspace``: KernelForge's git workspace, kept between calls. The first call copies the task into it and
  starts a campaign (``python -m kernelforge.cli forge-loop``). A call for a stage this workspace's result was not
  yet reported for reads that result and runs nothing: a rewrite's S3 after its S2. A call for a stage already
  reported is a new attempt: the finished campaign is set aside and a new one starts from the best kernel. It is
  given the task's ``program.md`` as it is then: one a turn has written into since (why the last attempt lost)
  replaces the workspace's, in a commit of its own. Nothing else of the task is read again.
- ``--item``: the lane's item, a JSON file with its ``stage`` and its ``gate``.
- ``--report``: where the report goes: ``{"stage", "measured", "artifacts", "summary"}``, with ``cost`` on a call
  that ran a campaign (below), and ``"read": true`` on a call that ran none and read the result of an earlier one.
- ``--minutes``: the forge's time. KernelForge's own minimum is an hour of budget, so a shorter time is given as a
  hard deadline inside that hour.
- ``--profiling``, ``--kb-warmstart``, ``--experience-kb``: let KernelForge use its profiler on the card, start
  from its knowledge base, and keep an experience base. Each is off unless the call names it; a campaign names
  one by giving its own ``forge.command`` with the flag added. KernelForge profiles only with a budget of more
  than two hours, and this adapter is told ten minutes less than ``forge.minutes``.

**What a rewrite's later campaigns keep of its earlier ones** (in the workspace's ``.git``): the first campaign's
baseline, for the totals below; the kernel's file name, so a new attempt whose call died before KernelForge began
is taken up from the forge's best kernel and not from the reference stage's; and the SNR threshold the first gate
set, which every later campaign and its negative control keep to. An S3 that forges again has a gate on speed, and
would otherwise run on KernelForge's own default threshold.

**What it can measure,** so a plan's gate names one of these when a forge does the stage:

- ``correct`` (KernelForge's own correctness suite passed for the best kernel), ``snr_db``;
- ``negative_control_fired``: ``python driver.py --negative-control`` in the workspace failed its check, as it must:
  it printed a mismatch (``allclose: ... False``) or an SNR under the threshold. A driver that does not know the
  flag passes, or exits with a usage error, and the control then did not fire;
- ``improved``; ``speedup``, KernelForge's own score (the mean of the cases' speedups), and ``saved_pct``, the
  percent of the time that speedup saves; ``baseline_ms`` and ``best_ms``, the driver's raw mean times;
- per case, ``case_ms.<case>`` and ``case_speedup.<case>``;
- ``speedup_total`` and ``case_speedup_total.<case>``, against the kernel the reference stage left (the first
  campaign's baseline): on a later attempt of a stage, whose campaign starts from the kernel the one before it kept
  and so measures against that kernel, they differ from ``case_speedup``; on a first campaign they are the same;
- any other flag the gate requires (``topk_identical``), read from the task driver run on the kept kernel's own
  commit: ``python driver.py`` prints ``check: <name> True`` or ``False`` for it, once or once per case (all must
  be ``True``). A required flag the driver prints no line for, or any of a driver that does not end with status 0,
  is left out of the report, which says so.

**What it cost:** a call that ran a campaign adds ``cost`` to its report, from KernelForge's own usage file
(``forge_experiments/llm_usage.json``): ``{"usd", "calls", "input_tokens", "output_tokens",
"cache_creation_input_tokens", "cache_read_input_tokens", "source"}``, each only where KernelForge says it, and
``usd`` only where it says the cost is known. A call that only read a campaign's result adds none: that campaign's
cost is on the report of the call that ran it.

It exits 0 when it wrote a report, also when nothing beat the baseline (the report then says so and the stage's
gate decides). It exits with KernelForge's code when KernelForge failed, and 2 for a task it cannot start from.

On SIGTERM it asks KernelForge to stop (``<workspace>/.stop``), ends KernelForge and everything it started, and
exits 143. KernelForge's benches run in sessions of their own, so they are found by their parent, not by a group.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import NamedTuple

#: a minute, in seconds: the least a call is told, and what a stop waits
_MINUTE_S = 60.0
#: the decimals a speedup is reported to
_SPEEDUP_DIGITS = 4
#: the decimals a cost in dollars is reported to
_USD_DIGITS = 4
#: the measure a kept kernel's signal-to-noise ratio is reported and gated as
SNR_DB = "snr_db"
_UTF8 = "utf-8"
#: the task's instrument, which KernelForge and this adapter run
DRIVER = "driver.py"
#: a git workspace's own directory
_GIT_DIR = ".git"
#: git's word for adding: a file to the index, a worktree
_GIT_ADD = "add"
_GIT_STATUS = "status"
#: git status in the form a program reads
_PORCELAIN = "--porcelain"
_GIT_COMMIT = "commit"
_GIT_CHECKOUT = "checkout"
_GIT_WORKTREE = "worktree"
#: the task's program, which KernelForge reads from the workspace
PROGRAM_MD = "program.md"
#: KernelForge's result of a campaign, in its experiments directory
RESULT_FILE = "result.json"
#: KernelForge's state of a campaign, there too: the cases' times, and how it ended
STATE_FILE = "run_state.json"

PROGRAM, PROGRAM_NAME = "kernelforge", "KernelForge"  # what the lane probes for, and calls it
EXPERIMENTS = "forge_experiments"
MARK = "arbor_forge.json"  # in the experiments directory: which stages this result was reported for
BRANCH = "arbor-forge"
SNR_LINE = re.compile(r"SNR:\s*([-\d.]+)\s*dB")
BACKEND_LINE = re.compile(r"\*\*Backend\*\*\s*:\s*`?([A-Za-z0-9_+-]+)")
BACKEND_ENV = "FORGE_KERNEL_BACKEND"
KEPT_ONLY = ("correct", SNR_DB)  # what a report has only when KernelForge kept a kernel
FLAGS = ("correct", "negative_control_fired", "improved")  # the flags of the report's own; others are the driver's
MEASURES = (SNR_DB, "baseline_ms", "best_ms", "speedup", "saved_pct", "speedup_total")  # and numbers, with:
CASE_MEASURES = ("case_ms.", "case_speedup.", "case_speedup_total.")  # one per case
CHECK_LINE = re.compile(r"^check:\s*([A-Za-z_][\w.-]*)\s+(True|False)\s*$", re.M)  # a driver's named check
BYTECODE = ("__pycache__/", "*.py[cod]")  # what running the task's Python leaves in the workspace
MISMATCH = re.compile(r"allclose.*False")  # `allclose: False`, `case_allclose: <case> False`
IDENTITY = {
    "GIT_AUTHOR_NAME": "arbor forge",
    "GIT_AUTHOR_EMAIL": "forge@arbor.invalid",
    "GIT_COMMITTER_NAME": "arbor forge",
    "GIT_COMMITTER_EMAIL": "forge@arbor.invalid",
}
_child: list[subprocess.Popen] = []


def say(text: str) -> None:
    print(f"[forge adapter] {text}", flush=True)


def fills(measure: str) -> bool:
    """Whether a report of this adapter can hold a number for a gate's ``measure``."""
    return measure in MEASURES or measure.startswith(CASE_MEASURES)


def read(path: Path) -> dict:
    try:
        doc = json.loads(path.read_text(encoding=_UTF8))
        return doc if isinstance(doc, dict) else {}
    except (OSError, ValueError):
        return {}


def git(ws: Path, *args: str, check: bool = True) -> str:
    done = subprocess.run(
        ["git", *args], cwd=ws, env={**os.environ, **IDENTITY}, capture_output=True, text=True, timeout=300
    )
    if check and done.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {(done.stderr or done.stdout).strip()[:300]}")
    return done.stdout.strip()


# ── the task ─────────────────────────────────────────────────────────────────────────────────────────────────────────


def kernel_of(task: Path) -> str:
    """The task's kernel file: ``*_kernel.py``, else the one Python file that is not the driver or the harness."""
    named = sorted(p.name for p in task.glob("*_kernel.py"))
    others = sorted(p.name for p in task.glob("*.py") if p.name not in (DRIVER, "graph_harness.py"))
    found = named or others
    if len(found) != 1:
        say(f"the task at {task} must hold one kernel file (`*_kernel.py`) beside driver.py: found {found or 'none'}")
        raise SystemExit(2)
    return found[0]


def prepare(task: Path, ws: Path) -> str:
    """Copy the task into the workspace and make it the git workspace KernelForge wants; the kernel's name."""
    if not (task / DRIVER).is_file():
        say(f"the task at {task} has no driver.py")
        raise SystemExit(2)
    kernel = kernel_of(task)
    for p in task.iterdir():
        if p.is_file():
            shutil.copyfile(p, ws / p.name)
    if not (ws / _GIT_DIR).exists():
        git(ws, "init", "-q")
    keep_out(ws)
    git(ws, _GIT_ADD, "-A")
    if git(ws, _GIT_STATUS, _PORCELAIN):
        git(ws, _GIT_COMMIT, "-q", "-m", "forge task: what the reference stage left")
    return kernel


#: The subject of every commit in which this adapter puts the TASK's program.md into the workspace. What a turn
#: writes there has another subject (its own, or ``NOTE_KEPT``), so the two are told apart in the workspace's log.
TASK_COMMIT = "forge task:"
NOTE_KEPT = "forge note: what a turn wrote into the workspace's program.md"


def keep_turns_note(ws: Path) -> bool:
    """Before a new attempt puts the workspace's tracked files back: a change a turn left in the workspace's
    ``program.md`` and did not commit is committed, so the put-back does not discard it. True when one was kept.

    A turn that reads why a forge lost writes it where the forge reads, which is this file, as often as into the
    reference stage's own. Anything else a turn changed in the workspace is still put back: the kernel is the
    forge's."""
    try:
        if not (ws / PROGRAM_MD).is_file():  # a deleted file is no note: the put-back restores it
            return False
        if not git(ws, _GIT_STATUS, _PORCELAIN, "--", PROGRAM_MD):
            return False
        git(ws, _GIT_ADD, "--", PROGRAM_MD)
        git(ws, _GIT_COMMIT, "-q", "-m", NOTE_KEPT, "--", PROGRAM_MD)
        return True
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        say(f"a turn's change to the workspace's program.md could not be kept ({str(exc)[:200]})")
        return False


def task_as_taken(ws: Path) -> bytes | None:
    """The task's ``program.md`` as this adapter last put it into the workspace; None when the log cannot say."""
    try:
        commit = git(ws, "log", "-1", "--format=%H", f"--grep=^{TASK_COMMIT}", "--", PROGRAM_MD, check=False)
        if not commit:
            return None
        done = subprocess.run(["git", "show", f"{commit}:program.md"], cwd=ws, capture_output=True, timeout=300)
        return done.stdout if done.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def renew_program(task: Path, ws: Path) -> bool:
    """For a new attempt of a stage: the task's ``program.md`` as it is now, when the TASK's has changed.

    The workspace holds the ``program.md`` of its first campaign, and KernelForge reads the workspace's. A turn that
    fails a forged stage writes why the kernel lost in one of two places, and both must reach the next campaign:
    - into the reference stage's own file, which is the task's: it has then changed since this adapter last took
      it, and replaces the workspace's, in a commit of its own (KernelForge refuses a workspace with an uncommitted
      change to a tracked file);
    - into the workspace's file itself: the task's is then as it was last taken, and the workspace's is left alone.
      Replacing it whenever the two differ would write the turn's note away with the older text.
    When both changed, the task's wins: it is the file the kernels skill names. True when the workspace's file was
    replaced; a task without one leaves it as it is.

    It runs after the finished campaign was set aside, so it must not end the call: a write or a commit that fails
    (a full disk, a commit hook) puts the workspace's file back as it was, and the attempt goes on with the earlier
    text. A call that died here would leave no mark, and the next one would start over from the reference stage's
    kernel."""
    try:
        new = (task / PROGRAM_MD).read_bytes()
        there = (ws / PROGRAM_MD).read_bytes() if (ws / PROGRAM_MD).is_file() else None
    except OSError:
        return False
    # What the task's file was at the last comparison, by its digest in the memo. The last `forge task:` commit
    # alone does not say it: a turn that writes one note into both files leaves them equal with no such commit,
    # and a note it then adds to the workspace's only would be taken for a change of the task's.
    #
    # It is remembered only once this comparison is settled: the files are equal, the workspace's is kept, or the
    # task's was committed. Remembered before a commit that then failed (a hook, a full disk, a call that died),
    # it told every later attempt that the task's new text had been taken, and none was given it.
    digest = hashlib.sha256(new).hexdigest()
    seen = read(memo_of(ws)).get("task_program_sha256")
    if there == new:
        remember(ws, task_program_sha256=digest)
        return False
    taken = task_as_taken(ws)
    if there is not None and (seen == digest or (seen is None and taken == new)):
        remember(ws, task_program_sha256=digest)
        say(
            "the workspace's program.md holds what a turn wrote there, and the task's is as it was last taken: "
            "this attempt is given the workspace's"
        )
        return False
    try:
        if taken is not None and there is not None and there != taken:
            say(
                "the task's program.md and the workspace's have both changed since the last attempt: this attempt "
                "is given the task's, and what a turn wrote into the workspace's stays in the workspace's log"
            )
        (ws / PROGRAM_MD).write_bytes(new)
        git(ws, _GIT_ADD, "--", PROGRAM_MD)
        if git(ws, _GIT_STATUS, _PORCELAIN, "--", PROGRAM_MD):
            git(
                ws,
                _GIT_COMMIT,
                "-q",
                "-m",
                "forge task: program.md as the reference stage has it now",
                "--",
                PROGRAM_MD,
            )
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        git(ws, "reset", "-q", "--", PROGRAM_MD, check=False)
        git(ws, _GIT_CHECKOUT, "-q", "--", PROGRAM_MD, check=False)
        say(
            f"the task's program.md could not be put in the workspace ({str(exc)[:200]}): this attempt goes on with "
            f"the earlier text, and the next one is given the task's again"
        )
        return False
    remember(ws, task_program_sha256=digest)
    return True


def keep_out(ws: Path) -> None:
    """Keep out of the workspace's git what is never the task's, before every campaign.

    KernelForge's own directory and its stop file: a start that failed leaves its lock there, and committed with
    the task it makes the next start refuse a workspace with tracked changes. Python's bytecode: KernelForge
    rejects a session that leaves a new file git does not ignore, and running the driver in the workspace writes
    ``__pycache__/``, so every session would be rejected for it. Whatever an earlier call committed of these is
    untracked again."""
    exclude = ws / _GIT_DIR / "info" / "exclude"
    exclude.parent.mkdir(parents=True, exist_ok=True)
    have = exclude.read_text(encoding=_UTF8) if exclude.exists() else ""
    for line in (f"/{EXPERIMENTS}/", f"/{EXPERIMENTS}.attempt*/", "/.stop", *BYTECODE):
        if line not in have.splitlines():
            have += ("" if have.endswith("\n") or not have else "\n") + line + "\n"
    exclude.write_text(have, encoding=_UTF8)
    git(ws, "rm", "-r", "-q", "--cached", "--ignore-unmatch", EXPERIMENTS, "__pycache__", check=False)
    if git(ws, "rev-parse", "--verify", "-q", "HEAD", check=False) and git(
        ws, "diff", "--cached", "--name-only", check=False
    ):
        git(ws, _GIT_COMMIT, "-q", "-m", "forge task: KernelForge's files and bytecode are not the task's", check=False)


# ── running KernelForge ──────────────────────────────────────────────────────────────────────────────────────────────


def descendants(pid: int) -> list[int]:
    """Every process below ``pid``, children before parents' later siblings: found by parent, since KernelForge's
    benches are in sessions of their own."""
    parents: dict[int, list[int]] = {}
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = stat.read_text().rsplit(")", 1)[1].split()
            parents.setdefault(int(fields[1]), []).append(int(stat.parent.name))
        except (OSError, IndexError, ValueError):
            continue
    out, todo = [], [pid]
    while todo:
        for child in parents.get(todo.pop(), []):
            out.append(child)
            todo.append(child)
    return out


def stop(ws: Path, proc: subprocess.Popen, wait_s: float = _MINUTE_S) -> None:
    """Ask KernelForge to stop, then end it and what it started, with SIGTERM."""
    try:
        (ws / ".stop").touch()
    except OSError:  # the signals below end it without the file
        pass
    for pid in [*reversed(descendants(proc.pid)), proc.pid]:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:  # it has exited already
            pass
    end = time.time() + wait_s
    while proc.poll() is None and time.time() < end:
        time.sleep(0.5)


def _terminated(signum, frame) -> None:
    for proc in _child:
        stop(Path(proc.args[proc.args.index("--workspace") + 1]), proc)
    raise SystemExit(143)


def backend_of(ws: Path) -> str | None:
    """The backend the task's ``program.md`` names (``**Backend**: <name>``), lower-cased; None when it names none."""
    try:
        found = BACKEND_LINE.search((ws / PROGRAM_MD).read_text(encoding=_UTF8, errors="replace"))
    except OSError:
        return None
    return found.group(1).lower() if found else None


#: What KernelForge does only when the call asks (``--profiling``, ``--kb-warmstart``, ``--experience-kb``), and the
#: flag that turns each off. Off by default: each reaches outside the task (a profiler on the card, a knowledge base).
OPTIONAL = (
    ("kb_warmstart", "--no-kb-warmstart"),
    ("experience_kb", "--no-experience-kb"),
    ("profiling", "--no-profiling"),
)


#: KernelForge profiles only a call whose budget is OVER this many hours (its long-horizon rule is strictly greater).
#: At two hours or under its analysis is static-only, whatever `--profiling` says, and it says nothing of it.
PROFILE_OVER_HOURS = 2.0
#: The least minutes a call must be told for KernelForge to do anything: this adapter never tells it less than one
#: hour (`--max-hours`), and it keeps half of that to finalize. Arbor starts no forge under it, and waits for the
#: next job instead (arbor/forge.py ``ADAPTER_LEAST_MINUTES``, which states the same number).
LEAST_MINUTES = 60.0


def memo_of(ws: Path) -> Path:
    """What the rewrite's later campaigns need of its earlier ones, beside the first baseline (``origin_of``): the
    kernel's file name, and the correctness threshold the first gate set. Inside the workspace's .git, so it stays
    when a finished campaign's directory is set aside, and KernelForge never sees it as a file of the task."""
    return ws / _GIT_DIR / "arbor_forge_task.json"


def remember(ws: Path, **fields) -> None:
    doc = {**read(memo_of(ws)), **{k: v for k, v in fields.items() if v is not None}}
    try:
        memo_of(ws).write_text(json.dumps(doc) + "\n", encoding=_UTF8)
    except OSError:
        pass  # without it a later campaign starts as it did before there was one


def _bar(value) -> float | None:
    """A usable SNR threshold: a finite number above 0. A string, a NaN or a negative number is none."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) and value > 0 else None


def threshold_from(ws: Path, item: dict) -> tuple[float | None, str]:
    """The SNR a kept kernel must reach, and where it comes from: the calling item's gate when it measures
    ``snr_db``; else the rewrite's first SNR gate as the lane read it from the pinned plan and handed it over with
    the item (``rewrite_snr_db``); else the one an earlier gate of this rewrite set, which the workspace's memo
    holds (S2's, for an S3 that forges again). The memo is a file a turn or KernelForge's agent can reach, so the
    plan's figure goes ahead of it, what is not a threshold in it is not used, and every campaign says which
    threshold it runs on.

    With both the item's own gate and the plan's first, the greater of the two: a stage after the first may ask
    for more than it did, and not for less. An S3 whose own gate was an SNR of 30 under a first gate of 45 ran at
    30, and could keep a kernel the first gate would have failed."""
    gate = item.get("gate") or {}
    own = _bar(gate.get("min")) if gate.get("measure") == SNR_DB else None
    carried = _bar(item.get("rewrite_snr_db"))
    if own is not None and (carried is None or own >= carried):
        return own, "the item's own gate"
    if carried is not None:
        return carried, (
            "the rewrite's first SNR gate, in the pinned plan"
            if own is None
            else "the rewrite's first SNR gate, in the pinned plan, which is above the item's own"
        )
    memo = read(memo_of(ws))
    if _bar(memo.get("snr_threshold")) is not None:
        return _bar(memo.get("snr_threshold")), "the rewrite's earlier gate, kept in the workspace's memo"
    if "snr_threshold" in memo:
        return None, f"the workspace's memo holds {memo.get('snr_threshold')!r}, which is no threshold"
    return None, "no gate of this rewrite has set one"


def threshold_of(ws: Path, item: dict) -> float | None:
    return threshold_from(ws, item)[0]


class Call(NamedTuple):
    """How a campaign is called: the minutes it is told, whether it goes on with one that was cut (``--resume``),
    and what the call switched on (the names of ``OPTIONAL``)."""

    minutes: float
    resume: bool = False
    on: tuple = ()


def _task_flags(ws: Path, kernel: str | None, item: dict) -> list[str]:
    """What a campaign's first call names beside the flags every call has: the kernel, the driver and the branch,
    the task's program, the backend, and the correctness bar. A campaign that is gone on with has them already."""
    argv = ["--kernel", str(ws / kernel), "--driver", str(ws / DRIVER), "--git-branch", BRANCH]
    if (ws / PROGRAM_MD).is_file():
        argv += ["--program-md-file", str(ws / PROGRAM_MD)]
    # The environment's backend goes on as the flag too. A KernelForge that reads the variable itself reads the
    # same name; one that does not has the flag as the one way to be told, and would infer another backend.
    # Lower-cased, as the task's name is: KernelForge knows its backends by their lower-case names alone.
    named = os.environ.get(BACKEND_ENV, "").strip().lower()
    if named:
        say(f"the backend is the environment's ({BACKEND_ENV}={named}), ahead of the task's")
    backend = named or backend_of(ws)
    if backend:
        argv += ["--kernel-backend", backend]
    # Every campaign of a rewrite keeps to the correctness bar its first gate set: a later attempt of a stage
    # whose own gate measures speed would otherwise run on KernelForge's default, and keep what S2 would fail.
    threshold, source = threshold_from(ws, item)
    if threshold is not None:
        argv += ["--snr-threshold", repr(threshold)]
        remember(ws, snr_threshold=threshold)
        say(f"the SNR threshold of this campaign is {threshold!r}: {source}")
    else:
        say(f"this campaign runs on KernelForge's own SNR threshold: {source}")
    return argv


def forge_loop(ws: Path, kernel: str | None, item: dict, call: Call) -> int:
    seconds = max(_MINUTE_S, call.minutes * _MINUTE_S)
    hours = f"{max(1.0, seconds / 3600):.2f}"
    if "profiling" in call.on and float(hours) <= PROFILE_OVER_HOURS:
        say(
            f"--profiling is given, and this call has {seconds / 60:.0f} min (--max-hours {hours}): KernelForge "
            f"profiles only a call of more than {PROFILE_OVER_HOURS:g} hours, so this one runs static-only"
        )
    argv = [
        sys.executable,
        "-m",
        "kernelforge.cli",
        "forge-loop",
        "--workspace",
        str(ws),
        "--result-json",
        str(ws / EXPERIMENTS / RESULT_FILE),
        "--max-hours",
        hours,
        "--deadline-unix",
        f"{time.time() + seconds:.0f}",
        "--session-timeout-sec",
        str(int(max(600.0, seconds - 1800.0))),
        "--lanes",
        "1",
        *[flag for name, flag in OPTIONAL if name not in call.on],
    ]
    argv += ["--resume"] if call.resume else _task_flags(ws, kernel, item)
    (ws / ".stop").unlink(missing_ok=True)  # an earlier stop's request must not end this run at once
    say("running: " + " ".join(argv[1:]))
    proc = subprocess.Popen(argv, cwd=ws, env={**os.environ, **IDENTITY})
    _child.append(proc)
    try:
        end = time.time() + seconds + 300.0  # KernelForge's own deadline, and a margin for it to close
        while proc.poll() is None and time.time() < end:
            time.sleep(1.0)
        if proc.poll() is None:
            say("KernelForge ran past its deadline: stopping it")
            stop(ws, proc)
            return 124
        return proc.returncode
    finally:
        _child.remove(proc)


# ── the report ───────────────────────────────────────────────────────────────────────────────────────────────────────


def negative_control(ws: Path, threshold: float) -> bool:
    """Whether the driver's negative control failed its check, as it must."""
    try:
        done = subprocess.run(
            [sys.executable, DRIVER, "--negative-control"], cwd=ws, capture_output=True, text=True, timeout=1800
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    # Fired means the check itself said no: a mismatch line, or an SNR under the threshold. An exit code alone does
    # not count, since a driver that does not know the flag exits with a usage error.
    text = (done.stdout or "") + (done.stderr or "")
    snrs = [float(x) for x in SNR_LINE.findall(text)]
    return bool(MISMATCH.search(text)) or bool(snrs and min(snrs) < threshold)


def driver_checks(ws: Path, commit: str, names: list[str]) -> tuple[dict[str, bool], str]:
    """The task driver's named checks for ``names`` on the kernel the forge kept, and a sentence when one is missing.
    The driver runs in the kept kernel's own commit, checked out beside the workspace: the workspace may hold a later
    candidate. A name printed once per case is true when every line says ``True``. A driver that does not end with
    status 0 gives no flag: the lines it printed before it failed are not every case's."""
    tree = ws.parent / f"{ws.name}.checks"
    shutil.rmtree(tree, ignore_errors=True)
    git(ws, _GIT_WORKTREE, "prune", check=False)
    try:
        git(ws, _GIT_WORKTREE, _GIT_ADD, "-q", "--detach", str(tree), commit)
    except (RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
        return {}, f"the kept kernel's commit could not be checked out to run the driver's checks ({str(exc)[:200]})"
    try:
        done = subprocess.run([sys.executable, DRIVER], cwd=tree, capture_output=True, text=True, timeout=1800)
        text = (done.stdout or "") + (done.stderr or "")
    except (OSError, subprocess.TimeoutExpired) as exc:
        done, text = None, ""
        say(f"the driver's checks did not run: {exc}")
    finally:
        git(ws, _GIT_WORKTREE, "remove", "--force", str(tree), check=False)
        shutil.rmtree(tree, ignore_errors=True)
    if done is not None and done.returncode != 0:
        return {}, (
            f"the task driver ended with status {done.returncode} on the kept kernel, so none of its checks "
            f"is read ({', '.join(f'`{n}`' for n in names)})"
        )
    said: dict[str, bool] = {}
    for name, value in CHECK_LINE.findall(text):
        said[name] = said.get(name, True) and value == "True"
    found = {n: said[n] for n in names if n in said}
    missing = [n for n in names if n not in found]
    return found, (
        f"the task driver printed no `check: <name> True|False` line for "
        f"{', '.join(f'`{n}`' for n in missing)} on the kept kernel"
        if missing
        else ""
    )


def origin_of(ws: Path) -> Path:
    """Where the first campaign's baseline is kept for the attempts after it: inside the workspace's .git, which
    no campaign is set aside with and KernelForge never sees as a file of the task."""
    return ws / _GIT_DIR / "arbor_forge_origin.json"


def keep_origin(ws: Path) -> None:
    """Before a finished campaign is set aside for a new attempt: keep the baseline of the rewrite's first campaign
    (the kernel the reference stage left, case by case). Written once: a third attempt keeps the first's."""
    path = origin_of(ws)
    if path.exists():
        return
    exp = ws / EXPERIMENTS
    cases = read(exp / STATE_FILE).get("baseline_case_times") or {}
    doc = {
        "baseline_ms": read(exp / RESULT_FILE).get("baseline_ms"),
        "case_ms": {k: v for k, v in cases.items() if isinstance(v, (int, float)) and v > 0},
    }
    try:
        path.write_text(json.dumps(doc) + "\n", encoding=_UTF8)
    except OSError:
        pass  # without it a later report has no totals, and says so by lacking them


def measured(ws: Path, item: dict) -> tuple[dict, list[str], str]:
    """(what the gate may read, the files it rests on, a sentence) from KernelForge's own result files."""
    exp = ws / EXPERIMENTS
    result, best, state = read(exp / RESULT_FILE), read(exp / "best_result.json"), read(exp / STATE_FILE)
    out = _times(result, best)
    out.update(_cases(ws, state))
    artifacts = [str(exp / RESULT_FILE), str(exp / STATE_FILE)]
    if best:
        kept, files = _kept(ws, best)
        out.update(kept)
        artifacts += files
    flags, unread = _gate_flags(ws, item, best)
    out.update(flags)
    return out, artifacts, _summary(out, best, state, item.get("gate") or {}, unread)


def _times(result: dict, best: dict) -> dict:
    """Whether a kernel was kept, the baseline's time and the best one, and the speedup with what it saves."""
    out: dict = {"improved": bool(result.get("improved") or best)}
    baseline = result.get("baseline_ms") or best.get("baseline_wall_ms")
    fastest = result.get("best_ms") or best.get("best_wall_ms") or baseline
    if isinstance(baseline, (int, float)) and isinstance(fastest, (int, float)) and baseline > 0 and fastest > 0:
        out.update(baseline_ms=baseline, best_ms=fastest)
    # KernelForge's own score is the mean of the cases' speedups, which is what it keeps a kernel by. The ratio of
    # the two raw times is not it (a case that got slower can hide in the mean time), so it is only the fallback.
    score = result.get("mean_case_speedup") or best.get("mean_case_speedup")
    if not isinstance(score, (int, float)) or score <= 0:
        score = out["baseline_ms"] / out["best_ms"] if "best_ms" in out else None
    if score:
        out.update(speedup=round(score, _SPEEDUP_DIGITS), saved_pct=round(100.0 * (1.0 - 1.0 / score), 2))
    return out


def _cases(ws: Path, state: dict) -> dict:
    """Each case's time and speedup in this campaign, and the totals against the rewrite's first baseline."""
    out: dict = {}
    before, after = state.get("baseline_case_times") or {}, state.get("best_case_times") or {}
    for case, ms in after.items():
        if isinstance(ms, (int, float)) and ms > 0:
            out[f"case_ms.{case}"] = ms
            if isinstance(before.get(case), (int, float)):
                out[f"case_speedup.{case}"] = round(before[case] / ms, _SPEEDUP_DIGITS)
    # A later attempt's campaign starts from the kernel the one before it kept, so its speedups are against that
    # kernel. Against the kernel the reference stage left, the totals: from the first campaign's own baseline, which
    # is this campaign's when it is the first.
    first = read(origin_of(ws)).get("case_ms") or before
    totals = {
        case: first[case] / ms
        for case, ms in (after or before).items()
        if isinstance(ms, (int, float)) and ms > 0 and isinstance(first.get(case), (int, float))
    }
    if totals:
        out.update({f"case_speedup_total.{case}": round(v, _SPEEDUP_DIGITS) for case, v in totals.items()})
        out["speedup_total"] = round(sum(totals.values()) / len(totals), _SPEEDUP_DIGITS)
    return out


def _kept(ws: Path, best: dict) -> tuple[dict, list[str]]:
    """What only a kept kernel has (whether it is correct, its SNR), and the files it adds to what the report rests
    on: KernelForge's record of it and the files it changed."""
    out: dict = {"correct": bool(best.get("correctness_passed"))}
    if isinstance(best.get("snr_db"), (int, float)):
        out["snr_db"] = best["snr_db"]
    return out, [str(ws / EXPERIMENTS / "best_result.json")] + [str(ws / f) for f in best.get("changed_files") or []]


def _gate_flags(ws: Path, item: dict, best: dict) -> tuple[dict, str]:
    """The flags the item's gate requires that are not the report's own (the driver's named checks, on the kept
    kernel), the negative control where the gate or the stage asks for it, and a sentence for a check that could
    not be read."""
    out: dict = {}
    gate = item.get("gate") or {}
    named = [f for f in gate.get("require") or [] if f not in FLAGS]
    unread = ""
    if named and best:
        found, unread = driver_checks(ws, str(best.get("commit_hash") or ""), named)
        out.update(found)
    if "negative_control_fired" in (gate.get("require") or []) or item.get("stage") == "S2":
        threshold = threshold_of(ws, item)
        out["negative_control_fired"] = negative_control(ws, 30.0 if threshold is None else threshold)
    return out, unread


def _summary(out: dict, best: dict, state: dict, gate: dict, unread: str) -> str:
    """The report's sentence: what was kept, and what the gate asks that the report does not hold."""
    if not best:
        ended = state.get("termination_reason")
        summary = (
            "KernelForge kept no kernel"
            + (f" (it ended: {ended})" if ended else "")
            + ": nothing it tried was correct and faster than the baseline"
        )
    else:
        summary = (
            f"KernelForge kept iteration {best.get('iteration')} (commit {str(best.get('commit_hash'))[:10]} "
            f"on {BRANCH}): {out.get('baseline_ms')} ms to {out.get('best_ms')} ms, SNR {out.get('snr_db')} dB"
        )
    want = gate.get("measure")
    if want and want not in out:
        # `correct` and `snr_db` are the kept kernel's: with none kept they have no value, which is not an unknown name.
        summary += (
            f". The gate's measure `{want}` has no value: it is the kept kernel's"
            if want in KEPT_ONLY
            else f". The gate's measure `{want}` is not one this adapter fills: the stage's turn declares it"
        )
    if unread:
        summary += f". The gate requires flags the driver reports: {unread}"
    return summary


COST_KEYS = ("calls", "input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")


def cost(ws: Path) -> dict:
    """What the campaign in ``ws`` used of its model, as KernelForge's usage file says it; {} without one."""
    usage = read(ws / EXPERIMENTS / "llm_usage.json")
    number = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)  # noqa: E731
    out = {k: usage[k] for k in COST_KEYS if number(usage.get(k))}
    if usage.get("cost_available") and number(usage.get("total_cost_usd")):
        out["usd"] = round(float(usage["total_cost_usd"]), _USD_DIGITS)
        if usage.get("cost_source"):
            out["source"] = str(usage["cost_source"])
    return out


def _arguments(argv: list[str] | None) -> tuple[argparse.Namespace, tuple]:
    """The call's arguments, and the names of what it switched on."""
    p = argparse.ArgumentParser(
        description="Run KernelForge on one forge task and write the report Arbor reads.", allow_abbrev=False
    )
    for name in ("task", "workspace", "item", "report"):
        p.add_argument(f"--{name}", required=True)
    p.add_argument("--minutes", type=float, default=120.0)
    for name, _off in OPTIONAL:
        p.add_argument(
            "--" + name.replace("_", "-"),
            action="store_true",
            dest=name,
            help="let KernelForge do this (off by default)",
        )
    a = p.parse_args(argv)
    return a, tuple(name for name, _off in OPTIONAL if getattr(a, name))


def _begin(ws: Path, stage: str, mark: dict) -> tuple[str | None, bool, bool]:
    """How this call's campaign begins, from what the workspace holds: (the kernel's name where the workspace says
    it, whether a campaign that was cut is gone on with, whether it is a new attempt from the forge's own kernel)."""
    exp = ws / EXPERIMENTS
    if mark:  # a new attempt of a stage: from the best kernel, a new campaign
        aside = ws / f"{EXPERIMENTS}.attempt{len(list(ws.glob(EXPERIMENTS + '.attempt*'))) + 1}"
        keep_origin(ws)
        exp.rename(aside)
        if keep_turns_note(ws):
            say("a turn left a change in the workspace's program.md: it is kept, in a commit of its own")
        git(ws, _GIT_CHECKOUT, "-q", "--", ".", check=False)
        say(f"a new attempt of {stage}: the finished campaign is in {aside.name}")
        return mark.get("kernel"), False, True
    if (exp / STATE_FILE).is_file():  # a campaign that was cut: go on with it
        git(ws, _GIT_CHECKOUT, "-q", "--", ".", check=False)
        return None, True, False
    # No campaign here, in a workspace that has finished one: a new attempt's call died after it set the
    # finished campaign aside and before KernelForge began. The kernel is still the forge's best one, so
    # this is that attempt again, and not a first call that would copy the reference stage's kernel over it.
    was = read(memo_of(ws)).get("kernel")
    if was and (ws / str(was)).is_file() and list(ws.glob(EXPERIMENTS + ".attempt*")):
        keep_turns_note(ws)
        git(ws, _GIT_CHECKOUT, "-q", "--", ".", check=False)
        say(f"a new attempt of {stage} that an earlier call began and did not start: from the forge's kernel")
        return str(was), False, True
    return None, False, False


def _ready(task: Path, ws: Path, begun: tuple[str | None, bool, bool]) -> str | None:
    """The workspace made ready for the campaign, and the kernel's name: the task copied in for a first call; else
    the workspace's git kept to the same rules and, for a new attempt, the task's ``program.md`` as it is now."""
    kernel, resume, again = begun
    if not resume and kernel is None:
        return prepare(task, ws)
    if (ws / _GIT_DIR).exists():  # a workspace an earlier call made: the same rules for its git
        keep_out(ws)
        if again and renew_program(task, ws):
            say("the task's program.md has changed since the last campaign: this attempt is given it")
    return kernel


def _campaign(a: argparse.Namespace, on: tuple, item: dict, mark: dict) -> tuple[int, dict]:
    """A campaign for this call: (KernelForge's exit code, the workspace's mark: a new one when it is 0)."""
    task, ws = Path(a.task), Path(a.workspace)
    begun = _begin(ws, str(item.get("stage") or ""), mark)
    kernel = _ready(task, ws, begun)
    rc = forge_loop(ws, kernel, item, Call(a.minutes, begun[1], on))
    if rc != 0:
        say(f"KernelForge exited {rc}")
        return rc, mark
    kernel = kernel or mark.get("kernel") or read(ws / EXPERIMENTS / "campaign_config.json").get("kernel_path")
    # Nothing is reported yet of a campaign that just ran: a new attempt's, a cut one's and a first one's alike.
    mark = {"kernel": Path(str(kernel)).name if kernel else None, "reported": []}
    remember(ws, kernel=mark["kernel"])
    return 0, mark


def _report(path: Path, ws: Path, item: dict, mark: dict, ran: bool) -> None:
    """Write the report Arbor reads, and mark the campaign as reported for the item's stage."""
    stage = str(item.get("stage") or "")
    values, artifacts, summary = measured(ws, item)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {"stage": stage, "measured": values, "artifacts": artifacts, "summary": summary}
    used = cost(ws) if ran else {}
    if used:
        doc["cost"] = used
    if not ran:
        doc["read"] = True  # no campaign ran in this call: it read the result of one an earlier call ran
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding=_UTF8)
    mark["reported"] = sorted(set(mark.get("reported") or []) | {stage})
    (ws / EXPERIMENTS / MARK).write_text(json.dumps(mark) + "\n", encoding=_UTF8)
    say(summary)


def main(argv: list[str] | None = None) -> int:
    a, on = _arguments(argv)
    ws, item = Path(a.workspace), read(Path(a.item))
    stage = str(item.get("stage") or "")
    ws.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, _terminated)

    mark = read(ws / EXPERIMENTS / MARK)
    ran = not (mark and stage not in list(mark.get("reported") or []))
    if not ran:
        say(f"the campaign in {ws} is finished and was not yet reported for {stage}: reading its result")
    else:
        rc, mark = _campaign(a, on, item, mark)
        if rc != 0:
            return rc
    _report(Path(a.report), ws, item, mark, ran)
    return 0


if __name__ == "__main__":
    sys.exit(main())
