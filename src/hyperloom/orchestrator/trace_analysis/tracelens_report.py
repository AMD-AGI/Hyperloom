# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""An optional TraceLens perf report beside a trace digest.

With :data:`TRACELENS_REPORT_ENV` true, the rank trace a digest read is also given to TraceLens's inference perf report
(:data:`TRACELENS_CLI`, with the digest's graph-capture folder), in the background, into ``tracelens/`` beside the
digest. The report is reference material for a person or a model reading the digest: nothing decides on it, and a report
that is slow, times out or fails costs nothing but itself. ``status.json`` in that directory says whether it is running,
succeeded, timed out or failed, and the digest's ``digest.md`` ends with where to find it.

The report runs as ``python -m`` this module in its own session, so the analysis that started it returns at once and the
report outlives it; it is ended after :data:`TRACELENS_REPORT_TIMEOUT_ENV` seconds (:data:`DEFAULT_TIMEOUT_SEC` by
default). ``assets/install.sh`` installs TraceLens only when :data:`TRACELENS_REPORT_ENV` is true.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from hyperloom_common.env import env_flag, env_int

from .digest import DigestFiles, TraceDigest

TRACELENS_REPORT_ENV = "HYPERLOOM_TRACELENS_REPORT"
TRACELENS_REPORT_TIMEOUT_ENV = "HYPERLOOM_TRACELENS_REPORT_TIMEOUT_SEC"
DEFAULT_TIMEOUT_SEC = 3600
TRACELENS_CLI = "TraceLens_generate_perf_report_pytorch_inference"
REPORT_DIR = "tracelens"
STATUS_FILE = "status.json"
RUNNING, SUCCEEDED, TIMED_OUT, FAILED = "running", "succeeded", "timed_out", "failed"
_ENCODING = "utf-8"


def _write_status(out_dir: Path, state: str, **fields: object) -> None:
    (out_dir / STATUS_FILE).write_text(json.dumps({"state": state, **fields}, indent=1), encoding=_ENCODING)


def _command(trace: Path, capture: Path | None, out_dir: Path) -> list[str]:
    command = [TRACELENS_CLI, "--profile_json_path", str(trace), "--output_csvs_dir", str(out_dir / "csvs")]
    command += ["--output_xlsx_path", str(out_dir / "report.xlsx"), "--enable_kernel_summary"]
    return command + (["--capture_folder", str(capture)] if capture else [])


def start_report(digest: TraceDigest, files: DigestFiles) -> Path | None:
    """Start the TraceLens report of ``digest``'s trace beside ``files`` when :data:`TRACELENS_REPORT_ENV` is true, and
    note it at the end of the digest's markdown; return its directory, ``None`` when the report is off."""
    if not env_flag(TRACELENS_REPORT_ENV):
        return None
    out_dir = files.markdown.parent / REPORT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    timeout = env_int(TRACELENS_REPORT_TIMEOUT_ENV, DEFAULT_TIMEOUT_SEC)
    command = _command(digest.trace, digest.capture, out_dir)
    if shutil.which(TRACELENS_CLI) is None:
        _write_status(
            out_dir,
            FAILED,
            error=f"{TRACELENS_CLI} is not installed: run assets/install.sh with {TRACELENS_REPORT_ENV}=1",
            command=command,
        )
    else:
        _write_status(out_dir, RUNNING, started_unix=round(time.time(), 3), timeout_sec=timeout, command=command)
        with (out_dir / "tracelens.log").open("ab") as log:
            subprocess.Popen(
                [sys.executable, "-m", __name__, str(out_dir), str(timeout), "--", *command],
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
    with files.markdown.open("a", encoding=_ENCODING) as handle:
        handle.write(
            f"\n## TraceLens report\n\nTraceLens's perf report of the same trace is in `{out_dir}`; "
            f"`{STATUS_FILE}` there says whether it is done. It is reference only: this digest is the analysis.\n"
        )
    return out_dir


def _run(out_dir: Path, timeout: int, command: list[str]) -> None:
    started = time.time()
    try:
        completed = subprocess.run(command, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        _write_status(out_dir, TIMED_OUT, seconds=round(time.time() - started, 1), timeout_sec=timeout, command=command)
        return
    state = SUCCEEDED if completed.returncode == 0 else FAILED
    _write_status(
        out_dir, state, seconds=round(time.time() - started, 1), returncode=completed.returncode, command=command
    )


def main(argv: list[str] | None = None) -> None:
    """Run one report: ``<out_dir> <timeout_sec> -- <command...>``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("timeout", type=int)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    _run(args.out_dir, args.timeout, args.command[1:] if args.command[:1] == ["--"] else args.command)


if __name__ == "__main__":
    main()


__all__ = [
    "DEFAULT_TIMEOUT_SEC",
    "FAILED",
    "REPORT_DIR",
    "RUNNING",
    "STATUS_FILE",
    "SUCCEEDED",
    "TIMED_OUT",
    "TRACELENS_CLI",
    "TRACELENS_REPORT_ENV",
    "TRACELENS_REPORT_TIMEOUT_ENV",
    "start_report",
]
