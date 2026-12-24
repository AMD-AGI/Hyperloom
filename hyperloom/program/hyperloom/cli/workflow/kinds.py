# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The jobs of a flow that are Hyperloom commands: an enablement or a quantization before a session, the session,
and its sweep.

A flow of fixed steps names this module as its job (``"job": "hyperloom.cli.workflow.kinds"``, ``fixed.py``), and a
step's ``kind`` is ``enablement``, ``quantize``, ``session`` or ``sweep``. Each is one Hyperloom command, run as
that command and not imported, so a step is what a person would type:

    python -m hyperloom.cli.workflow.kinds enablement --config C --out DIR
    python -m hyperloom.cli.workflow.kinds quantize   --config C --out DIR
    python -m hyperloom.cli.workflow.kinds session    --config C --out DIR
    python -m hyperloom.cli.workflow.kinds sweep      --config C --out DIR

The job leaves ``result.json`` in its folder ``DIR`` and ends with the command's own exit code. The step that
follows reads what it needs from a path the config named, or from the folder of the step it ``needs``, so a flow
can be written before any of its steps has run; a step that needs a failed one does not start.

**An enablement's config** is a JSON object:

| Key | What it is |
| --- | --- |
| ``argv`` | the arguments of ``hyperloom enablement``, without ``--out`` |
| ``enablement_out`` | the directory the command is given as ``--out``; ``DIR/enablement`` when not named |

It leaves ``status`` (``enabled``, or why not), ``enabled``, the verdict as the command wrote it,
``reference_script`` (the base launch record a session takes as ``--reference-script``, when the combo is
enabled), what was left in place in the environment, and ``rebuild`` (the script that puts it back after a
container restart, when there is one). Exit codes: 0 enabled, 1 not enabled or the machine cannot run it, 2
usage, 3 another run holds the directory.

**A quantization's config:**

| Key | What it is |
| --- | --- |
| ``prompt`` | the request, in plain words |
| ``workspace`` | where the command writes its runs |
| ``quark_root`` | the AMD Quark checkout; ``QUARK_ROOT`` of the environment when not named |
| ``acceptable_eval_gap``, ``max_requantize_attempts`` | the command's options of those names |
| ``model_link`` | a path at which the job leaves a link to the quantized model, for the next step's ``--model`` |
| ``allow_partial`` | false makes a partial result fail the job; true, the default, lets the flow go on |

It leaves ``status`` (the command's: ``success``, ``partial`` or ``failed``), ``quantized_model_dir``,
``run_dir`` and the command's assessment. The command answers on its output, as one JSON object; the job keeps
that output as ``quantize.json`` beside its result. Exit codes: 0 a model was written (``status`` says whether its
audit was complete), 1 failed, 2 usage.

**Neither job is carried on.** A cut enablement or quantization starts over when its job is launched again: both
commands begin a new run each time. An enablement may install into the environment it runs in, so the session
after it runs there, or after the rebuild.

**A session's config:**

| Key | What it is |
| --- | --- |
| ``argv`` | the arguments of ``hyperloom run``, without ``--resume`` and ``--launch-info-file`` |

It leaves ``session_dir``, ``status`` (the stop reason the session's report gives) and what FINAL chose
(``final``). Its exit code is the command's: 0 the session ran its course, 1 it failed or was stopped, 2 usage, 3
another process holds it. **A session is carried on:** the step keeps the command's launch record in its folder,
and a step launched again continues the session that record names (``hyperloom run --resume``) and starts no
second one. The session keeps its own settings, so a step launched again gives
none of them; it does give again the switches of its ``argv`` that hold for one run of the command and that no
session keeps (``--degraded-kb``, ``--apply-gpu-power-settings``, ``-v``), each by its full name. The command
itself takes such a name cut short (``--degraded``); a step could not give that again, so a config that cuts one
short is refused when the step first starts, before any session exists.

**A sweep's config:**

| Key | What it is |
| --- | --- |
| ``session_dir`` | the closed session to sweep; without it, the one the step it needs left |
| ``concs`` | the concurrencies, in place of those the session's recipe publishes |

It leaves ``session_dir``, ``status`` and the sweep's summary file when the session has one.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from hyperloom.cli.options import LEG_OPTIONS
from hyperloom.cli.workflow import NEEDS, RESULT, read_artifact
from hyperloom.enablement.bringup.launch import HANDOVER_DIR
from hyperloom.enablement.handover import VERDICT_FILE
from hyperloom.enablement.rebuild import REBUILD_FILE
from hyperloom.launch.frozen_base import BASE_LAUNCH_FILE
from hyperloom.scheduling.conc_sweep.report import SUMMARY_FILE
from hyperloom.session.layout import REPORT_FILE, REPORTS_DIR
from hyperloom.workflow.steps import UTF8, make_dirs, write
from hyperloom_common.jsonio import extract_last_json_with_key, read_json_strict

#: The statuses of a quantization that wrote a model.
WROTE_A_MODEL = ("success", "partial")
EXIT_FAILED = 1
#: An enablement's status when its combo is enabled, and for the exit codes that leave no verdict.
ENABLED = "enabled"
NOT_ENABLED = "not enabled"
_WITHOUT_VERDICT = {2: "refused", 3: "busy"}
_ENABLEMENT_OUT = "--out"
#: In a session step's folder: the launch record `hyperloom run` writes, which names the session.
LAUNCH_INFO = "launch.json"
# The step supplies the launch record itself. All other per-leg options are switches.
PER_RUN_SWITCHES = ("-v", *(f"--{name.replace('_', '-')}" for name in LEG_OPTIONS if name != "launch_info_file"))
#: The key of a session's directory, in a launch record, in a config and in a result.
SESSION_DIR = "session_dir"
EXIT_CODE = "exit_code"
STATUS = "status"


def _command(*words: str) -> list[str]:
    """A Hyperloom command, by the Python that runs this job."""
    return [sys.executable, "-m", "hyperloom", *words]


def run_command(argv: Sequence[str], *, stdout: Path | None = None) -> int:
    """Run ``argv`` to its end. Its errors go to this job's own, which the flow keeps as the job's log."""
    with stdout.open("wb") if stdout is not None else nullcontext() as output:
        return subprocess.run(argv, check=False, stdout=output).returncode


def _why_not(code: int, verdict: dict[str, Any] | None) -> str:
    """Why a combo is not enabled, in a word a flow's state keeps: the verdict's own reason, or the exit code's
    meaning when the command left no verdict."""
    if verdict is not None:
        return str(verdict.get("stop_reason") or NOT_ENABLED)
    return _WITHOUT_VERDICT.get(code, NOT_ENABLED)


def _gives(argv: list[str], option: str) -> bool:
    """Argparse accepts long options in abbreviated form, with a separate value or with ``=``."""
    names = (word.partition("=")[0] for word in argv)
    return any(len(name) > 2 and option.startswith(name) for name in names)


def enablement(config: dict[str, Any], out: Path) -> int:
    """Run the config's enablement; leave its verdict and, when the combo is enabled, what a session starts from."""
    argv = [str(word) for word in config.get("argv") or []]
    if _gives(argv, _ENABLEMENT_OUT):
        raise SystemExit("an enablement's config names its directory as `enablement_out`, not in `argv`")
    given = Path(config["enablement_out"]) if config.get("enablement_out") else out / "enablement"
    code = run_command(_command("enablement", *argv, _ENABLEMENT_OUT, str(given)))
    handover = given / HANDOVER_DIR
    verdict = read_artifact(handover / VERDICT_FILE)
    enabled = bool(verdict and verdict.get("enabled")) and code == 0
    base = handover / BASE_LAUNCH_FILE
    rebuild = handover / REBUILD_FILE
    write(
        out / RESULT,
        {
            EXIT_CODE: code,
            STATUS: ENABLED if enabled else _why_not(code, verdict),
            "enabled": enabled,
            "verdict": verdict,
            "handover": str(handover) if handover.is_dir() else None,
            # What `hyperloom run --reference-script` takes: there only when the combo is enabled.
            "reference_script": str(base) if enabled and base.is_file() else None,
            # What the enablement left in the environment that no launch carries. A session started from it runs
            # in this environment, or after the rebuild.
            "left_in_place": list((verdict or {}).get("left_in_place") or []),
            "rebuild": str(rebuild) if rebuild.is_file() else None,
        },
    )
    if code == 0 and not enabled:
        print(f"the enablement exited 0 and left no verdict of an enabled combo in {handover}", file=sys.stderr)
        return EXIT_FAILED
    return code


def _link(link: Path, target: Path) -> None:
    """``link`` names ``target``, replacing what an earlier run of the job left there."""
    link.parent.mkdir(parents=True, exist_ok=True)
    tmp = link.with_name(f"{link.name}.{os.getpid()}.tmp")
    if tmp.is_symlink() or tmp.exists():
        tmp.unlink()
    tmp.symlink_to(target, target_is_directory=True)
    os.replace(tmp, link)


def _quantize_argv(config: dict[str, Any]) -> list[str]:
    """The arguments of ``hyperloom quantize`` for a job: the config's request, with nobody to ask."""
    for key in ("prompt", "workspace"):
        if not config.get(key):
            raise SystemExit(f"a quantization's config names its `{key}`")
    argv = ["--prompt", str(config["prompt"]), "--workspace", str(config["workspace"]), "--interactive", "off"]
    if config.get("quark_root"):
        argv += ["--quark-root", str(config["quark_root"])]
    if config.get("acceptable_eval_gap") is not None:
        argv += ["--acceptable-eval-gap", str(config["acceptable_eval_gap"])]
    if config.get("max_requantize_attempts") is not None:
        argv += ["--max-requantize-attempts", str(config["max_requantize_attempts"])]
    return argv


def quantize(config: dict[str, Any], out: Path) -> int:
    """Run the config's quantization; leave how it ended and where the model is."""
    argv = _quantize_argv(config)
    kept = out / "quantize.json"
    make_dirs(out)
    code = run_command(_command("quantize", *argv), stdout=kept)
    try:
        summary = extract_last_json_with_key(kept.read_text(encoding=UTF8, errors="replace"), STATUS) or {}
    except OSError:
        summary = {}
    status = summary.get(STATUS)
    model = summary.get("quantized_model_dir")
    wrote = status in WROTE_A_MODEL and isinstance(model, str) and Path(model).is_dir()
    partial = status == "partial"
    link = Path(config["model_link"]) if wrote and config.get("model_link") else None
    if link is not None:
        _link(link, Path(model))
    write(
        out / RESULT,
        {
            EXIT_CODE: code,
            STATUS: status,
            # The model the session after this job is given as --model: there only when the command wrote one.
            "quantized_model_dir": model if wrote else None,
            "model_link": str(link) if link is not None else None,
            "run_dir": summary.get("run_dir"),
            "assessment": summary.get("assessment"),
            # The model loads, and its audit or its eval is incomplete: the flow goes on unless told otherwise.
            "partial": partial,
        },
    )
    if code == 0 and not wrote:
        print(f"the quantization exited 0 and named no model that is there (status {status!r})", file=sys.stderr)
        return EXIT_FAILED
    if code == 0 and partial:
        print("the quantization is partial: the model loads, and its audit or its eval is incomplete", file=sys.stderr)
        if config.get("allow_partial") is False:
            return EXIT_FAILED
    return code


def _begun(out: Path) -> Path | None:
    """Only a missing record permits a first launch. The session command checks the recorded directory on resume."""
    path = out / LAUNCH_INFO
    try:
        record = read_json_strict(path, require_dict=True)
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise SystemExit(f"{path}: cannot read the session launch record: {exc}") from exc
    named = record.get(SESSION_DIR)
    if not isinstance(named, str) or not named.strip():
        raise SystemExit(f"{path}: the launch record does not name a session directory ({SESSION_DIR})")
    return Path(named)


def _ended(code: int, session_dir: Path | None) -> dict[str, Any]:
    """What a step over a session leaves: where the session is and how it ended, by the session's own report."""
    report = (read_artifact(session_dir / REPORTS_DIR / REPORT_FILE) if session_dir is not None else None) or {}
    return {
        EXIT_CODE: code,
        STATUS: str(report.get("stop_reason") or "no report"),
        SESSION_DIR: str(session_dir) if session_dir is not None else None,
        # The commit FINAL chose, as the report holds it; none for a session that ended before FINAL.
        "final": report.get("final"),
    }


def _in_full(word: str) -> str | None:
    """The switch of :data:`PER_RUN_SWITCHES` that ``word`` stands for without being its name: a long name cut
    short, which the command's parser takes, or ``-v`` more than once in one word; ``None`` for any other word."""
    if word.startswith("--"):
        cut = (name for name in PER_RUN_SWITCHES if name != word and name.startswith(word))
        return next(cut, None) if len(word) > 2 else None
    return "-v" if len(word) > 2 and word[0] == "-" and set(word[1:]) == {"v"} else None


def _first_launch(given: list[str]) -> list[str]:
    """The config's ``argv`` as a step's first launch gives it: refused when it names what the step gives itself,
    or a switch of one run in a form the step could not give again at a later launch."""
    for option in ("--resume", "--launch-info-file"):
        if _gives(given, option):
            raise SystemExit(f"a session's config does not give {option}: the step gives it")
    for word in given:
        if full := _in_full(word):
            raise SystemExit(
                f"a session's config names {full} in full, not as {word}: the step gives it again at each launch,"
                " by that name"
            )
    return given


def session(config: dict[str, Any], out: Path) -> int:
    """Run the config's session, or carry on the one an earlier launch of this step began, with the switches of the
    config that hold for one run (:data:`PER_RUN_SWITCHES`); leave where it is and how it ended."""
    begun = _begun(out)
    given = [str(word) for word in config.get("argv") or []]
    if begun is not None:
        argv = ["--resume", str(begun), *(word for word in given if word in PER_RUN_SWITCHES)]
    else:
        argv = _first_launch(given)
    code = run_command(_command("run", *argv, "--launch-info-file", str(out / LAUNCH_INFO)))
    write(out / RESULT, _ended(code, begun or _begun(out)))
    return code


def _session_of(config: dict[str, Any]) -> Path:
    """The session a step reads: the one its config names, else the one the step it needs left."""
    named = config.get(SESSION_DIR)
    if not named and config.get(NEEDS):
        named = (read_artifact(Path(str(config[NEEDS])) / RESULT) or {}).get(SESSION_DIR)
    if not named:
        raise SystemExit("a sweep's config names its session (`session_dir`), or the step needs the one that ran it")
    return Path(str(named))


def sweep(config: dict[str, Any], out: Path) -> int:
    """Sweep the config's closed session over concurrencies; leave how the sweep ended and where its summary is."""
    session_dir = _session_of(config)
    argv = [str(session_dir)]
    if config.get("concs"):
        argv += ["--conc-sweep-concs", ",".join(str(int(conc)) for conc in config["concs"])]
    code = run_command(_command("conc-sweep", *argv))
    summary = session_dir / REPORTS_DIR / SUMMARY_FILE
    write(
        out / RESULT,
        {
            EXIT_CODE: code,
            STATUS: "swept" if code == 0 else "not swept",
            SESSION_DIR: str(session_dir),
            "summary": str(summary) if summary.is_file() else None,
        },
    )
    return code


KINDS: dict[str, Callable[[dict[str, Any], Path], int]] = {
    "enablement": enablement,
    "quantize": quantize,
    "session": session,
    "sweep": sweep,
}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m hyperloom.cli.workflow.kinds", description=__doc__.split("\n\n")[0]
    )
    parser.add_argument("kind", choices=KINDS)
    parser.add_argument("--config", type=Path, required=True, help="the job's config, a JSON file")
    parser.add_argument("--out", type=Path, required=True, help="the job's folder")
    args = parser.parse_args(argv)
    try:
        config = read_json_strict(args.config, require_dict=True)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"{args.config}: cannot read the job's config: {exc}") from exc
    return KINDS[args.kind](config, args.out)


if __name__ == "__main__":
    sys.exit(main())
