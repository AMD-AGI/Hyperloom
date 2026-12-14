# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Two jobs a flow runs before a session: an enablement and a quantization.

A flow of fixed steps names this module as its job (``"job": "hyperloom.workflow.kinds"``, ``fixed.py``), and a
step's ``kind`` is ``enablement`` or ``quantize``. Each is one Hyperloom command, run as that command and not
imported, so a step is what a person would type:

    python -m hyperloom.workflow.kinds enablement --config C --out DIR
    python -m hyperloom.workflow.kinds quantize   --config C --out DIR

The job leaves ``result.json`` in its folder ``DIR`` and ends with the command's own exit code. The step that
follows reads what it needs from a path the config named, so a flow can be written before any of its steps has
run; a session that ``needs`` one of these steps does not start when the step failed.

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
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from hyperloom.workflow.fixed import RESULT, UTF8

#: What an enablement hands over, relative to its ``--out``: the folder, the base launch record, the verdict and the
#: rebuild script. The command's own names; a test holds these to them.
HANDOVER_DIR = "handover"
BASE_LAUNCH_FILE = "base_launch.json"
VERDICT_FILE = "verdict.json"
REBUILD_FILE = "rebuild.sh"
#: The statuses of a quantization that wrote a model.
WROTE_A_MODEL = ("success", "partial")
EXIT_FAILED = 1
#: An enablement's status when its combo is enabled, and for the exit codes that leave no verdict.
ENABLED = "enabled"
NOT_ENABLED = "not enabled"
_WITHOUT_VERDICT = {2: "refused", 3: "busy"}

#: Runs a command and returns its exit code; with ``stdout`` given, the command's output goes to that file.
Run = Callable[..., int]


def _command(*words: str) -> list[str]:
    """A Hyperloom command, by the Python that runs this job."""
    return [sys.executable, "-m", "hyperloom", *words]


def run_command(argv: Sequence[str], *, stdout: Path | None = None, environ: Mapping[str, str] | None = None) -> int:
    """Run ``argv`` to its end. Its errors go to this job's own, which the flow keeps as the job's log."""
    env = None if environ is None else dict(environ)
    if stdout is None:
        return subprocess.run(list(argv), check=False, env=env).returncode
    with stdout.open("wb") as kept:
        return subprocess.run(list(argv), check=False, env=env, stdout=kept).returncode


def _read(path: Path) -> dict[str, Any]:
    document = json.loads(Path(path).read_text(encoding=UTF8))
    if not isinstance(document, dict):
        raise SystemExit(f"{path}: a job's config is a JSON object")
    return document


def _write(path: Path, document: dict[str, Any]) -> None:
    """Whole or not at all: a job's files are read once the job has ended, and never half-written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(document, indent=1) + "\n", encoding=UTF8)
    os.replace(tmp, path)


def _document(path: Path) -> dict[str, Any] | None:
    """The JSON object in ``path``; ``None`` when it is not there or is not one."""
    try:
        document = json.loads(path.read_text(encoding=UTF8))
    except (OSError, ValueError):
        return None
    return document if isinstance(document, dict) else None


def _why_not(code: int, verdict: dict[str, Any] | None) -> str:
    """Why a combo is not enabled, in a word a flow's state keeps: the verdict's own reason, or the exit code's
    meaning when the command left no verdict."""
    if verdict is not None:
        return str(verdict.get("stop_reason") or NOT_ENABLED)
    return _WITHOUT_VERDICT.get(code, NOT_ENABLED)


def enablement(
    config: dict[str, Any], out: Path, *, run: Run | None = None, environ: Mapping[str, str] | None = None
) -> int:
    """Run the config's enablement; leave its verdict and, when the combo is enabled, what a session starts from."""
    argv = [str(word) for word in config.get("argv") or []]
    if "--out" in argv or any(word.startswith("--out=") for word in argv):
        raise SystemExit("an enablement's config names its directory as `enablement_out`, not in `argv`")
    given = Path(config["enablement_out"]) if config.get("enablement_out") else out / "enablement"
    code = (run or run_command)(_command("enablement", *argv, "--out", str(given)), environ=environ)
    handover = given / HANDOVER_DIR
    verdict = _document(handover / VERDICT_FILE)
    enabled = bool(verdict and verdict.get("enabled")) and code == 0
    base = handover / BASE_LAUNCH_FILE
    rebuild = handover / REBUILD_FILE
    _write(
        out / RESULT,
        {
            "exit_code": code,
            "status": ENABLED if enabled else _why_not(code, verdict),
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


def _summary(text: str) -> dict[str, Any]:
    """The JSON object a quantization answered with: the last one in its output that says how it ended, whatever
    was printed before it; empty when there is none."""
    decoder = json.JSONDecoder()
    found: dict[str, Any] = {}
    at = text.find("{")
    while at != -1:
        try:
            document, end = decoder.raw_decode(text, at)
        except ValueError:
            at = text.find("{", at + 1)
            continue
        if isinstance(document, dict) and "status" in document:
            found = document
        at = text.find("{", end)
    return found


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


def quantize(
    config: dict[str, Any], out: Path, *, run: Run | None = None, environ: Mapping[str, str] | None = None
) -> int:
    """Run the config's quantization; leave how it ended and where the model is."""
    argv = _quantize_argv(config)
    kept = out / "quantize.json"
    out.mkdir(parents=True, exist_ok=True)
    code = (run or run_command)(_command("quantize", *argv), stdout=kept, environ=environ)
    try:
        summary = _summary(kept.read_text(encoding=UTF8, errors="replace"))
    except OSError:
        summary = {}
    status = summary.get("status")
    model = summary.get("quantized_model_dir")
    wrote = status in WROTE_A_MODEL and isinstance(model, str) and Path(model).is_dir()
    partial = status == "partial"
    link = Path(config["model_link"]) if wrote and config.get("model_link") else None
    if link is not None:
        _link(link, Path(model))
    _write(
        out / RESULT,
        {
            "exit_code": code,
            "status": status,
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


KINDS: dict[str, Callable[..., int]] = {"enablement": enablement, "quantize": quantize}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m hyperloom.workflow.kinds", description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="kind", required=True)
    for kind in KINDS:
        one = commands.add_parser(kind)
        one.add_argument("--config", required=True, help="the job's config, a JSON file")
        one.add_argument("--out", required=True, help="the job's folder")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    return KINDS[args.kind](_read(Path(args.config)), out)


if __name__ == "__main__":
    sys.exit(main())
