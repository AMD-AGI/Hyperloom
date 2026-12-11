# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``hyperloom setup``: make this host ready for ``hyperloom optimize``.

It is run once, with the Python that will run the campaign: the one that imports the serving framework. In order:

1. the serving framework: one that 2.0 serves must import (it is never installed here);
2. the packages the engine and the bench import, installed into this Python when missing;
3. the engine and git;
4. the workspace, ``$USER_DATA_PATH``;
5. the bench's tools, staged once into the workspace with a Python of their own;
6. an LLM credential in the environment.

``--check-only`` looks and changes nothing; ``--dry-run`` says what would be done. Exit code 0 when the host is
ready, 1 when a step failed or something is still missing. Hyperloom 1.x's setup also installed a framework, patched
ROCm's profiler libraries and wrote credentials to ``.env``; 2.0's does none of that, and refuses the flags that ask
for it by name.
"""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import sys
import sysconfig
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from hyperloom.frontdoor import Refused, bench, check, engine, session

READY, FAILED = 0, 1
#: What this Python must import, and the requirement that installs it: the pins of the ``llm`` and ``runner``
#: extras. ``lm_eval`` runs the engine's accuracy check, under the serving Python.
PACKAGES = (
    ("yaml", "PyYAML>=6.0"),
    ("packaging", "packaging"),
    ("claude_agent_sdk", "claude-agent-sdk>=0.2.110"),
    ("lm_eval", "lm_eval[api]==0.4.13"),
)
#: What the Python that stages the bench's tools must import, beside ``inference_suite`` itself.
STAGE_PACKAGES = ("PyYAML>=6.0", "packaging")
ENV_STAGE_PYTHON = "HYPERLOOM_STAGE_PYTHON"
STAGE_VENV = "stage-venv"
STAGE_TRIES = 3
#: 1.x's installer flags that ask for what 2.0's setup does not do.
_REFUSED = {
    "--framework-env": "2.0 installs no framework: serve from a Python that already has one",
    "--vllm-venv-root": "2.0 installs no framework: serve from a Python that already has one",
    "--deps-root": "2.0 clones no dependency: the bench's tools go under the workspace",
    "--verify-hotfix": "2.0 does not patch ROCm's profiler libraries",
}


@dataclass
class Setup:
    """One run of the command: how it acts, and what it found."""

    check_only: bool = False
    dry_run: bool = False
    environ: Mapping[str, str] = field(default_factory=lambda: os.environ)
    ok: bool = True

    @property
    def acts(self) -> bool:
        return not (self.check_only or self.dry_run)

    def say(self, text: str) -> None:
        print(f"[hyperloom setup] {text}", flush=True)

    def missing(self, text: str) -> None:
        self.ok = False
        print(f"[hyperloom setup] NOT READY: {text}", flush=True)

    def run(self, argv: Sequence[str], *, env: Mapping[str, str] | None = None) -> int:
        """Run ``argv`` with its output on the terminal; under ``--dry-run`` only say it."""
        self.say(("would run: " if self.dry_run else "running: ") + shlex.join(argv))
        if self.dry_run:
            return 0
        return run_command(argv, dict(self.environ if env is None else env))


def run_command(argv: Sequence[str], env: Mapping[str, str]) -> int:
    try:
        return subprocess.run(list(argv), env=dict(env), check=False).returncode
    except OSError as error:
        print(f"[hyperloom setup] {argv[0]} could not be run: {error}", flush=True)
        return 127


# -- the steps ---------------------------------------------------------------------------------------------------------


def _framework(setup: Setup) -> None:
    named = setup.environ.get(check.ENV_FRAMEWORK, "").strip().lower()
    wanted = (named,) if named else check.FRAMEWORKS
    found = [name for name in wanted if name in check.FRAMEWORKS and check._has(name)]
    if found:
        setup.say(f"the serving framework: {', '.join(found)}, in {sys.executable}")
    else:
        setup.missing(
            f"{sys.executable} imports none of {', '.join(wanted)}: run setup with the Python that serves the model"
        )


def externally_managed() -> bool:
    """Whether this Python is the system's own, which pip changes only when told it may."""
    if sys.prefix != sys.base_prefix:
        return False
    return (Path(sysconfig.get_path("stdlib")) / "EXTERNALLY-MANAGED").is_file()


def _packages(setup: Setup) -> None:
    lacking = [requirement for module, requirement in PACKAGES if not check._has(module)]
    if not lacking:
        setup.say("the packages the engine and the bench import are here")
        return
    if setup.check_only:
        setup.missing(f"{sys.executable} lacks {', '.join(lacking)}")
        return
    command = [sys.executable, "-m", "pip", "install", "--no-input", "--disable-pip-version-check"]
    if externally_managed():
        command.append("--break-system-packages")
    if setup.run([*command, *lacking]) != 0:
        setup.missing(f"pip could not install {', '.join(lacking)} into {sys.executable}")


def _engine_and_git(setup: Setup) -> None:
    try:
        setup.say(f"the engine: {engine.root(setup.environ)}")
    except Refused as refused:
        setup.missing(" ".join(refused.lines))
    if shutil.which("git"):
        setup.say(f"git: {shutil.which('git')}")
    else:
        setup.missing("git is not on PATH: the served tree is kept as a git repository")


def _workspace(setup: Setup, given: str | None) -> Path:
    workspace = Path(given).expanduser() if given else session.workspace_root(setup.environ)
    if setup.acts:
        try:
            workspace.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            setup.missing(f"the workspace {workspace} cannot be made: {error}")
            return workspace
    if workspace.is_dir() and not os.access(workspace, os.W_OK | os.X_OK):
        setup.missing(f"the workspace {workspace} is not writable by this account")
    else:
        setup.say(f"the workspace: {workspace}" + ("" if workspace.is_dir() else " (not made yet)"))
    return workspace


def _suite_parent() -> str:
    """The directory ``inference_suite`` is imported from, for the Python that stages."""
    import inference_suite

    return str(Path(inference_suite.__file__).resolve().parents[1])


def stage_python(setup: Setup, workspace: Path) -> str | None:
    """The Python that stages the tools: the one ``$HYPERLOOM_STAGE_PYTHON`` names, else a venv in the workspace made
    for it. Staging installs the suite's own pinned packages into the Python that runs it, so it is never the serving
    Python's. ``None`` when there is none and none can be made."""
    named = setup.environ.get(ENV_STAGE_PYTHON, "").strip()
    if named:
        if not (Path(named).is_file() and os.access(named, os.X_OK)):
            setup.missing(f"${ENV_STAGE_PYTHON}={named} is not a Python that can be run")
            return None
        return named
    venv = workspace / "runtime" / STAGE_VENV
    python = venv / "bin" / "python"
    if python.is_file() or setup.dry_run:
        if not python.is_file():
            setup.say(f"would make a venv for staging at {venv}")
        return str(python)
    if setup.run([sys.executable, "-m", "venv", str(venv)]) != 0:
        setup.missing(
            f"a venv for staging could not be made at {venv}: name a Python that has PyYAML and packaging "
            f"with ${ENV_STAGE_PYTHON}"
        )
        return None
    if setup.run([str(python), "-m", "pip", "install", "--no-input", "--disable-pip-version-check", *STAGE_PACKAGES]) != 0:
        setup.missing(f"pip could not install {', '.join(STAGE_PACKAGES)} into {venv}")
        return None
    return str(python)


def _tools(setup: Setup, workspace: Path) -> None:
    """Stage the tools every measured round runs, unless they are staged or the engine's own bench is asked for."""
    try:
        by = bench.which(setup.environ)
    except Refused as refused:
        setup.missing(" ".join(refused.lines))
        return
    if by != bench.SUITE:
        setup.say(f"the bench: the engine's own (${bench.ENV_BENCH}={by}); no tools are staged")
        return
    named = setup.environ.get(bench.ENV_TOOL_CACHE, "").strip()
    cache = Path(named).expanduser() if named else workspace / "runtime" / "tool-cache"
    if (cache / bench.MANIFEST_FILE).is_file():
        setup.say(f"the bench's tools: staged at {cache}")
        return
    if setup.check_only:
        setup.missing(f"the bench's tools are not staged at {cache}")
        return
    python = stage_python(setup, workspace)
    if python is None:
        return
    env = dict(setup.environ)
    env["PYTHONPATH"] = os.pathsep.join(part for part in (_suite_parent(), env.get("PYTHONPATH", "")) if part)
    command = [python, "-m", "inference_suite", "stage", "--tool-cache", str(cache)]
    setup.say("staging the bench's tools: it needs the network, and takes some minutes the first time")
    for attempt in range(1, STAGE_TRIES + 1):
        if setup.run(command, env=env) == 0:
            if setup.acts:
                setup.say(f"the bench's tools: staged at {cache}")
            return
        setup.say(f"staging did not finish (try {attempt} of {STAGE_TRIES})")
    setup.missing(f"the bench's tools could not be staged at {cache}; the lines above say why")


def _credentials(setup: Setup) -> None:
    from hyperloom_common.llm import llm_config

    if llm_config.anthropic_agent_credentialed(setup.environ):
        setup.say("an LLM credential is in the environment")
    else:
        setup.missing(
            "no LLM credential is in the environment: export ANTHROPIC_API_KEY (and ANTHROPIC_BASE_URL for a gateway) "
            "before `hyperloom optimize`; setup keeps no credential"
        )


# -- the command -------------------------------------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hyperloom setup", description=(__doc__ or "").split("\n\n")[0], allow_abbrev=False
    )
    parser.add_argument("--check-only", action="store_true", help="Verify only; change nothing")
    parser.add_argument("--dry-run", action="store_true", help="Say what would be done; change nothing")
    parser.add_argument("--user-data-path", default=None, metavar="PATH", help="The workspace, in place of $USER_DATA_PATH")
    parser.add_argument("--yes", "-y", action="store_true", help="Taken: 2.0's setup asks nothing")
    parser.add_argument("--install-framework", default="none", metavar="FW", help="Only `none`: 2.0 installs no framework")
    parser.add_argument("--frameworks", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--require-frameworks", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--skip-base-check", action="store_true", help=argparse.SUPPRESS)
    for flag in _REFUSED:
        parser.add_argument(flag, nargs="?", const=True, default=None, help=argparse.SUPPRESS)
    return parser


def refusals(args: argparse.Namespace) -> list[str]:
    lines = [
        f"{flag} is refused: {why}" for flag, why in _REFUSED.items() if getattr(args, flag[2:].replace("-", "_")) is not None
    ]
    if str(args.install_framework).lower() != "none":
        lines.append(
            f"--install-framework {args.install_framework} is refused: 2.0 installs no framework; "
            "serve from a Python that already has one"
        )
    return lines


def run(argv: Sequence[str] | None = None, environ: Mapping[str, str] | None = None) -> int:
    # 1.x forwards what follows `--` to its installer; the same words are this command's own flags.
    words = [word for word in (sys.argv[1:] if argv is None else argv) if word != "--"]
    args = _parser().parse_args(words)
    refused = refusals(args)
    if refused:
        for line in refused:
            print(f"hyperloom setup: {line}", file=sys.stderr)
        return 2
    setup = Setup(check_only=args.check_only, dry_run=args.dry_run, environ=os.environ if environ is None else environ)
    _framework(setup)
    _packages(setup)
    _engine_and_git(setup)
    workspace = _workspace(setup, args.user_data_path)
    _tools(setup, workspace)
    _credentials(setup)
    if not setup.ok:
        setup.say("this host is not ready: the lines marked NOT READY say what is left")
        return FAILED
    if setup.dry_run:
        setup.say("done (dry run: nothing was changed)")
        return READY
    setup.say("this host is ready" + (" (check only: nothing was changed)" if setup.check_only else ""))
    if args.user_data_path and setup.environ.get(session.ENV_WORKSPACE, "").strip() != args.user_data_path:
        setup.say(f"before a run: export {session.ENV_WORKSPACE}={shlex.quote(str(workspace))}")
    setup.say("next: hyperloom check <model directory>, then hyperloom optimize --model <model directory> ...")
    return READY


def main(argv: Sequence[str] | None = None) -> int:
    return run(argv)


__all__ = ["FAILED", "PACKAGES", "READY", "Setup", "main", "run", "stage_python"]
