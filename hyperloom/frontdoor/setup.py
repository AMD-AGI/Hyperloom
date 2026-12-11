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
ready, 1 when a step failed or something is still missing.

Three flags do one more thing each, with Hyperloom 1.x's own installer, carried in ``hyperloom.host_setup``:

- ``--apply-hotfix`` runs its host phases: the base preflight, then the ROCm profiler hotfix where it applies (a
  torch built for ROCm 7.2). It needs an account that may write ROCm's library directory.
- ``--verify-hotfix`` only checks that the hotfix is in place, and exits with that answer.
- ``--migrate-env FILE`` moves a 1.x workspace's ``.env`` over: the installer's settings go to the host file under
  the workspace, and the credentials stay where they are.

1.x's setup also installed a framework and wrote credentials to ``.env``. 2.0's keeps no credential, and refuses
the flags that ask for a framework install by name.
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

from hyperloom import host_setup
from hyperloom.frontdoor import Refused, bench, check, engine, forge, session
from hyperloom.host_setup import hostfile

READY, FAILED = 0, 1
#: What this Python must import, and the requirement that installs it: the pins of the ``llm`` and ``runner``
#: extras. ``lm_eval`` runs the engine's accuracy check, under the serving Python.
PACKAGES = (
    ("yaml", "PyYAML>=6.0"),
    ("packaging", "packaging"),
    ("claude_agent_sdk", "claude-agent-sdk>=0.2.110"),
    ("lm_eval", "lm_eval[api]==0.4.13"),
    # What the carried KernelForge imports, for a campaign whose kernel work hands it stages.
    *forge.PACKAGES,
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

    def run(self, argv: Sequence[str], *, env: Mapping[str, str] | None = None, always: bool = False) -> int:
        """Run ``argv`` with its output on the terminal; under ``--dry-run`` only say it. ``always`` is for a
        command that changes nothing itself in the mode this run is in."""
        said_only = self.dry_run and not always
        self.say(("would run: " if said_only else "running: ") + shlex.join(argv))
        if said_only:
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


def run_quiet(argv: Sequence[str], env: Mapping[str, str]) -> int:
    """Run ``argv`` with its output kept off the terminal, and return its exit code."""
    try:
        return subprocess.run(list(argv), env=dict(env), capture_output=True, check=False, timeout=300).returncode
    except (OSError, subprocess.TimeoutExpired):
        return 127


def _kernel_forge(setup: Setup) -> None:
    """KernelForge, which a campaign's kernel work may hand stages to: its command must start under this Python.
    A campaign uses it only when asked (``KERNEL_OPT_BACKEND_ORDER=forge``); setup prepares the host either way."""
    if any(not check._has(module) for module, _ in forge.PACKAGES):
        return  # said by the packages' step, and installed there when setup acts
    command = forge.probe()
    if setup.dry_run:
        setup.say("would check that KernelForge starts: " + shlex.join(command))
        return
    if run_quiet(command, {**setup.environ, "PYTHONPATH": forge.module_path(setup.environ)}) == 0:
        setup.say("KernelForge starts under this Python (a campaign uses it with KERNEL_OPT_BACKEND_ORDER=forge)")
    else:
        setup.missing("KernelForge does not start under this Python; to see why: " + shlex.join(command))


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


# -- the host, with 1.x's installer ------------------------------------------------------------------------------------


def installer_env(setup: Setup, workspace: Path) -> dict[str, str]:
    """The carried installer's environment: this one without anything that names a credential, with its root under
    the workspace, this Python as the one it verifies, and the switch that keeps it to the host."""
    env = {name: value for name, value in setup.environ.items() if not hostfile.is_credential(name)}
    env.update({
        "REPO_ROOT": str(hostfile.place(workspace)),
        host_setup.ENV_HOST_ONLY: "1",
        session.ENV_WORKSPACE: str(workspace),
        "PYTHON": sys.executable,
        "INFERENCE_OPTIMIZER_FORCE_PYTHON": "1",
    })  # fmt: skip
    return env


def _installer(setup: Setup, workspace: Path, *argv: str) -> int:
    """Run the carried installer with ``argv``, in the mode this run is in: its own ``--check-only`` and
    ``--dry-run`` change nothing, so it is run in every mode."""
    if not host_setup.INSTALLER.is_file():
        setup.missing(f"the installer is not at {host_setup.INSTALLER}")
        return 1
    if setup.acts:
        hostfile.place(workspace).mkdir(parents=True, exist_ok=True)
    mode = ["--check-only"] if setup.check_only else ["--dry-run"] if setup.dry_run else []
    return setup.run(["bash", str(host_setup.INSTALLER), *mode, *argv], env=installer_env(setup, workspace), always=True)


def _hotfix(setup: Setup, workspace: Path) -> None:
    """The installer's host phases: its base preflight, and the ROCm profiler hotfix where its own rule applies it."""
    if _installer(setup, workspace, "--install-framework", "none", "--yes") != 0:
        setup.missing("the installer's host phases did not pass; its lines above say why")
        return
    kept = hostfile.credentials_in(hostfile.path(workspace))
    if kept:  # the switch keeps the installer from writing one; a file that holds one all the same is said
        setup.missing(f"{hostfile.path(workspace)} names a credential ({', '.join(kept)}): remove it from that file")
        return
    found = hostfile.read(hostfile.path(workspace))
    if found:
        setup.say(f"the host file: {hostfile.path(workspace)} ({', '.join(sorted(found))})")


def migrate(source: str, workspace: Path | None, environ: Mapping[str, str]) -> int:
    """``--migrate-env``: bring a 1.x ``.env`` over. Returns the command's exit code."""

    def say(text: str) -> None:
        print(f"[hyperloom setup] {text}", flush=True)

    file = Path(source).expanduser()
    if not file.is_file():
        print(f"hyperloom setup: --migrate-env {source} is not a file", file=sys.stderr)
        return 2
    found = hostfile.survey(file)
    target = workspace or (Path(found.workspace).expanduser() if found.workspace else session.workspace_root(environ))
    say(f"migrating {file} to the workspace {target}")
    if found.moved:
        hostfile.write(hostfile.path(target), found.moved)
        say(f"moved to {hostfile.path(target)}: {', '.join(found.moved)}")
    else:
        say("it holds none of the installer's settings: nothing is moved")
    if found.workspace or workspace:
        say(f"the workspace is not kept in a file: export {session.ENV_WORKSPACE}={shlex.quote(str(target))}")
    if found.credentials:
        say(f"credentials stay in {file}, and are copied nowhere: {', '.join(found.credentials)}")
        say("export them in the shell that runs Hyperloom; this line loads them from that file:")
        print(f"  {hostfile.load_line(found)}", flush=True)
    if found.left:
        say(f"left in {file}; Hyperloom 2.0 reads none of them: {', '.join(found.left)}")
    say(f"{file} is not changed. Once the settings above are in use, it is yours to remove")
    return READY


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
    parser.add_argument("--apply-hotfix", action="store_true", help="Also run 1.x's host phases: the base preflight and the ROCm profiler hotfix (ROCm 7.2)")
    parser.add_argument("--verify-hotfix", action="store_true", help="Only check that the ROCm profiler hotfix is in place")
    parser.add_argument("--migrate-env", default=None, metavar="FILE", help="Only bring a Hyperloom 1.x .env over to the workspace")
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
    if args.migrate_env:
        return migrate(args.migrate_env, Path(args.user_data_path).expanduser() if args.user_data_path else None, setup.environ)
    if args.verify_hotfix:
        # As in 1.x: only this, and its answer is the command's.
        given = Path(args.user_data_path).expanduser() if args.user_data_path else session.workspace_root(setup.environ)
        setup.check_only = True
        return READY if setup.run(
            ["bash", str(host_setup.INSTALLER), "--verify-hotfix"], env=installer_env(setup, given), always=True
        ) == 0 else FAILED
    _framework(setup)
    _packages(setup)
    _kernel_forge(setup)
    _engine_and_git(setup)
    workspace = _workspace(setup, args.user_data_path)
    _tools(setup, workspace)
    if args.apply_hotfix:
        _hotfix(setup, workspace)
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
