# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``hyperloom setup``: make this host ready for ``hyperloom optimize``.

It is run once, with the Python that will run the campaign: the one that imports the serving framework. In order:

1. the serving framework: one that 2.0 serves must import (it is installed only when ``--install-framework`` asks);
2. the packages the engine and the bench import, installed into this Python when missing;
3. the engine and git;
4. the workspace, ``$USER_DATA_PATH``;
5. the bench's tools, staged once into the workspace with a Python of their own;
6. an LLM credential in the environment.

``--check-only`` looks and changes nothing; ``--dry-run`` says what would be done. Exit code 0 when the host is
ready, 1 when a step failed or something is still missing.

Four flags do one more thing each, with Hyperloom 1.x's own installer, carried in ``hyperloom.host_setup``:

- ``--install-framework sglang|vllm`` installs the framework first, on a host that has ROCm and a ROCm torch and no
  framework: the installer's base preflight, its framework install, and the profiler hotfix where its own rule
  applies it. Setup's own steps then run in a new process of the serving Python, which is the isolated
  environment's after a vLLM install into one. ``--framework-env``, ``--vllm-venv-root`` and ``--deps-root`` place
  the install, as in 1.x.
- ``--apply-hotfix`` runs its host phases: the base preflight, then the ROCm profiler hotfix where it applies (a
  torch built for ROCm 7.2). It needs an account that may write ROCm's library directory.
- ``--verify-hotfix`` only checks that the hotfix is in place, and exits with that answer.
- ``--migrate-env FILE`` moves a 1.x workspace's ``.env`` over: the installer's settings go to the host file under
  the workspace, and the credentials stay where they are.

``--print-env`` only prints the settings a run takes from the host file, as ``export`` lines a shell can ``eval``.

1.x's setup also wrote credentials to ``.env``. 2.0's keeps no credential. It installs SGLang and vLLM, the
frameworks 2.0 serves, and refuses any other by name.
"""

from __future__ import annotations

import argparse
import importlib.util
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
from hyperloom.frontdoor import Refused, bench, check, engine, forge, hostenv, packages, session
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
#: The frameworks ``--install-framework`` installs: the ones 2.0 serves.
INSTALLABLE = check.FRAMEWORKS
FRAMEWORK_ENVS = ("shared", "isolated")
#: The installer's flags that place a framework install. Each is forwarded with one, and refused without.
_PLACING = ("--framework-env", "--vllm-venv-root", "--deps-root")
#: The flags that are a command of their own: each does only its one thing.
_ALONE = ("--migrate-env", "--verify-hotfix", "--print-env")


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


def _framework(setup: Setup, listed: Sequence[str] = (), require: bool = False, elsewhere: str = "") -> None:
    """A framework 2.0 serves must import: one of ``listed`` (``--frameworks``), else the one ``$FRAMEWORK`` names,
    else any. With ``require`` (``--require-frameworks``) every one looked for must. ``elsewhere`` is the Python the
    host file says an install put the framework under, when there is one."""
    named = setup.environ.get(check.ENV_FRAMEWORK, "").strip().lower()
    wanted = tuple(listed) or ((named,) if named else check.FRAMEWORKS)
    found = [name for name in wanted if name in check.FRAMEWORKS and check._has(name)]
    lacking = [name for name in wanted if name not in found]
    if found and require and lacking:
        setup.missing(f"{sys.executable} does not import {', '.join(lacking)}, and --require-frameworks asks for each")
    elif found:
        setup.say(f"the serving framework: {', '.join(found)}, in {sys.executable}")
    elif elsewhere and os.path.abspath(elsewhere) != os.path.abspath(sys.executable):
        setup.missing(
            f"{sys.executable} imports none of {', '.join(wanted)}; setup installed the framework into an environment "
            f"of its own: run setup with {elsewhere}"
        )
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


def fails_at_import(module: str, environ: Mapping[str, str]) -> bool:
    """Whether ``module`` is installed in this Python and its import fails, asked of a process of its own: an
    import that fails can leave this one in a state nothing else should run in. ``False`` for a module that is not
    installed, and when the question cannot be asked. It changes nothing, so it is asked in every mode."""
    try:
        if importlib.util.find_spec(module) is None:
            return False
    except (ImportError, ValueError):
        return False
    try:
        done = subprocess.run(
            [sys.executable, "-c", f"import {module}"], env=dict(environ), capture_output=True, check=False, timeout=300
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return done.returncode != 0


def _tensorizer(setup: Setup) -> None:
    """A package vLLM's requirements install and vLLM itself takes as optional. One that is installed and fails at
    import is worse than none: a vLLM server may end at its start on it, and a campaign then has nothing to
    measure. Seen with tensorizer 2.10.1 under Python 3.14. Setup says it, with the command that takes it out."""
    if check._has("vllm") and fails_at_import("tensorizer", setup.environ):
        setup.missing(
            f"tensorizer is installed in {sys.executable} and fails at import; a vLLM server may end at its start on "
            f"that, and vLLM serves without the package: {sys.executable} -m pip uninstall -y tensorizer"
        )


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
    """The module path ``inference_suite`` runs from, for the Python that stages: the folder it is imported from,
    then the other folders its tree keeps packages in."""
    import inference_suite
    from hyperloom_common.checkout import import_roots

    return os.pathsep.join(str(folder) for folder in import_roots(Path(inference_suite.__file__).resolve().parent))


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
    if (
        setup.run([str(python), "-m", "pip", "install", "--no-input", "--disable-pip-version-check", *STAGE_PACKAGES])
        != 0
    ):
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
    from hyperloom.frontdoor import credentials
    from hyperloom_common.llm import llm_config

    found = credentials.survey(setup.environ)
    if found.credentialed:
        setup.say("an LLM credential is in the environment")
    else:
        setup.missing(
            "no LLM credential is in the environment"
            + (f" ({found.why_not})" if found.why_not else "")
            + ": export ANTHROPIC_API_KEY (and ANTHROPIC_BASE_URL for a gateway) "
            "before `hyperloom optimize`; setup keeps no credential"
        )
    if found.other_backend:
        setup.missing(
            f"${llm_config.AGENT_BACKEND_ENV}={found.other_backend}: {credentials.CLAUDE_ONLY}; unset it, or a "
            "campaign is refused at its start"
        )
    for note in found.notes:
        setup.say(f"note: {note}")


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
        hostfile.keep_private(workspace)
    mode = ["--check-only"] if setup.check_only else ["--dry-run"] if setup.dry_run else []
    return setup.run(
        ["bash", str(host_setup.INSTALLER), *mode, *argv], env=installer_env(setup, workspace), always=True
    )


def frameworks_named(args: argparse.Namespace) -> list[str]:
    """The names ``--frameworks`` lists, lower case, in order."""
    return [name.strip().lower() for name in (args.frameworks or "").split(",") if name.strip()]


def installer_words(args: argparse.Namespace, install: str) -> list[str]:
    """The installer's own flags for this run: the framework to install, and each of 1.x's flags the command line
    gave. It asks nothing (``--yes``): setup has no terminal of its own to answer on."""
    words = ["--install-framework", install]
    for flag in _PLACING:
        value = getattr(args, flag[2:].replace("-", "_"))
        if value is not None:
            words += [flag, value]
    if args.frameworks is not None:
        words += ["--frameworks", ",".join(frameworks_named(args))]
    if args.require_frameworks:
        words.append("--require-frameworks")
    if args.skip_base_check:
        words.append("--skip-base-check")
    return [*words, "--yes"]


def _host_file(setup: Setup, workspace: Path) -> bool:
    """Say what the installer left in the host file. ``False``, and not ready, when the file names a credential: the
    switch keeps the installer from writing one, and a file that holds one all the same is said."""
    if setup.acts:  # the script writes the file with the account's mask: it is made this account's alone
        hostfile.keep_private(workspace)
    kept = hostfile.credentials_in(hostfile.path(workspace))
    if kept:
        setup.missing(f"{hostfile.path(workspace)} names a credential ({', '.join(kept)}): remove it from that file")
        return False
    found = hostfile.read(hostfile.path(workspace))
    if found:
        setup.say(f"the host file: {hostfile.path(workspace)} ({', '.join(sorted(found))})")
    why = hostfile.not_private(workspace)
    if why:
        setup.say(f"the host file lends a run nothing, and setup follows no Python it names: {why}")
    return True


def _hotfix(setup: Setup, workspace: Path, words: Sequence[str]) -> None:
    """The installer's host phases: its base preflight, and the ROCm profiler hotfix where its own rule applies it."""
    if _installer(setup, workspace, *words) != 0:
        setup.missing("the installer's host phases did not pass; its lines above say why")
        return
    _host_file(setup, workspace)


def imported_from(python: str, module: str, env: Mapping[str, str]) -> str:
    """Where ``python`` imports ``module`` from: the package's file, or "" when it does not import it or cannot be
    asked. A new process is asked, since this one may have been running while the module was installed."""
    code = (
        "import importlib.util, sys\n"
        "spec = importlib.util.find_spec(sys.argv[1])\n"
        "print((spec.origin or next(iter(spec.submodule_search_locations or []), '')) if spec else '')\n"
    )
    try:
        done = subprocess.run(
            [python, "-c", code, module], env=dict(env), capture_output=True, text=True, check=False, timeout=120
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    lines = done.stdout.strip().splitlines()
    return lines[-1].strip() if done.returncode == 0 and lines else ""


def _under(path: str, directory: str) -> bool:
    try:
        return Path(path).resolve().is_relative_to(Path(directory).resolve())
    except OSError:
        return False


def _source_checkout(setup: Setup, args: argparse.Namespace, install: str, workspace: Path, python: str) -> None:
    """Make the host file say where the installed framework is served from: the checkout of a build from source
    (``FRAMEWORK_REPO_PATH``, which a campaign takes as its source tree), or nothing. The installer records the
    checkout of a vLLM build only, and takes no name out: an SGLang build is recorded here, and a checkout an earlier
    install left is dropped when the framework is not served from it."""
    file = hostfile.path(workspace)
    recorded = hostfile.read(file, only=(hostenv.ENV_FRAMEWORK_PATH,)).get(hostenv.ENV_FRAMEWORK_PATH, "")
    candidates = [recorded]
    if install == "sglang":
        # Where the installer clones SGLang for a build from source: $SGLANG_ROOT, else under its dependency root.
        deps = (
            args.deps_root
            or setup.environ.get("HYPERLOOM_CACHE_DIR", "").strip()
            or str(hostfile.place(workspace) / ".cache")
        )
        candidates.append(setup.environ.get("SGLANG_ROOT", "").strip() or str(Path(deps).expanduser() / "sglang"))
    origin = imported_from(python, install, setup.environ)
    for candidate in candidates:
        if candidate and origin and (Path(candidate) / ".git").exists() and _under(origin, candidate):
            if candidate != recorded:
                hostfile.write(file, {hostenv.ENV_FRAMEWORK_PATH: str(Path(candidate).resolve())})
            setup.say(f"{install} is served from a checkout, which a campaign takes as its source tree: {candidate}")
            return
    if recorded:
        hostfile.forget(file, (hostenv.ENV_FRAMEWORK_PATH,))
        setup.say(f"{install} is not served from {recorded}: the host file no longer names it as the source tree")


def tree() -> str:
    """The folders this tree's packages are imported from, as one module path: what another Python needs to
    run this package."""
    return packages.joined()


def own_words(args: argparse.Namespace) -> list[str]:
    """The command line of setup's own steps, for the process that carries on after an install: this run's mode,
    workspace and frameworks, and nothing that would run the installer again."""
    words = [flag for flag, given in (("--check-only", args.check_only), ("--dry-run", args.dry_run)) if given]
    if args.user_data_path:
        words += ["--user-data-path", args.user_data_path]
    if args.frameworks is not None:
        words += ["--frameworks", ",".join(frameworks_named(args))]
    if args.require_frameworks:
        words.append("--require-frameworks")
    return words


def _carry_on(setup: Setup, python: str, words: Sequence[str]) -> int:
    """Run setup's own steps in a new process of ``python``, and return its exit code. A process that was running
    while a framework was installed does not see it; and after an install into an environment of its own, the
    Python that serves is that environment's."""
    env = dict(setup.environ)
    env["PYTHONPATH"] = os.pathsep.join(part for part in (tree(), env.get("PYTHONPATH", "")) if part)
    return setup.run([python, "-m", "hyperloom", "setup", *words], env=env, always=True)


def _with_install(setup: Setup, args: argparse.Namespace, install: str) -> int:
    """``--install-framework sglang|vllm``: the installer first, then setup's own steps under the Python that serves.
    Returns the command's exit code."""
    workspace = _workspace(setup, args.user_data_path)
    if not setup.ok:  # the installer's root is under the workspace
        setup.say("this host is not ready: the lines marked NOT READY say what is left")
        return FAILED
    if args.apply_hotfix:
        setup.say("--apply-hotfix: an install runs the installer's hotfix phase itself")
    setup.say(f"the framework: {install}, with Hyperloom 1.x's installer, before setup's own steps")
    if _installer(setup, workspace, *installer_words(args, install)) != 0 or not _host_file(setup, workspace):
        if setup.ok:
            setup.missing(f"the installer did not finish for {install}; its lines above say why")
        if install == "vllm":
            setup.say(
                "vLLM goes to /opt/hyperloom unless told otherwise: an account that cannot write there names other "
                "places with --vllm-venv-root PATH and, for a source build, VLLM_ROOT=PATH"
            )
        setup.say("this host is not ready: the lines marked NOT READY say what is left")
        return FAILED
    isolated = hostfile.serving_python(workspace)
    serving = isolated or sys.executable
    if not setup.acts and not isolated:
        # Nothing was installed, so this process sees all there is to see.
        return _own_steps(setup, args, workspace=workspace, installs_later=setup.dry_run)
    if setup.acts:
        _source_checkout(setup, args, install, workspace, serving)
    if isolated:
        setup.say(f"the serving Python is {serving}: setup carries on under it")
    else:
        setup.say("setup carries on in a new process, which sees what was installed")
    code = _carry_on(setup, serving, own_words(args))
    if code == READY and isolated and os.path.abspath(isolated) != os.path.abspath(sys.executable):
        prefix = f"PYTHONPATH={shlex.quote(tree())} {shlex.quote(serving)} -m hyperloom"
        setup.say(f"the framework is in an environment of its own: run Hyperloom with its Python, as `{prefix} ...`")
    return code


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


def print_env(workspace: Path) -> int:
    """``--print-env``: the settings a run takes from the host file, as ``export`` lines. Nothing but those lines and
    comments goes to stdout, so a shell can ``eval`` what is printed. A run takes them by itself; this is for a
    shell that wants them, and for seeing what setup kept."""
    file = hostfile.path(workspace)
    found = hostfile.read(file, only=hostenv.RUN_SETTINGS)
    if not file.is_file():
        print(f"# no host file at {file}: setup has kept nothing for this workspace")
        return READY
    why = hostfile.not_private(workspace)
    if why:
        print(f"# a run takes nothing from the host file: {why}")
        return READY
    print(f"# from {file}: what setup found on this host; a run takes each unless its environment sets the name")
    for name in hostenv.RUN_SETTINGS:
        if found.get(name):
            print(f"export {name}={shlex.quote(found[name])}")
    python = hostfile.serving_python(workspace)
    if python:
        print(f"# the framework is in an environment of its own: run Hyperloom with {python}")
    return READY


# -- the command -------------------------------------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hyperloom setup", description=(__doc__ or "").split("\n\n")[0], allow_abbrev=False
    )
    parser.add_argument("--check-only", action="store_true", help="Verify only; change nothing")
    parser.add_argument("--dry-run", action="store_true", help="Say what would be done; change nothing")
    parser.add_argument(
        "--user-data-path", default=None, metavar="PATH", help="The workspace, in place of $USER_DATA_PATH"
    )
    parser.add_argument("--yes", "-y", action="store_true", help="Taken: 2.0's setup asks nothing")
    parser.add_argument(
        "--install-framework",
        default="none",
        metavar="FW",
        help="Install a framework first, with 1.x's installer: sglang or vllm (default: none)",
    )
    parser.add_argument(
        "--framework-env",
        default=None,
        metavar="MODE",
        help="With an install: shared or isolated (vLLM goes to an isolated environment unless told)",
    )
    parser.add_argument(
        "--vllm-venv-root",
        default=None,
        metavar="PATH",
        help="With an install of vLLM: its isolated environment (default: /opt/hyperloom/vllm-venv)",
    )
    parser.add_argument(
        "--deps-root",
        default=None,
        metavar="PATH",
        help="With an install: where the dependency checkouts go (default: under the workspace)",
    )
    parser.add_argument(
        "--frameworks",
        default=None,
        metavar="LIST",
        help="The frameworks to look for, comma separated (default: $FRAMEWORK, else vllm and sglang)",
    )
    parser.add_argument(
        "--require-frameworks", action="store_true", help="Every framework looked for must import, not one of them"
    )
    parser.add_argument(
        "--skip-base-check", action="store_true", help="With the installer: leave its base preflight out"
    )
    parser.add_argument(
        "--apply-hotfix",
        action="store_true",
        help="Also run 1.x's host phases: the base preflight and the ROCm profiler hotfix (ROCm 7.2)",
    )
    parser.add_argument(
        "--verify-hotfix", action="store_true", help="Only check that the ROCm profiler hotfix is in place"
    )
    parser.add_argument(
        "--migrate-env", default=None, metavar="FILE", help="Only bring a Hyperloom 1.x .env over to the workspace"
    )
    parser.add_argument(
        "--print-env",
        action="store_true",
        help="Only print the settings a run takes from the host file, as export lines",
    )
    return parser


def refusals(args: argparse.Namespace) -> list[str]:
    """What this command line asks that setup will not do, one line each. Nothing is made before they are said."""
    lines: list[str] = []
    served = " and ".join(check.FRAMEWORKS)
    install = str(args.install_framework).strip().lower()
    if install == "atom":
        lines.append(f"--install-framework atom is refused: 2.0 serves {served}, and installs no other framework")
    elif install not in ("none", *INSTALLABLE):
        lines.append(
            f"--install-framework {args.install_framework} is refused: it is one of none, {', '.join(INSTALLABLE)}"
        )
    installs = install in INSTALLABLE
    for flag in _PLACING:
        if getattr(args, flag[2:].replace("-", "_")) is not None and not installs:
            lines.append(f"{flag} is refused: it places a framework install, and none is asked (--install-framework)")
    if args.framework_env is not None and args.framework_env not in FRAMEWORK_ENVS:
        lines.append(f"--framework-env {args.framework_env} is refused: it is one of {', '.join(FRAMEWORK_ENVS)}")
    if install == "sglang" and args.framework_env == "isolated":
        lines.append(
            "--framework-env isolated is refused with sglang: the installer has an environment of its own for vLLM only"
        )
    if install == "sglang" and args.vllm_venv_root is not None:
        lines.append("--vllm-venv-root is refused with sglang: it is where vLLM's own environment goes")
    if args.frameworks is not None and not frameworks_named(args):
        lines.append("--frameworks is refused: it names no framework")
    for name in frameworks_named(args):
        if name not in check.FRAMEWORKS:
            lines.append(f"--frameworks {name} is refused: 2.0 serves {served}")
    alone = [flag for flag in _ALONE if getattr(args, flag[2:].replace("-", "_"))]
    if alone and (installs or args.apply_hotfix or len(alone) > 1):
        lines.append(f"{alone[0]} is refused with another of setup's actions: it does only its own")
    return lines


def _own_steps(
    setup: Setup, args: argparse.Namespace, *, workspace: Path | None = None, installs_later: bool = False
) -> int:
    """Setup's own steps, in order, and the command's exit code. ``installs_later`` is a dry run of an install: the
    framework is not there to verify yet."""
    if installs_later:
        setup.say("would verify the serving framework once it is installed")
    else:
        given = Path(args.user_data_path).expanduser() if args.user_data_path else session.workspace_root(setup.environ)
        _framework(setup, frameworks_named(args), args.require_frameworks, hostfile.serving_python(given))
        _tensorizer(setup)
    _packages(setup)
    _kernel_forge(setup)
    _engine_and_git(setup)
    asked_install = workspace is not None
    if workspace is None:
        workspace = _workspace(setup, args.user_data_path)
    _tools(setup, workspace)
    if args.apply_hotfix and not asked_install:
        _hotfix(setup, workspace, installer_words(args, "none"))
    elif args.skip_base_check and not asked_install:
        setup.say(
            "--skip-base-check: no base check runs without --install-framework or --apply-hotfix, so none is skipped"
        )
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
        return migrate(
            args.migrate_env, Path(args.user_data_path).expanduser() if args.user_data_path else None, setup.environ
        )
    if args.print_env:
        return print_env(
            Path(args.user_data_path).expanduser() if args.user_data_path else session.workspace_root(setup.environ)
        )
    if args.verify_hotfix:
        # As in 1.x: only this, and its answer is the command's.
        given = Path(args.user_data_path).expanduser() if args.user_data_path else session.workspace_root(setup.environ)
        setup.check_only = True
        return (
            READY
            if setup.run(
                ["bash", str(host_setup.INSTALLER), "--verify-hotfix"], env=installer_env(setup, given), always=True
            )
            == 0
            else FAILED
        )
    install = str(args.install_framework).strip().lower()
    if install != "none":
        return _with_install(setup, args, install)
    return _own_steps(setup, args)


def main(argv: Sequence[str] | None = None) -> int:
    return run(argv)


__all__ = ["FAILED", "INSTALLABLE", "PACKAGES", "READY", "Setup", "main", "run", "stage_python"]
