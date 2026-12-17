# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The engine: where it is, how it is started, and what its exit means.

The engine is a directory: the one ``$HYPERLOOM_ENGINE_ROOT`` names, else ``arbor/`` beside this package in the
tree, else the copy a wheel carries inside the package (``hyperloom/_engine/``, when the wheel was built with one).
It is run as a child process, ``python -m arbor launch --config <file>``, with its root in the environment; nothing
of it is imported here. Its output goes to the terminal and to a log in the session.

The exit code of ``hyperloom optimize`` keeps Hyperloom 1.x's meanings: 0 completed, 1 failed or aborted, 2 invalid
arguments or a refused start, 3 another process holds the session. One is 2.0's own: 75, the campaign was handed
over at this job's hand-off time and the next job carries it on (``jobs``).
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from hyperloom.frontdoor import Refused, packages, pathenv

ENV_ROOT = "HYPERLOOM_ENGINE_ROOT"
#: The engine's own exit codes that the front door tells apart.
ENGINE_REFUSED = 2
ENGINE_LEASE_HELD = 73
ENGINE_HANDED_OVER = 75
#: A merge's own: the served tree could not be put back, and is neither the base's nor the merged one.
ENGINE_TREE_NOT_PUT_BACK = 3
#: ``hyperloom optimize``'s exit codes.
COMPLETED, FAILED, INVALID, HELD = 0, 1, 2, 3
#: The campaign was handed over at this job's hand-off time: not ended, and the next job carries it on.
HANDED_OVER = 75
EXIT_FILE = "exit.json"
#: Where a wheel built with the engine carries it, inside this package.
CARRIED = "_engine"
#: In a carried copy, the commit of the engine it was built from (the build writes it).
COMMIT_FILE = ".carried-commit"
FINISHED = "finished"


def _is_engine(root: Path) -> bool:
    return (root / "arbor" / "__main__.py").is_file()


def root(environ: Mapping[str, str] | None = None) -> Path:
    """The engine's checkout. Refuses when there is none."""
    environ = os.environ if environ is None else environ
    given = environ.get(ENV_ROOT, "").strip()
    if given:
        named = Path(given).expanduser()
        if not _is_engine(named):
            raise Refused(f"${ENV_ROOT}={given} is not the engine's checkout")
        return named.resolve()
    for place in (packages.beside() / "arbor", packages.PACKAGE / CARRIED):
        if _is_engine(place):
            return place
    raise Refused(
        f"the engine is not found: set ${ENV_ROOT} to its checkout, "
        "or in a clone of Hyperloom run `git submodule update --init arbor`"
    )


def commit(engine_root: Path) -> str:
    """The engine's commit: the one a carried copy was built from, else its checkout's; "" when neither says.

    Git is asked only when ``engine_root`` is a repository's own root. A carried copy sits inside a workspace, and
    a workspace inside someone's repository would answer with that repository's commit.
    """
    try:
        return (engine_root / COMMIT_FILE).read_text(encoding="utf-8").strip()
    except OSError:
        pass
    try:
        done = subprocess.run(
            ["git", "-C", str(engine_root), "rev-parse", "--show-prefix", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return ""
    lines = done.stdout.split("\n")
    return lines[1].strip() if done.returncode == 0 and len(lines) > 1 and lines[0] == "" else ""


def command(config: Path, *, check: bool = False, job: Sequence[str] = ()) -> list[str]:
    """The engine's command on ``config``; ``check`` asks only whether it would start. ``job``: the flags of this
    job's hand-off time, for a campaign that goes from job to job (``jobs.flags``), and of the campaign's time at a
    resume (``jobs.time_flags``)."""
    return [sys.executable, "-m", "arbor", "launch", "--config", str(config), *job, *(["--check"] if check else [])]


def restore_command(config: Path) -> list[str]:
    """The engine's command that lays the latest checkpoint of ``config``'s session into its served tree, with the
    dossier the checkpoint holds."""
    return [sys.executable, "-m", "arbor", "restore", "--config", str(config), "--dossier", "checkpoint"]


def export_command(config: Path, *, image: str = "") -> list[str]:
    """The engine's command that writes what ``config``'s campaign kept as something that travels: the kept tree
    and the kept launch, for a merge and for a campaign that starts from this one. Asked again at the same kept
    point it answers with the same. ``image`` is the serving image's name when the session was told one; the
    engine records it and holds nothing to it."""
    return [sys.executable, "-m", "arbor", "export", "--config", str(config), *(["--image", image] if image else [])]


def merge_command(
    config: Path, *, onto: Path, add: Path, start: Path | None = None, deadline: str = "none"
) -> list[str]:
    """The engine's command that merges what one campaign kept onto what another kept, in ``config``'s own session.
    ``onto``, ``add`` and ``start`` are the engine's sessions of the base, of the addition and of what both started
    from (none: the tree as installed); the engine finds each one's export itself. A merge is one run with a
    deadline of its own, a time or ``none``: cut there, it exits as a hand-over and the same command takes it up."""
    words = ["--onto", str(onto), "--add", str(add), *(["--start", str(start)] if start is not None else [])]
    return [sys.executable, "-m", "arbor", "merge", "--config", str(config), *words, "--deadline", deadline]


def lay_command(config: Path, start: str) -> list[str]:
    """The engine's command that lays what ``config``'s campaign begins on into the served tree, before the campaign's
    first start. ``start`` is the engine's session of a campaign whose kept tree is laid, or the word for the tree as
    installed. The engine records where it laid the campaign and starts it from there."""
    return [sys.executable, "-m", "arbor", "lay", "--config", str(config), "--from", start]


def _write_out_headers(env: dict[str, str]) -> None:
    """Resolve the references to a credential in the ``*_CUSTOM_HEADERS`` settings of ``env``, in place. Only the
    credentials Hyperloom 1.x resolved there are; any other reference is left as written."""
    names = [name for name in ("ANTHROPIC_CUSTOM_HEADERS", "OPENAI_CUSTOM_HEADERS") if "${" in env.get(name, "")]
    if not names:
        return
    from hyperloom_common.llm import llm_config

    source = llm_config.with_synthesized_anthropic_keys(env)
    for name in names:
        env[name] = llm_config.expand_env_refs(env[name], source, only=llm_config.HEADER_REF_ALLOWLIST)


def environment(
    engine_root: Path, environ: Mapping[str, str], extra: Mapping[str, str] | None = None
) -> dict[str, str]:
    """The child's environment: this process's, with the engine's root first on the module path, the directory of
    this Python first on the command path (``pathenv``: the server's command and the eval's are found there with
    no environment activated), and a gateway's headers with the credential they name written out: the agent's
    command sends a header as it is, so a ``${ANTHROPIC_API_KEY}`` left in one would reach the gateway as those
    words."""
    env = dict(environ)
    _write_out_headers(env)
    env["PATH"] = pathenv.with_this_python(environ.get("PATH", ""))
    env["ARBOR_ROOT"] = str(engine_root)
    env["PYTHONPATH"] = os.pathsep.join(part for part in (str(engine_root), environ.get("PYTHONPATH", "")) if part)
    env.update(extra or {})
    return env


def run(argv: list[str], env: Mapping[str, str], log: Path, on_line: Callable[[bytes], None] | None = None) -> int:
    """Run the engine, copying its output to the terminal and to ``log``. A SIGTERM sent to this process is passed
    on to the engine, which ends in its own way; the engine's exit code is returned. ``on_line`` is called with
    each line of the engine's output as it comes; what it raises is not the engine's failure and is dropped."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("ab") as record:
        child = subprocess.Popen(argv, env=dict(env), stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

        def pass_on(signum: int, frame: Any) -> None:
            child.terminate()

        before = signal.signal(signal.SIGTERM, pass_on)
        try:
            assert child.stdout is not None
            while True:
                try:
                    chunk = child.stdout.readline()
                except KeyboardInterrupt:  # the terminal sent it to the engine as well
                    continue
                if not chunk:
                    break
                record.write(chunk)
                record.flush()
                sys.stdout.buffer.write(chunk)
                sys.stdout.buffer.flush()
                if on_line is not None:
                    try:
                        on_line(chunk)
                    except Exception:  # noqa: BLE001 - a reader of the output never ends the engine's copy
                        pass
            while True:
                try:
                    return child.wait()
                except KeyboardInterrupt:
                    continue
        finally:
            signal.signal(signal.SIGTERM, before)


def holds_to_settings(engine_root: Path) -> bool:
    """Whether the engine at ``engine_root`` holds a campaign to its settings when the campaign's levels name
    them alone: it reverts a change to anything else before it is measured. An engine before that only told
    the agent its levels, and kept a patch that measured well."""
    try:
        text = (engine_root / "arbor" / "directions.py").read_text(encoding="utf-8")
    except OSError:
        return False
    return "def settings_only(" in text


def ended(engine_session: Path) -> dict[str, Any] | None:
    """What the engine wrote of its end (``exit.json``), or ``None`` when it wrote nothing readable."""
    try:
        document = json.loads((engine_session / EXIT_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return document if isinstance(document, dict) else None


def exit_code(engine_code: int, end: Mapping[str, Any] | None) -> int:
    """``hyperloom optimize``'s exit code for the engine's ``engine_code`` and what it wrote of its end."""
    if engine_code == 0 and end is not None and end.get("outcome") == FINISHED:
        return COMPLETED
    if engine_code == ENGINE_REFUSED:
        return INVALID
    if engine_code == ENGINE_LEASE_HELD:
        return HELD
    if engine_code == ENGINE_HANDED_OVER:
        return HANDED_OVER
    return FAILED


__all__ = [
    "COMPLETED",
    "ENV_ROOT",
    "FAILED",
    "HELD",
    "INVALID",
    "command",
    "commit",
    "ended",
    "environment",
    "exit_code",
    "holds_to_settings",
    "root",
    "run",
]
