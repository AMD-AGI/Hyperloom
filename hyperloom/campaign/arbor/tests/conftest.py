# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Suite-wide fixtures."""

import functools
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

from arbor.cli import review

# What the driver exports, for a pass, to its agents' shells through os.environ (arbor/driver.py, _run_pass). A test
# that runs a pass would leave them set for every later test, the trace hooks' tests (evals/) included, which would
# then write into a finished test's session.
_PASS_ENV = (
    "ARBOR_SESSION_DIR",
    "ARBOR_KNOWLEDGE_SESSION",
    "ARBOR_KNOWLEDGE_ITERATION",
    "ARBOR_KNOWLEDGE_CONFIG",
    "ARBOR_KNOWLEDGE_LOADED",
    "ARBOR_AGENT_MODEL",
    # the chapter and the turn a knowledge call is made from, which the pass clears and the loop says for
    # each turn (arbor/driver.py _run_pass, arbor/policy/claude_loop/; read by arbor/knowledge/search.py)
    "ARBOR_KNOWLEDGE_CHAPTER",
    "ARBOR_KNOWLEDGE_TURN",
    # a split run names its own invocation record to the commands it starts (arbor/cli/payload.py)
    "ARBOR_INVOKED_BY",
)


# ── suites: each test carries its component's marker (components.py) ────────────────────────────────────────────────


def pytest_configure(config):
    from arbor.tests import components

    for name, comp in components.COMPONENTS.items():
        config.addinivalue_line("markers", f"{name}: the {name} suite: {comp.what}")
    config.addinivalue_line("markers", f"{components.GPU}: needs a GPU node; skipped unless asked for (gpu/)")


def pytest_collection_modifyitems(config, items):
    """Each test is marked with its file's component, so ``-m <component>`` runs that suite alone. A file in no
    component is left unmarked; test_components.py says which."""
    from arbor.tests import components

    for item in items:
        name = components.of_test(item.path)
        if name is not None:
            item.add_marker(getattr(pytest.mark, name))


@pytest.fixture(autouse=True)
def _no_review_gate(monkeypatch):
    """The review gate (arbor/cli/review.py) is on by default and waits for a human; the suite
    starts its campaigns without it, as `run --no-review-gate` does. test_review_gate.py
    turns it on where it is the subject."""
    monkeypatch.setenv(review.ENV, "0")


@pytest.fixture(autouse=True)
def _arbor_run_in_this_process(monkeypatch):
    """`arbor run` on a campaign's own config starts the launcher (arbor/driver.py ``launches``), which runs each
    command as a process of its own. The suite's scenarios drive the loop in their own process, on stubs, so they
    keep that path with ``ARBOR_STANDALONE=1``; test_switch.py takes it away where the switch is the subject."""
    monkeypatch.setenv("ARBOR_STANDALONE", "1")


@pytest.fixture(autouse=True)
def _no_global_kb(monkeypatch):
    """A campaign's records go to the global KB its two variables name (arbor/collect/kb/service.py): no test reaches
    the person's own, whatever their shell has set. test_kb_live.py names a stand-in instead."""
    from arbor.collect.kb import service

    for name in service.GLOBAL:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _no_kb(monkeypatch):
    """A config without ``kb`` collects its campaign into the global KB (arbor/collect/kb/service.py): the suite's
    campaigns run without it. test_kb.py turns it on where it is the subject."""
    from arbor.collect.kb import service

    monkeypatch.setattr(service, "DEFAULT_ON", False)


@pytest.fixture(autouse=True)
def _no_profile_gate(monkeypatch):
    """A set map waits for a profile of the served config (arbor/profile_gate.py); the suite's map tests set maps with
    no profile, as they test the map, so the gate is off. test_profile_gate.py turns it on where it is the subject."""
    from arbor import profile_gate

    monkeypatch.setattr(profile_gate, "ENFORCE", False)


@pytest.fixture(autouse=True)
def _no_dealing_left_said(monkeypatch):
    """A master says at its start whether it deals its map, for its process (arbor/stretch/modes.py ``dealing``),
    and the kernel lane reads it. A test that starts a dealing master in its own process left that said for every
    test after it, and a test of the lane's verdict then failed or passed by the order of the run. The stand-in is
    set on the part that reads it: one set on the package's entry would reach nothing."""
    from arbor.stretch import modes

    monkeypatch.setattr(modes, "_DEALS", [False])


@pytest.fixture(autouse=True)
def _the_watchdog_never_ends_the_suite(monkeypatch):
    """The phase watchdog and SIGTERM's (arbor/component.py ``stuck``, ``Stoppable._arm``) end their process with
    ``os._exit``: in the suite they record the code instead (``component.EXIT``), whatever a test's clock does to a
    phase's deadline. And no test leaves its heartbeat running, or a run's SIGTERM handler installed, into the next: a
    later SIGTERM would run a finished test's handler."""
    import signal

    from arbor import component

    before = signal.getsignal(signal.SIGTERM)
    exits: list[int] = []
    monkeypatch.setattr(component, "EXIT", exits.append)
    yield exits
    if component._heartbeat is not None:
        component._heartbeat.stop()
        component._heartbeat = None
    if signal.getsignal(signal.SIGTERM) is not before:
        signal.signal(signal.SIGTERM, before)


@pytest.fixture(autouse=True)
def _a_cache_flush_answers(request, monkeypatch):
    """The suite's iterations fake a healthy server with nothing listening, so the cold-cache step before the bench
    (claude_loop._cold_cache) would find no flush endpoint and restart a server that is not there. Its flush answers
    instead, so those iterations stay what they test. test_cold_cache.py tests the step itself."""
    if request.module.__name__.endswith("test_cold_cache") or request.node.get_closest_marker("gpu"):
        return
    from arbor.policy import claude_loop

    # On the part whose function reads them (``_cold_cache``): a name set on the package's entry reaches no reader.
    monkeypatch.setattr(claude_loop.restarts, "_flush_cache", lambda config: True)
    monkeypatch.setattr(claude_loop.restarts, "_served_prompt_tokens", lambda config: None)


@pytest.fixture(autouse=True)
def _the_hosts_card_order_is_not_the_suites(request, monkeypatch):
    """``watch.rocr_card_order`` runs ``amd-smi``, so without this the answer of every caller depends on the
    machine running the suite: the same test passes on a box with no GPU and fails on one whose ROCR device
    order is not its card order (an MI355X, where six of eight differ). Unreadable is the suite's default,
    which is the fall-back every caller already has; a test of the mapping sets its own order. The GPU layer
    (gpu/) reads the real one."""
    if request.node.get_closest_marker("gpu"):
        return
    from arbor.execute import watch

    # The cache, not the function: a reader that asks for the host's order gets "unreadable" and spawns
    # nothing, while a test that passes its own ``run`` still reads that one.
    monkeypatch.setattr(watch, "_ROCR_ORDER", None)


@pytest.fixture(autouse=True)
def _a_fake_server_answers(request, monkeypatch):
    """The suite's iterations fake a healthy server with nothing listening. A failing bench there means the bench
    broke, not the server: the lost-server probe (claude_loop._one_token) answers 200, so those iterations stay what
    they test. test_server_lost.py tests the probe itself, and the GPU smoke layer (gpu/) a real server's."""
    if request.module.__name__.endswith("test_server_lost") or request.node.get_closest_marker("gpu"):
        return
    from arbor.policy import claude_loop

    # On the part whose functions read it (``_asked``, ``_server_lost``).
    monkeypatch.setattr(claude_loop.control, "_one_token", lambda config: 200)


@pytest.fixture(scope="session")
def loop_files() -> dict[str, str]:
    """The loop's text, for a test that holds the loop by what its code says: ``arbor/policy/claude_loop`` is a
    package, so the text of every file of it by the file's name, the entry first and then each part. A test that
    read the entry alone would hold nothing of the code that lives in a part, and one that read a single part
    would not see the same text written into another."""
    from arbor.policy import claude_loop

    folder = Path(claude_loop.__file__).resolve().parent
    files = sorted(folder.glob("*.py"), key=lambda path: (path.name != "__init__.py", path.name))
    assert files[0].name == "__init__.py" and len(files) > 1, "the loop is a package with parts"
    return {path.name: path.read_text(encoding="utf-8") for path in files}


@pytest.fixture(autouse=True)
def _pass_env_restored():
    """Each test leaves the pass's environment as it found it."""
    saved = {k: os.environ.get(k) for k in _PASS_ENV}
    yield
    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


# ── git with no identity of the account's ──────────────────────────────────────────────────────────────────────────

#: What a commit needs to know of its author. The suite's repositories commit and revert as the engine does, and an
#: account with no ``user.name`` (a fresh runner's) is refused by git: "empty ident name not allowed".
_GIT_IDENTITY = {
    "GIT_AUTHOR_NAME": "arbor-tests",
    "GIT_AUTHOR_EMAIL": "arbor-tests@localhost",
    "GIT_COMMITTER_NAME": "arbor-tests",
    "GIT_COMMITTER_EMAIL": "arbor-tests@localhost",
}


@functools.lru_cache(maxsize=1)
def _git_knows_who() -> bool:
    """Whether git has a name for this account's commits, from its own configuration; asked once a run. True where
    there is no git to ask: nothing commits there."""
    try:
        asked = subprocess.run(["git", "config", "--get", "user.name"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return True
    return asked.returncode == 0 and bool(asked.stdout.strip())


def git_identity(environ, known: bool) -> dict:
    """The variables a test's environment gains so that its repositories can commit: none where git knows the
    account (``known``), else each of ``_GIT_IDENTITY`` that ``environ`` does not already say."""
    return {} if known else {name: value for name, value in _GIT_IDENTITY.items() if not environ.get(name)}


@pytest.fixture(autouse=True)
def _git_identity(monkeypatch):
    """Each test's repositories can commit, whatever the account: where git has no name for it, the test's
    environment says one, for the test alone. A test that names its own author keeps it."""
    for name, value in git_identity(os.environ, _git_knows_who()).items():
        monkeypatch.setenv(name, value)


# ── git and a clock that steps back ──────────────────────────────────────────

#: How far back the suite dates a repository's index before each git command Arbor runs (_git_reads_recent_files).
INDEX_BACKDATE_S = 5


def _repo_of(argv: list[str], workdir) -> Path:
    """The repository a git command runs in: its working directory, moved by each ``-C``."""
    repo = Path(workdir) if workdir else Path.cwd()
    args = list(argv[1:])
    while len(args) > 1 and args[0] in ("-C", "-c"):
        if args[0] == "-C":
            repo = repo / args[1]
        args = args[2:]
    return repo


def _index_of(repo: Path) -> Path | None:
    """The repository's index file: ``.git/index``, or a worktree's, through its ``.git`` file."""
    dot = repo / ".git"
    if dot.is_dir():
        return dot / "index"
    try:
        text = dot.read_text().strip()
    except OSError:
        return None
    if not text.startswith("gitdir:"):
        return None
    gitdir = Path(text.split(":", 1)[1].strip())
    return (gitdir if gitdir.is_absolute() else repo / gitdir) / "index"


@pytest.fixture(autouse=True)
def _git_reads_recent_files(monkeypatch):
    """Git sees every file the suite's fakes edit, whatever the clock does.

    Git keeps a snapshot of each tracked file (its times, size and inode) and trusts a file whose snapshot still
    matches: it does not read it. As Linux distributions build it, it compares the times to the second. Its guard reads
    a file whose snapshot is no older than the index itself, which holds while the clock only moves forward. Under WSL2
    the clock steps back (half a second, every half minute, on one laptop), so a fake agent's same-size edit made within
    a second of git's last look at the file can match the snapshot: has_changes has said "no changes" twice in a day.

    So before each git command Arbor runs here on the host, the repository's index is dated INDEX_BACKDATE_S seconds
    back, never forward: git then reads every file it recorded in that time. Native Linux needs none of this, and Arbor
    itself warns under WSL (arbor/execute/preflight.py)."""
    from arbor.execute import workspace

    real = workspace.run_in

    def run_in(container, argv, workdir=None, **kwargs):
        if container == workspace.HOST and argv and argv[0] == "git":
            index = _index_of(_repo_of(argv, workdir))
            try:
                st = index.stat() if index is not None else None
                if st is not None:
                    os.utime(index, (st.st_atime, min(st.st_mtime, time.time() - INDEX_BACKDATE_S)))
            except OSError:  # no index to backdate
                pass
        return real(container, argv, workdir, **kwargs)

    # Every module that imported run_in by name, so each of Arbor's git commands goes through it.
    for name, module in list(sys.modules.items()):
        if (name == "arbor" or name.startswith("arbor.")) and getattr(module, "run_in", None) is real:
            monkeypatch.setattr(module, "run_in", run_in)


def git_maintenance_off(environ) -> dict[str, str]:
    """What to add to an environment so that no git started with it runs git's own maintenance: two settings
    (``maintenance.auto``, ``gc.auto``) through ``GIT_CONFIG_COUNT``, after any the environment already holds.

    ``maintenance.auto=false`` is the one that does the work: with ``gc.auto=0`` alone a commit still starts
    ``git maintenance run --auto`` (git 2.43, by its trace). ``gc.auto`` is for a git before 2.29, which has no
    ``maintenance`` and runs ``gc --auto`` itself."""
    try:
        n = int(environ.get("GIT_CONFIG_COUNT") or 0)
    except ValueError:
        n = 0
    added = {"GIT_CONFIG_COUNT": str(n + 2)}
    for i, (key, value) in enumerate((("maintenance.auto", "false"), ("gc.auto", "0")), start=n):
        added[f"GIT_CONFIG_KEY_{i}"], added[f"GIT_CONFIG_VALUE_{i}"] = key, value
    return added


@pytest.fixture(autouse=True)
def _git_runs_no_maintenance(monkeypatch):
    """No git command of the suite starts git's own maintenance.

    After a commit git runs its maintenance, and from 2.47 on it runs it detached, as a process that outlives the
    command. While it runs it holds ``.git/objects/maintenance.lock``, so a test that copies a repository it has just
    committed to can meet a file that is gone before it is read: ``shutil.copytree`` failed so on GitHub's runner
    (git 2.56), in test_slots_packages.py. The suite's repositories are small and live for one test: none needs it.

    The settings go through the environment (``git_maintenance_off``), so they reach every git the suite and Arbor
    start here on the host, in any repository, and no repository's config is written."""
    for key, value in git_maintenance_off(os.environ).items():
        monkeypatch.setenv(key, value)


@pytest.fixture(autouse=True)
def _no_wsl_warning(monkeypatch):
    """Arbor warns at start under WSL (arbor/execute/preflight.py); the suite's output is the same on every machine.
    test_wsl_clock.py turns it on where it is the subject."""
    from arbor.execute import preflight

    monkeypatch.setattr(preflight, "wsl_kernel", lambda: None)


#: The files a master, a worker or an integration writes, by name, and the schema each is held to.
_ROLE_FILES = (
    (re.compile(r"^(?:\d{4}-)?work_order(?:-\d+)?\.json$"), "work_order"),
    (re.compile(r"^(?:\d{4}-)?worker_report\.json$"), "worker_report"),
    (re.compile(r"^role_exit\.json$"), "role_exit"),
    (re.compile(r"^integration\.json$"), "integration"),
)


def role_record_faults(root) -> list[str]:
    """What is wrong, against its schema (docs/schema/roles/), with each record under ``root`` that the code wrote
    between a master and its workers. A file a test wrote by hand to stand for one is not the code's: only a record
    stamped ``written_at`` with this Arbor's id is held (an integration's record: one in its own place)."""
    from arbor import interface

    faults = []
    for folder, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d != ".git"]
        for name in files:
            kind = next((k for pattern, k in _ROLE_FILES if pattern.match(name)), None)
            if kind is None:
                continue
            try:
                doc = json.loads((Path(folder) / name).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(doc, dict):
                continue
            # The integration's record has no id: it is known by its place, integrate/round-<n>/.
            here = Path(folder)
            mine = (
                (here.parent.name == "integrate" and re.match(r"^round-\d+$", here.name) is not None)
                if kind == "integration"
                else (doc.get("schema") == interface.ROLE_SCHEMAS[kind] and "written_at" in doc)
            )
            if mine:
                faults += [f"{Path(folder) / name}: {fault}" for fault in interface.check_record(kind, doc)]
    return faults


@pytest.fixture(autouse=True)
def _role_records_are_what_their_schemas_say(request):
    """Whatever a test runs, the work orders, worker reports, role exits and integration records it leaves under its
    ``tmp_path`` are what their schemas say. So a field added to one of them is added to its schema, in the same
    change."""
    yield
    root = request.node.funcargs.get("tmp_path") if hasattr(request.node, "funcargs") else None
    if root is None:
        return
    faults = role_record_faults(root)
    assert not faults, "a record between the master and its workers is not what its schema says:\n" + "\n".join(
        faults[:12]
    )
