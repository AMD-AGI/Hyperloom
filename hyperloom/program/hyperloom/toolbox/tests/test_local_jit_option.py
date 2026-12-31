# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The shared compiled-code cache of the local toolbox: the directory named, else this account's below this host's
temporary directory, and never a link there nor one another account owns or can write: such a store is not used, and the
session runs without the cache.

What is proved here is the wiring only: which directory the host publishes to and the runner reads. That a cache serves
a test and is published to is proved by the measure package's own tests, and on a GPU by the toolbox's measured runs.
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
import stat
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from hyperloom.measure.runner.cache_layout import CACHE_ENV as RUNNER_CACHE_ENV
from hyperloom.measure.runner.jit import JIT_CACHE_ENV
from hyperloom.toolbox.jit_store import REFUSED_LOCAL
from hyperloom.toolbox.local_hosted import (
    DEFAULT_JIT_STORE,
    JIT_STORE_ENV,
    LocalHostedToolbox,
    LocalOptions,
    aiter_builds_missing,
    jit_store_root,
)
from hyperloom.toolbox.tests.helpers import lineage_blackboard
from hyperloom.toolbox.tests.test_local_hosted import _toolbox_of
from hyperloom.measure.jit.prune import RETIRED_DIR
from hyperloom.measure.jit_kinds import AITER_JIT

_RUNNER = "runner-1"
#: An account other than the one running the suite.
_NOBODY = 65534


@pytest.fixture(autouse=True)
def _no_ambient_store(monkeypatch: pytest.MonkeyPatch) -> None:
    """Whatever the machine running the suite exports must not decide where the cache is."""
    monkeypatch.delenv(JIT_STORE_ENV, raising=False)


@pytest.fixture
def host_temp_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """This host's temporary directory, the test's own: the default cache lies below it."""
    host_tmp = tmp_path / "host-tmp"
    host_tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(host_tmp))
    return host_tmp


def _runner_env(toolbox: LocalHostedToolbox) -> dict[str, str]:
    return dict(toolbox.provider._templates[_RUNNER].envs)


async def _closing_build(tmp_path: Path, **extra: Any) -> tuple[LocalHostedToolbox, dict[str, str]]:
    """A toolbox built with ``extra`` options, its facts read, and closed: ``(toolbox, what a branch sandbox gets)``."""
    blackboard = lineage_blackboard(tmp_path / "blackboard")
    toolbox = _toolbox_of(blackboard, tmp_path, tmp_path / "session", "a" * 40, **extra)
    try:
        branch_env = dict((await toolbox.lease_branch_sandbox("branch-1", 1)).env)
    finally:
        await toolbox.close()
    return toolbox, branch_env


def _default_store(host_temp_dir: Path) -> Path:
    return host_temp_dir / f"{DEFAULT_JIT_STORE}-{os.getuid()}"


def test_no_directory_named_means_this_accounts_default_below_the_hosts_temporary_directory(
    host_temp_dir: Path,
) -> None:
    default = _default_store(host_temp_dir)

    assert jit_store_root(LocalOptions(), {}) == default
    assert jit_store_root(LocalOptions(), {JIT_STORE_ENV: "  "}) == default, "a blank variable is not a directory"


def test_the_host_environment_names_the_directory_when_the_option_does_not(tmp_path: Path) -> None:
    root = jit_store_root(LocalOptions(), {JIT_STORE_ENV: f" {tmp_path / 'from-env'} "})

    assert root == tmp_path / "from-env"


def test_the_option_wins_over_the_environment(tmp_path: Path) -> None:
    options = LocalOptions(jit_store=tmp_path / "from-option")

    assert jit_store_root(options, {JIT_STORE_ENV: str(tmp_path / "from-env")}) == tmp_path / "from-option"


def test_a_relative_directory_is_made_absolute_because_the_runner_starts_elsewhere(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    assert jit_store_root(LocalOptions(jit_store=Path("store")), {}) == Path.cwd() / "store"
    assert jit_store_root(LocalOptions(), {JIT_STORE_ENV: "store"}) == Path.cwd() / "store"


async def test_a_relative_runner_cache_is_made_absolute_because_the_runner_starts_elsewhere(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(RUNNER_CACHE_ENV, "cache")

    toolbox, _ = await _closing_build(tmp_path)

    assert _runner_env(toolbox)[RUNNER_CACHE_ENV] == str((tmp_path / "cache").resolve())


async def test_a_toolbox_built_without_a_directory_publishes_to_the_default_and_its_runners_read_it(
    tmp_path: Path, host_temp_dir: Path
) -> None:
    toolbox, branch_env = await _closing_build(tmp_path)

    published = toolbox.backend._config.jit_store
    assert published is not None and published.root == _default_store(host_temp_dir)
    made = published.root.stat()
    assert (made.st_uid, stat.S_IMODE(made.st_mode)) == (os.getuid(), 0o700), "made this account's, for it only"
    assert _runner_env(toolbox)[JIT_CACHE_ENV] == str(published.root)
    assert JIT_CACHE_ENV not in branch_env, "the agent's own sandboxes are not told where the cache is"


async def test_a_directory_in_the_options_is_where_the_host_publishes_and_the_runner_reads(tmp_path: Path) -> None:
    store = tmp_path / "store"

    toolbox, branch_env = await _closing_build(tmp_path, jit_store=store)

    published = toolbox.backend._config.jit_store
    assert published is not None and published.root == store
    assert _runner_env(toolbox)[JIT_CACHE_ENV] == str(store)
    assert JIT_CACHE_ENV not in branch_env, "the agent's own sandboxes are not told where the cache is"


async def test_a_store_below_a_directory_that_does_not_exist_is_made_with_its_parents(tmp_path: Path) -> None:
    store = tmp_path / "missing" / "store"

    toolbox, _ = await _closing_build(tmp_path, jit_store=store)

    published = toolbox.backend._config.jit_store
    assert published is not None and published.root == store


async def test_building_the_toolbox_prunes_a_key_no_test_has_used_for_long(tmp_path: Path) -> None:
    store = tmp_path / "store"
    idle = store / "snapshots" / AITER_JIT.name / ("e" * 64)
    idle.mkdir(parents=True)
    store.chmod(0o700)
    long_ago = idle.stat().st_mtime - 30 * 24 * 3600
    os.utime(idle, (long_ago, long_ago))

    await _closing_build(tmp_path, jit_store=store)

    assert not idle.exists() and len(list((store / RETIRED_DIR).iterdir())) == 1


async def test_a_directory_in_the_host_environment_turns_the_cache_on_for_a_caller_that_passes_no_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(JIT_STORE_ENV, str(tmp_path / "store"))

    toolbox, _ = await _closing_build(tmp_path)

    published = toolbox.backend._config.jit_store
    assert published is not None and published.root == tmp_path / "store"
    assert _runner_env(toolbox)[JIT_CACHE_ENV] == str(published.root)


async def test_the_runner_reads_the_directory_the_host_publishes_to_even_when_the_runner_environment_names_another(
    tmp_path: Path,
) -> None:
    store = tmp_path / "store"

    toolbox, _ = await _closing_build(
        tmp_path, jit_store=store, runner_envs={JIT_CACHE_ENV: str(tmp_path / "elsewhere")}
    )

    assert _runner_env(toolbox)[JIT_CACHE_ENV] == str(store)


def _another_accounts(directory: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make ``directory`` another account's: really, handed to user 65534, where the suite runs as root; elsewhere, as
    the ownership check sees it (this account's uid reads as another's), since no other account is at hand."""
    if os.geteuid() == 0:
        os.chown(directory, _NOBODY, _NOBODY)
        assert directory.stat().st_uid == _NOBODY != os.getuid()
        return
    uid = os.getuid()
    monkeypatch.setattr(os, "getuid", lambda: uid + 1)


async def _refused_build(tmp_path: Path, **extra: Any) -> str:
    """Why the store of a toolbox built with ``extra`` options was refused. The toolbox is built all the same: it
    publishes nothing, its runners are not told the store, even where the runner environment names one, and the session
    logs why, once."""
    runner_envs = {JIT_CACHE_ENV: str(tmp_path / "named-by-the-runner-environment")}
    with _jit_warnings() as warnings:
        toolbox, branch_env = await _closing_build(tmp_path, runner_envs=runner_envs, **extra)
    assert toolbox.backend._config.jit_store is None, "nothing is published"
    assert JIT_CACHE_ENV not in _runner_env(toolbox) and JIT_CACHE_ENV not in branch_env, "nor read"
    (warning,) = warnings
    assert REFUSED_LOCAL in warning and "candidates that patch aiter's csrc or hsa are refused" in warning
    return warning


class _Collect(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        if "jit cache" in record.getMessage():
            self.messages.append(record.getMessage())


@contextlib.contextmanager
def _jit_warnings() -> Iterator[list[str]]:
    """The jit-cache warnings the store check logs while the block runs."""
    logger = logging.getLogger("hyperloom.toolbox.jit_store")
    handler = _Collect()
    logger.addHandler(handler)
    try:
        yield handler.messages
    finally:
        logger.removeHandler(handler)


async def test_a_store_that_cannot_be_made_is_refused_and_the_session_refuses_candidates_that_patch_aiters_sources(
    tmp_path: Path,
) -> None:
    """A name below a file raises NotADirectoryError as the store is made: the session runs on without the store, and
    without it no test has an aiter JIT directory, so acceptance refuses a ``csrc`` or ``hsa`` patch for the session."""
    blocker = tmp_path / "a-file"
    blocker.write_text("not a directory")

    with _jit_warnings() as warnings:
        toolbox, _ = await _closing_build(tmp_path, jit_store=blocker / "store")

    assert toolbox.backend._config.jit_store is None, "nothing is published"
    (warning,) = warnings
    assert f"{blocker / 'store'} cannot be made or checked (NotADirectoryError" in warning and REFUSED_LOCAL in warning
    assert toolbox._acceptance._setup.aiter_builds_missing == aiter_builds_missing({})


async def test_any_os_error_in_making_the_store_starts_the_session_without_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not only a name below a file: a directory this account cannot write, which the suite cannot build as root."""

    def unwritable(root: Path) -> Path:
        raise PermissionError(13, "Permission denied", str(root))

    monkeypatch.setattr("hyperloom.toolbox.jit_store.private_jit_store", unwritable)

    toolbox, _ = await _closing_build(tmp_path, jit_store=tmp_path / "store")

    assert toolbox.backend._config.jit_store is None


async def test_a_store_another_account_owns_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = tmp_path / "store"
    store.mkdir(mode=0o755)
    _another_accounts(store, monkeypatch)

    assert re.search(
        f"{re.escape(str(store))} is not a directory of this account's", await _refused_build(tmp_path, jit_store=store)
    )


@pytest.mark.parametrize("mode", [0o775, 0o757, 0o1777])
async def test_a_store_its_group_or_others_can_write_is_refused(tmp_path: Path, mode: int) -> None:
    store = tmp_path / "store"
    store.mkdir()
    store.chmod(mode)

    assert f"{store} is not a directory of this account's that only it can write" in await _refused_build(
        tmp_path, jit_store=store
    )
    assert stat.S_IMODE(store.stat().st_mode) == mode, "and it is left as it is"


@pytest.mark.parametrize("mode", [0o777, 0o775])
async def test_a_store_below_a_directory_its_group_or_others_can_write_is_refused(tmp_path: Path, mode: int) -> None:
    """Whoever can write a directory above the store can move the store aside and put one of their own in its place."""
    above = tmp_path / "shared"
    above.mkdir()
    above.chmod(mode)
    store = above / "store"
    store.mkdir(mode=0o700)

    refused = await _refused_build(tmp_path, jit_store=store)
    assert f"could change the compiled-code cache {store}: {above} (mode {mode:04o}" in refused
    assert "can be written by its group or others" in refused


@pytest.mark.skipif(os.geteuid() != 0, reason="handing a directory to another account takes root")
async def test_a_store_below_a_directory_another_account_owns_is_refused(tmp_path: Path) -> None:
    above = tmp_path / "theirs"
    above.mkdir(mode=0o755)
    store = above / "store"
    store.mkdir(mode=0o700)
    os.chown(above, _NOBODY, _NOBODY)

    assert f"{above} (mode 0755, owner uid {_NOBODY}" in await _refused_build(tmp_path, jit_store=store)


async def test_a_store_below_a_sticky_directory_anyone_can_write_is_accepted(tmp_path: Path) -> None:
    """A host's shared temporary directory is sticky: others can add entries to it but not move this account's."""
    above = tmp_path / "host-tmp"
    above.mkdir()
    above.chmod(0o1777)
    store = above / "store"

    toolbox, _ = await _closing_build(tmp_path, jit_store=store)

    assert _runner_env(toolbox)[JIT_CACHE_ENV] == str(store)


async def test_a_default_store_planted_before_the_toolbox_made_it_is_refused_not_used(
    tmp_path: Path, host_temp_dir: Path
) -> None:
    planted = _default_store(host_temp_dir)
    planted.mkdir()
    planted.chmod(0o777)  # as another account on the host would leave it, to put its own snapshots in

    assert str(planted) in await _refused_build(tmp_path)


def _theirs(path: Path) -> None:
    """Hand ``path`` (a link is not followed) to user 65534 where the suite runs as root; elsewhere leave it this
    account's: what is refused below is the link itself, whoever made it."""
    if os.geteuid() == 0:
        os.chown(path, _NOBODY, _NOBODY, follow_symlinks=False)


@pytest.mark.parametrize(
    "target_made", [False, True], ids=["to-a-missing-directory", "to-a-directory-of-this-accounts"]
)
async def test_a_link_planted_at_the_default_name_is_refused_not_followed(
    tmp_path: Path, host_temp_dir: Path, target_made: bool
) -> None:
    """Followed, the link would have the toolbox make or take a private store in a directory another account can write,
    which that account could later swap for one of its own."""
    theirs = host_temp_dir / "theirs"
    theirs.mkdir(mode=0o755)
    target = theirs / "store"
    if target_made:
        target.mkdir(mode=0o700)
    planted = _default_store(host_temp_dir)
    planted.symlink_to(target)
    _theirs(theirs)
    _theirs(planted)

    assert f"{planted} is not a directory of this account's" in await _refused_build(tmp_path)
    assert planted.is_symlink() and target.exists() == target_made, "the link is left as it is, nothing made through it"


async def test_a_named_store_that_is_a_link_is_refused_even_to_a_directory_of_this_accounts(tmp_path: Path) -> None:
    own = tmp_path / "own"
    own.mkdir(mode=0o700)
    store = tmp_path / "store"
    store.symlink_to(own)

    assert f"{store} is not a directory of this account's" in await _refused_build(tmp_path, jit_store=store)
