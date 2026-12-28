# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Hosts sharing one compiled-code cache: another host retires or removes an entry between two steps of this one.

Each test does the other host's rename or removal at the moment it races, by running it once just before this host's
own file operation on the same path. What this host then does must be what it does when the other host had not raced:
nothing counted twice, no key in use retired for space it did not need, no prune or fetch that fails instead of
missing.
"""

from __future__ import annotations

import errno
import hashlib
import os
from pathlib import Path

import pytest

from hyperloom.measure import fsafe
from hyperloom.measure.jit import prune as jit_prune
from hyperloom.measure.jit.prune import PRUNE_CURSOR, RETIRED_DIR, PruneLimits, prune
from hyperloom.measure.jit.store import DirJitStore
from hyperloom.measure.jit.tests.test_prune import (  # noqa: F401 - the pruning suite's fixture and helpers
    DAY,
    FRESH_KEY,
    NOW,
    _age,
    _blob,
    _key_dir,
    _live,
    _six_idle_keys,
    store,
)
from hyperloom.measure.jit_kinds import AITER_JIT

_rename = os.rename
#: Two blobs no key lists; the sweep, in hash order, meets the first first.
FIRST_ORPHAN, ORPHAN = b"another orphan", b"a blob nothing lists any more"


def _retire_as_another_host(store: DirJitStore, key: str) -> None:
    """The other host's step 1 of a prune: the key moved below ``retired/`` under a name of its own."""
    (store.root / RETIRED_DIR).mkdir(mode=0o700, exist_ok=True)
    _rename(_key_dir(store, key), store.root / RETIRED_DIR / f"{int(NOW)}-aiter_jit-{key}-{'f' * 12}")


def test_a_key_another_host_retired_first_is_not_counted_against_the_size_bound_so_no_key_in_use_goes(
    tmp_path, monkeypatch
) -> None:
    """Key 1 is idle and both hosts retire it; this host's rename finds it gone. Counting it as still live would put the
    store over the bound and retire key 2, which a test may be about to read."""
    store = _six_idle_keys(tmp_path)
    first = _key_dir(store, "1" * 64)

    def racing(source, target):
        if Path(source) == first and first.is_dir():
            _retire_as_another_host(store, "1" * 64)
        return _rename(source, target)

    monkeypatch.setattr(os, "rename", racing)

    done = prune(store, PruneLimits(max_idle_sec=9.5 * DAY, max_bytes=5500, grace_sec=2 * DAY), now=NOW)

    assert _live(store) == ["2", "3", "4", "5", "6"], "5000 live bytes fit: no key in use is retired"
    assert (done.retired, done.problems) == (0, []), "the other host retired it, not this one"
    assert len(list((store.root / RETIRED_DIR).iterdir())) == 1


def test_a_key_another_host_retires_after_it_was_listed_is_skipped_and_the_rest_are_still_pruned(
    tmp_path, monkeypatch
) -> None:
    store = _six_idle_keys(tmp_path)
    listed = jit_prune._live_names

    def racing(root: Path):
        names = list(listed(root))
        _retire_as_another_host(store, "1" * 64)
        return iter(names)

    monkeypatch.setattr(jit_prune, "_live_names", racing)

    done = prune(store, PruneLimits(max_idle_sec=8.5 * DAY, max_bytes=10**9, grace_sec=2 * DAY), now=NOW)

    assert (done.retired, done.problems) == (1, []), "key 2, idle too, is retired by this host"
    assert _live(store) == ["3", "4", "5", "6"]


def _two_orphans(store: DirJitStore) -> tuple[Path, Path]:
    """The two orphans, stored long ago, in the order the sweep meets them."""
    assert hashlib.sha256(FIRST_ORPHAN).hexdigest() < hashlib.sha256(ORPHAN).hexdigest()
    paths = []
    for value in (FIRST_ORPHAN, ORPHAN):
        path = _blob(store, value)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(value)
        _age(path, NOW - 20 * DAY)
        paths.append(path)
    return paths[0], paths[1]


@pytest.mark.parametrize("racing_step", ["lstat", "unlink"], ids=["before-it-looked", "before-it-removed"])
def test_a_blob_another_host_removed_first_is_not_counted_and_the_sweep_goes_on_to_the_next(
    tmp_path, monkeypatch, racing_step
) -> None:
    store = _six_idle_keys(tmp_path)
    gone, ours = _two_orphans(store)
    step = getattr(Path, racing_step)

    def racing(path: Path, *args, **kwargs):
        if path == gone and os.path.lexists(gone):
            os.unlink(gone)  # the other host's sweep
        return step(path, *args, **kwargs)

    monkeypatch.setattr(Path, racing_step, racing)

    done = prune(store, PruneLimits(max_idle_sec=30 * DAY, max_bytes=10**9, grace_sec=2 * DAY), now=NOW)

    assert (done.blobs, done.bytes, done.problems) == (1, len(ORPHAN), []), "only the blob this host removed is counted"
    assert not gone.exists() and not ours.exists()
    assert sum(1 for path in (store.root / "blobs").rglob("*") if path.is_file()) == 6, "every listed blob stays"


def test_a_cursor_that_cannot_be_written_is_said_and_leaves_no_half_written_file(store, monkeypatch) -> None:
    def refused(_source, _target):
        raise OSError(errno.ESTALE, "Stale file handle")

    monkeypatch.setattr(os, "replace", refused)

    done = prune(store, PruneLimits(max_idle_sec=14 * DAY, max_bytes=10**9, grace_sec=2 * DAY, budget_sec=0), now=NOW)

    assert done.stopped_at == "reading the live keys" and done.retired == 1, "what the prune did stands"
    assert done.problems == [f"{PRUNE_CURSOR} was not written (OSError)"]
    assert [path.name for path in store.root.iterdir() if path.name.startswith(".incoming-")] == []
    assert not (store.root / PRUNE_CURSOR).exists()


@pytest.mark.parametrize(
    ("vanishing", "said"),
    [("key", ": cannot be read: "), ("store", ": the store cannot be read: ")],
    ids=["key-retired-after-listing", "store-moved-before-copying"],
)
def test_a_reader_whose_key_or_store_goes_between_listing_and_reading_gets_a_miss_not_an_error(
    store, tmp_path, monkeypatch, vanishing, said
) -> None:
    """A test fetching at boot while another host retires the key (or the store directory is moved away): the fetch says
    why it missed and copies nothing, as for any other snapshot that does not verify."""
    path = _key_dir(store, FRESH_KEY) if vanishing == "key" else store.root
    opened = fsafe.open_root

    def racing(root: Path) -> int:
        if Path(root) == path and path.is_dir():
            if vanishing == "key":
                _retire_as_another_host(store, FRESH_KEY)
            else:
                _rename(store.root, tmp_path / "moved")
        return opened(root)

    monkeypatch.setattr(fsafe, "open_root", racing)

    got = store.fetch(AITER_JIT, FRESH_KEY, tmp_path / "private")

    assert got.snapshot is None and got.files == 0
    assert len(got.problems) == 1 and said in got.problems[0], got.problems
    assert not (tmp_path / "private").exists() or not any((tmp_path / "private").iterdir())
