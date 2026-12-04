# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The checkpoint prefetch: which files it reads, in which order, how far memory lets it, what it reads again after the
page cache dropped them, and that nothing it meets stops the round. A fake host stands for the machine, so no test reads
more than a few kilobytes."""

from __future__ import annotations

import json
import logging
import mmap
import os
import threading
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from hyperloom_common import weight_prefetch as wp
from hyperloom_common.env import EnvValueError
from hyperloom_common.weight_prefetch import (
    WEIGHT_PREFETCH_ENV,
    LinuxHost,
    Memory,
    WeightPrefetch,
    checkpoint_files,
    start_weight_prefetch,
)

GIB = 1 << 30
#: Headroom of this limit before anything is cached: 200 - 10 used - 20 margin (a tenth of the limit).
LIMIT, USED = 200 * GIB, 10 * GIB


class FakeHost:
    """A machine whose files are only sizes and whose page cache is a set of uncached spans per file. Reading a span
    caches it and, as file pages do, adds it to the memory in use."""

    def __init__(self, sizes: dict[str, int], *, fs: str | None = "nfs4", used: int = USED) -> None:
        self.sizes = sizes
        self.fs = fs
        self.limit, self.used = LIMIT, used
        self.uncached_spans = {name: [(0, size)] for name, size in sizes.items()}
        self.reads: list[tuple[str, tuple[int, int]]] = []
        self.lock = threading.Lock()
        self.fail_read: set[str] = set()
        self.read_seen = threading.Event()
        #: Whether a read page counts toward this cgroup's use; a page another cgroup already charged does not.
        self.charged = True
        #: Files whose residency the kernel does not tell (another account's, on a read-only mount).
        self.blind: set[str] = set()
        #: Whether the limit is a cgroup's; ``False`` stands for a host where ``/proc/meminfo`` stands in.
        self.cgroup_limit = True

    def fs_type(self, path: Path) -> str | None:
        return self.fs

    def memory(self) -> Memory | None:
        with self.lock:
            return Memory(self.limit, self.used, cgroup_limit=self.cgroup_limit)

    def size(self, path: Path) -> int:
        return self.sizes[path.name]

    def uncached(self, path: Path, size: int) -> list[tuple[int, int]] | None:
        if path.name in self.blind:
            return None
        with self.lock:
            return list(self.uncached_spans[path.name])

    def cached_share(self, path: Path, size: int) -> float | None:
        if path.name in self.blind:
            return None
        with self.lock:
            return 1.0 - sum(end - start for start, end in self.uncached_spans[path.name]) / size if size else 1.0

    def read(self, path: Path, span: tuple[int, int], stop: threading.Event) -> int:
        if path.name in self.fail_read:
            raise OSError(5, "Input/output error")
        with self.lock:
            self.reads.append((path.name, span))
            self.uncached_spans[path.name] = _subtract(self.uncached_spans[path.name], span)
            self.used += (span[1] - span[0]) if self.charged else 0
        self.read_seen.set()
        return span[1] - span[0]

    def cached(self, name: str) -> bool:
        with self.lock:
            return not self.uncached_spans[name]

    def read_bytes(self) -> dict[str, int]:
        """The bytes read of each file, in the order the files were first read."""
        with self.lock:
            totals: dict[str, int] = {}
            for name, (start, end) in self.reads:
                totals[name] = totals.get(name, 0) + end - start
            return totals

    def drop_cache(self) -> None:
        with self.lock:
            for name, size in self.sizes.items():
                self.used -= size - sum(end - start for start, end in self.uncached_spans[name])
                self.uncached_spans[name] = [(0, size)]


def _subtract(spans: list[tuple[int, int]], cut: tuple[int, int]) -> list[tuple[int, int]]:
    kept = []
    for start, end in spans:
        if end <= cut[0] or start >= cut[1]:
            kept.append((start, end))
            continue
        if start < cut[0]:
            kept.append((start, cut[0]))
        if end > cut[1]:
            kept.append((cut[1], end))
    return kept


def _model(tmp_path: Path, sizes: dict[str, int], index: bool = True) -> Path:
    model = tmp_path / "model"
    model.mkdir()
    for name in sizes:
        (model / name).write_bytes(b"")
    if index:
        weight_map = {f"layer.{n}.weight": name for n, name in enumerate(reversed(list(sizes)))}
        (model / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")
    return model


@pytest.fixture
def machine(monkeypatch):
    """Make ``host`` the machine every :class:`WeightPrefetch` built after it reads, as ``start_weight_prefetch`` builds
    it, with one stream and no refill unless the test says otherwise, a drop seen from 1 GiB cached (the files of most
    tests are small), and a refill or a gap read after 50 ms without a fall, a refill after at most 1 s."""

    def install(
        host,
        *,
        streams: int = 1,
        max_refills: int = 0,
        poll_interval_sec: float = 0.01,
        min_collapse: int = GIB,
        gap_steady_sec: float = 0.05,
        settle_max_sec: float = 1.0,
    ) -> None:
        monkeypatch.setattr(wp, "LinuxHost", lambda: host)
        monkeypatch.setattr(wp, "_STREAMS", streams)
        monkeypatch.setattr(wp, "_MAX_REFILLS", max_refills)
        monkeypatch.setattr(wp, "_POLL_INTERVAL_SEC", poll_interval_sec)
        monkeypatch.setattr(wp, "_SETTLE_MAX_SEC", settle_max_sec)
        monkeypatch.setattr(wp, "_MIN_COLLAPSE", min_collapse)
        monkeypatch.setattr(wp, "_GAP_STEADY_SEC", gap_steady_sec)

    return install


@pytest.fixture
def run(machine):
    """Run a prefetch of ``model`` on ``host`` until it ends on its own or, while it only watches the cache, until
    ``watch_sec`` later the server is ready and stops it."""

    def run(model: Path, host, *, watch_sec: float = 0.3, **tuning) -> WeightPrefetch:
        machine(host, **tuning)
        prefetch = WeightPrefetch(model)
        prefetch.start()
        if not prefetch.join(watch_sec):
            prefetch.stop("ready")
        assert prefetch.join(10.0), "the prefetch ends once stopped"
        return prefetch

    return run


def _names(n: int, size: int = 60 * GIB) -> dict[str, int]:
    return {f"model-{i:05d}-of-{n:05d}.safetensors": size for i in range(1, n + 1)}


def test_the_files_are_the_ones_the_index_names_in_the_loaders_order(tmp_path) -> None:
    model = tmp_path / "m"
    model.mkdir()
    for name in ("model-10.safetensors", "model-9.safetensors", "model-2.safetensors", "stray.safetensors", "a.bin"):
        (model / name).write_bytes(b"")
    index = {"weight_map": {"z": "model-9.safetensors", "a": "model-10.safetensors", "m": "model-2.safetensors"}}
    (model / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")

    assert [p.name for p in checkpoint_files(model)] == [
        "model-2.safetensors",
        "model-9.safetensors",
        "model-10.safetensors",
    ]


def test_without_an_index_every_safetensors_file_is_read_in_name_order(tmp_path) -> None:
    model = tmp_path / "m"
    model.mkdir()
    for name in ("b-11.safetensors", "b-3.safetensors", "config.json"):
        (model / name).write_bytes(b"")
    assert [p.name for p in checkpoint_files(model)] == ["b-3.safetensors", "b-11.safetensors"]


def test_files_of_one_size_are_read_in_the_loaders_order_while_they_fit_the_headroom(tmp_path, run) -> None:
    sizes = _names(4)  # 4 x 60 GiB against 170 GiB of headroom: two fit
    host = FakeHost(sizes)
    prefetch = run(_model(tmp_path, sizes), host)

    names = list(sizes)
    assert host.read_bytes() == {names[0]: 60 * GIB, names[1]: 60 * GIB}
    assert all(end - start <= GIB for _, (start, end) in host.reads), "in pieces several streams can share"
    assert prefetch.outcome.read_bytes == 120 * GIB and prefetch.outcome.passes == 1


def test_a_file_that_does_not_fit_is_left_out_and_a_later_one_that_fits_is_read(tmp_path, run) -> None:
    sizes = {"model-1.safetensors": 30 * GIB, "model-2.safetensors": 200 * GIB, "model-3.safetensors": 120 * GIB}
    host = FakeHost(sizes)  # 170 GiB of headroom: the 200 GiB file never fits, the 120 GiB one after it does
    prefetch = run(_model(tmp_path, sizes), host)

    assert host.read_bytes() == {"model-1.safetensors": 30 * GIB, "model-3.safetensors": 120 * GIB}
    assert [item["name"] for item in prefetch.outcome.chosen] == ["model-1.safetensors", "model-3.safetensors"]


def test_the_headroom_at_the_start_bounds_the_reads_even_when_use_does_not_grow(tmp_path, run) -> None:
    sizes = _names(4)
    host = FakeHost(sizes)
    host.charged = False  # the pages are charged elsewhere, so the live headroom alone would let all four through
    run(_model(tmp_path, sizes), host)

    assert list(host.read_bytes()) == list(sizes)[:2]


def test_only_what_is_not_cached_is_read(tmp_path, run) -> None:
    sizes = _names(1, 10 * GIB)
    host = FakeHost(sizes)
    name = next(iter(sizes))
    host.uncached_spans[name] = [(0, GIB), (5 * GIB, 6 * GIB)]
    run(_model(tmp_path, sizes), host)

    assert host.reads == [(name, (0, GIB)), (name, (5 * GIB, 6 * GIB))]


@pytest.mark.parametrize("fs", ["ext4", "xfs", "tmpfs", "overlay", None])
def test_a_checkpoint_on_a_local_or_unknown_file_system_is_not_read(tmp_path, fs, caplog, run) -> None:
    sizes = _names(2, GIB)
    host = FakeHost(sizes, fs=fs)
    with caplog.at_level(logging.INFO, logger=wp.__name__):
        prefetch = run(_model(tmp_path, sizes), host)
    assert host.reads == [] and prefetch.outcome.passes == 0
    assert "not a network file system" in caplog.text


@pytest.mark.parametrize("fs", ["nfs", "nfs4", "ceph", "fuse.juicefs", "lustre"])
def test_a_checkpoint_on_a_network_file_system_is_read(tmp_path, fs, run) -> None:
    sizes = _names(1, GIB)
    host = FakeHost(sizes, fs=fs)
    run(_model(tmp_path, sizes), host)
    assert len(host.reads) == 1


def test_too_little_headroom_reads_nothing(tmp_path, caplog, run) -> None:
    sizes = _names(1, GIB)
    host = FakeHost(sizes, used=LIMIT - 20 * GIB - 7 * GIB)  # 7 GiB over the margin: under the 8 GiB that matters
    with caplog.at_level(logging.INFO, logger=wp.__name__):
        run(_model(tmp_path, sizes), host)
    assert host.reads == [] and "too small to matter" in caplog.text


def test_it_stops_when_the_server_takes_the_headroom_and_does_not_read_again(tmp_path, caplog, run) -> None:
    sizes = _names(3, 50 * GIB)  # all three fit the 170 GiB the start leaves
    host = FakeHost(sizes)
    original = host.read

    def read(path, span, stop):
        got = original(path, span, stop)
        with host.lock:
            host.used += 80 * GIB  # the server allocates while the first file is read
        return got

    host.read = read  # type: ignore[method-assign]
    with caplog.at_level(logging.INFO, logger=wp.__name__):
        prefetch = run(_model(tmp_path, sizes), host, max_refills=3)

    assert list(host.read_bytes()) == [next(iter(sizes))]
    assert prefetch.outcome.out_of_room
    assert prefetch.outcome.passes == 1, "a cache nothing dropped is not read again"
    assert "headroom ran out" in caplog.text


def test_after_each_drop_the_whole_checkpoint_is_read_again_a_bounded_number_of_times(tmp_path, run) -> None:
    sizes = _names(4)  # 240 GiB against 170 GiB of headroom: the first pass reads two files, each refill all four
    host = FakeHost(sizes)
    original = host.read

    def read(path, span, stop):
        got = original(path, span, stop)
        with host.lock:
            whole = sum(1 for spans in host.uncached_spans.values() if not spans)
        if whole == (2 if len(host.reads) == 120 else 4):
            threading.Timer(0.1, host.drop_cache).start()  # the loader drops the page cache a moment after each pass
        return got

    host.read = read  # type: ignore[method-assign]
    prefetch = run(_model(tmp_path, sizes), host, max_refills=2, watch_sec=10.0)

    names = list(sizes)
    assert prefetch.outcome.passes == 3, "it ends on its own once the refills are spent"
    assert [entry["reason"] for entry in prefetch.outcome.pass_log] == ["first", "collapse", "collapse"]
    assert [entry["read_bytes"] for entry in prefetch.outcome.pass_log] == [120 * GIB, 240 * GIB, 240 * GIB]
    assert [drop["rule"] for drop in prefetch.outcome.drops] == ["collapse"] * 3
    assert all(drop["cached_after"] < drop["cached_before"] / 4 for drop in prefetch.outcome.drops)
    assert prefetch.outcome.cache_samples_gib == [], "samples are kept only while no drop was found"
    assert [name for name, _ in host.reads] == [n for n in names[:2] for _ in range(60)] + [
        n for n in names for _ in range(60)
    ] * 2, "a refill reads every file in the loader's order, past the headroom the first pass kept to"


def test_a_drop_seen_while_a_pass_reads_ends_it_and_reads_the_checkpoint_again_from_its_first_file(
    tmp_path, run
) -> None:
    sizes = {"model-1.safetensors": 8 * GIB, "model-2.safetensors": 2 * GIB}
    host = FakeHost(sizes)
    original = host.read
    interrupted = threading.Event()

    def read(path, span, stop):
        if path.name == "model-2.safetensors" and not interrupted.is_set():
            stop.wait(0.2)  # long enough for a look at the cache to see the first file whole
            host.drop_cache()  # the loader drops the cache while the second file is read
            if stop.wait(10.0):
                interrupted.set()
            return 0
        return original(path, span, stop)

    host.read = read  # type: ignore[method-assign]
    prefetch = run(_model(tmp_path, sizes), host, max_refills=1, watch_sec=3.0)

    assert interrupted.is_set(), "the drop ended the read in progress"
    assert prefetch.outcome.passes == 2
    reads = [name for name, _ in host.reads]
    assert reads == ["model-1.safetensors"] * 8 + ["model-1.safetensors"] * 8 + ["model-2.safetensors"] * 2
    assert host.cached("model-1.safetensors") and host.cached("model-2.safetensors")


def test_reclaim_of_the_oldest_pages_mid_pass_neither_ends_the_pass_nor_is_read_again(tmp_path, run) -> None:
    """As measured on DeepSeek V4 (two servers on one host): 111 GiB read, then half of the first file, 47.3 GiB, gone
    between two looks while the server's memory grew. That is the kernel reclaiming the oldest pages at the cgroup limit,
    not a loader's drop; with no headroom left after the pass, the gap it leaves is not read either."""
    sizes = _names(3, 50 * GIB)
    host = FakeHost(sizes)
    names = list(sizes)
    original = host.read
    reclaimed = threading.Event()

    def read(path, span, stop):
        got = original(path, span, stop)
        if path.name == names[2] and span[0] == 0:
            with host.lock:  # the first half of the first file, the oldest pages, reclaimed at once
                host.uncached_spans[names[0]] = [(0, 25 * GIB)]
                host.used += 45 * GIB - 25 * GIB  # as the server's 45 GiB take the room: the pass ends at the limit
            reclaimed.set()
            stop.wait(0.2)  # several looks at the cache see the loss while the pass reads on
        return got

    host.read = read  # type: ignore[method-assign]
    prefetch = run(_model(tmp_path, sizes), host, max_refills=3, watch_sec=0.5)

    assert reclaimed.is_set()
    assert prefetch.outcome.passes == 1, "neither ended early nor refilled"
    assert host.read_bytes() == dict.fromkeys(names, 50 * GIB)
    assert not host.cached(names[0]), "what reclaim took is left to the loader"


def _deepseek_v4(used: int) -> FakeHost:
    """DeepSeek V4.1 Flash on a 448 GiB sandbox: 46 shards of 286.1 GiB, then two engram files of 101.54 GB each."""
    engram = 101_540_000_000
    shards = {f"model-{n:05d}-of-00048.safetensors": int(286.1 * GIB) // 46 for n in range(1, 47)}
    host = FakeHost(
        {**shards, "model-00047-of-00048.safetensors": engram, "model-00048-of-00048.safetensors": engram}, used=used
    )
    host.limit = 448 * GIB
    return host


def test_deepseek_v4_reclaim_before_the_engram_drop_is_ignored_and_the_drop_rereads_everything_in_order(
    tmp_path, run
) -> None:
    """The measured timeline of one DeepSeek V4 server: the first pass reads (in the loader's order here) while the
    server allocates; reclaim takes ~50 GiB of the oldest pages ~90 s in; ~180 s in, the engram host table drops the
    cache of all 48 files and allocates ~200 GiB of huge pages. The reclaim is no drop; the drop ends the pass, and
    the pass after it reads every file in the loader's order, the engram files last, past the headroom."""
    host = _deepseek_v4(used=GIB)
    names = list(host.sizes)
    original = host.read
    reclaimed, dropped, seen = threading.Event(), threading.Event(), threading.Event()
    lock = threading.Lock()
    count = iter(range(10**6))
    after_drop: list[str] = []

    def read(path, span, stop):
        if stop.is_set():
            return 0  # a read the drop interrupted
        if seen.is_set():
            after_drop.append(path.name)
            return original(path, span, stop)
        with lock:
            n = next(count)
        if n == 100:
            with host.lock:  # the oldest 50 GiB reclaimed while the server allocates
                for name in names[:8]:
                    host.uncached_spans[name] = [(0, host.sizes[name])]
                host.used += 30 * GIB
            reclaimed.set()
            stop.wait(0.2)
        if n < 250:
            return original(path, span, stop)
        if n == 250:
            stop.wait(0.2)  # a look at the cache sees what is there
            host.drop_cache()
            with host.lock:
                host.used += 200 * GIB
            dropped.set()
        if stop.wait(5.0):  # the first pass reads on, slowly, until the drop is seen
            seen.set()
        return 0

    host.read = read  # type: ignore[method-assign]
    prefetch = run(_model(tmp_path, host.sizes), host, streams=8, max_refills=2, watch_sec=3.0, min_collapse=16 * GIB)

    assert reclaimed.is_set() and dropped.is_set(), "the reclaim did not end the first pass"
    assert [item["name"] for item in prefetch.outcome.chosen] == names[:47], "the loader's order, as far as it fits"
    assert prefetch.outcome.passes == 2
    assert list(dict.fromkeys(after_drop)) == names, "after the drop, every file in the loader's order"
    assert all(host.cached(name) for name in names), "the engram files too, past the headroom"


def test_only_a_collapse_of_the_cached_total_is_a_drop() -> None:
    """The sampled total against the most of the last 10 s, replaying the measured DeepSeek V4 timelines."""
    host = _deepseek_v4(used=GIB)
    names = list(host.sizes)
    items = [wp._Chosen(Path(name), size, True) for name, size in host.sizes.items()]
    now = [0.0]
    watch = wp._Watch(host, items, clock=lambda: now[0])

    def look(seconds: float = 1.0) -> int:
        now[0] += seconds
        return watch.collapsed()

    def cache(name: str, start: int = 0, end: int | None = None) -> None:
        end = host.sizes[name] if end is None else end
        host.uncached_spans[name] = _subtract(host.uncached_spans[name], (start, end))

    for name in names[:30]:  # ~186 GiB read over a minute and a half
        cache(name)
        assert look(3.0) == 0
    for name in names[:8]:  # reclaim takes the oldest ~50 GiB in one look: no drop
        host.uncached_spans[name] = [(0, host.sizes[name])]
    assert look() == 0
    for _ in range(10):  # then a shard a second for ten seconds, 62 GiB of 136: no drop either
        name = next(n for n in names if not host.uncached_spans[n])
        host.uncached_spans[name] = [(0, host.sizes[name])]
        assert look() == 0
    for name in names[8:]:
        cache(name)
    assert look() == 0
    cached = watch.cached()
    host.drop_cache()  # the engram host table drops every file
    assert look() == cached
    assert look() == 0, "the same drop is not found twice"


def _after_each_pass(tmp_path, machine, host: FakeHost, after_pass, *, passes: int) -> WeightPrefetch:
    """Run a prefetch of DeepSeek V4 on ``host``; once each pass has ended and the warm cache was looked at,
    ``after_pass`` changes the cache while the prefetch watches, up to ``passes`` times; the server is ready a moment
    after the last."""
    machine(host, streams=8, max_refills=2, min_collapse=16 * GIB)
    prefetch = WeightPrefetch(_model(tmp_path, host.sizes))
    prefetch.start()
    done = 0
    for _ in range(500):
        log = prefetch.outcome.pass_log
        if len(log) > done and "end" in log[done]:
            threading.Event().wait(0.1)  # a few looks at the warm cache
            after_pass(done)
            done += 1
        if done == passes or prefetch.join(0.02):
            break
    threading.Event().wait(0.3)
    prefetch.stop("ready")
    assert prefetch.join(10.0)
    return prefetch


def _drop_unmapped(host: FakeHost, kept: float) -> None:
    """A loader's drop on a host other servers share: of what the cache held of each file, only the share ``kept``
    stays, the pages the other servers have mapped. Files here are read whole, so a file is cached whole or not at all."""
    with host.lock:
        for name, size in host.sizes.items():
            cached = size - sum(end - start for start, end in host.uncached_spans[name])
            gone = int(cached * (1 - kept))
            if gone:
                host.uncached_spans[name] = [(0, size - cached + gone)]
                host.used -= gone


def test_a_drop_other_servers_on_the_host_hide_is_read_again_once(tmp_path, machine) -> None:
    """As measured with three servers on one host: the drop took only what the other servers had not mapped, under the
    three quarters the collapse rule looks for, and the latest server never read again (main weights 1930 s). The
    level rule reads once: the cache fell below half of the most it held, and this cgroup has its headroom back. That
    pass leaves the cache whole, so no gap is read after it."""

    host = _deepseek_v4(used=GIB)
    prefetch = _after_each_pass(tmp_path, machine, host, lambda n: _drop_unmapped(host, kept=0.45), passes=1)

    outcome = prefetch.outcome
    assert outcome.passes == 2, "one read after the hidden drop, and no gap after it"
    assert [entry["reason"] for entry in outcome.pass_log] == ["first", "level"]
    assert outcome.pass_log[1]["files_read"] == len(host.sizes), "the whole checkpoint"
    assert [drop["rule"] for drop in outcome.drops] == ["level"]
    drop = outcome.drops[0]
    assert drop["cached_before"] == outcome.pass_log[0]["read_bytes"], "the most it held: what the first pass read"
    assert drop["cached_before"] / 4 < drop["cached_after"] < drop["cached_before"] / 2, "not a collapse"
    record = tmp_path / "weight_prefetch.json"
    prefetch.write_outcome(record)
    written = json.loads(record.read_text(encoding="utf-8"))
    assert [entry["reason"] for entry in written["pass_log"]] == ["first", "level"]
    assert record.stat().st_size < 16 * 1024


def _drop_inside_the_level_pass(
    tmp_path, machine, *, cgroup_limit: bool = True, after_gap=None
) -> tuple[WeightPrefetch, FakeHost, dict]:
    """The measured timeline of two DeepSeek V4 servers started together (the slower server of the pair): the
    first pass; after it the other server's loader drops what this one has not mapped (305 -> 146 GiB, under half of
    the most held), which the level rule reads again; then this server's engram drop lands 40 s into that 209 s pass and
    takes what the other server has not mapped, under the three quarters a collapse needs. The pass reads on past it, so
    it ends with the cache above half of the most it held and a stretch the drop took missing. ``after_gap(prefetch,
    host)`` runs once a third pass has ended. What the cache held when a third pass started is in the returned dict."""
    host = _deepseek_v4(used=GIB)
    host.cgroup_limit = cgroup_limit
    names = list(host.sizes)
    machine(host, max_refills=2, min_collapse=16 * GIB)
    prefetch = WeightPrefetch(_model(tmp_path, host.sizes))
    original = host.read
    seen: dict = {}

    def read(path, span, stop):
        passes = prefetch.outcome.passes
        if passes == 2 and not seen.get("dropped"):
            with host.lock:
                left = sum(_span_total(spans) for spans in host.uncached_spans.values())
            target = seen.setdefault("target", left * 40 // 209)  # 40 s into the 209 s pass, as measured
            seen["read"] = seen.get("read", 0) + span[1] - span[0]
            if seen["read"] > target:
                _drop_unmapped(host, kept=0.35)  # the engram drop, while the pass reads on
                seen["dropped"] = True
        if passes == 3 and "gap" not in seen:
            with host.lock:
                seen["gap"] = {name: list(spans) for name, spans in host.uncached_spans.items()}
                seen["used"] = host.used
            seen["cached"] = sum(host.sizes.values()) - sum(_span_total(spans) for spans in seen["gap"].values())
            seen["reads_before"] = len(host.reads)
        return original(path, span, stop)

    host.read = read  # type: ignore[method-assign]
    prefetch.start()
    first_dropped = gap_done = False
    for _ in range(1000):
        log = prefetch.outcome.pass_log
        if not first_dropped and log and "end" in log[0]:
            threading.Event().wait(0.1)  # a few looks at the warm cache
            _drop_unmapped(host, kept=0.45)  # the other server's drop after the first pass
            first_dropped = True
        if not gap_done and len(log) >= 3 and "end" in log[2]:
            gap_done = True
            if after_gap is None:
                break
            after_gap(prefetch, host)
        if not cgroup_limit and len(log) >= 2 and "end" in log[1]:
            threading.Event().wait(0.5)  # many looks after the level pass
            break
        if len(log) >= 4 and "end" in log[-1]:
            break
        threading.Event().wait(0.02)
    threading.Event().wait(0.3)
    prefetch.stop("ready")
    assert prefetch.join(10.0)
    assert names and seen.get("dropped"), "the engram drop came during the level pass"
    return prefetch, host, seen


def _span_total(spans) -> int:
    return sum(end - start for start, end in spans)


def test_a_drop_while_a_refill_reads_leaves_a_gap_read_once_between_passes(tmp_path, machine) -> None:
    """The measured pair: the level pass ends with the cache above half of the most it held, so the level rule would not read
    again, but the stretch the engram drop took is missing. Between passes the gap rule reads what is not cached of it,
    in the loader's order and bounded by the headroom, without spending the refill left for a collapse."""
    prefetch, host, seen = _drop_inside_the_level_pass(tmp_path, machine)

    outcome = prefetch.outcome
    assert [entry["reason"] for entry in outcome.pass_log] == ["first", "level", "gap"]
    assert [entry["ended_by_drop"] for entry in outcome.pass_log] == [False, False, False]
    assert [drop["rule"] for drop in outcome.drops] == ["level"], "the gap is no drop and no refill"
    assert seen["cached"] > outcome.cache_peak_bytes / 2, "above half of the most held: the level rule cannot fire"
    gap = sum(_span_total(spans) for spans in seen["gap"].values())
    assert gap > 100 * GIB
    entry = outcome.pass_log[2]
    assert abs(entry["gap_bytes"] - gap) < len(host.sizes), "the sampled gap"
    headroom = Memory(host.limit, seen["used"]).headroom()
    assert 16 * GIB <= headroom < gap
    expected = [(name, piece) for name in host.sizes for piece in wp._pieces(seen["gap"][name])]
    gap_reads = host.reads[seen["reads_before"] :]
    assert gap_reads == expected[: len(gap_reads)], "only what is missing, in the loader's order"
    assert headroom - GIB <= entry["read_bytes"] <= headroom, "as far as the headroom goes"
    assert entry["out_of_room"] is True


def test_the_gap_is_read_once_and_a_collapse_after_it_still_has_its_refill(tmp_path, machine) -> None:
    holder: dict = {}

    def after_gap(prefetch: WeightPrefetch, host: FakeHost) -> None:
        with host.lock:
            host.used -= 100 * GIB  # headroom comes back while part of the gap is still missing
        threading.Event().wait(0.3)  # many looks: the gap is not read a second time
        holder["passes_before_drop"] = prefetch.outcome.passes
        host.drop_cache()  # then the loader drops the checkpoint

    prefetch, _, _ = _drop_inside_the_level_pass(tmp_path, machine, after_gap=after_gap)

    assert holder["passes_before_drop"] == 3, "the gap is read once per server"
    outcome = prefetch.outcome
    assert [entry["reason"] for entry in outcome.pass_log] == ["first", "level", "gap", "collapse"]
    assert [drop["rule"] for drop in outcome.drops] == ["level", "collapse"]
    assert outcome.pass_log[3]["files_read"] == len(prefetch._files), "the collapse refill reads the whole checkpoint"


def test_the_gap_is_read_only_once_the_cache_has_stopped_falling(machine) -> None:
    """A drop in progress, the cache falling a shard a second, is left to the collapse and level rules; the gap counts
    only after ``_GAP_STEADY_SEC`` without a fall. Each look says in the record why it did not read the gap."""
    host = _deepseek_v4(used=GIB)
    prefetch, now, watch = _look_at(machine, host, gap_steady_sec=10.0)
    names = list(host.sizes)
    items = [wp._Chosen(Path(name), size, True) for name, size in host.sizes.items()]
    host.uncached_spans = {name: [] for name in names}
    watch.collapsed()
    gap = wp._GapWatch(watch, clock=lambda: now[0])

    def tick() -> int:
        now[0] += 1.0
        watch.collapsed()
        return prefetch._gap_due(watch, gap, items)

    assert tick() == 0
    assert prefetch.outcome.gap["last_reason"] == "gap_below_threshold", "nothing missing: no gap, not a blocked one"
    for name in names[:20]:
        host.uncached_spans[name] = [(0, host.sizes[name])]
        assert tick() == 0, "still falling"
    record = prefetch.outcome.gap
    assert record["last_reason"] == "cache_falling" and record["gap_bytes"] > 16 * GIB
    for _ in range(9):
        assert tick() == 0, "not yet steady for 10 s"
    missing = tick()
    assert abs(missing - sum(host.sizes[name] for name in names[:20])) < len(names)
    record = prefetch.outcome.gap
    assert record["fired"] is True and record["last_reason"] is None and record["gap_bytes"] == missing
    assert record["counts"] == {  # under 16 GiB until the third shard fell, then falling for 18 + 9 looks
        "already_used": 0,
        "no_cgroup_limit": 0,
        "gap_below_threshold": 3,
        "cache_falling": 27,
        "headroom_low": 0,
    }
    assert record["headroom_bytes"] == host.memory().headroom()


def test_without_a_cgroup_limit_the_gap_is_not_read(tmp_path, machine) -> None:
    """``MemAvailable`` counts the cache, so on a host without a cgroup limit the headroom does not tell a drop from
    reclaim: the measured timeline ends after the level pass, the gap left to the loader."""
    prefetch, host, _ = _drop_inside_the_level_pass(tmp_path, machine, cgroup_limit=False)

    assert [entry["reason"] for entry in prefetch.outcome.pass_log] == ["first", "level"]
    assert any(host.uncached_spans.values()), "the stretch the drop took stays missing"
    record = prefetch.outcome.gap
    assert record["fired"] is False and record["last_reason"] == "no_cgroup_limit" and record["gap_bytes"] > 16 * GIB
    assert record["counts"]["no_cgroup_limit"] > 0
    assert sum(record["counts"].values()) == record["counts"]["no_cgroup_limit"], "the first reason that holds"


def test_a_fall_below_half_during_the_first_pass_does_not_end_it(tmp_path, run) -> None:
    """The level rule looks only outside a pass: while the first pass reads its last file, two thirds of what it read
    leave the cache at once with headroom free, below half but short of a collapse. The pass reads on to its end (12 of
    the 30 GiB it once held cached); the level rule finds the fall only after it, and the whole checkpoint is read once
    more."""
    sizes = {**_names(3, 10 * GIB), "model-00004-of-00004.safetensors": 2 * GIB}
    host = FakeHost(sizes)
    names = list(sizes)
    original = host.read
    fallen = threading.Event()

    def read(path, span, stop):
        if path.name == names[3] and span[0] == 0 and not fallen.is_set():
            stop.wait(0.2)  # long enough for a look at the cache to see the first three files whole
            with host.lock:  # 20 of the 30 GiB cached so far gone: below half, under three quarters
                for name in names[:2]:
                    host.uncached_spans[name] = [(0, sizes[name])]
                host.used -= 20 * GIB
            fallen.set()
            stop.wait(0.3)  # many looks at the cache while the pass still reads
        return original(path, span, stop)

    host.read = read  # type: ignore[method-assign]
    prefetch = run(_model(tmp_path, sizes), host, max_refills=1, watch_sec=3.0)

    assert fallen.is_set()
    outcome = prefetch.outcome
    first = outcome.pass_log[0]
    assert first["ended_by_drop"] is False, "a fall below half during a pass does not end it"
    assert first["read_bytes"] == 32 * GIB and first["files_read"] == 4
    assert [entry["reason"] for entry in outcome.pass_log] == ["first", "level"]
    assert [drop["rule"] for drop in outcome.drops] == ["level"]


def _look_at(machine, host: FakeHost, **tuning) -> tuple[WeightPrefetch, list[float], wp._Watch]:
    machine(host, min_collapse=16 * GIB, **tuning)
    prefetch = WeightPrefetch(Path("/nonexistent"))
    items = [wp._Chosen(Path(name), size, True) for name, size in host.sizes.items()]
    now = [0.0]
    return prefetch, now, wp._Watch(host, items, clock=lambda: now[0])


def test_reclaim_at_the_cgroup_limit_after_the_first_pass_is_no_drop(machine) -> None:
    """The measured single-server timeline, with the first pass over before reclaim: the server's memory and the cache
    meet the limit, reclaim takes the oldest pages a few GB a second until most of what was read is gone. No headroom
    is left the whole time, so the level rule does not read again; the engram drop after it is a collapse."""
    host = _deepseek_v4(used=GIB)
    names = list(host.sizes)
    prefetch, now, watch = _look_at(machine, host)

    def look(level: bool = True) -> str | None:
        now[0] += 1.0
        return prefetch._look(watch, level=level)

    for name in names[:40]:  # ~250 GiB read, the first pass bounded by the headroom
        host.uncached_spans[name] = []
        assert look(level=False) is None
    host.used = host.limit - 40 * GIB  # out of room: under a GiB of headroom past the 44.8 GiB margin
    assert prefetch._host.memory().headroom() < GIB
    for name in names[:30]:  # reclaim at the limit, a shard a second: the server grows, the cache shrinks
        host.uncached_spans[name] = [(0, host.sizes[name])]
        assert look() is None
    assert watch.last <= watch.peak / 4, "most of what was read is gone, gradually"
    for name in names[:30]:
        host.uncached_spans[name] = []
    for _ in range(11):
        assert look() is None
    host.drop_cache()
    host.used = 60 * GIB
    assert look() == "collapse"
    assert [drop["rule"] for drop in prefetch.outcome.drops] == ["collapse"]


def test_a_fall_below_half_with_headroom_free_is_a_drop_only_when_the_level_rule_may_look(machine) -> None:
    host = _deepseek_v4(used=GIB)
    names = list(host.sizes)
    prefetch, now, watch = _look_at(machine, host)
    for name in names[:40]:
        host.uncached_spans[name] = []
    now[0] += 1.0
    assert prefetch._look(watch, level=True) is None
    for name in names[:24]:  # 60 % gone over 24 s: no collapse
        host.uncached_spans[name] = [(0, host.sizes[name])]
        now[0] += 1.0
        assert prefetch._look(watch, level=False) is None
    host.used = 100 * GIB
    now[0] += 1.0
    assert prefetch._look(watch, level=False) is None, "during a pass, or after a read again, only a collapse counts"
    now[0] += 1.0
    assert prefetch._look(watch, level=True) == "level"
    assert prefetch.outcome.cache_peak_bytes == watch.peak and prefetch.outcome.cache_peak_at


def test_a_small_cache_that_empties_is_not_a_drop() -> None:
    sizes = _names(2, 4 * GIB)
    host = FakeHost(sizes)
    items = [wp._Chosen(Path(name), size, True) for name, size in sizes.items()]
    host.uncached_spans = {name: [] for name in sizes}
    watch = wp._Watch(host, items, clock=lambda: 0.0)
    assert watch.collapsed() == 0
    host.drop_cache()
    assert watch.collapsed() == 0, "8 GiB is under the 16 GiB a drop is looked for in"


def test_a_cache_that_stays_warm_is_not_read_again(tmp_path, machine) -> None:
    sizes = _names(1, 4 * GIB)
    host = FakeHost(sizes)
    machine(host, max_refills=3)
    prefetch = WeightPrefetch(_model(tmp_path, sizes))
    prefetch.start()
    assert not prefetch.join(0.2), "it keeps watching the cache until it is stopped"
    prefetch.stop("ready")
    assert prefetch.join(5.0)
    assert prefetch.outcome.passes == 1 and host.read_bytes() == {next(iter(sizes)): 4 * GIB}
    outcome = prefetch.outcome
    assert outcome.drops == [] and outcome.cache_peak_bytes == 4 * GIB
    assert outcome.cache_samples_gib and outcome.cache_samples_gib[0][1:] == [4.0, 166.0]
    assert outcome.pass_log[0]["reason"] == "first" and outcome.pass_log[0]["files_read"] == 1


def test_stop_ends_a_read_in_progress(tmp_path, machine) -> None:
    sizes = _names(2, GIB)
    host = FakeHost(sizes)
    reading = threading.Event()

    def read(path, span, stop):
        reading.set()
        stop.wait(30.0)  # a read the stop interrupts between two chunks
        return 0

    host.read = read  # type: ignore[method-assign]
    machine(host)
    prefetch = WeightPrefetch(_model(tmp_path, sizes))
    prefetch.start()
    assert reading.wait(10.0)
    prefetch.stop("ready")
    assert prefetch.join(5.0)


def test_a_pass_that_ends_after_a_stop_gave_up_waiting_leaves_the_written_entry_alone(
    tmp_path, machine, monkeypatch
) -> None:
    """A read blocked on the storage outlives the stop's wait; the outcome is written while the pass is still open, and
    the pass's end adds a new entry rather than changing the one that was being copied."""
    sizes = _names(1, GIB)
    host = FakeHost(sizes)
    reading, release = threading.Event(), threading.Event()

    def read(path, span, stop):
        reading.set()
        release.wait(30.0)  # blocked on the storage, deaf to the stop
        return 0

    host.read = read  # type: ignore[method-assign]
    machine(host)
    monkeypatch.setattr(wp, "_STOP_WAIT_SEC", 0.05)
    prefetch = WeightPrefetch(_model(tmp_path, sizes))
    prefetch.start()
    assert reading.wait(10.0)
    prefetch.stop("ready")
    open_entry = prefetch.outcome.pass_log[0]
    record = tmp_path / "weight_prefetch.json"
    prefetch.write_outcome(record)
    assert "end" not in json.loads(record.read_text(encoding="utf-8"))["pass_log"][0]
    release.set()
    assert prefetch.join(10.0)
    assert "end" not in open_entry, "the entry being written is never changed"
    assert "end" in prefetch.outcome.pass_log[0]


def test_a_file_that_cannot_be_read_does_not_stop_the_others_and_is_counted(tmp_path, caplog, run) -> None:
    sizes = _names(3, GIB)
    host = FakeHost(sizes)
    names = list(sizes)
    host.fail_read = {names[1]}
    with caplog.at_level(logging.WARNING, logger=wp.__name__):
        prefetch = run(_model(tmp_path, sizes), host, streams=2)
    assert sorted(name for name, _ in host.reads) == [names[0], names[2]]
    assert prefetch.outcome.unreadable == 1
    failed = [record for record in caplog.records if "not read" in record.getMessage()]
    assert failed and failed[0].exc_info is not None, "the traceback is logged"
    assert "Input/output error" in caplog.text


def test_a_host_that_cannot_be_read_ends_the_prefetch_quietly(tmp_path, caplog, run) -> None:
    sizes = _names(1, GIB)
    host = FakeHost(sizes)

    def broken() -> Memory:
        raise PermissionError("cgroupfs is not readable")

    host.memory = broken  # type: ignore[method-assign]
    with caplog.at_level(logging.WARNING, logger=wp.__name__):
        prefetch = run(_model(tmp_path, sizes), host)
    assert host.reads == [] and prefetch.outcome.passes == 0
    assert prefetch.outcome.error == "PermissionError: cgroupfs is not readable" and prefetch.outcome.ended
    failed = [record for record in caplog.records if "failed and ends" in record.getMessage()]
    assert failed and failed[0].exc_info is not None, "the traceback is logged"


def test_a_file_whose_residency_the_kernel_hides_is_read_whole_within_the_budget_and_not_refilled(
    tmp_path, run
) -> None:
    sizes = _names(4, 60 * GIB)
    host = FakeHost(sizes)
    host.blind = set(sizes)
    original = host.read

    def read(path, span, stop):
        got = original(path, span, stop)
        host.drop_cache()  # a refill would read a known file again; a blind one must not be
        return got

    host.read = read  # type: ignore[method-assign]
    prefetch = run(_model(tmp_path, sizes), host, max_refills=2)

    names = list(sizes)
    assert host.read_bytes() == {names[0]: 60 * GIB, names[1]: 60 * GIB}, "by size, within 170 GiB"
    assert prefetch.outcome.passes == 1
    assert [item["residency_known"] for item in prefetch.outcome.chosen] == [False, False]


def test_the_outcome_names_the_files_the_totals_and_why_nothing_was_read(tmp_path, run) -> None:
    sizes = _names(4)
    prefetch = run(_model(tmp_path, sizes), FakeHost(sizes))
    outcome = prefetch.outcome
    assert [item["name"] for item in outcome.chosen] == list(sizes)[:2]
    assert (outcome.files, outcome.total_bytes, outcome.read_bytes) == (4, 240 * GIB, 120 * GIB)
    assert outcome.fs_type == "nfs4" and outcome.skipped is None and outcome.ended

    record = tmp_path / "weight_prefetch.json"
    prefetch.write_outcome(record)
    assert json.loads(record.read_text(encoding="utf-8"))["read_bytes"] == 120 * GIB

    (tmp_path / "local").mkdir()
    skipped = run(_model(tmp_path / "local", sizes), FakeHost(sizes, fs="ext4")).outcome
    assert skipped.skipped == "on ext4, not a network file system" and skipped.chosen == []


def test_the_gap_record_is_written_on_every_exit(tmp_path, run) -> None:
    """A prefetch that skipped, or was stopped before a look between passes, still writes the gap record, unfired and
    never looked at; one that watched writes its last look."""
    skipped = run(_model(tmp_path, _names(2)), FakeHost(_names(2), fs="ext4"))
    path = tmp_path / "skipped.json"
    skipped.write_outcome(path)
    gap = json.loads(path.read_text(encoding="utf-8"))["gap"]
    assert gap == {
        "fired": False,
        "last_check_at": None,
        "last_reason": None,
        "gap_bytes": 0,
        "headroom_bytes": None,
        "counts": dict.fromkeys(
            ["already_used", "no_cgroup_limit", "gap_below_threshold", "cache_falling", "headroom_low"], 0
        ),
    }
    (tmp_path / "warm").mkdir()
    sizes = _names(2, 10 * GIB)
    watched = run(_model(tmp_path / "warm", sizes), FakeHost(sizes), watch_sec=0.3)
    path = tmp_path / "watched.json"
    watched.write_outcome(path)
    gap = json.loads(path.read_text(encoding="utf-8"))["gap"]
    assert gap["fired"] is False and gap["last_reason"] == "gap_below_threshold" and gap["last_check_at"]
    assert gap["counts"]["gap_below_threshold"] > 0 and gap["headroom_bytes"] > 0
    assert path.stat().st_size < 16 * 1024


def test_an_outcome_that_cannot_be_written_is_logged(tmp_path, caplog) -> None:
    prefetch = WeightPrefetch(tmp_path)
    with caplog.at_level(logging.WARNING, logger=wp.__name__):
        prefetch.write_outcome(tmp_path / "missing" / "weight_prefetch.json")
    assert caplog.records and caplog.records[0].exc_info is not None


def test_it_is_off_unless_the_environment_turns_it_on(tmp_path, machine) -> None:
    sizes = _names(1, GIB)
    model = _model(tmp_path, sizes)
    host = FakeHost(sizes)
    machine(host)
    assert start_weight_prefetch(str(model), {}) is None
    assert start_weight_prefetch(str(model), {WEIGHT_PREFETCH_ENV: "0"}) is None
    assert start_weight_prefetch(str(model), {WEIGHT_PREFETCH_ENV: "false"}) is None
    with pytest.raises(EnvValueError, match=WEIGHT_PREFETCH_ENV):
        start_weight_prefetch(str(model), {WEIGHT_PREFETCH_ENV: "ture"})

    prefetch = start_weight_prefetch(str(model), {WEIGHT_PREFETCH_ENV: "1"})
    assert prefetch is not None
    assert host.read_seen.wait(10.0)
    prefetch.stop("ready")
    assert host.reads == [(next(iter(sizes)), (0, GIB))]


def test_a_model_that_is_not_a_directory_reads_nothing_and_says_so(tmp_path, machine) -> None:
    on = {WEIGHT_PREFETCH_ENV: "1"}
    host = FakeHost({})
    machine(host)
    for model in ("org/model-name", str(tmp_path / "missing")):
        prefetch = start_weight_prefetch(model, on)
        assert prefetch is not None and prefetch.join(10.0)
        assert prefetch.outcome.skipped == "the model is not a local directory"
    assert host.reads == []


def test_a_thread_that_cannot_start_starts_nothing(tmp_path, machine, monkeypatch, caplog) -> None:
    machine(FakeHost({}))

    def refuse(self) -> None:
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(threading.Thread, "start", refuse)
    with caplog.at_level(logging.WARNING, logger=wp.__name__):
        assert start_weight_prefetch(str(tmp_path), {WEIGHT_PREFETCH_ENV: "1"}) is None
    assert caplog.records[0].exc_info is not None


# --- the real machine, on files of a few kilobytes -----------------------------------------------------------------


def test_the_mount_a_path_is_on_is_the_longest_mount_point_it_starts_with() -> None:
    mountinfo = "\n".join(
        [
            "1 0 8:1 / / rw - ext4 /dev/sda1 rw",
            "2 1 0:50 / /mnt/models rw - nfs4 server:/export rw",
            "3 2 0:51 / /mnt/models/local\\040disk rw - xfs /dev/sdb rw",
            "4 1 0:52 / /mnt/modelsx rw - tmpfs tmpfs rw",
            "5 1 0:53 / /mnt/a\\134b rw - ceph ceph rw",
            "garbage",
        ]
    )
    assert wp._mount_fs_type(mountinfo, "/mnt/models/llama") == "nfs4"
    assert wp._mount_fs_type(mountinfo, "/mnt/models/local disk/llama") == "xfs"
    assert wp._mount_fs_type(mountinfo, "/mnt/modelsx/a") == "tmpfs"
    assert wp._mount_fs_type(mountinfo, "/home/x") == "ext4"
    assert wp._mount_fs_type(mountinfo, "/mnt/a\\b/c") == "ceph"
    assert wp._mount_fs_type("", "/x") is None


def test_the_cgroup_limit_is_the_processs_own_and_no_limit_falls_through(tmp_path) -> None:
    own = tmp_path / "pod" / "c1"
    own.mkdir(parents=True)
    (own / "memory.max").write_text("1000\n")
    (own / "memory.current").write_text("300\n")
    assert wp._cgroup_memory(tmp_path, "0::/pod/c1\n") == Memory(1000, 300)

    (own / "memory.max").write_text("max\n")
    assert wp._cgroup_memory(tmp_path, "0::/pod/c1\n") is None
    (tmp_path / "memory.max").write_text("2000\n")
    (tmp_path / "memory.current").write_text("100\n")
    assert wp._cgroup_memory(tmp_path, "0::/\n") == Memory(2000, 100)


def test_meminfo_stands_in_without_a_cgroup_limit() -> None:
    meminfo = "MemTotal:       1000 kB\nMemFree:  10 kB\nMemAvailable:    600 kB\n"
    assert wp._meminfo_memory(meminfo) == Memory(1000 * 1024, 400 * 1024, cgroup_limit=False)
    assert wp._meminfo_memory("MemTotal: 1 kB\n") is None


def test_uncached_pages_become_byte_ranges() -> None:
    page = mmap.PAGESIZE
    flags = bytes([1, 0, 0, 1, 0x81, 0, 2])  # bits above bit 0 do not mean resident
    assert list(wp._uncached_runs(flags, 10 * page, 10 * page + 6 * page + 5)) == [
        (11 * page, 13 * page),
        (15 * page, 16 * page + 5),
    ]
    assert wp._merge([(0, 4), (4, 8), (9, 10)]) == [(0, 8), (9, 10)]


def test_the_linux_host_reads_a_file_into_the_cache_and_then_finds_nothing_uncached(tmp_path) -> None:
    path = tmp_path / "w.safetensors"
    size = 3 * mmap.PAGESIZE + 17
    path.write_bytes(b"x" * size)
    host = LinuxHost()

    spans = host.uncached(path, size)
    assert all(0 <= start < end <= size for start, end in spans)
    assert host.read(path, (0, size), threading.Event()) == size
    assert host.uncached(path, size) == []
    assert host.uncached(path, 0) == []

    stopped = threading.Event()
    stopped.set()
    assert host.read(path, (0, size), stopped) == 0
    assert host.size(path) == size
    assert host.memory() is not None
    assert host.fs_type(tmp_path) is not None


@pytest.mark.parametrize(
    ("euid", "owner", "writable", "visible"),
    [(7, 7, False, True), (7, 5, True, True), (7, 5, False, False), (0, 5, False, False)],
)
def test_the_kernel_tells_residency_only_to_the_owner_or_a_writer(
    monkeypatch, tmp_path, euid, owner, writable, visible
) -> None:
    monkeypatch.setattr(wp.os, "geteuid", lambda: euid)
    monkeypatch.setattr(wp.os, "access", lambda path, mode, **kwargs: writable)
    assert wp._residency_visible(tmp_path, owner) is visible


class _NetworkHost(LinuxHost):
    """The real page cache and reads, on a file system said to be a network one, with room to spare."""

    def fs_type(self, path: Path) -> str | None:
        return "nfs4"

    def memory(self) -> Memory | None:
        return Memory(1 << 40, 0)


def _evicted(path: Path, size: int) -> None:
    path.write_bytes(os.urandom(size))
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


@pytest.mark.skipif(not hasattr(os, "posix_fadvise"), reason="needs posix_fadvise")
@pytest.mark.parametrize("visible", [True, False])
def test_an_evicted_file_is_found_uncached_and_read_back_into_the_cache(tmp_path, monkeypatch, visible, run) -> None:
    model = tmp_path / "model"
    model.mkdir()
    path = model / "model.safetensors"
    size = 8 << 20
    _evicted(path, size)
    host = LinuxHost()
    spans: list[tuple[int, int]] | None = None
    try:
        spans = host.uncached(path, size)
    except OSError as exc:
        pytest.skip(f"mincore is not available here: {exc}")
    if not spans:
        pytest.skip("this file system kept the pages after POSIX_FADV_DONTNEED")
    assert all(0 <= start < end <= size for start, end in spans)

    if not visible:  # another account's file: the kernel's answer is not taken, the file is read by its size
        monkeypatch.setattr(wp, "_residency_visible", lambda path, owner: False)
        assert host.uncached(path, size) is None
    prefetch = run(model, _NetworkHost())

    assert prefetch.outcome.read_bytes == (size if not visible else sum(end - start for start, end in spans))
    monkeypatch.setattr(wp, "_residency_visible", lambda path, owner: True)
    assert host.uncached(path, size) == [], "the read left the file in the page cache"


def test_a_pass_whose_streams_cannot_start_ends(tmp_path, run, monkeypatch) -> None:
    sizes = _names(1, 4 * GIB)
    host = FakeHost(sizes)

    class NoStreams(threading.Thread):
        def start(self) -> None:
            if self.name.startswith("weight-prefetch-"):
                raise RuntimeError("can't start new thread")
            super().start()

    monkeypatch.setattr(wp.threading, "Thread", NoStreams)
    prefetch = run(_model(tmp_path, sizes), host, max_refills=1)

    assert prefetch.outcome.ended and prefetch.outcome.passes == 1 and not host.reads


# --- servers sharing one host, replayed in simulated seconds ------------------------------------------------------

#: The shared page cache is kept in blocks of this many bytes; every span it hands out starts on one.
BLOCK = 256 << 20


class SharedHost:
    """One server's cgroup on a host whose page cache several servers share, in blocks: which blocks of each checkpoint
    file are cached, and which of them this cgroup is charged for (it read or faulted them in first). Its use is its own
    memory (``anon``) and the cache it is charged for; past the limit the kernel reclaims its oldest pages first."""

    def __init__(self, sizes: dict[str, int], limit: int = 448 * GIB) -> None:
        self.sizes, self.limit, self.anon = sizes, limit, GIB
        self.blocks = {name: -(-size // BLOCK) for name, size in sizes.items()}
        self.cached = {name: bytearray(count) for name, count in self.blocks.items()}
        self.mine = {name: bytearray(count) for name, count in self.blocks.items()}
        self.charged = 0
        self.order: deque[tuple[str, int]] = deque()

    def _bytes(self, name: str, index: int) -> int:
        return min(BLOCK, self.sizes[name] - index * BLOCK)

    def fs_type(self, path: Path) -> str | None:
        return "nfs4"

    def memory(self) -> Memory:
        return Memory(self.limit, self.anon + self.charged)

    def size(self, path: Path) -> int:
        return self.sizes[path.name]

    def uncached(self, path: Path, size: int) -> list[tuple[int, int]]:
        spans: list[tuple[int, int]] = []
        for index, cached in enumerate(self.cached[path.name]):
            if cached:
                continue
            start, end = index * BLOCK, index * BLOCK + self._bytes(path.name, index)
            spans[-1:] = [(spans[-1][0], end)] if spans and spans[-1][1] == start else [*spans[-1:], (start, end)]
        return spans

    def cached_share(self, path: Path, size: int) -> float:
        name = path.name
        return sum(self._bytes(name, i) for i, cached in enumerate(self.cached[name]) if cached) / size

    def cache(self, name: str, index: int, *, charge: bool) -> int:
        """Cache one block, charged to this cgroup when ``charge`` and it was not cached; the bytes newly cached."""
        if self.cached[name][index]:
            return 0
        self.cached[name][index] = 1
        if charge:
            self.mine[name][index] = 1
            self.charged += self._bytes(name, index)
            self.order.append((name, index))
        return self._bytes(name, index)

    def evict(self, name: str, index: int) -> None:
        if self.cached[name][index] and self.mine[name][index]:
            self.charged -= self._bytes(name, index)
        self.cached[name][index] = self.mine[name][index] = 0

    def reclaim(self) -> None:
        while self.anon + self.charged > self.limit and self.order:
            name, index = self.order.popleft()
            if self.mine[name][index]:
                self.evict(name, index)

    def read(self, path: Path, span: tuple[int, int], stop: threading.Event) -> int:
        for index in range(span[0] // BLOCK, -(-span[1] // BLOCK)):
            self.cache(path.name, index, charge=True)
        self.reclaim()
        return span[1] - span[0]

    def cached_blocks(self) -> list[tuple[str, int]]:
        return [(name, i) for name, flags in self.cached.items() for i, cached in enumerate(flags) if cached]

    def fill(self, amount: int, *, charge: bool = False) -> None:
        """A loader or another server's pass reads ``amount`` bytes the cache lacks, in the loader's order."""
        for name, flags in self.cached.items():
            for index in range(len(flags)):
                if amount <= 0:
                    return
                amount -= self.cache(name, index, charge=charge)
        if charge:
            self.reclaim()

    def drop(self, kept: float) -> None:
        """A loader's ``POSIX_FADV_DONTNEED``: of each file's cached blocks only the first share ``kept`` stays, what
        the other servers have mapped."""
        for name, flags in self.cached.items():
            cached = [i for i, flag in enumerate(flags) if flag]
            for index in cached[int(len(cached) * kept) :]:
                self.evict(name, index)

    def drop_file(self, name: str, share: float = 1.0) -> None:
        """One step of a loader's ``POSIX_FADV_DONTNEED`` loop: the cached blocks of one file, or ``share`` of them, spread
        over it, when the other blocks are mapped by another server."""
        for index in range(0, self.blocks[name], round(1 / share)):
            self.evict(name, index)

    def fall(self, share: float) -> None:
        """Another server's reclaim or partial drop: ``share`` of the cached blocks, spread over the checkpoint."""
        cached = self.cached_blocks()
        step = max(1, round(1 / share))
        for name, index in cached[step // 2 :: step]:
            self.evict(name, index)


@dataclass
class Replay:
    """Simulated seconds on a :class:`SharedHost`: ``events`` maps a second to what the loaders and the other servers
    do then. The observed server's prefetch runs its own loop on this clock, its passes reading at ``rate``."""

    host: SharedHost
    events: dict[int, list[Callable[[SharedHost], None]]]
    ready_at: float
    rate: float = 1.4 * GIB
    now: float = 0.0
    #: The longest wait after a drop for the cache to stop falling (``_SETTLE_MAX_SEC``).
    settle_max_sec: float = 120.0
    #: Each pass of the observed server: its reason and the simulated second it started.
    passes: list[tuple[str, int]] = field(default_factory=list)
    #: The bytes of the checkpoint not cached when each pass ended.
    missing_after: list[int] = field(default_factory=list)

    def advance(self, seconds: float) -> int:
        """Move the clock on, applying the events of each whole second it passes; how many it passed."""
        first, self.now = int(self.now), self.now + seconds
        for second in range(first + 1, int(self.now) + 1):
            for event in self.events.get(second, ()):
                event(self.host)
        return int(self.now) - first

    def wait(self, seconds: float) -> bool:
        self.advance(seconds)
        return self.now >= self.ready_at

    def run(self, machine, tmp_path: Path, start: int) -> WeightPrefetch:
        """Replay until ``start``, then run the observed server's prefetch, from its spawn to ``ready_at``."""
        self.advance(start)
        machine(
            self.host,
            streams=8,
            max_refills=2,
            min_collapse=16 * GIB,
            poll_interval_sec=1.0,
            gap_steady_sec=10.0,
            settle_max_sec=self.settle_max_sec,
        )
        prefetch = WeightPrefetch(_model(tmp_path, self.host.sizes))
        prefetch._clock, prefetch._wait = lambda: self.now, self.wait

        def read_pass(chosen, watch, *, bounded, reason, details=None):
            """The pass of :meth:`WeightPrefetch._read_pass` on this clock: one stream at ``rate``, a look a second."""
            self.passes.append((reason, int(self.now)))
            prefetch.outcome.passes += 1
            record = {"pass": prefetch.outcome.passes, "reason": reason, **(details or {})}
            prefetch.outcome.pass_log.append(record)
            tally, started, rule = wp._PassTally(bounded=bounded), self.now, None
            pieces = [
                (item, piece) for item in chosen for piece in wp._pieces(self.host.uncached(item.path, item.size))
            ]
            for item, piece in pieces:
                if bounded and piece[1] - piece[0] > self.host.memory().headroom():
                    tally.out_of_room = True
                    break
                tally.read += self.host.read(item.path, piece, threading.Event())
                tally.files.add(item.path)
                for _ in range(self.advance((piece[1] - piece[0]) / self.rate)):
                    rule = rule or prefetch._look(watch, level=False)
                if rule:
                    break
            prefetch._end_pass(record, tally, len(chosen), self.now - started, dropped=rule is not None)
            self.missing_after.append(
                sum(_span_total(self.host.uncached(item.path, item.size)) for item in prefetch._files)
            )
            return rule

        prefetch._read_pass = read_pass  # type: ignore[method-assign]
        prefetch._prefetch()
        return prefetch


def _every(events, seconds: Iterable[int], action: Callable[[SharedHost], None]) -> None:
    for second in seconds:
        events.setdefault(second, []).append(action)


#: When the three co-located servers start, in seconds: +0, +3.5 and +9.5 minutes.
_STARTS = (0, 210, 570)
#: Seconds from a server's start to its engram host table's drop, as measured on one DeepSeek V4 server.
_ENGRAM_AT = 180
#: What a server's engram drop keeps, the share the other servers have mapped: none for the first (the others are not
#: loading yet), 45 % for the later two (measured: the latest of three).
_KEPT = (0.0, 0.45, 0.45)
#: Seconds between the falls the other servers' reclaim and drops cause, cycled: ~30-90 s.
_FALL_EVERY = (30, 47, 90, 62, 38, 75, 55, 84, 33, 68)
#: Share of the cached checkpoint each of those falls takes, cycled.
_FALL_SHARE = (0.04, 0.08, 0.06, 0.1)


def _three_servers(
    observed: int, *, falls: Sequence[int] = (), fall_share: Sequence[float] = _FALL_SHARE, read_back: bool = True
) -> Replay:
    """Three DeepSeek V4 servers on one host, started at ``_STARTS``, seen from server ``observed``: each server's first
    pass and refill (the other two read at 1.4 GiB/s, scripted; the observed one runs its prefetch), its engram drop
    at ``_ENGRAM_AT`` (the observed server then also allocates ~200 GiB of huge pages), its loader faulting its shard
    in, 1 GiB every 10 s, and the other servers' falls at the seconds in ``falls``, each read back by them within ~15 s
    unless ``read_back`` is false."""
    host = SharedHost(_deepseek_v4(used=GIB).sizes)
    events: dict[int, list[Callable[[SharedHost], None]]] = {}
    total = sum(host.sizes.values())
    for server, start in enumerate(_STARTS):
        mine = server == observed
        drop_at = start + _ENGRAM_AT

        def engram(host: SharedHost, kept: float = _KEPT[server], mine: bool = mine) -> None:
            host.drop(kept)
            host.anon += 200 * GIB if mine else 0

        _every(events, [drop_at], engram)
        _every(events, range(drop_at + 10, start + 1200, 10), lambda host, mine=mine: host.fill(GIB, charge=mine))
        if not mine:
            reads = range(start, start + int(400 * GIB / (1.4 * GIB)))
            _every(events, reads, lambda host: host.fill(int(1.4 * GIB)))
            refill = range(drop_at + 5, drop_at + 5 + int(total / (1.4 * GIB)))
            _every(events, refill, lambda host: host.fill(int(1.4 * GIB)))
    for n, second in enumerate(falls):
        _every(events, [second], lambda host, share=fall_share[n % len(fall_share)]: host.fall(share))
        if read_back:
            _every(events, range(second + 5, second + 20), lambda host: host.fill(int(1.4 * GIB)))
    return Replay(host, events, ready_at=_STARTS[observed] + 1200)


def _cycled_falls(first: int, last: int, gaps: Sequence[int] = _FALL_EVERY) -> list[int]:
    seconds, second, n = [], first, 0
    while second < last:
        seconds.append(second)
        second += gaps[n % len(gaps)]
        n += 1
    return seconds


def _gap_start(replay: Replay) -> int | None:
    return next((second for reason, second in replay.passes if reason == "gap"), None)


@pytest.mark.parametrize(
    ("observed", "reasons", "gap_after_start"),
    [(0, ["first", "collapse", "gap"], 760), (1, ["first", "level"], None), (2, ["first", "level"], None)],
)
def test_three_co_located_servers_read_the_gap_only_where_one_is_left(
    tmp_path, machine, observed, reasons, gap_after_start
) -> None:
    """Three servers started at +0, +3.5 and +9.5 min, no other falls. The first server's engram drop is a collapse
    (nothing else is loading yet); its refill ends before the third server's engram drop takes 55 % of the checkpoint,
    which the first server, its level rule spent, reads as the gap 10 s later. The later two find their own drop by
    the level rule (the measured third server, which on main never read again) and the refill leaves no gap."""
    replay = _three_servers(observed)
    prefetch = replay.run(machine, tmp_path, _STARTS[observed])

    assert [reason for reason, _ in replay.passes] == reasons
    start = _gap_start(replay)
    assert (None if start is None else start - _STARTS[observed]) == gap_after_start
    record = prefetch.outcome.gap
    assert record["fired"] is (start is not None)
    assert record["last_reason"] == ("already_used" if start is not None else "gap_below_threshold")
    if start is not None:
        assert start == _STARTS[2] + _ENGRAM_AT + 10, "10 s after the third server's drop, the first quiet stretch"


@pytest.mark.parametrize("observed", [0, 1, 2])
def test_falls_every_30_to_90_s_from_the_neighbours_do_not_keep_the_gap_from_being_read(
    tmp_path, machine, observed
) -> None:
    """The same three servers while the other servers' reclaim and partial drops take 4-10 % of the cached checkpoint
    every 30-90 s and read it back within 15 s. The gap rule looks every second between passes until the server is
    ready, and any 10 s without a fall will do: each server reads its gap 10 s after the fall that opened it. For the
    later two that is a neighbour's fall before their own engram drop, so their gap is spent before the level refill."""
    falls = _cycled_falls(60, 1800)
    replay = _three_servers(observed, falls=falls)
    prefetch = replay.run(machine, tmp_path, _STARTS[observed])

    start = _gap_start(replay)
    assert start is not None, "not starved"
    assert 10 <= start - max(second for second in falls + [_STARTS[2] + _ENGRAM_AT] if second < start) <= 11
    reasons = [reason for reason, _ in replay.passes]
    assert reasons == [["first", "collapse", "gap"], ["first", "gap", "level"], ["first", "gap", "level"]][observed]
    record = prefetch.outcome.gap
    assert record["fired"] is True and record["last_reason"] == "already_used"
    assert record["counts"]["cache_falling"] > 0, "the looks within 10 s of a fall say so"


def test_falls_every_9_s_hold_the_gap_back_until_they_stop(tmp_path, machine) -> None:
    """What would starve the gap rule: a fall at least every ``_GAP_STEADY_SEC``. After the second server's level refill
    and the others' refills, their reclaim takes 1 % of the cached checkpoint every 9 s and nobody reads it back: the
    gap passes 16 GiB, but every look says ``cache_falling`` until the falls stop; the first look 10 s after the last
    reads it. The third server, at its limit after its refill, says ``headroom_low`` instead, and its loader reads
    the gap back before the server is ready."""
    falls = list(range(1100, 1300, 9))
    replay = _three_servers(1, falls=falls, fall_share=[0.01], read_back=False)
    prefetch = replay.run(machine, tmp_path, _STARTS[1])

    assert [reason for reason, _ in replay.passes] == ["first", "level", "gap"]
    assert 10 <= _gap_start(replay) - falls[-1] <= 11
    assert prefetch.outcome.gap["counts"]["cache_falling"] >= 100, "held back for the last 100 s or more of the falls"
    assert prefetch.outcome.pass_log[2]["gap_bytes"] >= 16 * GIB

    (tmp_path / "third").mkdir()
    replay = _three_servers(2, falls=falls, fall_share=[0.01], read_back=False)
    prefetch = replay.run(machine, tmp_path / "third", _STARTS[2])
    assert [reason for reason, _ in replay.passes] == ["first", "level"]
    record = prefetch.outcome.gap
    assert record["fired"] is False and record["counts"]["headroom_low"] > 0, "a gap, held back by the headroom"
    assert record["headroom_bytes"] < 16 * GIB


#: A checkpoint of 48 files of 6 GiB, which one 448 GiB cgroup holds whole.
_LOOP_FILES = {f"model-{n:05d}-of-00048.safetensors": 6 * GIB for n in range(1, 49)}
#: When the observed server's loader starts its ``POSIX_FADV_DONTNEED`` loop, after its first pass has ended.
_LOOP_AT = 300


#: The same for two co-located servers, whose first passes read at half the rate.
_PAIR_LOOP_AT = 500


def _dontneed_loop(events, host: SharedHost, start: int, seconds: int = 45, share: float = 1.0) -> int:
    """A loader's ``POSIX_FADV_DONTNEED`` loop over the files in its order, from ``start`` over ``seconds`` (measured:
    SGLang's engram host table, tens of seconds for 48 files), dropping ``share`` of each file's cached blocks; the
    second its last file is dropped."""
    names = list(host.sizes)
    for n, name in enumerate(names):
        drop = lambda host, name=name: host.drop_file(name, share)  # noqa: E731
        _every(events, [start + round(n * seconds / len(names))], drop)
    return start + round((len(names) - 1) * seconds / len(names))


def _found_at(replay: Replay, prefetch: WeightPrefetch, n: int = 1) -> float:
    """The simulated second the drop pass ``n`` was read for was found: its start less the wait before it."""
    return replay.passes[n][1] - prefetch.outcome.pass_log[n]["settle_sec"]


def test_the_refill_starts_after_a_drop_loop_found_at_its_start_has_ended(tmp_path, machine) -> None:
    """The measured hosted root cause: the loader drops the checkpoint one file after the other for ~45 s, and the level
    rule finds the drop half way through, 20 s and more before the loop ends. A refill started then queues only what is
    uncached at its start, so the rest of the loop drops the files it skipped (with no wait, the level pass ends with
    ~23 files missing). The refill waits until the cache has not fallen for 10 s: it starts 10 s after the loop's last
    file and ends with the whole checkpoint cached, so the gap rule has nothing left to read."""
    host = SharedHost(dict(_LOOP_FILES))
    events: dict[int, list[Callable[[SharedHost], None]]] = {}
    loop_end = _dontneed_loop(events, host, _LOOP_AT)
    replay = Replay(host, events, ready_at=900)
    prefetch = replay.run(machine, tmp_path, 0)

    assert [reason for reason, _ in replay.passes] == ["first", "level"]
    entry = prefetch.outcome.pass_log[1]
    assert entry["settle_capped"] is False
    assert loop_end - _found_at(replay, prefetch) >= 20, "found while more than 20 s of the loop was still to run"
    assert replay.passes[1][1] == loop_end + 10, "the refill starts 10 s after the loop's last file"
    assert replay.missing_after[1] == 0, "the whole checkpoint cached at the end of the refill"

    (tmp_path / "no-wait").mkdir()
    host = SharedHost(dict(_LOOP_FILES))
    events = {}
    _dontneed_loop(events, host, _LOOP_AT)
    replay = Replay(host, events, ready_at=900, settle_max_sec=0.0)
    replay.run(machine, tmp_path / "no-wait", 0)
    assert replay.passes[1][0] == "level" and replay.passes[1][1] < loop_end - 15, "without the wait: at once"
    assert replay.missing_after[1] > 100 * GIB, "the rest of the loop drops what the refill skipped"


def test_two_co_located_servers_overlapping_their_drop_loops_refill_after_both(tmp_path, machine) -> None:
    """Two servers on one host, the observed server reading at half the rate it reads alone (the two share the
    storage). The neighbour's drop loop takes the half of each file the observed server's loader has not mapped; the
    observed server's own loop starts 20 s later and takes the rest. Together they take the cache below half ~30 s
    before the own loop ends; the refill waits through both loops and starts 10 s after the own loop's last file, and
    ends with the checkpoint cached. Started at once, it would have queued only what was uncached then, and the two
    loops would have dropped the rest after it began."""

    def loops(events, host: SharedHost) -> int:
        _dontneed_loop(events, host, _PAIR_LOOP_AT, share=0.5)
        return _dontneed_loop(events, host, _PAIR_LOOP_AT + 20)

    host = SharedHost(dict(_LOOP_FILES))
    events: dict[int, list[Callable[[SharedHost], None]]] = {}
    own_end = loops(events, host)
    replay = Replay(host, events, ready_at=1500, rate=0.7 * GIB)
    prefetch = replay.run(machine, tmp_path, 0)

    assert [reason for reason, _ in replay.passes] == ["first", "level"]
    assert own_end - _found_at(replay, prefetch) >= 25, "found 25 s and more before the own loop ends"
    assert replay.passes[1][1] == own_end + 10
    assert prefetch.outcome.pass_log[1]["settle_capped"] is False
    assert replay.missing_after[1] == 0

    (tmp_path / "no-wait").mkdir()
    host = SharedHost(dict(_LOOP_FILES))
    events = {}
    loops(events, host)
    replay = Replay(host, events, ready_at=1500, rate=0.7 * GIB, settle_max_sec=0.0)
    replay.run(machine, tmp_path / "no-wait", 0)
    assert replay.missing_after[1] > 100 * GIB, "without the wait the loops drop what the refill skipped"


def test_a_neighbours_recurring_falls_start_the_refill_at_the_cap(tmp_path, machine) -> None:
    """After the drop loop, a neighbour reads the checkpoint back while its reclaim takes half the cache every 9 s, so
    the cache never stays 10 s without a fall: the refill does not wait for that forever but starts
    ``_SETTLE_MAX_SEC`` (120 s) after the drop was found, while the falls go on, and the pass log says it hit the cap."""
    host = SharedHost(dict(_LOOP_FILES))
    events: dict[int, list[Callable[[SharedHost], None]]] = {}
    _dontneed_loop(events, host, _LOOP_AT)
    _every(events, range(_LOOP_AT + 30, 900), lambda host: host.fill(int(1.4 * GIB)))
    falls = list(range(_LOOP_AT + 40, 800, 9))
    _every(events, falls, lambda host: host.fall(0.5))
    replay = Replay(host, events, ready_at=900)
    prefetch = replay.run(machine, tmp_path, 0)

    assert [reason for reason, _ in replay.passes][:2] == ["first", "level"]
    entry = prefetch.outcome.pass_log[1]
    assert entry["settle_capped"] is True and entry["settle_sec"] == 120.0
    assert replay.passes[1][1] < falls[-1], "started while the falls go on"


def test_an_unexpected_error_in_the_prefetch_is_in_its_outcome_and_raised(monkeypatch) -> None:
    prefetch = WeightPrefetch(Path("/nonexistent"))

    def broken() -> None:
        raise AttributeError("'list' object has no attribute 'get'")

    monkeypatch.setattr(prefetch, "_prefetch", broken)

    with pytest.raises(AttributeError):
        prefetch._run()
    assert prefetch.outcome.error == "AttributeError: 'list' object has no attribute 'get'"
    assert not prefetch.outcome.ended
