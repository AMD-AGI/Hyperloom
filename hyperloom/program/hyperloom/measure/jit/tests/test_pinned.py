# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The bytes of the shared compiled-code cache that other releases and other hosts read, stated as literals.

A key, a snapshot list, a stored group, a staged contribution and the prune's cursor are read by tests that run another
release of this code, on another host, against the same store: the same inputs must give the same bytes. Each value
here was computed once and is written out, so a change to how it is made fails here and not in a cache that silently
stops being shared."""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import re
from pathlib import Path

import pytest

from hyperloom.measure.jit.builds import BuildLog
from hyperloom.measure.jit.key import (
    BuildSurface,
    Machine,
    aiter_key,
    extended_key,
    flydsl_key,
    tree_identity,
    triton_key,
)
from hyperloom.measure.jit.locations import localised, portable
from hyperloom.measure.jit.prune import PRUNE_CURSOR, RETIRED_DIR, PruneLimits, prune
from hyperloom.measure.jit.session import GivenModules, JitCacheSession, KindPlan
from hyperloom.measure.jit.store import DirJitStore, Snapshot, StoredFile
from hyperloom.measure.jit_kinds import AITER_CPP, AITER_JIT, FLYDSL, TRITON

MACHINE = Machine("sha256:" + "1" * 64, "gfx950", "MI355X", "SPX/NPS1")
BARE = Machine("sha256:" + "2" * 64, "gfx942", "MI300X", None)
TREE = tree_identity([], [])
PATCHED = tree_identity(
    [("jit/core.py", "upsert", "sha256:" + "a" * 64, "0644"), ("aiter.meta", "csrc/k.cu", "delete", "", "")],
    [("sglang", "srt/a.py", "sha256:" + "b" * 64)],
)
SURFACE = BuildSurface(
    {"AITER_CONFIG_GEMM_A8W8": "sha256:aa:sha256:bb", "AITER_CONFIG_BATCHED": "unreadable:/t.csv"},
    {"ENABLE_CK": "1", "PYTHONPATH": "/opt/site", "GPU_ARCHS": "gfx942;gfx950"},
)
SERVERS = [
    {"SGLANG_AMD_MONO_K31_WIDE": "1", "FLYDSL_COMPILE_OPT_LEVEL": "3", "HOME": "/root", "ARCH": "gfx950"},
    {"SGLANG_AMD_MONO_K31_WIDE": "0", "MXFP4_G2_BHOIST": "1", "FLYDSL_RUNTIME_CACHE_DIR": "/x", "TP": "8"},
]
UNCOVERED = [
    ("sglang", "srt/a.py", "sha256:" + "1" * 64),
    ("vllm", "x.py", ""),
    ("sglang", "srt/a.py", "sha256:" + "1" * 64),
]
KEY = "a" * 64
HASH_DIR = "0123456789abcdef0123456789abcdef"
GROUP = f"{HASH_DIR}/__grp__kernel.json"
NO_BUILDS = BuildLog({}, frozenset())


def test_the_identity_of_a_source_tree_is_these_bytes() -> None:
    assert TREE == "40b1a9234ac883f182ff4fd062a0f619ff02c94d8a5caeefe58f7a0fe9015df4"
    assert PATCHED == "0660bbd14ddaed47dbe58bb9677d3962b9b09b723795251febffbaf4ca16dfa9"


def test_the_key_of_each_kind_is_these_bytes() -> None:
    assert triton_key(MACHINE) == "29ba5261a9aabe13a9c9e70663ed58af0aa8d4f5a9c57a69e02e6d97d2a0b767"
    assert triton_key(BARE) == "2818e51ba2402b6f8d2bd552ee54a8051125473a854597a81e9faf42a7fc0f5e"
    assert (
        aiter_key(MACHINE, TREE, BuildSurface()) == "954ad745e0f3e9443933a6efa5e81dd3d73c7f8cf6f9ae6b2ebe4ab812831640"
    )
    assert aiter_key(MACHINE, PATCHED, SURFACE) == "29238ae7d24a89c4798d2a02059fc84726608aa6a94801cefe27704f0609dd50"
    assert aiter_key(BARE, TREE, SURFACE) == "ebd639f32043bc4b6cda465605ade23b2f6deb1b6642522b225bab4ac23ffb9f"
    assert flydsl_key(MACHINE, TREE, [{}]) == "5f254c3c9b77cadaac484b6afd69919655c05a93f205ae19221c7a6108acb088"
    assert flydsl_key(MACHINE, PATCHED, SERVERS) == "0c5d97e8a7d5be041b02392f53f2e220cbb1c6a7022d4d0308f3e3dc07dd6789"
    assert flydsl_key(BARE, TREE, SERVERS[:1]) == "c7f396058a45348ef7e08bd3c0349a850d44cb0be6d06ef8b1039c5f4c43fcda"


def test_the_key_of_a_patch_trees_own_snapshots_is_these_bytes() -> None:
    assert extended_key(KEY, UNCOVERED) == "9e1ddf75ef982544a4ed9987f21519a0b0304aba71a3b16b58276fdc2695e64e"
    assert (
        extended_key(triton_key(MACHINE), [("aiter", "ops/mha.py", "")])
        == "ef7ac2ce0c83ef7babcebb73f5307505910b521e271e0eabeb1f4cb8db7a4438"
    )


def test_a_snapshot_list_is_these_bytes_and_its_name_their_hash() -> None:
    extending = Snapshot(
        "triton",
        "b" * 64,
        "c" * 64,
        {
            f"{HASH_DIR[:16]}/kernel.hsaco": StoredFile("d" * 64, 7),
            f"{HASH_DIR[:16]}/__grp__kernel.json": StoredFile("e" * 64, 0),
        },
    )
    first = Snapshot("aiter_jit", KEY, None, {"module_a.so": StoredFile(hashlib.sha256(b"a").hexdigest(), 1)})

    assert extending.to_bytes() == (
        b'{"files":{"0123456789abcdef/__grp__kernel.json":{"sha256":"' + b"e" * 64 + b'","size":0},'
        b'"0123456789abcdef/kernel.hsaco":{"sha256":"' + b"d" * 64 + b'","size":7}},'
        b'"key":"' + b"b" * 64 + b'","kind":"triton","parent":"' + b"c" * 64 + b'",'
        b'"schema":"hyperloom.jit-cache-snapshot/v1"}'
    )
    assert extending.sha256() == "6bfed28814b70185130f4513a0b93c5298d78592c03f0cd32d7555a8a09dfc80"
    assert first.to_bytes() == (
        b'{"files":{"module_a.so":{"sha256":"ca978112ca1bbdcafac231b39a23dc4da786eff8147c4e72b9807785afee48bb",'
        b'"size":1}},"key":"' + b"a" * 64 + b'","kind":"aiter_jit","parent":null,'
        b'"schema":"hyperloom.jit-cache-snapshot/v1"}'
    )
    assert first.sha256() == "52c7ecf758aad1a12d457bc88c5b21982cad07812a7505c7f8b79a73b8280b8b"
    assert Snapshot.parse(extending.to_bytes()) == extending and Snapshot.parse(first.to_bytes()) == first


def test_a_group_is_stored_and_given_back_as_these_bytes() -> None:
    root = Path("/work/sandbox/triton")
    written = {name: f"{root}/{HASH_DIR}/{name}" for name in ("kernel.json", "kernel.hsaco")}

    stored = portable(json.dumps({"child_paths": written}).encode(), root, TRITON, GROUP)

    assert stored == (
        b'{"child_paths":{"kernel.hsaco":"0123456789abcdef0123456789abcdef/kernel.hsaco",'
        b'"kernel.json":"0123456789abcdef0123456789abcdef/kernel.json"}}'
    )
    assert localised(stored, Path("/other/place"), TRITON, GROUP) == (
        b'{"child_paths": {"kernel.hsaco": "/other/place/0123456789abcdef0123456789abcdef/kernel.hsaco", '
        b'"kernel.json": "/other/place/0123456789abcdef0123456789abcdef/kernel.json"}}'
    )
    names = json.dumps({"child_paths": ["kernel.json", "kernel.hsaco"]}).encode()
    assert portable(names, root, TRITON, GROUP) == b'{"child_paths":["kernel.hsaco","kernel.json"]}'


def _session(tmp_path: Path, name: str, plans: list[KindPlan], **kwargs) -> JitCacheSession:
    return JitCacheSession(
        DirJitStore(tmp_path / "store"),
        plans,
        private_root=tmp_path / name / "private",
        staging=tmp_path / name / "out",
        **kwargs,
    )


def _compile(session: JitCacheSession, variable: str, relative: str, data: bytes) -> None:
    path = Path(session.environment()[variable]) / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def test_a_staged_contribution_is_the_list_of_the_whole_snapshot_and_a_blob_named_by_its_hash(tmp_path) -> None:
    first = _session(tmp_path, "one", [KindPlan(AITER_JIT, KEY), KindPlan(AITER_CPP, KEY)])
    first.seed()
    _compile(first, "AITER_JIT_DIR", "module_a.so", b"a")
    _compile(first, "AITER_ROOT_DIR", "build/pa_x/lib.so", b"lib")
    first.collect()
    staged = tmp_path / "one" / "out"
    library = Snapshot("aiter_cpp", KEY, None, {"pa_x/lib.so": StoredFile(hashlib.sha256(b"lib").hexdigest(), 3)})

    assert sorted(path.relative_to(staged).as_posix() for path in staged.rglob("*") if path.is_file()) == [
        "aiter_cpp/blobs/" + hashlib.sha256(b"lib").hexdigest(),
        "aiter_cpp/manifest.json",
        "aiter_jit/blobs/" + hashlib.sha256(b"a").hexdigest(),
        "aiter_jit/manifest.json",
    ]
    assert (staged / "aiter_jit" / "manifest.json").read_bytes() == (
        b'{"files":{"module_a.so":{"sha256":"ca978112ca1bbdcafac231b39a23dc4da786eff8147c4e72b9807785afee48bb",'
        b'"size":1}},"key":"' + b"a" * 64 + b'","kind":"aiter_jit","parent":null,'
        b'"schema":"hyperloom.jit-cache-snapshot/v1"}'
    )
    assert first.report(NO_BUILDS).document() == {
        "kinds": [
            {
                "kind": "aiter_jit",
                "key": KEY,
                "state": "miss",
                "seed_files": 0,
                "seed_bytes": 0,
                "seed_snapshot": None,
                "contribution": {
                    "sha256": "52c7ecf758aad1a12d457bc88c5b21982cad07812a7505c7f8b79a73b8280b8b",
                    "files": 1,
                    "bytes": 1,
                },
            },
            {
                "kind": "aiter_cpp",
                "key": KEY,
                "state": "miss",
                "seed_files": 0,
                "seed_bytes": 0,
                "seed_snapshot": None,
                "contribution": {"sha256": library.sha256(), "files": 1, "bytes": 3},
            },
        ],
        "builds_seen": 0,
        "jit_compile_sec": 0.0,
    }


def test_a_test_with_a_key_of_its_own_stages_under_it_and_names_the_snapshot_and_key_it_read(tmp_path) -> None:
    store = DirJitStore(tmp_path / "store")
    own = extended_key(KEY, UNCOVERED)
    first = _session(tmp_path, "one", [KindPlan(AITER_JIT, KEY)])
    first.seed()
    _compile(first, "AITER_JIT_DIR", "module_a.so", b"a")
    first.collect()
    store.publish(tmp_path / "one" / "out" / "aiter_jit", first.report(NO_BUILDS).kinds[0].contribution.sha256)

    second = _session(tmp_path, "two", [KindPlan(AITER_JIT, KEY, extended=own)])
    second.seed()
    _compile(second, "AITER_JIT_DIR", "module_b.so", b"b")
    second.collect()

    staged = json.loads((tmp_path / "two" / "out" / "aiter_jit" / "manifest.json").read_text())
    assert (staged["key"], staged["parent"]) == (
        own,
        "52c7ecf758aad1a12d457bc88c5b21982cad07812a7505c7f8b79a73b8280b8b",
    )
    assert sorted(staged["files"]) == ["module_a.so", "module_b.so"]
    (kind,) = second.report(NO_BUILDS).kinds
    assert (kind.key, kind.state, kind.seed_files, kind.seed_bytes) == (KEY, "hit", 1, 1), "the key it was given from"
    assert second.report(NO_BUILDS).notes == (
        "jit cache: aiter_jit add to keys of this patch tree's own: the test carries patched code that their shared "
        "keys do not cover",
    )


def test_the_notes_of_a_session_are_these_words_in_this_order(tmp_path) -> None:
    touched = frozenset({"module_d", "module_b", "module_a", "module_c", "module_e"})
    given = GivenModules(frozenset({"module_a", "module_b", "module_c", "module_e"}), lambda directory: None)
    plans = [
        KindPlan(
            TRITON, "b" * 64, read_only="the test carries patched code that the key of Triton's cache does not cover"
        ),
        KindPlan(FLYDSL, "c" * 64, extended="d" * 64),
        KindPlan(AITER_JIT, KEY, touched=touched, given=given, extended="e" * 64),
    ]

    session = _session(tmp_path, "t", plans, disabled={"aiter_cpp": "the sheet sets AITER_ROOT_DIR itself"})
    session.seed()

    assert session.report(NO_BUILDS).notes == (
        "jit cache: triton is read only in this test: the test carries patched code that the key of Triton's cache "
        "does not cover",
        "jit cache: aiter_jit: the modules of their CPU build could not be laid (FileNotFoundError); the server builds "
        "them",
        "jit cache: aiter_cpp is not used: the sheet sets AITER_ROOT_DIR itself",
        "jit cache: aiter_jit: the patch, the tuned tables or the build variables touch 5 aiter modules, built when "
        "first called (module_a, module_b, module_c, and 2 more)",
        "jit cache: flydsl, aiter_jit add to keys of this patch tree's own: the test carries patched code that their "
        "shared keys do not cover",
    )
    assert session.touched == touched and session.built_by_server == {"module_d"}


def test_modules_a_cpu_build_gives_are_laid_and_said_and_one_the_cache_gave_is_kept(tmp_path) -> None:
    store = DirJitStore(tmp_path / "store")
    first = _session(tmp_path, "one", [KindPlan(AITER_JIT, KEY)])
    first.seed()
    _compile(first, "AITER_JIT_DIR", "module_a.so", b"from the cache")
    first.collect()
    store.publish(tmp_path / "one" / "out" / "aiter_jit", first.report(NO_BUILDS).kinds[0].contribution.sha256)
    names = frozenset({"module_a", "module_b", "module_c", "module_d"})

    def lay(directory: Path) -> None:
        directory.mkdir(parents=True)
        for name in names:
            (directory / f"{name}.so").write_bytes(b"from the CPU build")

    second = _session(tmp_path, "two", [KindPlan(AITER_JIT, KEY, touched=names, given=GivenModules(names, lay))])
    second.seed()

    directory = Path(second.environment()["AITER_JIT_DIR"])
    assert {path.name: path.read_bytes() for path in directory.iterdir()} == {
        "module_a.so": b"from the cache",
        "module_b.so": b"from the CPU build",
        "module_c.so": b"from the CPU build",
        "module_d.so": b"from the CPU build",
    }
    assert second.report(NO_BUILDS).notes[-1] == (
        "jit cache: aiter_jit: 4 touched aiter modules come from their CPU build (module_a, module_b, module_c, and 1 "
        "more)"
    )
    assert all(second.gave(name) for name in names) and second.stale_modules(NO_BUILDS) == []
    assert [path.name for path in (tmp_path / "two" / "private").iterdir()] == ["aiter_jit"], (
        "no landing directory left"
    )


def test_more_stored_snapshots_that_fail_than_a_note_lists_are_counted(tmp_path) -> None:
    directory = tmp_path / "store" / "snapshots" / "aiter_jit" / KEY
    directory.mkdir(parents=True)
    for number in range(5):
        (directory / f"{number:064x}.json").write_bytes(b"{}")

    session = _session(tmp_path, "t", [KindPlan(AITER_JIT, KEY)])
    session.seed()

    report = session.report(NO_BUILDS)
    assert report.kinds[0].state == "verify_failed"
    assert report.notes == (
        f"jit cache: aiter_jit snapshot {'0' * 12}: the list does not hash to its name; ignored",
        f"jit cache: aiter_jit snapshot {'0' * 12}: the list does not hash to its name; ignored",
        f"jit cache: aiter_jit snapshot {'0' * 12}: the list does not hash to its name; ignored",
        "jit cache: aiter_jit: 2 more snapshots were ignored",
    )


def test_a_contribution_that_cannot_be_staged_is_a_note_and_leaves_nothing_staged(tmp_path) -> None:
    session = _session(tmp_path, "t", [KindPlan(AITER_JIT, KEY)])
    session.seed()
    _compile(session, "AITER_JIT_DIR", "module_a.so", b"a")
    (tmp_path / "t" / "out").write_bytes(b"a file where the staging directory goes")

    session.collect()

    report = session.report(NO_BUILDS)
    assert report.kinds[0].contribution is None
    (note,) = report.notes
    assert note.startswith("jit cache: aiter_jit was not contributed (NotADirectoryError: [Errno 20] Not a directory: ")


def test_a_stopped_prune_leaves_where_it_stopped_in_these_bytes_and_a_retired_key_this_name(
    tmp_path, monkeypatch
) -> None:
    clock = itertools.count()
    monkeypatch.setattr("hyperloom.measure.jit.prune._clock", lambda: float(next(clock)))
    store = DirJitStore(tmp_path / "store")
    now = 1_800_000_000.0
    for number in range(3):
        staging = tmp_path / f"staging{number}"
        (staging / "blobs").mkdir(parents=True)
        data = b"module %d" % number
        sha = hashlib.sha256(data).hexdigest()
        (staging / "blobs" / sha).write_bytes(data)
        snapshot = Snapshot("aiter_jit", str(number + 1) * 64, None, {"module_a.so": StoredFile(sha, len(data))})
        (staging / "manifest.json").write_bytes(snapshot.to_bytes())
        store.publish(staging, snapshot.sha256())
        os.utime(store.root / "snapshots" / "aiter_jit" / snapshot.key, (now - 20 * 86400, now - 20 * 86400))

    done = prune(
        store, PruneLimits(max_idle_sec=14 * 86400, max_bytes=10**9, grace_sec=2 * 86400, budget_sec=2), now=now
    )

    assert (done.stopped_at, done.retired) == ("reading the live keys", 2)
    assert (store.root / PRUNE_CURSOR).read_bytes() == b'{"key": "aiter_jit/' + b"2" * 64 + b'"}'
    assert PRUNE_CURSOR == "prune-cursor.json" and RETIRED_DIR == "retired"
    retired = sorted(path.name for path in (store.root / RETIRED_DIR).iterdir())
    assert [re.sub(r"[0-9a-f]{12}$", "<nonce>", name) for name in retired] == [
        f"1800000000-aiter_jit-{'1' * 64}-<nonce>",
        f"1800000000-aiter_jit-{'2' * 64}-<nonce>",
    ]


@pytest.mark.parametrize("kind", [AITER_JIT, AITER_CPP, TRITON, FLYDSL])
def test_a_kind_is_named_and_pointed_at_by_these_words(kind) -> None:
    named = {
        "aiter_jit": ("AITER_JIT_DIR", ""),
        "aiter_cpp": ("AITER_ROOT_DIR", "build"),
        "triton": ("TRITON_CACHE_DIR", ""),
        "flydsl": ("FLYDSL_RUNTIME_CACHE_DIR", ""),
    }
    assert (kind.env_var, kind.content) == named[kind.name]
