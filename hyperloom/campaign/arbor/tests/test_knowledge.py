# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Knowledge search (arbor/knowledge/): the registry, the markdown adapter, the cache and its pins, the
index, ``find`` and ``get`` with their caps, and the budget and log per iteration. Git is real (a local repository
stands for a remote); the sources are small trees of pages written here."""

from __future__ import annotations

import hashlib
import http.server
import json
import os
import subprocess
import threading
from pathlib import Path

import pytest

from arbor.knowledge import __main__ as cli
from arbor.knowledge import cache, registry, search
from arbor.knowledge.adapters import markdown

ROOT = Path(__file__).resolve().parents[2]

LDS = """---
title: CDNA4 memory
tags: [lds, gfx950]
---
# CDNA4 memory

## LDS

Each CU has 160 KiB of LDS with 64 banks on gfx950. Direct global to LDS loads move up to 128 bits per lane, against
32 bits per lane on gfx942, which changes how a kernel stages its tiles and how much it can double-buffer at once.

```python
# not a heading: a comment in code
x = 1
```

## HBM

HBM3E reaches about 5.6 TB/s in practice, against the 8 TB/s of the data sheet; use the measured figure for a floor,
and the Infinity Cache's rate only when the working set fits in its 256 MiB, which a decode step's weights do not.
"""

MOE = """# Fused MoE in AITER

## Tile selection

AITER picks the fused MoE tile from its tuned CSV, keyed by tokens, experts and the hidden size; a miss falls back to
the heuristic tile.
"""


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv(cache.ENV, str(tmp_path / "cache"))
    for k in (
        "ARBOR_KNOWLEDGE_SESSION",
        "ARBOR_KNOWLEDGE_ITERATION",
        "ARBOR_KNOWLEDGE_CONFIG",
        "ARBOR_KNOWLEDGE_REGISTRY",
    ):
        monkeypatch.delenv(k, raising=False)


def _tree(root: Path, pages: dict) -> Path:
    for rel, text in pages.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    return root


def _registry(tmp_path: Path, entries: list[dict]) -> Path:
    p = tmp_path / "sources.json"
    p.write_text(json.dumps({"sources": entries}))
    return p


def _dir_entry(sid: str, path: Path, trust="curated", **kw) -> dict:
    return {
        "id": sid,
        "kind": "dir",
        "path": str(path),
        "adapter": "markdown",
        "policy": "copy",
        "licence": "MIT",
        "distribution": "public",
        "trust": trust,
        **kw,
    }


# ── the registry ──────────────────────────────────────────────────────────────


def test_the_shipped_registry_loads_clean() -> None:
    sources, problems = registry.load()
    assert problems == []
    assert {"arbor-notes", "kernels-reference", "hardware-reference", "kernelforge"} <= {s.id for s in sources}
    own, kernelforge = (
        [raw["id"] for raw in json.loads(f.read_text())["sources"]] for f in (registry.REGISTRY, registry.KERNELFORGE)
    )
    assert own == ["arbor-notes"], "the shipped file alone is the engine's own notes"
    assert kernelforge == ["kernels-reference", "hardware-reference", "kernelforge"], (
        "the sources whose pages are KernelForge's are in a file of their own, which leaves with those pages"
    )
    assert [s.id for s in sources][:4] == own + kernelforge, "and are loaded after the engine's own, in order"
    private = (
        {raw["id"] for raw in json.loads(registry.PRIVATE.read_text())["sources"]}
        if registry.PRIVATE.is_file()
        else set()
    )
    assert {s.id for s in sources if s.opt_in} <= private, (
        "an opt-in source is a private one: a campaign gets it only when its config names it"
    )
    assert private <= {s.id for s in sources}, "the private file's sources are loaded with the registry's own"
    assert all(registry.VAR_RE.fullmatch(s.url) for s in sources if s.opt_in), (
        "a private repository's address is not in this tree: the host that syncs it sets the variable"
    )


def test_a_tree_without_the_kernelforge_pages_file_has_the_engine_s_notes_alone(tmp_path, monkeypatch) -> None:
    """A copy of Arbor that leaves ``knowledge/kernelforge/`` out leaves the file of its sources out too: the
    registry then loads clean with the engine's own notes, and nothing names a folder the copy lacks."""
    monkeypatch.setattr(registry, "KERNELFORGE", tmp_path / "missing.json")
    monkeypatch.setattr(registry, "PRIVATE", tmp_path / "missing-too.json")
    sources, problems = registry.load()
    assert problems == [] and [s.id for s in sources] == ["arbor-notes"]
    assert all(cache.pages_root(s).is_dir() for s in sources if s.kind == "dir")


def test_the_shipped_registry_adds_the_private_sources_when_their_file_is_there(tmp_path, monkeypatch) -> None:
    private = _registry(tmp_path, [_dir_entry("secret", tmp_path, opt_in=True)])
    monkeypatch.setattr(registry, "PRIVATE", tmp_path / "missing.json")
    public, problems = registry.load()
    assert problems == [] and "secret" not in {s.id for s in public} and not any(s.opt_in for s in public), (
        "a tree without the private file has the public sources alone"
    )
    monkeypatch.setattr(registry, "PRIVATE", private)
    assert [s.id for s in registry.load()[0]] == [s.id for s in public] + ["secret"]
    assert [s.id for s in registry.load(private)[0]] == ["secret"], "a registry named by its path is read alone"


@pytest.mark.parametrize(
    "change,said",
    [
        ({"id": "Kernel Wiki"}, "is not lower-case words"),
        ({"kind": "http"}, "kind 'http' is not one of"),
        ({"kind": "git", "url": "u", "commit": "abc"}, "pinned by its full commit"),
        ({"trust": "high"}, "trust 'high' is not one of"),
        ({"licence": ""}, "no licence"),
        ({"adapter": "pdf"}, "adapter 'pdf' is not one of"),
        ({"mirror": "x"}, "unknown keys mirror"),
    ],
)
def test_an_entry_is_refused_for_what_is_wrong(change: dict, said: str) -> None:
    _, why = registry.entry({**_dir_entry("notes", Path("/x")), **change})
    assert any(said in w for w in why), why


def test_a_campaign_gets_the_sources_for_its_target_and_its_config_narrows_them() -> None:
    amd = registry.entry(_dir_entry("amd", Path("/a"), targets=["gfx950"]))[0]
    nv = registry.entry(_dir_entry("nv", Path("/n"), trust="technique-only", targets=["sm100"]))[0]
    other = registry.entry(_dir_entry("other", Path("/o"), targets=["sm100"]))[0]
    every = [amd, nv, other]
    assert [s.id for s in registry.select(every, {"knowledge": {"target": "gfx950"}})] == ["amd", "nv"], (
        "a technique-only source's techniques transfer; another target's numbers do not"
    )
    assert [s.id for s in registry.select(every, {"knowledge": {"sources": ["other"]}})] == ["other"]
    assert [s.id for s in registry.select(every, {"knowledge": {"exclude": ["nv"]}})] == ["amd", "other"]


# ── the markdown adapter ──────────────────────────────────────────────────────


def test_pages_are_chunked_by_their_headings_with_their_lines() -> None:
    page = markdown.Page("hw/cdna4.md", "", LDS, *markdown.frontmatter(LDS))
    meta, body = markdown.frontmatter(LDS)
    assert meta["tags"] == ["lds", "gfx950"] and body == 5
    parts = markdown.chunks(page)
    assert [c.heading for c in parts] == ["CDNA4 memory › LDS", "CDNA4 memory › HBM"], (
        "the bare title joins the section after it"
    )
    lds = parts[0]
    lines = LDS.splitlines()
    assert lines[lds.start - 1] == "# CDNA4 memory" and "not a heading" in lds.text, "a heading inside code is code"
    assert lines[lds.end] == "## HBM", "the section ends where the next begins"


def test_a_section_with_little_body_joins_the_one_before_it() -> None:
    text = (
        "# PR 1\n\n## Description\n\n"
        + "Adds gfx950 to the custom paged attention kernels. " * 6
        + "\n\n## Changed files\n\n- `csrc/rocm/attention.cu`\n- `vllm/platforms/rocm.py`\n"
    )
    parts = markdown.chunks(markdown.Page("prs/1.md", "PR 1", text))
    assert len(parts) == 1 and "csrc/rocm/attention.cu" in parts[0].text, "a file list is not a chunk of its own"
    assert parts[0].heading == "PR 1 › Description", "a bare title takes the heading of the section after it"


def test_a_long_section_is_split_on_lines(tmp_path) -> None:
    text = "# Big\n\n" + "\n".join(f"line {n} " + "x" * 90 for n in range(60)) + "\n"
    parts = markdown.chunks(markdown.Page("big.md", "Big", text))
    assert len(parts) > 2 and all(len(c.text) < markdown.CHUNK_CHARS + 200 for c in parts)
    assert parts[1].start == parts[0].end + 1


# ── sync, find, get ───────────────────────────────────────────────────────────


def _world(tmp_path: Path, stale: str = "") -> tuple[Path, list]:
    """Two dir sources, ``hw`` and ``aiter``, synced; ``stale``, when given, is ``hw``'s corrections file."""
    hw = _tree(tmp_path / "hw", {"cdna4/memory.md": LDS, "skip/old.md": "# Old\n\nLDS was 64 KiB.\n"})
    aiter = _tree(tmp_path / "aiter", {"ops/fused_moe.md": MOE})
    fixes = {}
    if stale:
        (tmp_path / "STALE.md").write_text(stale)
        fixes["stale"] = str(tmp_path / "STALE.md")
    reg = _registry(tmp_path, [_dir_entry("hw", hw, exclude=["skip"], **fixes), _dir_entry("aiter", aiter)])
    sources, problems = registry.load(reg)
    assert problems == []
    for s in sources:
        cache.sync(s)
    return reg, sources


def test_find_returns_cited_snippets_from_every_source_and_get_the_cited_lines(tmp_path, capsys) -> None:
    reg, _ = _world(tmp_path)

    assert cli.main(["--registry", str(reg), "find", "LDS per CU on gfx950"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("knowledge find:") and "[hw, curated] CDNA4 memory › LDS" in out
    assert "64 KiB" not in out, "an excluded page is not indexed"
    r = search.find(search.Context.from_env(registry_path=reg), "fused moe tile")
    assert r["hits"][0]["source"] == "aiter" and len(r["hits"][0]["snippet"]) <= search.SNIPPET_CHARS

    citation = next(
        h["cite"]
        for h in search.find(search.Context.from_env(registry_path=reg), "LDS banks")["hits"]
        if h["source"] == "hw"
    )
    assert cli.main(["--registry", str(reg), "get", citation]) == 0
    text = capsys.readouterr().out
    assert "160 KiB of LDS with 64 banks" in text and text.startswith(f"knowledge get: {citation}")


def test_find_stops_at_its_cap_and_says_what_was_not_searched(tmp_path) -> None:
    reg, sources = _world(tmp_path)
    big = _tree(tmp_path / "big", {f"p{n}.md": f"# Page {n}\n\nLDS LDS LDS {'y ' * 200}\n" for n in range(20)})
    reg2 = _registry(
        tmp_path,
        [*json.loads(reg.read_text())["sources"], _dir_entry("big", big), _dir_entry("unsynced", tmp_path / "hw")],
    )
    cache.sync(registry.load(reg2)[0][2])
    r = search.find(search.Context.from_env(registry_path=reg2), "LDS", k=8, cap=700)
    assert 1 <= len(r["hits"]) < 8 and r["chars"] <= 700
    assert r["not_synced"] == ["unsynced"]


def test_get_refuses_another_pin_a_path_outside_the_source_and_an_excluded_one(tmp_path) -> None:
    reg, sources = _world(tmp_path)
    ctx = search.Context.from_env(registry_path=reg)
    cite = search.find(ctx, "LDS banks")["hits"][0]["cite"]
    with pytest.raises(ValueError, match="is from pin 000000000000"):
        search.get(ctx, cite.replace(cite.split("@")[1][:12], "000000000000"))
    with pytest.raises(ValueError, match="is not a page of"):
        search.get(ctx, cite.split(":")[0] + ":../aiter/ops/fused_moe.md#L1-3")
    for odd in ("skip/old.md", "cdna4/../skip/old.md", "./skip/old.md", "skip//old.md"):  # under the source's exclude
        with pytest.raises(ValueError, match="is excluded from hw"):
            search.get(ctx, cite.split(":")[0] + f":{odd}#L1-3")
        assert search.resolve(cite.split(":")[0] + f":{odd}#L1-2", sources) == (False, f"{odd} is excluded from hw")
    assert search.get(ctx, cite.split(":")[0] + ":./cdna4/memory.md#L1-2")["cite"] == cite.split("#")[0] + "#L1-2", (
        "a path comes back as the index spells it"
    )
    far = registry.entry(
        {
            "id": "far",
            "kind": "git",
            "url": "file:///nowhere",
            "commit": "b" * 40,
            "paths": ["wiki"],
            "exclude": ["wiki/old"],
            "adapter": "markdown",
            "policy": "in-place",
            "licence": "MIT",
            "distribution": "internal",
            "trust": "curated",
        }
    )[0]
    assert search.resolve(f"far@{'b' * 12}:wiki/old/p.md#L1-2", [far]) == (
        False,
        "wiki/old/p.md is excluded from far",
    ), "an excluded path is refused before any copy is looked for: an unsynced host says the same"
    assert search.resolve(f"far@{'b' * 12}:wiki/p.md#L1-2", [far])[0] is True
    with pytest.raises(ValueError, match="is not a citation"):
        search.get(ctx, "hw:memory.md")


def test_get_cuts_a_long_span_and_says_how_to_read_on(tmp_path) -> None:
    long = _tree(tmp_path / "long", {"l.md": "# L\n\n" + "\n".join("z" * 100 for _ in range(100)) + "\n"})
    reg = _registry(tmp_path, [_dir_entry("long", long)])
    cache.sync(registry.load(reg)[0][0])
    ctx = search.Context.from_env(registry_path=reg)
    pin = cache.current(ctx.sources[0])["pin"]
    r = search.get(ctx, search.cite("long", pin, "l.md", 1, 102), cap=1000)
    assert r["chars"] <= 1000 and r["more"].startswith("cut at 1000 characters: read on with long@")


def test_a_dir_source_s_pin_follows_its_pages_and_check_says_when_it_moved(tmp_path) -> None:
    reg, sources = _world(tmp_path)
    hw = sources[0]
    first = cache.current(hw)["pin"]
    assert cache.check(hw) == []
    (tmp_path / "hw" / "cdna4" / "memory.md").write_text(LDS + "\n## L2\n\n4 MB per XCD.\n")
    assert cache.check(hw) == [f"hw: {tmp_path / 'hw'} changed since it was synced"]
    assert cache.sync(hw)["pin"] != first and cache.check(hw) == []


def test_a_file_source_is_pinned_by_its_sha256(tmp_path) -> None:
    f = tmp_path / "notes" / "one.md"
    _tree(tmp_path / "notes", {"one.md": MOE, "two.md": LDS})
    entry = {
        "id": "one",
        "kind": "file",
        "path": str(f),
        "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
        "adapter": "markdown",
        "policy": "copy",
        "licence": "MIT",
        "distribution": "public",
        "trust": "curated",
    }
    source = registry.entry(entry)[0]
    assert cache.sync(source)["pages"] == 1, "only that file"
    f.write_text(MOE + "changed\n")
    with pytest.raises(cache.SyncError, match="pinned"):
        cache.sync(source, force=True)


def _git(repo: Path, *args) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


def _upstream(tmp_path: Path, monkeypatch, pages: dict) -> tuple[Path, str]:
    """A git repository standing for a remote, ``pages`` committed in it: (its path, that commit)."""
    for k, v in (("NAME", "t"), ("EMAIL", "t@t")):
        monkeypatch.setenv(f"GIT_AUTHOR_{k}", v)
        monkeypatch.setenv(f"GIT_COMMITTER_{k}", v)
    repo = _tree(tmp_path / "upstream", pages)
    _git(repo, "init", "-q")
    _git(repo, "config", "uploadpack.allowFilter", "true")
    _git(repo, "config", "uploadpack.allowAnySHA1InWant", "true")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "one")
    return repo, _git(repo, "rev-parse", "HEAD")


def test_a_git_source_is_fetched_at_its_commit_and_only_its_paths(tmp_path, monkeypatch) -> None:
    for k, v in (("NAME", "t"), ("EMAIL", "t@t")):
        monkeypatch.setenv(f"GIT_AUTHOR_{k}", v)
        monkeypatch.setenv(f"GIT_COMMITTER_{k}", v)
    repo = _tree(tmp_path / "upstream", {"wiki/hw.md": LDS, "artifacts/big.md": "# Big\n\nLDS kernel dump\n"})
    _git(repo, "init", "-q")
    _git(repo, "config", "uploadpack.allowFilter", "true")
    _git(repo, "config", "uploadpack.allowAnySHA1InWant", "true")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "one")
    pinned = _git(repo, "rev-parse", "HEAD")
    (repo / "wiki" / "hw.md").write_text("# Later\n\nchanged after the pin\n")
    _git(repo, "commit", "-qam", "two")
    entry = {
        "id": "wiki",
        "kind": "git",
        "url": f"file://{repo}",
        "commit": pinned,
        "paths": ["wiki"],
        "adapter": "markdown",
        "policy": "in-place",
        "licence": "MIT",
        "distribution": "internal",
        "trust": "technique-only",
    }
    source = registry.entry(entry)[0]

    m = cache.sync(source)
    src = Path(m["dir"]) / "src"
    assert m["pin"] == pinned and m["pages"] == 1
    assert "160 KiB" in (src / "wiki" / "hw.md").read_text(), "the pinned commit, not the branch's tip"
    assert not (src / "artifacts").exists(), "only its paths"
    assert cache.check(registry.entry({**entry, "commit": _git(repo, "rev-parse", "HEAD")})[0])[0].startswith(
        "wiki: synced at"
    )


# ── the budget and the log ────────────────────────────────────────────────────


def test_in_a_campaign_each_call_is_logged_and_a_call_past_the_budget_is_refused(tmp_path, monkeypatch, capsys) -> None:
    reg, _ = _world(tmp_path)
    session = tmp_path / "session"
    config = tmp_path / "campaign.json"
    config.write_text(json.dumps({"knowledge": {"budget": {"find": 2}}}))
    monkeypatch.setenv("ARBOR_KNOWLEDGE_SESSION", str(session))
    monkeypatch.setenv("ARBOR_KNOWLEDGE_ITERATION", "4")
    monkeypatch.setenv("ARBOR_KNOWLEDGE_CONFIG", str(config))
    monkeypatch.delenv(search.ENV_CHAPTER, raising=False)  # what an earlier test's loop left in the environment

    for q in ("LDS", "HBM"):
        assert cli.main(["--registry", str(reg), "find", q]) == 0
    assert cli.main(["--registry", str(reg), "find", "MoE"]) == 3
    assert "this iteration's budget (2) is spent" in capsys.readouterr().err
    monkeypatch.setenv("ARBOR_KNOWLEDGE_ITERATION", "5")
    assert cli.main(["--registry", str(reg), "find", "MoE"]) == 0, "a new iteration, a new budget"

    log = [json.loads(line) for line in (session / "knowledge" / search.LOG).read_text().splitlines()]
    assert [(r["iteration"], r["verb"], r["query"], r.get("refused", False)) for r in log] == [
        (4, "find", "LDS", False),
        (4, "find", "HBM", False),
        (4, "find", "MoE", True),
        (5, "find", "MoE", False),
    ]
    assert log[0]["hits"] and log[0]["sources"][0].startswith("hw@")
    pins = json.loads((session / "knowledge" / "pins.json").read_text())["sources"]
    assert set(pins) == {"hw", "aiter"} and all(pins.values())


def test_a_call_says_where_it_was_made_and_each_chapter_has_a_budget_of_its_own(tmp_path, monkeypatch, capsys) -> None:
    """The dossier's chapters run as one iteration, each in a turn of its own: one budget for all of them was spent
    by the first that searched, and the log could not say which chapter a call was made from."""
    reg, _ = _world(tmp_path)
    session = tmp_path / "session"
    config = tmp_path / "campaign.json"
    config.write_text(json.dumps({"knowledge": {"budget": {"find": 1}}}))
    monkeypatch.setenv("ARBOR_KNOWLEDGE_SESSION", str(session))
    monkeypatch.setenv("ARBOR_KNOWLEDGE_ITERATION", "1")
    monkeypatch.setenv("ARBOR_KNOWLEDGE_CONFIG", str(config))
    monkeypatch.setenv(search.ENV_CHAPTER, "map.discover")
    monkeypatch.setenv(search.ENV_TURN, "run:dossier:discover")
    assert cli.main(["--registry", str(reg), "find", "LDS"]) == 0
    assert cli.main(["--registry", str(reg), "find", "HBM"]) == 3
    assert "this chapter's budget (map.discover: 1) is spent" in capsys.readouterr().err
    monkeypatch.setenv(search.ENV_CHAPTER, "map.measure")
    monkeypatch.setenv(search.ENV_TURN, "run:dossier:measure")
    assert cli.main(["--registry", str(reg), "find", "HBM"]) == 0, "another chapter of the same iteration"

    log = [json.loads(line) for line in (session / "knowledge" / search.LOG).read_text().splitlines()]
    assert [(r["chapter"], r["turn"], r.get("refused", False)) for r in log] == [
        ("map.discover", "run:dossier:discover", False),
        ("map.discover", "run:dossier:discover", True),
        ("map.measure", "run:dossier:measure", False),
    ]
    assert all(isinstance(r["seconds"], float) and r["seconds"] >= 0 for r in log if not r.get("refused"))
    # Without a chapter (a call by hand in a session, an earlier Arbor's line) the budget is the iteration's.
    monkeypatch.delenv(search.ENV_CHAPTER)
    assert cli.main(["--registry", str(reg), "find", "MoE"]) == 0
    assert cli.main(["--registry", str(reg), "find", "MoE"]) == 3
    assert "this iteration's budget (1) is spent" in capsys.readouterr().err


def test_a_call_that_failed_is_logged_with_why_and_counts_toward_no_budget(tmp_path, monkeypatch, capsys) -> None:
    from arbor.records import usage

    reg, _ = _world(tmp_path)
    session = tmp_path / "session"
    config = tmp_path / "campaign.json"
    config.write_text(json.dumps({"knowledge": {"budget": {"get": 1, "find": 1}}}))
    monkeypatch.setenv("ARBOR_KNOWLEDGE_SESSION", str(session))
    monkeypatch.setenv("ARBOR_KNOWLEDGE_ITERATION", "7")
    monkeypatch.setenv("ARBOR_KNOWLEDGE_CONFIG", str(config))
    monkeypatch.delenv(search.ENV_CHAPTER, raising=False)  # what an earlier test's loop left in the environment
    assert cli.main(["--registry", str(reg), "get", "not a citation"]) == 2
    assert cli.main(["--registry", str(reg), "find", "LDS", "--source", "nowhere"]) == 2
    capsys.readouterr()
    assert cli.main(["--registry", str(reg), "find", "LDS"]) == 0, "the failed find took nothing of the budget"
    log = [json.loads(line) for line in (session / "knowledge" / search.LOG).read_text().splitlines()]
    assert [(r["verb"], r.get("failed", False)) for r in log] == [("get", True), ("find", True), ("find", False)]
    assert "is not a citation" in log[0]["error"] and "nowhere is not one of this campaign's sources" in log[1]["error"]
    assert usage.knowledge(session, 7) == {"find": 1}, "a failed call is no use of the search on the row"


# ── corrections, KernelWiki, frontmatter, the deny rule ───────────────────────

STALE = """# Lines that are wrong

| File:line | The claim | The right value |
| --- | --- | --- |
| `cdna4/memory.md:9` | "160 KiB of LDS" | 999 KiB (a test's correction) |
| same file, `:19` | "about 5.6 TB/s" | 7 TB/s (a test's correction) |

| File:line | The claim | What the other page says |
| --- | --- | --- |
| `a/b.md:10`, `:20` | two lines | one fix |

- `cdna4/memory.md:10`: correct, no action.
"""


def test_corrections_are_read_from_the_tables_rows_and_their_same_file_rows(tmp_path) -> None:
    from arbor.knowledge import stale

    (tmp_path / "STALE.md").write_text(STALE)
    fixes = stale.parse(tmp_path / "STALE.md")
    assert fixes == {
        "cdna4/memory.md": [
            (9, '"160 KiB of LDS"', "999 KiB (a test's correction)"),
            (19, '"about 5.6 TB/s"', "7 TB/s (a test's correction)"),
        ],
        "a/b.md": [(10, "two lines", "one fix"), (20, "two lines", "one fix")],
    }, "a header, a separator and a list's line are not corrections"
    assert stale.parse(tmp_path / "missing.md") == {}


def test_a_corrections_file_that_is_not_there_leaves_the_source_with_none(tmp_path) -> None:
    """A tree cut for the public repository can leave the corrections file out (knowledge/kernelforge/kernels/STALE.md):
    the source still syncs and checks, with no caveat."""
    hw = _tree(tmp_path / "hw", {"cdna4/memory.md": LDS})
    reg = _registry(tmp_path, [_dir_entry("hw", hw, stale=str(tmp_path / "STALE.md"))])
    sources, problems = registry.load(reg)
    assert problems == []
    assert cache.corrections(sources[0]) == ({}, "")
    assert cache.sync(sources[0])["caveats"] == 0 and cache.check(sources[0]) == []


def test_a_correction_is_shown_with_the_hit_and_the_get_that_cover_its_line(tmp_path, capsys) -> None:
    reg, sources = _world(tmp_path, stale=STALE)
    ctx = search.Context.from_env(registry_path=reg)
    m = cache.current(sources[0])
    assert m["caveats"] == 2 and m["stale"] == hashlib.sha256(STALE.encode()).hexdigest()

    hit = next(h for h in search.find(ctx, "LDS banks")["hits"] if h["source"] == "hw")
    assert hit["correction"].startswith('line 9: "160 KiB of LDS" -> 999 KiB')
    assert cli.main(["--registry", str(reg), "find", "LDS banks"]) == 0
    assert "   CORRECTION: line 9:" in capsys.readouterr().out
    got = search.get(ctx, hit["cite"])
    assert any(x.startswith("line 9:") for x in got["corrections"])
    assert "\nCORRECTION: line 9:" in search.render_get(got)
    lines_10_12 = hit["cite"].rsplit("#", 1)[0] + "#L10-12"
    assert search.get(ctx, lines_10_12)["corrections"] == [], "a get that does not cover the line has none"
    assert "correction" not in next(h for h in search.find(ctx, "fused moe tile")["hits"] if h["source"] == "aiter")

    (tmp_path / "STALE.md").write_text(STALE.replace("999 KiB", "888 KiB"))
    assert cache.check(sources[0]) == [f"hw: its corrections ({tmp_path / 'STALE.md'}) changed since it was synced"]
    cache.sync(sources[0])
    assert cache.check(sources[0]) == []
    hit = next(h for h in search.find(ctx, "LDS banks")["hits"] if h["source"] == "hw")
    assert "888 KiB" in hit["correction"], "a changed corrections file reindexes, and the combined index follows"


def test_kernelwiki_weighs_its_pages_by_kind_and_searches_its_aliases(tmp_path) -> None:
    from arbor.knowledge.adapters import kernelwiki

    body = "Multicast loads cut the L2 traffic of a GEMM's operand tiles. " * 5
    root = _tree(
        tmp_path / "kw",
        {
            "wiki/techniques/multicast.md": f"---\ntitle: Multicast loads\ntags: [gemm]\n---\n# Multicast\n\n"
            f"The tensor memory accelerator issues them. {body}\n",
            "sources/blogs/multicast.md": f"# A blog\n\n{body}\n",
            "sources/prs/123.md": f"# PR 123\n\n{body}\n",
            "data/notes.md": "# Process notes\n\nMulticast.\n",
            "data/aliases.yaml": 'tma:\n  - "tensor memory accelerator"\n  - TMA\n  - cp.async.bulk\n',
        },
    )
    entry = _dir_entry(
        "kw", root, adapter="kernelwiki", trust="technique-only", paths=["wiki", "sources", "data/aliases.yaml"]
    )
    source = registry.load(_registry(tmp_path, [entry]))[0][0]
    weights = {p.path: p.weight for p in kernelwiki.pages(root, source)}
    assert weights == {
        "sources/blogs/multicast.md": 0.9,
        "sources/prs/123.md": 0.75,
        "wiki/techniques/multicast.md": 1.0,
    }, "data/'s own notes are not pages"
    assert kernelwiki.expand("TMA multicast in a kernel", root) == ["cp.async.bulk", "tensor memory accelerator"]
    assert kernelwiki.expand("atomics", root) == [] and kernelwiki.expand("TMA", None) == []

    cache.sync(source)
    hits = search.find(search.Context.from_env(registry_path=_registry(tmp_path, [entry])), "TMA")["hits"]
    assert [h["cite"].split(":")[1].split("#")[0] for h in hits] == ["wiki/techniques/multicast.md"], (
        "a page that spells the term another way is found by its alias"
    )


def test_frontmatter_tags_are_searched_and_an_index_page_weighs_less(tmp_path) -> None:
    root = _tree(
        tmp_path / "t",
        {
            "mfma.md": "---\ntags: [mfma, gfx950]\n---\n# Matrix cores\n\n" + "Tiles. " * 40,
            "INDEX.md": "# Index\n\n" + "- [Matrix cores](cores.md)\n" * 30,
        },
    )
    reg = _registry(tmp_path, [_dir_entry("t", root)])
    source = registry.load(reg)[0][0]
    assert {p.path: p.weight for p in markdown.pages(root, source)} == {
        "INDEX.md": markdown.INDEX_WEIGHT,
        "mfma.md": 1.0,
    }
    cache.sync(source)
    hits = search.find(search.Context.from_env(registry_path=reg), "mfma")["hits"]
    assert hits and hits[0]["cite"].split(":")[1].startswith("mfma.md#"), "the word is only in the page's tags"


def test_the_deny_rules_cover_the_cache_and_when_asked_the_sources_read_in_place(tmp_path, monkeypatch) -> None:
    from arbor.policy import claude_loop

    reg, sources = _world(tmp_path)
    rule = f"Read(/{(tmp_path / 'cache').resolve().as_posix()}/**)"
    assert cache.denials(sources, {}) == [rule]
    hw = f"Read(/{(tmp_path / 'hw').resolve().as_posix()}/**)"
    assert cache.denials(sources, {"knowledge": {"deny_sources": ["hw"]}}) == [rule, hw]
    assert len(cache.denials(sources, {"knowledge": {"deny_sources": True}})) == 3

    monkeypatch.setenv("ARBOR_KNOWLEDGE_REGISTRY", str(reg))
    assert claude_loop._knowledge_denials(None) == [] and claude_loop._knowledge_denials(["kernels"]) == []
    assert claude_loop._knowledge_denials(["kernels", "knowledge:search"]) == [rule]
    monkeypatch.setenv("ARBOR_KNOWLEDGE_REGISTRY", str(tmp_path / "nothing.json"))
    assert claude_loop._knowledge_denials(["knowledge:search"]) == [rule], "an unreadable registry denies the cache"


# ── what must hold in the tree ────────────────────────────────────────────────


def test_the_package_adds_no_page_to_every_prompt() -> None:
    """arbor/pack/render.py renders every *.md at the top of arbor/knowledge/ into every agent's program."""
    assert sorted(p.name for p in (ROOT / "arbor" / "knowledge").glob("*.md")) == [
        "mi355x-optimization.md",
        "tracelens-usage.md",
    ]


def test_the_skill_checks_clean_as_a_use_skill() -> None:
    from arbor import skillcheck

    skill = skillcheck.find(ROOT)["knowledge:search"]
    assert skillcheck.family_problems(ROOT / ".claude" / "skills" / "knowledge") == []
    assert skillcheck.skill_problems(skill) == ([], [])
    assert skill.modes == ("use",) and "iterate" in skill.arbor["chapters"]


def test_the_driver_tells_an_agent_s_shell_its_session_and_iteration(tmp_path, monkeypatch) -> None:
    from arbor import driver
    from arbor.tests.test_component_mode import _fake_iterations, _world as campaign_world

    seen: list = []
    for k in (
        "ARBOR_KNOWLEDGE_SESSION",
        "ARBOR_KNOWLEDGE_ITERATION",
        "ARBOR_KNOWLEDGE_CONFIG",
        "ARBOR_KNOWLEDGE_LOADED",
        "ARBOR_SESSION_DIR",
    ):
        monkeypatch.setenv(k, "")  # recorded, so what the driver sets is undone after the test
    _fake_iterations(monkeypatch, [])
    stub = driver.run_iteration

    def records(config_path, arbor_root, session_dir, iteration):
        import os

        seen.append(
            (
                os.environ.get("ARBOR_KNOWLEDGE_SESSION"),
                os.environ.get("ARBOR_KNOWLEDGE_ITERATION"),
                os.environ.get("ARBOR_KNOWLEDGE_LOADED"),
                os.environ.get("ARBOR_SESSION_DIR"),
            )
        )
        return stub(config_path, arbor_root, session_dir, iteration)

    monkeypatch.setattr("arbor.driver.run_iteration", records)
    cfg, _root, session, _ws = campaign_world(tmp_path, mode=None, component=None)
    assert driver.main(["--config", str(cfg), "--cooldown", "0", "--max-iters", "2", "--no-review-gate"]) == 0
    # The trace hooks' session too: a resume on another node has no pointer from init, so this is what they follow.
    assert seen == [(str(session), "1", "0", str(session)), (str(session), "2", "0", str(session))], (
        "this world's pack does not load the skill"
    )


def test_find_takes_one_hit_per_page_and_fills_the_room_left_from_any_source(tmp_path) -> None:
    long_page = "# Tiles\n\n" + "".join(f"## Part {n}\n\n" + "tiles " * 60 + "\n\n" for n in range(6))
    one = _tree(
        tmp_path / "one",
        {"long.md": long_page, **{f"p{n}.md": f"# P{n}\n\n" + "tiles " * (20 + n) + "\n" for n in range(5)}},
    )
    reg = _registry(tmp_path, [_dir_entry("one", one)])
    cache.sync(registry.load(reg)[0][0])
    r = search.find(search.Context.from_env(registry_path=reg), "tiles", k=5, cap=100000)
    pages = [h["cite"].split(":", 1)[1].split("#")[0] for h in r["hits"]]
    assert len(pages) == 5 and len(set(pages)) == 5, "one hit per page"
    assert all(h["source"] == "one" for h in r["hits"]), (
        "past PER_SOURCE, the room goes to the only source that has hits left"
    )


def test_the_deny_rule_also_covers_the_folder_another_checkout_synced(tmp_path) -> None:
    there = _tree(tmp_path / "other-checkout" / "hw", {"cdna4/memory.md": LDS})
    here = _tree(tmp_path / "this-checkout" / "hw", {"cdna4/memory.md": LDS})
    cache.sync(registry.load(_registry(tmp_path, [_dir_entry("hw", there)]))[0][0])
    mine = registry.load(_registry(tmp_path, [_dir_entry("hw", here)]))[0]
    rules = cache.denials(mine, {"knowledge": {"deny_sources": ["hw"]}})
    assert f"Read(/{here.resolve().as_posix()}/**)" in rules, "the pages in this checkout"
    assert f"Read(/{there.resolve().as_posix()}/**)" in rules, "and where get and the reader read them"


# ── behind search, the campaign's sync, citations ─────────────────────────────


def test_the_reference_trees_are_behind_search_and_only_a_folder_source_can_be() -> None:
    sources, problems = registry.load()
    assert problems == []
    assert sorted(s.id for s in sources if s.behind_search) == ["hardware-reference", "kernels-reference"]
    _, why = registry.entry(
        {**_dir_entry("x", Path("/x")), "kind": "git", "url": "u", "commit": "a" * 40, "behind_search": True}
    )
    assert any("only a dir or file source is behind search" in w for w in why)
    _, why = registry.entry({**_dir_entry("x", Path("/x")), "behind_search": "yes"})
    assert any("behind_search is true or false" in w for w in why)


def test_the_deny_rules_default_to_the_sources_behind_search_and_the_config_replaces_them(tmp_path) -> None:
    hw = _tree(tmp_path / "hw", {"cdna4/memory.md": LDS})
    aiter = _tree(tmp_path / "aiter", {"ops/fused_moe.md": MOE})
    sources = registry.load(
        _registry(tmp_path, [_dir_entry("hw", hw, behind_search=True), _dir_entry("aiter", aiter)])
    )[0]
    cache_rule = f"Read(/{(tmp_path / 'cache').resolve().as_posix()}/**)"
    hw_rule, aiter_rule = (f"Read(/{p.resolve().as_posix()}/**)" for p in (hw, aiter))
    assert cache.denials(sources, {}) == [cache_rule, hw_rule], "by default, the registry's behind_search"
    assert cache.denials(sources, {"knowledge": {"deny_sources": False}}) == [cache_rule]
    assert cache.denials(sources, {"knowledge": {"deny_sources": ["aiter"]}}) == [cache_rule, aiter_rule]
    assert cache.denials(sources, {"knowledge": {"deny_sources": True}}) == [cache_rule, hw_rule, aiter_rule]


def test_a_folder_source_is_read_in_the_checkout_that_synced_it_last(tmp_path) -> None:
    first = _tree(tmp_path / "one" / "hw", {"cdna4/memory.md": LDS})
    second = _tree(tmp_path / "two" / "hw", {"cdna4/memory.md": LDS})
    a = cache.sync(registry.load(_registry(tmp_path, [_dir_entry("hw", first)]))[0][0])
    b = cache.sync(registry.load(_registry(tmp_path, [_dir_entry("hw", second)]))[0][0])
    assert a["pin"] == b["pin"] and a["dir"] == b["dir"], "the same pages: one folder in the cache"
    assert b["pages_root"] == str(second) and cache.current(
        registry.load(_registry(tmp_path, [_dir_entry("hw", second)]))[0][0]
    )["pages_root"] == str(second)


def test_a_campaign_syncs_its_sources_and_one_that_fails_is_logged_not_raised(tmp_path) -> None:
    hw = _tree(tmp_path / "hw", {"cdna4/memory.md": LDS})
    reg = _registry(tmp_path, [_dir_entry("hw", hw), _dir_entry("gone", tmp_path / "nowhere")])

    lines: list[str] = []
    synced = cache.sync_campaign({}, log=lines.append, registry_path=reg)
    assert [m["id"] for m in synced] == ["hw"]
    assert any(line.startswith("[arbor] knowledge: gone not synced") for line in lines)
    assert lines[-1].startswith("[arbor] knowledge: 1 of the campaign's sources synced into")


def test_the_master_syncs_only_for_a_pack_that_loads_the_skill(monkeypatch) -> None:
    from types import SimpleNamespace

    from arbor import lifecycle, master

    calls: list = []
    monkeypatch.setattr(cache, "sync_campaign", lambda config, root: calls.append((config, root)))
    campaign = SimpleNamespace(config={"knowledge": {"target": "gfx950"}})
    monkeypatch.setattr(lifecycle, "declared", lambda c: lifecycle.Lifecycle(load=("profiler",)))
    assert master.sync_knowledge(campaign, "/arbor") is False and calls == []
    monkeypatch.setattr(lifecycle, "declared", lambda c: lifecycle.Lifecycle(load=("profiler", "knowledge:search")))
    assert master.sync_knowledge(campaign, "/arbor") is True and calls == [
        ({"knowledge": {"target": "gfx950"}}, Path("/arbor"))
    ]
    monkeypatch.setattr(cache, "sync_campaign", lambda config, root: 1 / 0)
    assert master.sync_knowledge(campaign, "/arbor") is True, "a failed sync never stops the campaign"


def test_a_citation_resolves_at_the_registry_s_pin_or_one_synced_and_holds_its_lines(tmp_path) -> None:
    reg, sources = _world(tmp_path)
    hw = sources[0]
    pin = cache.current(hw)["pin"]
    good = search.cite("hw", pin, "cdna4/memory.md", 9, 10)
    assert search.resolve(good, sources) == (True, "resolves")
    assert search.resolve(good.replace("#L9-10", "#L9-99"), sources)[1].startswith("lines 9-99 are not in")
    assert search.resolve(f"hw@{'0' * 12}:cdna4/memory.md#L1-2", sources)[1].startswith(
        "pin 000000000000 is neither the registry's"
    )
    assert search.resolve("nope@abcdef012345:x.md#L1-2", sources) == (False, "nope is not a registered source")
    assert not search.resolve(search.cite("hw", pin, "nothere.md", 1, 2), sources)[0]

    (tmp_path / "hw" / "cdna4" / "memory.md").write_text(LDS + "\nA later line.\n")  # the folder moves on
    ok, why = search.resolve(good, sources)
    assert ok and "an older pin of hw" in why, "a pin a sync recorded still resolves"


# ── opt-in sources, and a url from the environment ────────────────────────────


def test_an_opt_in_source_joins_a_campaign_only_when_its_config_names_it() -> None:
    amd = registry.entry(_dir_entry("amd", Path("/a"), targets=["gfx950"]))[0]
    inner = registry.entry(_dir_entry("inner", Path("/i"), targets=["gfx950"], opt_in=True))[0]
    every = [amd, inner]
    assert [s.id for s in registry.select(every, {"knowledge": {"target": "gfx950"}})] == ["amd"]
    assert [s.id for s in registry.select(every, {"knowledge": {"target": "gfx950", "opt_in": ["inner"]}})] == [
        "amd",
        "inner",
    ]
    assert [s.id for s in registry.select(every, {"knowledge": {"sources": ["inner"]}})] == ["inner"]
    assert [
        s.id
        for s in registry.select(every, {"knowledge": {"target": "gfx950", "sources": ["amd"], "opt_in": ["inner"]}})
    ] == ["amd", "inner"], "opt_in extends a sources list too"
    assert [s.id for s in registry.select(every, {"knowledge": {"target": "sm90", "opt_in": ["inner"]}})] == [], (
        "an opted-in source still has to apply to the target"
    )
    assert [s.id for s in registry.select(every, {"knowledge": {"target": "sm90", "sources": ["inner"]}})] == [
        "inner"
    ], "sources names any entry, whatever its targets"
    assert [s.id for s in registry.by_default(every)] == ["amd"]
    assert [s.id for s in registry.by_default(every, {"knowledge": {"opt_in": ["inner"]}})] == ["amd", "inner"]
    assert [s.id for s in registry.by_default(every, {"knowledge": {"sources": ["inner"]}})] == ["amd", "inner"]
    assert registry.entry(_dir_entry("x", Path("/x"), opt_in="yes"))[1] == ["x: opt_in is true or false"]


def test_a_plain_sync_and_check_skip_an_opt_in_source_until_it_is_named_or_synced(tmp_path, capsys) -> None:
    hw = _tree(tmp_path / "hw", {"cdna4/memory.md": LDS})
    inner = _tree(tmp_path / "inner", {"ops/fused_moe.md": MOE})
    reg = str(_registry(tmp_path, [_dir_entry("hw", hw), _dir_entry("inner", inner, opt_in=True)]))
    assert cli.main(["--registry", reg, "sync"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("hw@") and "inner" not in out, "a plain sync leaves an opt-in source alone"
    assert cli.main(["--registry", reg, "check"]) == 0
    assert "1 sources: 0 problems; not checked, opt-in and not named: inner" in capsys.readouterr().out
    assert cli.main(["--registry", reg, "list"]) == 0
    assert "inner" not in capsys.readouterr().out
    assert cli.main(["--registry", reg, "find", "LDS", "--source", "inner"]) == 2
    assert "inner is not one of this campaign's sources" in capsys.readouterr().err

    cfg = tmp_path / "campaign.json"
    cfg.write_text(json.dumps({"knowledge": {"opt_in": ["inner"]}}))
    assert cli.main(["--registry", reg, "--config", str(cfg), "sync"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("hw@") and "\ninner@" in out, "a config that opts in syncs it"
    assert cli.main(["--registry", reg, "--config", str(cfg), "list"]) == 0
    assert "inner" in capsys.readouterr().out
    assert cli.main(["--registry", reg, "check"]) == 0
    assert "2 sources: 0 problems" in capsys.readouterr().out, "synced here, its pin is checked from then on"

    manifest = cache.root() / "inner.json"
    manifest.write_text(json.dumps({**json.loads(manifest.read_text()), "index_version": -1}))
    assert cli.main(["--registry", reg, "check"]) == 1
    out = capsys.readouterr().out
    assert (
        "inner: not synced (python3 -m arbor.knowledge sync --source inner)" in out and "2 sources: 1 problems" in out
    ), "a synced opt-in source whose index is stale is reported as any other, not skipped"


def test_a_url_from_the_environment_is_filled_at_sync_and_what_it_held_is_never_echoed(tmp_path, monkeypatch) -> None:
    repo, pinned = _upstream(tmp_path, monkeypatch, {"wiki/hw.md": LDS})
    raw = {
        "id": "inner",
        "kind": "git",
        "url": "${ARBOR_TEST_INNER_URL}",
        "commit": pinned,
        "paths": ["wiki"],
        "adapter": "markdown",
        "policy": "in-place",
        "licence": "none declared",
        "distribution": "internal",
        "trust": "curated",
    }
    source, problems = registry.entry(raw)
    assert problems == []
    assert registry.entry({**raw, "url": "https://$HOST/x.git"})[1] == ["inner: a url names a variable as ${NAME}"]

    monkeypatch.delenv("ARBOR_TEST_INNER_URL", raising=False)
    with pytest.raises(cache.SyncError, match=r"inner: \$\{ARBOR_TEST_INNER_URL\} in its url is not set here"):
        cache.sync(source)
    monkeypatch.setenv("ARBOR_TEST_INNER_URL", "http://ghp_hunter2token@127.0.0.1:1/org/repo.git")
    with pytest.raises(cache.SyncError, match=r"inner: a url names a variable as \$\{NAME\}: \$ARBOR_TEST_INNER_URL"):
        cache.sync(source, url="$ARBOR_TEST_INNER_URL")
    with pytest.raises(cache.SyncError) as failed:
        cache.sync(source)  # a token as the user, a port nothing answers on
    msg = str(failed.value)
    assert "hunter2" not in msg and "127.0.0.1" not in msg and "/org/repo.git" not in msg, msg
    assert "${ARBOR_TEST_INNER_URL}" in msg, (
        "git's error carries the variable's name, not the address, user or path it held"
    )
    monkeypatch.setenv("ARBOR_TEST_INNER_URL", f"file://{tmp_path}/hunter2/nowhere")
    with pytest.raises(cache.SyncError) as failed:
        cache.sync(source)
    assert "hunter2" not in str(failed.value) and "${ARBOR_TEST_INNER_URL}" in str(failed.value), (
        "git quotes a file: url by its path alone; the path is hidden too"
    )

    class Deny(http.server.BaseHTTPRequestHandler):  # a server that wants a credential, as a private host
        def do_GET(self):
            self.send_response(401)
            self.send_header("WWW-Authenticate", 'Basic realm="inner"')
            self.end_headers()

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Deny)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    try:
        for held, secrets in (
            ("http://tok%40sec%2Fret@127.0.0.1:PORT/org/repo.git", ("tok@sec/ret", "tok%40sec")),
            ("http://user:pa@ssword@127.0.0.1:PORT/org/repo.git", ("ssword",)),
            ("http://tok[secret@127.0.0.1:PORT/org/repo.git", ("secret",)),
        ):
            monkeypatch.setenv("ARBOR_TEST_INNER_URL", held.replace("PORT", str(port)))
            with pytest.raises(cache.SyncError) as failed:
                cache.sync(source)
            msg = str(failed.value)
            assert not any(s in msg for s in secrets) and str(port) not in msg and "127.0.0.1" not in msg, msg
            assert "${ARBOR_TEST_INNER_URL}" in msg or "withheld" in msg, msg
    finally:
        server.shutdown()
    monkeypatch.setenv("ARBOR_TEST_INNER_URL", f"file://{repo}")
    m = cache.sync(source)
    assert m["pin"] == pinned and m["pages"] == 1


def test_what_a_url_from_the_environment_held_is_in_no_file_of_the_cache(tmp_path, monkeypatch) -> None:
    held = tmp_path / "held-address-7731"
    held.mkdir()
    repo, pinned = _upstream(held, monkeypatch, {"wiki/hw.md": LDS})
    monkeypatch.setenv("ARBOR_TEST_INNER_URL", f"file://{repo}")
    raw = {
        "id": "inner",
        "kind": "git",
        "url": "${ARBOR_TEST_INNER_URL}",
        "commit": pinned,
        "paths": ["wiki"],
        "adapter": "markdown",
        "policy": "in-place",
        "licence": "none declared",
        "distribution": "internal",
        "trust": "curated",
    }

    def holders() -> list[str]:
        return sorted(
            f.relative_to(cache.root()).as_posix()
            for f in cache.root().rglob("*")
            if f.is_file() and b"held-address-7731" in f.read_bytes()
        )

    m = cache.sync(registry.entry(raw)[0])
    src = Path(m["pages_root"])
    assert m["pages"] == 1 and (src / "wiki" / "hw.md").is_file(), "the pages are there"
    assert not (src / ".git").exists(), "the repository git made is gone: it held the address in .git/config"
    assert holders() == [], "no file of the cache holds what the variable held"
    # A fetch that fails after git recorded the address (a commit the repository does not have) leaves none either.
    with pytest.raises(cache.SyncError):
        cache.sync(registry.entry({**raw, "id": "gone", "commit": "0" * 40})[0])
    assert any(cache.root().glob("gone@*")), "the failed fetch did reach its folder"
    assert holders() == []


def test_git_never_waits_on_a_prompt_and_one_without_an_answer_is_a_sync_error(tmp_path, monkeypatch) -> None:
    stub = tmp_path / "bin"
    stub.mkdir()
    (stub / "git").write_text(
        '#!/bin/sh\nprintenv GIT_TERMINAL_PROMPT GIT_SSH_COMMAND > "$ARBOR_TEST_STUB_OUT"\nsleep 5\n'
    )
    (stub / "git").chmod(0o755)
    monkeypatch.setenv("PATH", f"{stub}:{os.environ['PATH']}")
    monkeypatch.setenv("ARBOR_TEST_STUB_OUT", str(tmp_path / "env.txt"))
    monkeypatch.delenv("GIT_SSH_COMMAND", raising=False)
    monkeypatch.setattr(cache, "GIT_TIMEOUT_S", 0.5)
    source = registry.entry(
        {
            "id": "slow",
            "kind": "git",
            "url": "git@host.invalid:x/y.git",
            "commit": "a" * 40,
            "adapter": "markdown",
            "policy": "in-place",
            "licence": "MIT",
            "distribution": "internal",
            "trust": "curated",
        }
    )[0]
    with pytest.raises(cache.SyncError, match=r"git init -q: no answer in 0\.5 s"):
        cache.sync(source)
    assert (tmp_path / "env.txt").read_text().splitlines() == ["0", "ssh -o BatchMode=yes"], (
        "no credential prompt, no host-key prompt"
    )
    monkeypatch.setenv("GIT_SSH", "/usr/bin/true")
    with pytest.raises(cache.SyncError):
        cache.sync(source)
    assert (tmp_path / "env.txt").read_text().splitlines() == ["0"], "a host's own ssh transport is kept"


def test_a_remote_that_does_not_answer_is_left_out_after_its_short_limit_helpers_and_all(tmp_path, monkeypatch) -> None:
    """A start syncs its sources: a remote the node cannot reach must not hold it for minutes. The stub's
    `ls-remote` starts a helper that holds the command's pipes for a minute, as git's own helper does while its
    connection waits: with git alone stopped, the wait would last as long as the helper."""
    import time

    stub = tmp_path / "bin"
    stub.mkdir()
    (stub / "git").write_text(
        '#!/bin/sh\necho "$1" >> "$ARBOR_TEST_STUB_OUT"\ncase "$1" in ls-remote) sleep 60 & wait ;; esac\n'
    )
    (stub / "git").chmod(0o755)
    monkeypatch.setenv("PATH", f"{stub}:{os.environ['PATH']}")
    monkeypatch.setenv("ARBOR_TEST_STUB_OUT", str(tmp_path / "calls.txt"))
    monkeypatch.setenv(cache.CONTACT_ENV, "1")
    hw = _tree(tmp_path / "hw", {"cdna4/memory.md": LDS})
    far = {
        "id": "far",
        "kind": "git",
        "url": "https://host.invalid/x/y.git",
        "commit": "a" * 40,
        "adapter": "markdown",
        "policy": "in-place",
        "licence": "MIT",
        "distribution": "internal",
        "trust": "curated",
    }
    reg = _registry(tmp_path, [far, _dir_entry("hw", hw)])
    lines: list[str] = []
    t0 = time.time()
    synced = cache.sync_campaign({}, log=lines.append, registry_path=reg)
    assert time.time() - t0 < 20, "the helper's minute is not waited on"
    assert [m["id"] for m in synced] == ["hw"], "the campaign starts on the sources it has"
    assert any("far not synced" in x and "git ls-remote origin HEAD: no answer in 1 s" in x for x in lines), lines
    calls = (tmp_path / "calls.txt").read_text().split()
    assert "ls-remote" in calls and "fetch" not in calls, "nothing is fetched from a remote that did not answer"
    for value, want in (("7.5", 7.5), ("0", cache.CONTACT_TIMEOUT_S), ("soon", cache.CONTACT_TIMEOUT_S)):
        monkeypatch.setenv(cache.CONTACT_ENV, value)
        assert cache.contact_timeout() == want
    monkeypatch.delenv(cache.CONTACT_ENV)
    assert cache.contact_timeout() == cache.CONTACT_TIMEOUT_S


def test_git_config_s_own_ssh_command_is_kept(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    for k in ("GIT_SSH_COMMAND", "GIT_SSH", "GIT_CONFIG_GLOBAL", "XDG_CONFIG_HOME"):
        monkeypatch.delenv(k, raising=False)
    (tmp_path / ".gitconfig").write_text("[core]\n\tsshCommand = my-wrapper\n")
    assert "GIT_SSH_COMMAND" not in cache._git_env(tmp_path)
    (tmp_path / ".gitconfig").write_text("")
    assert cache._git_env(tmp_path)["GIT_SSH_COMMAND"] == "ssh -o BatchMode=yes"


def test_a_changed_exclude_rebuilds_the_index_at_the_same_pin_and_find_follows(tmp_path, monkeypatch) -> None:
    repo, pinned = _upstream(
        tmp_path,
        monkeypatch,
        {"wiki/hw.md": LDS, "wiki/old/legacy.md": "# Legacy\n\nLDS was 64 KiB with 32 banks on the old part.\n"},
    )
    raw = {
        "id": "wiki",
        "kind": "git",
        "url": f"file://{repo}",
        "commit": pinned,
        "paths": ["wiki"],
        "adapter": "markdown",
        "policy": "in-place",
        "licence": "MIT",
        "distribution": "internal",
        "trust": "curated",
    }

    def found(reg: Path) -> list[str]:
        hits = search.find(search.Context.from_env(registry_path=reg), "LDS banks")["hits"]
        return [h["cite"].split(":")[1].split("#")[0] for h in hits]

    reg = _registry(tmp_path, [raw])
    source = registry.load(reg)[0][0]
    m = cache.sync(source)
    assert m["pages"] == 2 and m["shape"] == cache.shape(source)
    assert "wiki/old/legacy.md" in found(reg)

    narrowed = registry.entry({**raw, "exclude": ["wiki/old"]})[0]
    assert cache.check(narrowed) == ["wiki: its adapter, paths or exclude changed since it was synced (sync again)"]
    m2 = cache.sync(narrowed)
    assert m2["pages"] == 1 and m2["dir"] == m["dir"], "the same pin's folder, its index rebuilt"
    reg = _registry(tmp_path, [{**raw, "exclude": ["wiki/old"]}])
    assert found(reg) == ["wiki/hw.md"], "the combined index follows the rebuilt one"
    assert cache.check(narrowed) == []

    for p in (Path(m2["dir"]) / "manifest.json", cache.root() / "wiki.json"):
        doc = json.loads(p.read_text())
        doc.pop("shape")
        p.write_text(json.dumps(doc))
    assert cache.check(narrowed) == [], "a cache from before shapes were recorded passes; its next sync records one"
    assert "shape" in cache.sync(narrowed)


def test_the_make_up_lists_an_opt_in_source_only_under_a_config_that_names_it(monkeypatch) -> None:
    from arbor.lifecycle import makeup

    amd = registry.entry(_dir_entry("amd", Path("/a")))[0]
    inner = registry.entry(_dir_entry("inner", Path("/i"), opt_in=True))[0]
    monkeypatch.setattr(registry, "load", lambda *a, **k: ([amd, inner], []))
    skills = {"loaded": ["knowledge:search"]}
    assert [s["id"] for s in makeup._knowledge(skills, {})["sources"]] == ["amd"]
    listed = makeup._knowledge(skills, {"knowledge": {"opt_in": ["inner"]}})["sources"]
    assert [(s["id"], s["from"]) for s in listed] == [("amd", "registry"), ("inner", "registry")]


def test_a_package_the_config_brings_is_named_by_that_even_when_it_is_opt_in(tmp_path, monkeypatch) -> None:
    pages = _tree(tmp_path / "mine", {"ops/fused_moe.md": MOE})
    package = {**_dir_entry("mine", pages), "opt_in": True}
    config = {"knowledge": {"target": "gfx950", "packages": [package]}}
    reg = _registry(tmp_path, [_dir_entry("amd", tmp_path / "a", targets=["gfx950"])])
    sources, problems = registry.resolve(config, reg)
    assert problems == [] and [s.id for s in registry.select(sources, config)] == ["amd", "mine"]
    assert [s.id for s in registry.by_default(sources, config)] == ["amd", "mine"]
    monkeypatch.delenv("ARBOR_TEST_PKG_URL", raising=False)
    far = {
        "id": "far",
        "kind": "git",
        "url": "https://${ARBOR_TEST_PKG_URL}/x.git",
        "commit": "a" * 40,
        "adapter": "markdown",
        "policy": "in-place",
        "licence": "MIT",
        "distribution": "internal",
        "trust": "curated",
    }
    assert registry.config_errors({"knowledge": {"packages": [far]}}) == [
        "knowledge.packages: far: ${ARBOR_TEST_PKG_URL} in its url is not set here"
    ], "a launcher's package whose variable is not set refuses the start, as one whose folder is not there does"
    monkeypatch.setenv("ARBOR_TEST_PKG_URL", "example.invalid")
    assert registry.config_errors({"knowledge": {"packages": [far]}}) == []


# ── the private sources' own checks ───────────────────────────────────────────

# The tests that name the private sources (their entries, adapters and golden sets) stay with them on the internal tree
# (arbor/knowledge/private/checks.py) and run here, with this file's fixtures; a tree without them skips one test.
pytest.register_assert_rewrite("arbor.knowledge.private.checks")  # not a test file: its asserts say what failed too
try:
    from arbor.knowledge.private.checks import *  # noqa: F403 - its __all__: test functions
except ModuleNotFoundError as exc:
    if exc.name != "arbor.knowledge.private":
        raise

    def test_the_private_sources_checks_run_where_they_are() -> None:
        pytest.skip("the private sources' checks stay on the internal tree (arbor/knowledge/private/)")


def test_the_loop_says_which_turn_a_call_is_made_from(tmp_path, monkeypatch) -> None:
    import asyncio

    from arbor.policy import claude_loop

    seen = []

    async def once(prompt, cwd, allowed_tools, label, asks):
        seen.append(os.environ.get(search.ENV_TURN))  # what the turn's shell, and so a call made in it, reads
        return "done"

    monkeypatch.setenv(search.ENV_TURN, "the turn before")
    monkeypatch.setattr(claude_loop.turn, "_run_claude_once", once)
    asyncio.run(claude_loop._run_claude("go", str(tmp_path), [], label="run:dossier:measure"))
    asyncio.run(claude_loop._run_claude("go", str(tmp_path), [], label="critic"))
    assert seen == ["run:dossier:measure", "critic"]


def test_a_failed_fetch_raises_its_hidden_words_and_records_nothing(tmp_path, monkeypatch, caplog) -> None:
    """Git's error can hold what a url's variable held. The fetch raises the words with that hidden, or withholds
    them whole when the hiding itself fails, and records nothing at any level: a traceback would carry git's own
    words, and so would an error chained behind the one raised."""
    import logging

    _repo, pinned = _upstream(tmp_path, monkeypatch, {"wiki/hw.md": LDS})
    source, problems = registry.entry(
        {
            "id": "inner",
            "kind": "git",
            "url": "${ARBOR_TEST_INNER_URL}",
            "commit": pinned,
            "paths": ["wiki"],
            "adapter": "markdown",
            "policy": "in-place",
            "licence": "none declared",
            "distribution": "internal",
            "trust": "curated",
        }
    )
    assert problems == []
    monkeypatch.setenv("ARBOR_TEST_INNER_URL", f"file://{tmp_path}/hunter2/nowhere")

    def broken(*args, **kwargs):
        raise ValueError("the hiding broke on hunter2")

    with caplog.at_level(logging.DEBUG):
        with pytest.raises(cache.SyncError) as hidden:
            cache.sync(source)
        monkeypatch.setattr(cache, "_hide", broken)
        with pytest.raises(cache.SyncError, match="its words are withheld") as withheld:
            cache.sync(source)

    for failed in (hidden.value, withheld.value):
        assert "hunter2" not in str(failed)
        assert failed.__cause__ is None and failed.__suppress_context__, "nothing is chained behind the error raised"
    assert [r for r in caplog.records if r.name.startswith("arbor")] == [], "the fetch records nothing"
    assert "hunter2" not in caplog.text


def test_what_the_log_says_of_a_call_that_failed_holds_no_credential(tmp_path, monkeypatch) -> None:
    key = "made-up-key-" + "k3y" * 6
    reg, _ = _world(tmp_path)
    session = tmp_path / "session"
    monkeypatch.setenv("ARBOR_KNOWLEDGE_SESSION", str(session))
    ctx = search.Context.from_env(registry_path=reg)
    ctx.failed("get", "hw@abcdef1:x.md#L1", ValueError(f"the page's address held api_key={key}"))
    ctx.failed("find", "q", ValueError("plain words " * 40))
    rows = [json.loads(line) for line in (session / "knowledge" / "queries.jsonl").read_text().splitlines()]
    assert rows[0]["error"] == "the page's address held <redacted>" and key not in json.dumps(rows)
    assert rows[1]["error"] == ("plain words " * 40)[:300], "words with no credential are cut as they were"


def test_a_credential_across_the_cut_of_an_error_s_words_is_taken_out_whole() -> None:
    """``error_words`` redacts first and cuts after: a credential that begins before the limit and ends after it
    leaves nothing of itself, where a cut made first would keep its head as plain text."""
    key = "made-up-key-" + "k3y" * 6
    plain = "w" * (search.ERROR_WORDS - 15)
    assert search.error_words(ValueError(f"{plain} api_key={key}")) == f"{plain} <redacted>"
