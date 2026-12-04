"""Hermetic tests for the rewrite agent's own KB facade."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from kernelforge.config import Config
from kernelforge.config import KnowledgeConfig, KnowledgeStoreMode
from kernelforge.knowledge.kb_store.identity.kernel_recipe import (
    KERNEL_CANONICAL_DIMENSIONS,
    KernelRecipeIdentity,
    kernel_recipe_canonical_id,
)
from kernelforge.knowledge.kb_store import recipe as agent_kb_module
from kernelforge.knowledge.kb_store.recipe import KernelRecipeKB
from kernelforge.workflows.flydsl_rewrite.identity import framework_version, resolve_identity
from kernelforge.knowledge.kb_store.record_store import KBStoreError, RewriteRecordError
from kernelforge.workflows.flydsl_rewrite.spec import RewriteSpec

from kernelforge.tests.knowledge.kb_store._in_memory_store import (
    InMemoryKBStore,
    _remote_config,
    _use_in_memory_kb_store,
)
from kernelforge.tests.workflows.flydsl_rewrite._rewrite_spec import _spec

VLLM_VERSION = framework_version("vllm")
SOFTMAX_IDENTITY = f"kernel:flydsl:softmax:vllm:{VLLM_VERSION}:flydsl:mi355x"


def _resolved_identity(
    spec: RewriteSpec,
    config: Config,
    *,
    producer: str = "flydsl",
    backend: str = "flydsl",
) -> KernelRecipeIdentity:
    identity, _canonical_id, _signature, _implementation = resolve_identity(
        spec,
        gpu=str(config.gpu_type or "").strip(),
        source_text=Path(spec.source_kernel).read_text(
            encoding="utf-8",
            errors="replace",
        ),
        producer=producer,
        backend=backend,
    )
    return identity


def _kb(tmp_path, monkeypatch) -> tuple[KernelRecipeKB, InMemoryKBStore, RewriteSpec]:
    store = _use_in_memory_kb_store(monkeypatch)
    spec, _driver = _spec(tmp_path)
    config = _remote_config(tmp_path)
    identity = _resolved_identity(spec, config)
    return (
        KernelRecipeKB.open_identity(identity, config),
        store,
        spec,
    )


def test_a_run_without_a_configured_store_turns_every_call_into_a_no_op(
    tmp_path,
    monkeypatch,
):
    # Remote mode without KB Store credentials: the store layer reports it by declining to build a backend at all.
    monkeypatch.setattr(agent_kb_module, "create_rewrite_record_store", lambda _: None)
    spec, _driver = _spec(tmp_path)
    config = _remote_config(tmp_path)
    identity = _resolved_identity(spec, config)

    kb = KernelRecipeKB.open_identity(identity, config)

    assert kb.active is False
    assert kb.reason == "not_configured"
    assert kb.read_top_n(tmp_path / "top") == []
    assert kb.write_candidate({"metric": {}}) == {
        "written": False,
        "reason": "not_configured",
    }


def _failing_kb(tmp_path, failure: Exception) -> KernelRecipeKB:
    def fail(*_args, **_kwargs):
        raise failure

    spec, _driver = _spec(tmp_path)
    config = _remote_config(tmp_path)
    store = SimpleNamespace(candidates=fail, search_identities=fail)
    return KernelRecipeKB(store, _resolved_identity(spec, config), SOFTMAX_IDENTITY, config=config)


_EXPECTED_STORE_FAILURES = [
    KBStoreError("link down"),
    RewriteRecordError("unusable canonical id"),
    OSError("disk gone"),
]
_STORE_READS = {
    "read_top_n": lambda kb, tmp_path: kb.read_top_n(tmp_path / "top"),
    "fallback_canonical_ids": lambda kb, tmp_path: kb.fallback_canonical_ids(),
}


def _failure_id(failure: Exception) -> str:
    return type(failure).__name__


@pytest.mark.parametrize("read", ["read_top_n", "fallback_canonical_ids"])
@pytest.mark.parametrize("failure", [*_EXPECTED_STORE_FAILURES, ValueError("bad identity")], ids=_failure_id)
def test_an_expected_store_failure_cold_starts_a_read_and_records_why(tmp_path, read, failure):
    kb = _failing_kb(tmp_path, failure)

    assert _STORE_READS[read](kb, tmp_path) == []
    assert kb.reason == f"{type(failure).__name__}: {failure}"


def test_recipe_identity_requires_a_supported_producer():
    assert KERNEL_CANONICAL_DIMENSIONS == (
        "producer",
        "kernel_name",
        "framework",
        "framework_version",
        "backend",
        "gpu",
    )
    hip = KernelRecipeIdentity(
        producer="forge-loop",
        kernel_name="softmax",
        framework="vllm",
        framework_version=VLLM_VERSION,
        backend="hip",
        gpu="mi355x",
    )
    assert kernel_recipe_canonical_id(hip) == (f"kernel:forge-loop:softmax:vllm:{VLLM_VERSION}:hip:mi355x")
    with pytest.raises(ValueError, match="producer must be one of"):
        KernelRecipeIdentity(
            producer="other",
            kernel_name="softmax",
            framework="vllm",
            framework_version=VLLM_VERSION,
            backend="flydsl",
            gpu="mi355x",
        )


def test_top_n_materializes_isolated_complete_bundles_and_only_downloads_limit(
    tmp_path,
    monkeypatch,
):
    kb, store, _spec_ = _kb(tmp_path, monkeypatch)
    written: dict[str, dict] = {}
    for tag, speedup in (("slow", 1.2), ("fast", 3.0), ("middle", 2.0)):
        source = tmp_path / f"{tag}.py"
        source.write_text(f"# {tag}\n", encoding="utf-8")
        written[tag] = kb.write_candidate(
            {"tag": tag, "producer": "business-conflict"},
            files={
                "kernel.py": source,
                f"only/{tag}.txt": source,
            },
            speedup=speedup,
        )
        store.knowledge[(SOFTMAX_IDENTITY, written[tag]["session_id"])].update(
            canonical_id="business-conflict",
            session_id="business-conflict",
            champion="business-conflict",
            is_champion="business-conflict",
        )

    destination = tmp_path / "top-three"
    bundles = kb.read_top_n(destination)

    assert [bundle.value["tag"] for bundle in bundles] == [
        "fast",
        "middle",
        "slow",
    ]
    assert len({bundle.bundle_dir for bundle in bundles}) == 3
    assert [session_id for _canonical_id, session_id in store.downloads] == [
        written["fast"]["session_id"],
        written["middle"]["session_id"],
        written["slow"]["session_id"],
    ]
    for bundle in bundles:
        tag = bundle.value["tag"]
        assert bundle.bundle_dir == destination / bundle.session_id
        assert bundle.recipe_path == bundle.bundle_dir / "recipe.json"
        assert bundle.files_dir == bundle.bundle_dir / "files"
        assert {path.name for path in bundle.bundle_dir.iterdir()} == {
            "recipe.json",
            "files",
        }
        assert (bundle.files_dir / "kernel.py").read_text(encoding="utf-8") == f"# {tag}\n"
        assert (bundle.files_dir / "only" / f"{tag}.txt").is_file()
        assert sorted(path.name for path in (bundle.files_dir / "only").iterdir()) == [f"{tag}.txt"]
        recipe = json.loads(bundle.recipe_path.read_text(encoding="utf-8"))
        assert recipe["canonical_id"] == SOFTMAX_IDENTITY
        assert recipe["session_id"] == bundle.session_id
        assert recipe["producer"] == "flydsl"
        assert recipe["identity"]["producer"] == "flydsl"
        assert recipe["speedup"] == bundle.speedup
        assert recipe["value"]["tag"] == tag
        assert recipe["is_champion"] is bundle.is_champion
        assert recipe["champion"] is bundle.is_champion
    assert [bundle.value["tag"] for bundle in bundles if bundle.is_champion] == ["fast"]

    store.downloads.clear()
    limited = kb.read_top_n(tmp_path / "top-two", limit=2)
    assert [bundle.value["tag"] for bundle in limited] == ["fast", "middle"]
    assert [session_id for _canonical_id, session_id in store.downloads] == [
        written["fast"]["session_id"],
        written["middle"]["session_id"],
    ]


def test_remote_top_n_ranks_beyond_twenty_recent_sessions(tmp_path, monkeypatch):
    kb, store, _spec_ = _kb(tmp_path, monkeypatch)
    best = kb.write_candidate({"tag": "old-best"}, speedup=10.0)
    for index in range(21):
        kb.write_candidate({"tag": f"recent-{index}"}, speedup=1.0 + index / 100)
    store.champions.clear()

    bundle = kb.read_top_n(tmp_path / "best", limit=1)[0]
    assert bundle.session_id == best["session_id"]
    assert bundle.value == {"tag": "old-best"}
    assert bundle.speedup == 10.0


def test_materialization_cleans_stale_candidate_files(tmp_path, monkeypatch):
    kb, _store, spec = _kb(tmp_path, monkeypatch)
    outcome = kb.write_candidate(
        {"tag": "clean"},
        files={"kernel.py": Path(spec.flydsl_kernel)},
        speedup=2.0,
    )
    destination = tmp_path / "bundles"
    first = kb.read_top_n(destination, limit=1)[0]
    stale = first.files_dir / "stale.txt"
    stale.write_text("old", encoding="utf-8")
    (first.bundle_dir / "obsolete.json").write_text("{}", encoding="utf-8")

    second = kb.read_top_n(destination, limit=1)[0]
    assert second.session_id == outcome["session_id"]
    assert not stale.exists()
    assert not (second.bundle_dir / "obsolete.json").exists()
    assert (second.files_dir / "kernel.py").is_file()


def test_remote_materialization_rejects_traversal_before_download(tmp_path, monkeypatch):
    kb, store, spec = _kb(tmp_path, monkeypatch)
    outcome = kb.write_candidate(
        {"tag": "unsafe"},
        files={"kernel.py": Path(spec.flydsl_kernel)},
        speedup=2.0,
    )
    files = store.files[(SOFTMAX_IDENTITY, outcome["session_id"])]
    files["../escape.py"] = b"escaped"
    destination = tmp_path / "unsafe-bundles"

    assert kb.read_top_n(destination, limit=1) == []
    assert store.downloads == []
    assert not (destination / "escape.py").exists()
    assert "unsafe artifact path" in kb.reason


def test_remote_read_rejects_a_mismatched_session_envelope(tmp_path, monkeypatch):
    kb, store, _spec_ = _kb(tmp_path, monkeypatch)
    kb.write_candidate({"tag": "wrong-envelope"}, speedup=2.0)
    original_get_session = store.get_session

    def mismatched_get_session(canonical_id, session_id):
        envelope = original_get_session(canonical_id, session_id)
        assert envelope is not None
        envelope["canonical_id"] = "kernel:wrong"
        return envelope

    store.get_session = mismatched_get_session

    assert kb.read_top_n(tmp_path / "wrong-envelope", limit=1) == []
    assert store.downloads == []
    assert "canonical id mismatch" in kb.reason


def test_a_port_that_loses_to_its_baseline_is_recorded_but_never_promoted(
    tmp_path,
    monkeypatch,
):
    kb, store, _spec_ = _kb(tmp_path, monkeypatch)

    outcome = kb.write_candidate({"tag": "correct-but-slower"}, speedup=0.8)

    assert outcome["written"] is True
    assert outcome["champion"] is False
    assert SOFTMAX_IDENTITY not in store.champions
    assert kb.read_top_n(tmp_path / "best", limit=1)[0].value == {"tag": "correct-but-slower"}


def test_the_champion_pointer_only_moves_for_a_port_that_beats_the_incumbent(
    tmp_path,
    monkeypatch,
):
    kb, store, _spec_ = _kb(tmp_path, monkeypatch)

    first = kb.write_candidate({"tag": "first"}, speedup=2.0)
    second = kb.write_candidate({"tag": "second"}, speedup=1.5)
    third = kb.write_candidate({"tag": "third"}, speedup=2.5)

    assert [first["champion"], second["champion"], third["champion"]] == [
        True,
        False,
        True,
    ]
    assert store.champions[SOFTMAX_IDENTITY]["session_id"] == third["session_id"]
    assert store.champions[SOFTMAX_IDENTITY]["value"] == 2.5


def test_records_survive_on_the_local_backend_too(tmp_path):
    spec, _driver = _spec(tmp_path)
    artifact = b"line1\r\nline2\r\n\xff"
    Path(spec.flydsl_kernel).write_bytes(artifact)
    knowledge = KnowledgeConfig.from_env(
        {},
        mode="local",
        local_root=tmp_path / "local-knowledge",
    )
    assert knowledge.mode is KnowledgeStoreMode.LOCAL
    config = Config.from_env(
        workspace=spec.workspace,
        gpu_target="gfx950",
        gpu_type="mi355x",
        knowledge_config=knowledge,
        agent_precheck=False,
    )
    identity = _resolved_identity(spec, config)
    kb = KernelRecipeKB.open_identity(identity, config)

    outcome = kb.write_candidate({"tag": "on-disk"}, files=[spec.flydsl_kernel], speedup=2.0)

    assert outcome["written"] is True
    bundle = kb.read_top_n(tmp_path / "best", limit=1)[0]
    assert bundle.value == {"tag": "on-disk"}
    assert bundle.bundle_dir == tmp_path / "best" / outcome["session_id"]
    assert bundle.recipe_path.name == "recipe.json"
    assert bundle.files_dir.name == "files"
    recipe = json.loads(bundle.recipe_path.read_text(encoding="utf-8"))
    assert recipe["canonical_id"] == SOFTMAX_IDENTITY
    assert recipe["session_id"] == outcome["session_id"]
    assert recipe["producer"] == "flydsl"
    assert recipe["champion"] is True
    assert (bundle.files_dir / "kernel.py").read_bytes() == artifact


def test_a_knowledge_payload_that_is_not_a_mapping_is_refused(tmp_path, monkeypatch):
    kb, _store, _spec_ = _kb(tmp_path, monkeypatch)

    assert kb.write_candidate(["not", "a", "mapping"]) == {
        "written": False,
        "reason": "knowledge_not_a_mapping",
    }


def test_an_unreadable_artifact_fails_the_write_instead_of_recording_half_a_port(
    tmp_path,
    monkeypatch,
):
    """Nothing is recorded, and the error says which artifact was missing."""
    kb, store, _spec_ = _kb(tmp_path, monkeypatch)

    with pytest.raises(FileNotFoundError, match="absent.py"):
        kb.write_candidate({"tag": "x"}, files=[tmp_path / "absent.py"], speedup=2.0)

    assert store.knowledge == {}
