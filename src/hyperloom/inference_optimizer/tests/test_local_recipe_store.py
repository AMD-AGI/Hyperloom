# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for :class:`LocalRecipeStore` (on-disk recipe-snapshot store)."""

from __future__ import annotations

import concurrent.futures
import json
from pathlib import Path
from typing import Any

import pytest

from hyperloom.inference_optimizer.recipe_snapshot_constants import RecipeIdentity
from hyperloom.orchestrator.knowledge.recipe_kb import (
    RecipeUpsert,
    InvalidCanonicalIdError,
    LocalRecipeStore,
    RECIPE_FILENAME,
    canonical_id_for_path,
    cid_to_path_components,
    recipe_canonical_id,
)
from hyperloom.orchestrator.knowledge.recipe_kb.local_store import _matches_labels


def _archived(store: LocalRecipeStore, cid: str, version: int) -> dict[str, Any]:
    """The recipe row ``put_recipe`` archived under ``history/v<version>.json``."""
    return json.loads(store._history_version_path(cid, version).read_text(encoding="utf-8"))["snapshot"]


def test_matches_labels_matches_legacy_framework_payload() -> None:
    """A search filtered by ``framework_name`` must still match recipe rows persisted with the legacy ``framework`` key."""
    legacy_payload = {"model": "m", "hardware": "mi300x", "framework": "sglang"}
    assert _matches_labels(legacy_payload, {"framework_name": "sglang"}) is True
    assert _matches_labels(legacy_payload, {"framework_name": "vllm"}) is False


def _cid(
    *,
    model: str = "deepseek-r1",
    hardware: str = "mi300x",
    framework_name: str = "sglang",
    framework_version: str = "0.4.5",
    precision: str = "fp8",
) -> str:
    return recipe_canonical_id(
        RecipeIdentity(
            model=model,
            hardware=hardware,
            framework_name=framework_name,
            framework_version=framework_version,
            precision=precision,
        )
    )


def test_cid_to_path_components_rejects_empty_id() -> None:
    with pytest.raises(InvalidCanonicalIdError) as ei:
        cid_to_path_components("")
    assert "empty string" in ei.value.reason


def test_cid_to_path_components_rejects_wrong_prefix() -> None:
    with pytest.raises(InvalidCanonicalIdError) as ei:
        cid_to_path_components("recipe:m:hw:fw:v:p:mt:arch")
    assert "prefix" in ei.value.reason


def test_cid_to_path_components_rejects_empty_segment() -> None:
    with pytest.raises(InvalidCanonicalIdError):
        cid_to_path_components("inference:m::fw:v:p:mt:arch")


def test_put_recipe_rejects_traversal_cid(tmp_path: Path) -> None:
    store = LocalRecipeStore(root=tmp_path)
    with pytest.raises(InvalidCanonicalIdError):
        store.put_recipe(RecipeUpsert(canonical_id="inference:..:hw:fw:mt:arch:fv:prec"))


def test_canonical_id_for_path_rejects_path_outside_root(tmp_path: Path) -> None:
    outside = tmp_path.parent / "outside" / "recipe"
    with pytest.raises(InvalidCanonicalIdError) as ei:
        canonical_id_for_path(root=tmp_path, recipe_dir=outside)
    assert "not under store root" in ei.value.reason


def test_canonical_id_for_path_rejects_unexpected_depth(tmp_path: Path) -> None:
    with pytest.raises(InvalidCanonicalIdError) as ei:
        canonical_id_for_path(root=tmp_path, recipe_dir=tmp_path / "too" / "shallow")
    assert "expected" in ei.value.reason


def test_put_recipe_keeps_existing_history_envelope_when_snapshot_matches(
    tmp_path: Path,
) -> None:
    """A leftover ``history/v{live}`` from a crash between the two renames must not be overwritten by the next successful put."""
    store = LocalRecipeStore(root=tmp_path)
    cid = _cid()
    store.put_recipe(
        RecipeUpsert(canonical_id=cid, best_throughput=1000.0, provenance={"source": "first", "generator": "ut"})
    )
    store.put_recipe(
        RecipeUpsert(canonical_id=cid, best_throughput=2000.0, provenance={"source": "second", "generator": "ut"})
    )
    live = store.get_recipe(canonical_id=cid)
    assert live is not None and live["version"] == 2
    archive_path = store._history_version_path(cid, 2)
    crashed = {
        "canonical_id": cid,
        "version": 2,
        "archived_at": "2026-01-01T00:00:00.000000+00:00",
        "replaced_by": {"source": "crashed", "generator": "ut"},
        "snapshot": dict(live),
    }
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    archive_path.write_text(json.dumps(crashed, indent=2, sort_keys=True), encoding="utf-8")

    third = store.put_recipe(
        RecipeUpsert(canonical_id=cid, best_throughput=3000.0, provenance={"source": "third", "generator": "ut"})
    )
    assert third["version"] == 3
    live = store.get_recipe(canonical_id=cid)
    assert live is not None
    assert live["version"] == 3
    assert live["best_throughput"] == 3000.0
    leftover = json.loads(archive_path.read_text(encoding="utf-8"))
    assert leftover["replaced_by"] == {"source": "crashed", "generator": "ut"}
    assert leftover["archived_at"] == "2026-01-01T00:00:00.000000+00:00"
    assert leftover["snapshot"]["best_throughput"] == 2000.0
    assert _archived(store, cid, 1)["best_throughput"] == 1000.0


@pytest.mark.parametrize("corrupt_body", ["{ truncated", "[]"])
def test_put_recipe_rewrites_unreadable_history_and_still_advances(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    corrupt_body: str,
) -> None:
    """A leftover history file that cannot be parsed must not block later puts."""
    store = LocalRecipeStore(root=tmp_path)
    cid = _cid()
    store.put_recipe(
        RecipeUpsert(canonical_id=cid, best_throughput=1000.0, provenance={"source": "first", "generator": "ut"})
    )
    store.put_recipe(
        RecipeUpsert(canonical_id=cid, best_throughput=2000.0, provenance={"source": "second", "generator": "ut"})
    )
    archive_path = store._history_version_path(cid, 2)
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    archive_path.write_text(corrupt_body, encoding="utf-8")

    with caplog.at_level("WARNING"):
        third = store.put_recipe(
            RecipeUpsert(canonical_id=cid, best_throughput=3000.0, provenance={"source": "third", "generator": "ut"})
        )
    assert third["version"] == 3
    live = store.get_recipe(canonical_id=cid)
    assert live is not None
    assert live["version"] == 3
    assert live["best_throughput"] == 3000.0
    rewritten = json.loads(archive_path.read_text(encoding="utf-8"))
    assert rewritten["replaced_by"] == {"source": "third", "generator": "ut"}
    assert rewritten["snapshot"]["best_throughput"] == 2000.0
    assert any("unreadable history" in rec.message for rec in caplog.records)


def test_put_recipe_rejects_empty_canonical_id(tmp_path: Path) -> None:
    store = LocalRecipeStore(root=tmp_path)
    with pytest.raises(ValueError):
        store.put_recipe(RecipeUpsert(canonical_id=""))


def test_get_recipe_rejects_empty_canonical_id(tmp_path: Path) -> None:
    store = LocalRecipeStore(root=tmp_path)
    with pytest.raises(ValueError):
        store.get_recipe(canonical_id="")


def test_put_recipe_concurrent_writers_keep_versions_monotonic(
    tmp_path: Path,
) -> None:
    """Concurrent put_recipe calls under the cid lock must produce contiguous monotonic versions and a complete history chain."""
    store = LocalRecipeStore(root=tmp_path)
    cid = _cid()

    def write_once(idx: int) -> dict[str, Any]:
        return store.put_recipe(
            RecipeUpsert(
                canonical_id=cid,
                best_throughput=float(1000 + idx),
                provenance={"source": "concurrent", "generator": f"w{idx}"},
            )
        )

    n = 8
    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
        list(ex.map(write_once, range(n)))

    live = store.get_recipe(canonical_id=cid)
    assert live is not None
    assert live["version"] == n
    assert [_archived(store, cid, i)["version"] for i in range(1, n)] == list(range(1, n))


def test_walk_skips_non_5level_directories(tmp_path: Path) -> None:
    """A stray directory at the wrong depth must NOT be picked up by search."""
    store = LocalRecipeStore(root=tmp_path)
    cid = _cid()
    store.put_recipe(RecipeUpsert(canonical_id=cid))
    # Inject a recipe.json at depth 3 (wrong depth).
    stray = tmp_path / "model" / "hw" / "fw" / RECIPE_FILENAME
    stray.parent.mkdir(parents=True)
    stray.write_text(json.dumps({"canonical_id": "stray", "version": 1}))
    rows = store.search()
    cids_found = {r["canonical_id"] for r in rows}
    assert cid in cids_found
    assert "stray" not in cids_found
