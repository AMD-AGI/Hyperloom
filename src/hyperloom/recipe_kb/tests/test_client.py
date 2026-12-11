# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from hyperloom.recipe_kb.client import (
    RemoteRecipeClient,
    RemoteRecipeConfigurationError,
    _champion,
    _validate_download_listing,
)
from hyperloom.recipe_kb.document import CURRENT_KNOWLEDGE_SCHEMA_VERSION, RECORD_KIND_HYPERLOOM_RECIPE
from hyperloom.recipe_kb.models import (
    MAX_FILE_BYTES,
    Artifact,
    KBSelectionProfile,
    KnowledgeBundle,
    RecipeScope,
    RemoteRecipeValidationError,
    RemoteWriteResult,
)
from hyperloom.recipe_kb.tests._fakes import DOWNLOAD_BYTES, DOWNLOAD_SHA256, SCOPE, FakeStore
from hyperloom_common.kb_store import KBStoreError

_CANONICAL_ID = "inference:m:h:f:mt:a:v:p"
_OVERLAY = "patch/overlays/000000/00-fix.patch"


def _write(store: FakeStore, files_dir: Path, *, score: float = 130.0) -> RemoteWriteResult:
    """Publish a one-overlay Recipe through the client the way a CLOSE writer hands one over."""
    patch = files_dir / _OVERLAY
    patch.parent.mkdir(parents=True)
    patch.write_text("diff --git a/a b/a\n", encoding="utf-8")
    bundle = KnowledgeBundle(
        {
            "knowledge_schema_version": CURRENT_KNOWLEDGE_SCHEMA_VERSION,
            "record_kind": RECORD_KIND_HYPERLOOM_RECIPE,
            "optimized_throughput": score,
            "value": {
                "config": {"extra_server_args": "--page-size 32"},
                "patch": {"patches": [_OVERLAY]},
                "kernel": {"gemm": {}, "fusion": {}, "rewrite": {}},
            },
        },
        [Artifact(_OVERLAY, patch)],
    )
    profile = KBSelectionProfile(
        scope=SCOPE,
        primary_metric="optimized_throughput",
        primary_value=score,
        objective_schema="single_throughput",
        metrics={"optimized_throughput": score},
    )
    return RemoteRecipeClient(store).write_if_better(  # type: ignore[arg-type]
        _CANONICAL_ID, "session-1", bundle, profile, files_dir=files_dir
    )


def test_remote_client_internal_validation_error_paths(tmp_path: Path) -> None:
    assert _champion(None, expected_metric="optimized_throughput") == 0.0
    assert _champion({"sessions": [], "champion": None}, expected_metric="optimized_throughput") == 0.0
    valid = {
        "champion": {
            "session_id": "best",
            "metric": "optimized_throughput",
            "value": 12.0,
        }
    }
    assert _champion(valid, expected_metric="optimized_throughput") == 12.0
    with pytest.raises(RemoteRecipeValidationError, match="missing champion"):
        _champion({}, expected_metric="optimized_throughput")
    with pytest.raises(RemoteRecipeValidationError, match="sessions but no champion"):
        _champion({"sessions": [{"session_id": "candidate"}], "champion": None}, expected_metric="optimized_throughput")
    with pytest.raises(RemoteRecipeValidationError, match="must be numeric"):
        _champion(
            {
                "champion": {
                    "session_id": "best",
                    "metric": "optimized_throughput",
                    "value": "not-a-number",
                }
            },
            expected_metric="optimized_throughput",
        )
    with pytest.raises(RemoteRecipeValidationError, match="finite"):
        _champion(
            {
                "champion": {
                    "session_id": "best",
                    "metric": "optimized_throughput",
                    "value": float("inf"),
                }
            },
            expected_metric="optimized_throughput",
        )

    with pytest.raises(RemoteRecipeValidationError, match="listing must be"):
        _validate_download_listing([])
    with pytest.raises(RemoteRecipeValidationError, match="files must be"):
        _validate_download_listing({"files": {"bad": 1}})
    with pytest.raises(RemoteRecipeValidationError, match="entry 0"):
        _validate_download_listing({"files": ["not-an-object"]})

    digest = hashlib.sha256(b"x").hexdigest()
    duplicate = {"path": "artifact", "size": 1, "sha256": digest}
    with pytest.raises(RemoteRecipeValidationError, match="duplicate"):
        _validate_download_listing({"files": [duplicate, duplicate]})

    class _ReadStore:
        def __init__(self, envelope=None) -> None:
            self.envelope = envelope

        def get_hyperloom_recipe_view(self, _canonical_id, *, scope=None):
            return self.envelope

    identity = "inference:m:h:f:mt:a:v:p"
    miss = tmp_path / "miss"
    miss.mkdir()
    (miss / "stale").write_text("old", encoding="utf-8")
    stale_generation = tmp_path / ".miss.generation-abandoned"
    stale_generation.mkdir()
    (stale_generation / "partial").write_text("old", encoding="utf-8")
    assert (
        RemoteRecipeClient(_ReadStore()).read(  # type: ignore[arg-type]
            identity,
            miss,
            scope=SCOPE,
        )
        is None
    )
    assert not miss.exists()
    assert not stale_generation.exists()


@pytest.mark.parametrize(
    ("url", "token", "match"),
    [
        ("", "", "KB_STORE_URL and KB_STORE_TOKEN"),
        ("https://kb.example", "", "KB_STORE_TOKEN"),
        ("", "token", "KB_STORE_URL"),
    ],
)
def test_client_from_env_requires_complete_configuration(
    monkeypatch,
    url: str,
    token: str,
    match: str,
) -> None:
    monkeypatch.setenv("KB_STORE_URL", url)
    monkeypatch.setenv("KB_STORE_TOKEN", token)
    with pytest.raises(RemoteRecipeConfigurationError, match=match):
        RemoteRecipeClient.from_env()


def test_client_from_env_returns_configured_client(monkeypatch) -> None:
    monkeypatch.setenv("KB_STORE_URL", "https://kb.example")
    monkeypatch.setenv("KB_STORE_TOKEN", "token")
    assert isinstance(RemoteRecipeClient.from_env(), RemoteRecipeClient)


def test_view_rejects_a_different_recipe_scope() -> None:
    store = FakeStore()
    store.envelope["scope"] = {**SCOPE.as_dict(), "conc": 128}

    with pytest.raises(RemoteRecipeValidationError, match="requested scope"):
        RemoteRecipeClient(store).get_view(  # type: ignore[arg-type]
            "inference:m:h:f:mt:a:v:p",
            SCOPE,
        )


def test_view_accepts_scope_dimensions_echoed_as_strings() -> None:
    store = FakeStore()
    store.envelope["scope"] = {
        key: str(value) if key != "kernel_optimizer" else value for key, value in SCOPE.as_dict().items()
    }
    store.envelope["knowledge"]["workload_shape"] = {
        key: str(value) for key, value in store.envelope["knowledge"]["workload_shape"].items()
    }

    assert RemoteRecipeClient(store).get_view(  # type: ignore[arg-type]
        "inference:m:h:f:mt:a:v:p",
        SCOPE,
    )


def test_write_boundary_sanitizes_directly_constructed_bundle(tmp_path: Path) -> None:
    store = FakeStore()
    bundle = KnowledgeBundle(
        {
            "optimized_throughput": 130.0,
            "value": {
                "config": {
                    "extra_server_args": "--page-size 32 --api-key secret",
                    "extra_envs": {
                        "VLLM_ROCM_USE_AITER": "1",
                        "OPENAI_API_KEY": "secret",
                    },
                    "workspace": "/workspace/private/session",
                }
            },
        }
    )

    result = RemoteRecipeClient(store).write_if_better(
        "inference:m:h:f:mt:a:v:p",
        "session-1",
        bundle,
        KBSelectionProfile(
            scope=SCOPE, primary_metric="optimized_throughput", primary_value=130.0, objective_schema="", metrics={}
        ),
        files_dir=tmp_path,
    )

    assert result.status == "written"
    assert store.published_knowledge is not None
    published_config = store.published_knowledge["value"]["config"]
    assert published_config == {
        "extra_server_args": "--page-size 32",
        "extra_envs": {"VLLM_ROCM_USE_AITER": "1"},
    }


def test_empty_replay_material_skips_even_when_throughput_beats_champion(
    tmp_path: Path,
) -> None:
    store = FakeStore(champion=100.0)
    bundle = KnowledgeBundle(
        {
            "knowledge_schema_version": 1,
            "record_kind": "hyperloom_recipe",
            "value": {
                "config": {"extra_server_args": "", "extra_envs": {}},
                "patch": {"patches": []},
                "kernel": {"gemm": {}, "fusion": {}, "rewrite": {}},
            },
        }
    )
    result = RemoteRecipeClient(store).write_if_better(
        "inference:m:h:f:mt:a:v:p",
        "session-1",
        bundle,
        KBSelectionProfile(
            scope=SCOPE, primary_metric="optimized_throughput", primary_value=200.0, objective_schema="", metrics={}
        ),
        files_dir=tmp_path,
    )
    assert result.status == "skipped"
    assert result.reason == "empty_replay_material"
    assert store.calls == []


def test_agentx_warm_replay_accepts_three_dimension_scope() -> None:
    store = FakeStore(metric="interactivity_gain_pct")
    scope = RecipeScope("forge", 8, 64)
    store.envelope["canonical_id"] = "agentx:m:h:f:mt:a:v:p"
    store.envelope["scope"] = {
        **scope.as_dict(),
        "scope_schema": "agentx_trace/v1",
    }
    store.envelope["knowledge"]["workload_shape"] = {"tp": 8, "conc": 64}
    store.envelope["knowledge"]["interactivity_gain_pct"] = 20.0
    store.envelope["knowledge"]["total_throughput"] = 960.0

    selected = RemoteRecipeClient(store).get_view(
        "agentx:m:h:f:mt:a:v:p",
        scope,
    )
    assert selected is not None
    assert selected["scope"]["tp"] == 8
    call = next(call for call in store.calls if call[0] == "get_hyperloom_recipe_view")
    assert call[-1] == {"kernel_optimizer": "forge", "tp": 8, "conc": 64}


def test_read_sequence_writes_flat_recipe_and_files_only(tmp_path: Path) -> None:
    store = FakeStore(champion=125.0)
    destination = tmp_path / "bundle"
    stale_files = destination / "files"
    stale_files.mkdir(parents=True)
    (stale_files / "old.patch").write_text("stale", encoding="utf-8")
    (destination / "recipe.json").write_text("stale", encoding="utf-8")
    (destination / "unrelated.txt").write_text("stale", encoding="utf-8")
    stale_dir = destination / "old-top-level"
    stale_dir.mkdir()
    (stale_dir / "old").write_text("stale", encoding="utf-8")
    row = RemoteRecipeClient(store).read(
        "inference:m:h:f:mt:a:v:p",
        destination,
        scope=SCOPE,
    )
    assert [call[0] for call in store.calls] == [
        "get_hyperloom_recipe_view",
        "list_session_files",
        "download_session",
    ]
    assert store.calls[-1][-1] is store.files_listing
    saved = json.loads((tmp_path / "bundle" / "recipe.json").read_text(encoding="utf-8"))
    assert saved == row
    assert "knowledge" not in saved
    assert saved["schema_version"] == 2
    assert saved["record_id"] == "record-1"
    assert saved["revision"] == 7
    assert saved["version"] == 7
    assert saved["session_id"] == "champion-session"
    assert saved["optimized_throughput"] == 125.0
    assert saved["view"] == {
        "source": "current",
        "replayable": True,
        "replay_disabled_reason": None,
    }
    assert not (tmp_path / "bundle" / "values.json").exists()
    assert not (tmp_path / "bundle" / "manifest.json").exists()
    assert (tmp_path / "bundle" / "files").is_dir()
    assert not (tmp_path / "bundle" / "files" / "old.patch").exists()
    assert (tmp_path / "bundle" / "files" / "kernel" / "rewrite" / "verified.bin").read_bytes() == DOWNLOAD_BYTES
    assert {path.name for path in destination.iterdir()} == {"recipe.json", "files"}


def test_history_only_view_verifies_empty_listing_without_download(
    tmp_path: Path,
) -> None:
    store = FakeStore()
    store.envelope["view"] = {
        "source": "legacy_gbrain",
        "replayable": False,
        "replay_disabled_reason": "legacy_history_only",
    }
    store.envelope["artifacts"] = {
        "file_count": 0,
        "files": [],
    }
    store.files_listing = {"files": []}
    store.envelope["knowledge"]["what_worked"] = [{"description": "old win"}]

    row = RemoteRecipeClient(store).read(
        "inference:m:h:f:mt:a:v:p",
        tmp_path / "history-only",
        scope=SCOPE,
    )

    assert row["view"]["replayable"] is False
    assert row["what_worked"] == [{"description": "old win"}]
    assert [call[0] for call in store.calls] == [
        "get_hyperloom_recipe_view",
        "list_session_files",
    ]
    assert (tmp_path / "history-only" / "files").is_dir()


def test_read_downloads_exactly_the_listing_it_compared(tmp_path: Path) -> None:
    class _RelistingStore(FakeStore):
        def list_session_files(self, canonical_id, session_id):
            super().list_session_files(canonical_id, session_id)
            return {"files": [dict(entry) for entry in self.files_listing["files"]]}

    store = _RelistingStore()
    row = RemoteRecipeClient(store).read(
        "inference:m:h:f:mt:a:v:p",
        tmp_path / "pinned-manifest",
        scope=SCOPE,
    )

    assert row is not None
    assert [call[0] for call in store.calls].count("list_session_files") == 1
    downloaded = next(call for call in store.calls if call[0] == "download_session")
    assert downloaded[-1] == store.files_listing
    assert downloaded[-1] is not store.files_listing


def test_view_manifest_mismatch_deactivates_without_download(
    tmp_path: Path,
) -> None:
    store = FakeStore()
    store.files_listing["files"][0]["sha256"] = "0" * 64
    destination = tmp_path / "concurrent-mismatch"
    destination.mkdir()
    (destination / "recipe.json").write_text("stale", encoding="utf-8")

    with pytest.raises(
        RemoteRecipeValidationError,
        match="does not match the selected",
    ):
        RemoteRecipeClient(store).read(
            "inference:m:h:f:mt:a:v:p",
            destination,
            scope=SCOPE,
        )

    assert not destination.exists()
    assert not any(call[0] == "download_session" for call in store.calls)


def test_read_rejects_non_json_knowledge_and_deactivates_destination(
    tmp_path: Path,
) -> None:
    store = FakeStore()
    store.envelope["knowledge"]["not_json"] = object()
    destination = tmp_path / "strict-json"
    destination.mkdir()
    sentinel = destination / "keep-me"
    sentinel.write_text("unchanged", encoding="utf-8")

    with pytest.raises(RemoteRecipeValidationError, match="strict JSON"):
        RemoteRecipeClient(store).read(
            "inference:m:h:f:mt:a:v:p",
            destination,
            scope=SCOPE,
        )

    assert not destination.exists()
    assert [call[0] for call in store.calls] == ["get_hyperloom_recipe_view"]


def test_read_replaces_existing_files_symlink_without_following(tmp_path: Path) -> None:
    store = FakeStore(champion=125.0)
    destination = tmp_path / "bundle-link"
    target = tmp_path / "outside"
    target.mkdir()
    destination.mkdir()
    (destination / "files").symlink_to(target, target_is_directory=True)
    RemoteRecipeClient(store).read(
        "inference:m:h:f:mt:a:v:p",
        destination,
        scope=SCOPE,
    )
    assert (destination / "files").is_dir()
    assert not (destination / "files").is_symlink()
    assert list(target.iterdir()) == []


def test_read_replaces_destination_symlink_without_following(tmp_path: Path) -> None:
    store = FakeStore(champion=125.0)
    target = tmp_path / "destination-target"
    target.mkdir()
    destination = tmp_path / "destination-link"
    destination.symlink_to(target, target_is_directory=True)
    RemoteRecipeClient(store).read(
        "inference:m:h:f:mt:a:v:p",
        destination,
        scope=SCOPE,
    )
    assert destination.is_dir()
    assert not destination.is_symlink()
    assert list(target.iterdir()) == []


def test_read_does_not_consult_rollup_champion_metric(tmp_path: Path) -> None:
    store = FakeStore(champion=125.0, metric="latency_ms")
    row = RemoteRecipeClient(store).read(
        "inference:m:h:f:mt:a:v:p",
        tmp_path / "direct-best-record",
        scope=SCOPE,
    )
    assert row is not None
    assert [call[0] for call in store.calls] == [
        "get_hyperloom_recipe_view",
        "list_session_files",
        "download_session",
    ]


def test_read_passes_through_the_services_selection_reason(tmp_path: Path) -> None:
    store = FakeStore()
    store.envelope["selected_by"] = {
        "reason": "champion",
        "metric": "optimized_throughput",
        "value": 125.0,
        "promoted_at": "2026-08-08T00:00:00Z",
    }
    row = RemoteRecipeClient(store).read(
        "inference:m:h:f:mt:a:v:p",
        tmp_path / "direct-best-record",
        scope=SCOPE,
    )
    assert row is not None
    assert row["selected_by"] == store.envelope["selected_by"]


def test_a_record_without_a_selection_reason_still_reads(tmp_path: Path) -> None:
    store = FakeStore()
    row = RemoteRecipeClient(store).read(
        "inference:m:h:f:mt:a:v:p",
        tmp_path / "direct-best-record",
        scope=SCOPE,
    )
    assert row is not None
    assert row["selected_by"] == {}


@pytest.mark.parametrize(
    "mode,match",
    [
        ("sha", "does not match the selected"),
        ("size", "does not match the selected"),
    ],
)
def test_read_refuses_a_listing_that_differs_from_the_view_before_recipe(
    tmp_path: Path,
    mode: str,
    match: str,
) -> None:
    store = FakeStore(champion=125.0)
    entry = store.files_listing["files"][0]
    if mode == "sha":
        entry["sha256"] = "0" * 64
    elif mode == "size":
        entry["size"] = len(DOWNLOAD_BYTES) + 1
    destination = tmp_path / f"verify-{mode}"
    destination.mkdir()
    (destination / "recipe.json").write_text("stale", encoding="utf-8")
    with pytest.raises(RemoteRecipeValidationError, match=match):
        RemoteRecipeClient(store).read(
            "inference:m:h:f:mt:a:v:p",
            destination,
            scope=SCOPE,
        )
    assert not destination.exists()


def test_a_download_the_client_refuses_deactivates_the_destination(tmp_path: Path) -> None:
    class _CorruptStore(FakeStore):
        def download_session(self, canonical_id, session_id, destination, *, listing=None):
            super().download_session(canonical_id, session_id, destination, listing=listing)
            raise KBStoreError("download of 'kernel/rewrite/verified.bin' sha256 mismatch")

    destination = tmp_path / "corrupt"
    destination.mkdir()
    (destination / "recipe.json").write_text("stale", encoding="utf-8")
    with pytest.raises(KBStoreError, match="sha256 mismatch"):
        RemoteRecipeClient(_CorruptStore()).read("inference:m:h:f:mt:a:v:p", destination, scope=SCOPE)
    assert not destination.exists()
    assert not list(tmp_path.glob(".corrupt.generation-*"))


def test_read_rejects_listing_without_required_size(tmp_path: Path) -> None:
    store = FakeStore(champion=125.0)
    store.files_listing = {
        "files": [
            {
                "path": "kernel/rewrite/source.cu",
                "sha256": DOWNLOAD_SHA256,
                "_content": DOWNLOAD_BYTES,
                "download_url": "unused",
            }
        ]
    }
    with pytest.raises(RemoteRecipeValidationError, match="size is required"):
        RemoteRecipeClient(store).read(
            "inference:m:h:f:mt:a:v:p",
            tmp_path / "missing-size",
            scope=SCOPE,
        )


@pytest.mark.parametrize(
    "listing,match",
    [
        (
            {"files": [{"path": "../escape", "size": 1, "sha256": DOWNLOAD_SHA256}]},
            "invalid artifact path",
        ),
        (
            {"files": [{"path": "a", "size": "1", "sha256": DOWNLOAD_SHA256}]},
            "size must be an integer",
        ),
        (
            {"files": [{"path": "a", "size": -1, "sha256": DOWNLOAD_SHA256}]},
            "outside",
        ),
        (
            {
                "files": [
                    {
                        "path": "a",
                        "size": MAX_FILE_BYTES + 1,
                        "sha256": DOWNLOAD_SHA256,
                    }
                ]
            },
            "outside",
        ),
        (
            {"files": [{"path": f"f-{index}", "sha256": DOWNLOAD_SHA256} for index in range(513)]},
            "file count",
        ),
        ({"files": [{"path": "a", "size": 1}]}, "sha256"),
        (
            {"files": [{"path": "a", "sha256": DOWNLOAD_SHA256}]},
            "size is required",
        ),
        (
            {"files": [{"path": "a", "size": 1, "sha256": "A" * 64}]},
            "sha256",
        ),
    ],
)
def test_read_validates_listing_before_cleanup(
    tmp_path: Path,
    listing: dict,
    match: str,
) -> None:
    store = FakeStore(champion=125.0)
    store.files_listing = listing
    destination = tmp_path / "invalid-listing"
    destination.mkdir()
    stale = destination / "recipe.json"
    stale.write_text("preserve-on-validation-failure", encoding="utf-8")
    with pytest.raises(RemoteRecipeValidationError, match=match):
        RemoteRecipeClient(store).read(
            "inference:m:h:f:mt:a:v:p",
            destination,
            scope=SCOPE,
        )
    assert not destination.exists()
    assert not any(call[0] == "download_session" for call in store.calls)


@pytest.mark.parametrize(
    "mode,match",
    [
        ("not_object", "must be an object"),
        ("schema", "schema_version"),
        ("canonical_id", "canonical_id"),
        ("session_id", "session_id"),
        ("record_id", "record_id"),
        ("version", "revision or version"),
        ("knowledge", "knowledge"),
    ],
)
def test_bad_envelope_deactivates_destination(
    tmp_path: Path,
    mode: str,
    match: str,
) -> None:
    store = FakeStore(champion=125.0)
    if mode == "not_object":
        store.envelope = []  # type: ignore[assignment]
    elif mode == "schema":
        store.envelope["schema_version"] = 1
    elif mode == "canonical_id":
        store.envelope["canonical_id"] = "inference:wrong"
    elif mode == "session_id":
        store.envelope["session_id"] = ""
    elif mode == "record_id":
        store.envelope["record_id"] = ""
    elif mode == "version":
        store.envelope.pop("revision")
    elif mode == "knowledge":
        store.envelope["knowledge"] = []
    destination = tmp_path / f"bad-envelope-{mode}"
    destination.mkdir()
    sentinel = destination / "keep-me"
    sentinel.write_text("unchanged", encoding="utf-8")
    with pytest.raises(RemoteRecipeValidationError, match=match):
        RemoteRecipeClient(store).read(
            "inference:m:h:f:mt:a:v:p",
            destination,
            scope=SCOPE,
        )
    assert not destination.exists()
    assert not any(call[0] == "list_session_files" for call in store.calls)


def test_write_order_replace_metric_and_409_retry(tmp_path: Path) -> None:
    store = FakeStore(champion=100.0, conflict=True)

    result = _write(store, tmp_path / "files")

    names = [call[0] for call in store.calls]
    assert names[:4] == ["get_rollup", "put_dir", "replace_knowledge", "set_champion"]
    assert names[-2:] == ["get_rollup", "set_champion"]
    assert store.calls[2][3] == "replace"
    assert store.calls[2][-1] == "single_throughput"
    assert store.calls[3][-3:-1] == ("optimized_throughput", 130.0)
    assert store.calls[0][-1] == SCOPE.as_dict()
    assert store.calls[2][4] == SCOPE.as_dict()
    assert store.calls[3][-1] == SCOPE.as_dict()
    assert len([call for call in store.calls if call[0] == "replace_knowledge"]) == 1
    assert all(not str(call[1]).startswith("kernel:") for call in store.calls if len(call) > 1)
    assert store.published_knowledge is not None
    assert store.published_knowledge["value"]["patch"]["patches"] == [_OVERLAY]
    assert result.status == "written"


def test_weaker_session_skips_before_upload(tmp_path: Path) -> None:
    store = FakeStore(champion=140.0)
    result = _write(store, tmp_path / "files")
    assert result.reason == "not_better_than_champion"
    assert [call[0] for call in store.calls] == ["get_rollup"]


@pytest.mark.parametrize(
    "rollup,match",
    [
        ({}, "missing champion"),
        (
            {"sessions": [{"session_id": "candidate"}], "champion": None},
            "sessions but no champion",
        ),
        ({"sessions": [], "champion": "bad"}, "must be an object"),
    ],
)
def test_malformed_rollup_fails_closed_before_write(
    tmp_path: Path,
    rollup: dict,
    match: str,
) -> None:
    class _MalformedRollupStore(FakeStore):
        def get_rollup(self, canonical_id, *, scope=None):
            self.calls.append(("get_rollup", canonical_id, scope))
            return rollup

    store = _MalformedRollupStore()
    with pytest.raises(RemoteRecipeValidationError, match=match):
        _write(store, tmp_path / "files")
    assert [call[0] for call in store.calls] == ["get_rollup"]


def test_absent_rollup_is_treated_as_first_write(tmp_path: Path) -> None:
    class _FirstWriteStore(FakeStore):
        def get_rollup(self, canonical_id, *, scope=None):
            self.calls.append(("get_rollup", canonical_id, scope))
            return

    store = _FirstWriteStore()
    result = _write(store, tmp_path / "files")
    assert result.status == "written"
    assert [call[0] for call in store.calls] == [
        "get_rollup",
        "put_dir",
        "replace_knowledge",
        "set_champion",
    ]


def test_non_throughput_champion_metric_is_rejected(tmp_path: Path) -> None:
    store = FakeStore(champion=1.0, metric="latency_ms")
    with pytest.raises(RemoteRecipeValidationError, match="latency_ms"):
        _write(store, tmp_path / "files")
    assert [call[0] for call in store.calls] == ["get_rollup"]


def test_nonfinite_champion_value_is_rejected(tmp_path: Path) -> None:
    store = FakeStore(champion=float("nan"))
    with pytest.raises(RemoteRecipeValidationError, match="finite"):
        _write(store, tmp_path / "files")


def test_put_dir_refs_must_cover_every_uploaded_file(tmp_path: Path) -> None:
    store = FakeStore(champion=100.0)
    store.put_dir = lambda *args, **kwargs: {}  # type: ignore[method-assign]
    with pytest.raises(RemoteRecipeValidationError, match="refs mismatch"):
        _write(store, tmp_path / "files")
    assert not any(call[0] == "replace_knowledge" for call in store.calls)
