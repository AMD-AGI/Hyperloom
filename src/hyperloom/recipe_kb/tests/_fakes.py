# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A KB Store that records its calls and serves one current Hyperloom Recipe View, and that Recipe's knowledge."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from hyperloom.recipe_kb.document import CURRENT_KNOWLEDGE_SCHEMA_VERSION, RECORD_KIND_HYPERLOOM_RECIPE
from hyperloom.recipe_kb.models import RecipeScope
from hyperloom_common.kb_store import KBStoreError

DOWNLOAD_BYTES = b"verified artifact"
DOWNLOAD_SHA256 = hashlib.sha256(DOWNLOAD_BYTES).hexdigest()
SCOPE = RecipeScope("forge", 8, 64, 1024, 256)


class FakeStore:
    def __init__(
        self,
        *,
        champion: float = 0.0,
        conflict: bool = False,
        metric: str | None = "optimized_throughput",
    ) -> None:
        self.champion = champion
        self.conflict = conflict
        self.metric = metric
        self.calls: list[tuple] = []
        self.published_knowledge: dict | None = None
        self.uploaded_paths: set[str] = set()
        self.files_listing: dict = {
            "files": [
                {
                    "path": "kernel/rewrite/verified.bin",
                    "size": len(DOWNLOAD_BYTES),
                    "sha256": DOWNLOAD_SHA256,
                    "_content": DOWNLOAD_BYTES,
                }
            ]
        }
        self.envelope = {
            "schema_version": 2,
            "record_id": "record-1",
            "revision": 7,
            "canonical_id": "inference:m:h:f:mt:a:v:p",
            "session_id": "champion-session",
            "scope": SCOPE.as_dict(),
            "view": {
                "source": "current",
                "replayable": True,
                "replay_disabled_reason": None,
            },
            "artifacts": {
                "file_count": 1,
                "files": [
                    {
                        "path": "kernel/rewrite/verified.bin",
                        "size": len(DOWNLOAD_BYTES),
                        "sha256": DOWNLOAD_SHA256,
                    }
                ],
            },
            "knowledge": {
                "knowledge_schema_version": CURRENT_KNOWLEDGE_SCHEMA_VERSION,
                "record_kind": RECORD_KIND_HYPERLOOM_RECIPE,
                "optimized_throughput": 125.0,
                "validated_e2e_gain": 25.0,
                "workload_shape": {
                    "tp": 8,
                    "conc": 64,
                    "isl": 1024,
                    "osl": 256,
                },
                "provenance": {"kernel_optimizer": "forge"},
                "value": {
                    "kernel": {
                        "gemm": {},
                        "fusion": {},
                        "rewrite": {},
                    },
                    "config": {
                        "extra_server_args": "--page-size 32",
                        "extra_envs": {"A": "1"},
                    },
                    "patch": {},
                },
                "lessons": [{"statement": "x"}],
            },
        }

    def get_rollup(self, canonical_id, *, scope=None):
        self.calls.append(("get_rollup", canonical_id, scope))
        champion = {"session_id": "champion-session", "value": self.champion}
        if self.metric is not None:
            champion["metric"] = self.metric
        return {"champion": champion}

    def get_hyperloom_recipe_view(self, canonical_id, *, scope=None):
        self.calls.append(("get_hyperloom_recipe_view", canonical_id, scope))
        return self.envelope

    def put_dir(self, canonical_id, session_id, files_dir):
        self.calls.append(("put_dir", canonical_id, session_id, Path(files_dir)))
        root = Path(files_dir)
        self.uploaded_paths = {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}
        return {
            path.relative_to(root).as_posix(): f"kb://{path.relative_to(root).as_posix()}"
            for path in root.rglob("*")
            if path.is_file()
        }

    def replace_knowledge(
        self,
        canonical_id,
        session_id,
        knowledge,
        *,
        scope=None,
        objective_schema="",
    ):
        self.calls.append(
            (
                "replace_knowledge",
                canonical_id,
                session_id,
                "replace",
                scope,
                objective_schema,
            )
        )
        self.published_knowledge = json.loads(json.dumps(knowledge))

    def set_champion(self, canonical_id, session_id, *, metric, value, scope=None):
        self.calls.append(("set_champion", canonical_id, session_id, metric, value, scope))
        if self.conflict:
            self.conflict = False
            self.champion = value - 1
            raise KBStoreError("POST champion -> HTTP 409: write_conflict")

    def list_session_files(self, canonical_id, session_id):
        self.calls.append(("list_session_files", canonical_id, session_id))
        return self.files_listing

    def download_session(self, canonical_id, session_id, destination, *, listing=None):
        self.calls.append(("download_session", canonical_id, session_id, listing))
        files_root = Path(destination) / "files"
        files_root.mkdir(parents=True)
        for entry in self.files_listing.get("files") or []:
            target = files_root / str(entry.get("path") or "")
            target.parent.mkdir(parents=True, exist_ok=True)
            content = entry.get("_content", DOWNLOAD_BYTES)
            if isinstance(content, str):
                content = content.encode()
            target.write_bytes(content)
        (Path(destination) / "values.json").write_text("stale", encoding="utf-8")
        (Path(destination) / "manifest.json").write_text("stale", encoding="utf-8")
        return []


def current_knowledge(*, timeline: list[str] | None = None) -> dict:
    return {
        "knowledge_schema_version": CURRENT_KNOWLEDGE_SCHEMA_VERSION,
        "record_kind": RECORD_KIND_HYPERLOOM_RECIPE,
        "optimized_throughput": 10.0,
        "validated_e2e_gain": 2.0,
        "value": {
            "config": {
                "extra_server_args": "--page-size 32",
                "extra_envs": {"CURRENT": "1"},
            },
            "patch": {"patches": list(timeline or [])},
            "kernel": {"gemm": {}, "fusion": {}, "rewrite": {}},
        },
    }
