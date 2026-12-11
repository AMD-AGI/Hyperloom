# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

from pathlib import Path

import pytest

from hyperloom.common.env_safety import ENV_FILE_LIST_SEP
from hyperloom.recipe_kb.models import (
    MAX_FILE_BYTES,
    MAX_PATH_BYTES,
    Artifact,
    KnowledgeBundle,
    RecipeScope,
    RemoteRecipeValidationError,
    extract_knowledge_artifact_refs,
)


def test_bundle_rejects_path_mismatch_and_prefix(tmp_path: Path) -> None:
    source = tmp_path / "a"
    source.write_text("x", encoding="utf-8")
    bundle = KnowledgeBundle({"value": {}}, [Artifact("patch/a", source)])
    with pytest.raises(RemoteRecipeValidationError, match="absent from knowledge"):
        bundle.validate()
    bad = KnowledgeBundle({"value": {}}, [Artifact("files/patch/a", source)])
    with pytest.raises(RemoteRecipeValidationError, match="files/ prefix"):
        bad.validate()
    missing = KnowledgeBundle({"value": {"patch": {"patches": ["patch/missing.patch"]}}})
    with pytest.raises(RemoteRecipeValidationError, match="missing artifacts"):
        missing.validate()


def test_mixed_slash_free_text_is_not_treated_as_an_artifact_ref(
    tmp_path: Path,
) -> None:
    source = tmp_path / "accepted.patch"
    source.write_text("diff", encoding="utf-8")
    ref = "patch/patches/accepted.patch"
    knowledge = {
        "value": {
            "patch": {
                "patches": [ref],
                "note": "see notes at a/b\\c",
            }
        }
    }

    assert extract_knowledge_artifact_refs(knowledge, [ref]) == {ref}
    KnowledgeBundle(knowledge, [Artifact(ref, source)]).validate()


def test_artifact_rejects_symlink_and_oversized_file(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.write_text("x", encoding="utf-8")
    link = tmp_path / "link"
    link.symlink_to(source)
    with pytest.raises(RemoteRecipeValidationError, match="symlink"):
        Artifact("patch/link", link).validate()
    oversized = tmp_path / "oversized"
    with oversized.open("wb") as handle:
        handle.truncate(MAX_FILE_BYTES + 1)
    with pytest.raises(RemoteRecipeValidationError, match="limit"):
        Artifact("patch/oversized", oversized).validate()


def test_path_limit_and_strict_json_validation(tmp_path: Path) -> None:
    source = tmp_path / "source-json"
    source.write_text("x", encoding="utf-8")
    with pytest.raises(RemoteRecipeValidationError, match="1024-byte"):
        Artifact("x" * (MAX_PATH_BYTES + 1), source).validate()
    with pytest.raises(RemoteRecipeValidationError, match="strict JSON"):
        KnowledgeBundle({"bad": float("nan")}).validate()


@pytest.mark.parametrize(
    ("scope", "match"),
    [
        (RecipeScope("native", 8, 64, 1024, 256), "unsupported kernel_optimizer"),
        (RecipeScope("forge", 0, 64, 1024, 256), "tp/conc must be positive"),
        (RecipeScope("forge", 8, 64, 1024, None), "present together"),
        (RecipeScope("forge", 8, 64, 0, 256), "isl/osl must be positive"),
    ],
)
def test_a_scope_the_store_cannot_partition_on_is_refused(scope: RecipeScope, match: str) -> None:
    with pytest.raises(RemoteRecipeValidationError, match=match):
        scope.validate()


def test_a_scope_without_isl_and_osl_belongs_to_the_agentx_scheme() -> None:
    inference = RecipeScope("geak", 8, 64, 1024, 256)
    agentx = RecipeScope("forge", 8, 64)

    inference.validate()
    agentx.validate()

    assert (inference.identity_scheme, agentx.identity_scheme) == ("inference", "agentx")
    assert inference.as_dict() == {"kernel_optimizer": "geak", "tp": 8, "conc": 64, "isl": 1024, "osl": 256}
    assert agentx.as_dict() == {"kernel_optimizer": "forge", "tp": 8, "conc": 64}


def test_each_uploaded_element_of_a_config_file_env_list_is_a_ref() -> None:
    refs = ["kernel/gemm/artifacts/gemm_bf16.csv", "kernel/gemm/artifacts/gemm_fp8.csv"]
    knowledge = {"value": {"config": {"extra_envs": {"AITER_CONFIG_GEMM_BF16": ENV_FILE_LIST_SEP.join(refs)}}}}

    assert extract_knowledge_artifact_refs(knowledge, refs) == set(refs)
    assert extract_knowledge_artifact_refs(knowledge, refs[:1]) == {refs[0]}
    assert extract_knowledge_artifact_refs(knowledge) == set()
