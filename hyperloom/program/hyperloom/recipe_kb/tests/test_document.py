# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import pytest

from hyperloom.recipe_kb.document import RECORD_KIND_HYPERLOOM_RECIPE, has_replay_material, knowledge_to_warm_recipe
from hyperloom.recipe_kb.models import RemoteRecipeValidationError
from hyperloom.recipe_kb.tests._fakes import current_knowledge


def test_provenance_alone_is_not_replay_material() -> None:
    """Provenance describes the overlays; without one there is nothing to replay."""
    assert not has_replay_material(
        {
            "value": {
                "config": {},
                "patch": {"provenance": [{"stack_index": 0, "complete": True}]},
                "kernel": {},
            }
        }
    )
    assert has_replay_material(
        {
            "value": {
                "config": {},
                "patch": {"patches": ["patch/overlays/000000/00-fix.patch"]},
                "kernel": {},
            }
        }
    )


def test_current_contract_projection_happy_path() -> None:
    row = knowledge_to_warm_recipe(
        {
            "schema_version": 2,
            "canonical_id": "inference:m:h:f:mt:a:v:p",
            "session_id": "s",
            "knowledge": current_knowledge(),
        }
    )
    assert "best_config" not in row
    assert "patch_timeline" not in row
    assert row["record_kind"] == RECORD_KIND_HYPERLOOM_RECIPE


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("knowledge_schema_version", None, "knowledge_schema_version"),
        ("knowledge_schema_version", 2, "knowledge_schema_version"),
        ("knowledge_schema_version", True, "knowledge_schema_version"),
        ("knowledge_schema_version", "1", "knowledge_schema_version"),
        ("record_kind", None, "record_kind"),
        ("record_kind", "other", "record_kind"),
    ],
)
def test_current_contract_rejects_missing_or_wrong_identity_fields(
    field: str,
    value: object,
    match: str,
) -> None:
    knowledge = current_knowledge()
    if value is None:
        knowledge.pop(field)
    else:
        knowledge[field] = value
    with pytest.raises(RemoteRecipeValidationError, match=match):
        knowledge_to_warm_recipe(knowledge)


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("config", None, "value.config"),
        ("patch", None, "value.patch"),
        ("patch", {"patches": "notalist"}, "flat string list"),
        ("patch", {"patches": [{"patch": "x"}]}, "flat string list"),
        ("kernel", None, "value.kernel"),
    ],
)
def test_current_contract_rejects_missing_required_value_fields(
    field: str,
    value: object,
    match: str,
) -> None:
    knowledge = current_knowledge()
    if value is None:
        knowledge["value"].pop(field)
    else:
        knowledge["value"][field] = value
    with pytest.raises(RemoteRecipeValidationError, match=match):
        knowledge_to_warm_recipe(knowledge)


def test_kernel_material_is_replay_material_only_when_a_column_holds_something() -> None:
    def view(kernel: dict) -> dict:
        return {"value": {"config": {}, "patch": {}, "kernel": kernel}}

    assert has_replay_material(view({"gemm": {"optimizations": [{"artifact_path": "kernel/gemm/tuned.csv"}]}}))
    assert not has_replay_material(view({"gemm": {"optimizations": []}, "fusion": {"items": []}, "rewrite": {}}))
    assert not has_replay_material({"value": {}})


@pytest.mark.parametrize(
    ("value", "match"),
    [
        (None, "missing value"),
        ({"config": {}, "patch": {"patches": ["../escape.patch"]}, "kernel": {}}, "invalid artifact path"),
        ({"config": {}, "patch": {"patches": ["/absolute.patch"]}, "kernel": {}}, "invalid artifact path"),
    ],
)
def test_current_contract_rejects_a_missing_value_or_an_unsafe_patch_ref(value: object, match: str) -> None:
    knowledge = current_knowledge()
    if value is None:
        knowledge.pop("value")
    else:
        knowledge["value"] = value
    with pytest.raises(RemoteRecipeValidationError, match=match):
        knowledge_to_warm_recipe(knowledge)


def test_the_warm_row_carries_each_positive_published_shape_dimension() -> None:
    knowledge = current_knowledge()
    knowledge["workload_shape"] = {"tp": 8, "conc": "64", "ep": 0, "partitions": 2, "batch": 3}

    row = knowledge_to_warm_recipe({"knowledge": knowledge})

    assert {key: row[key] for key in ("tp", "conc", "partitions")} == {"tp": 8, "conc": 64, "partitions": 2}
    assert "ep" not in row
    assert "batch" not in row
