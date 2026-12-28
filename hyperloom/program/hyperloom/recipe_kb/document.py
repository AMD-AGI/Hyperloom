# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The current Hyperloom Recipe contract as a reader sees it: its version, its validation and the warm-row projection."""

from __future__ import annotations

from typing import Any, Final, Mapping

from hyperloom_common.coerce import optional_positive_int, to_float, to_mapping

from .models import (
    CONFIG_SECTION,
    KERNEL_SECTION,
    PATCH_SECTION,
    RECIPE_SECTIONS,
    RemoteRecipeValidationError,
    validate_relative_path,
)

CURRENT_KNOWLEDGE_SCHEMA_VERSION = 1
RECORD_KIND_HYPERLOOM_RECIPE = "hyperloom_recipe"

#: Every dimension either supported identity scheme may place in its scope.
_SCOPE_SHAPE_KEYS: Final[tuple[str, ...]] = ("tp", "conc", "isl", "osl")

#: Every key ``workload_shape`` can publish. :func:`knowledge_to_warm_recipe` projects exactly these onto the warm
#: row, derived from the writer so the projection cannot quietly drop a dimension the writer started publishing.
SHAPE_KEYS: Final[tuple[str, ...]] = (*_SCOPE_SHAPE_KEYS, "ep", "partitions")


def has_replay_material(document: Mapping[str, Any]) -> bool:
    """Report nonempty config, patch, or kernel material from a View."""
    knowledge = to_mapping(document.get("knowledge")) or dict(document)
    value = to_mapping(knowledge.get("value"))
    if not value:
        return False
    config = to_mapping(value.get(CONFIG_SECTION))
    if str(config.get("extra_server_args") or "").strip() or to_mapping(config.get("extra_envs")):
        return True
    # ``provenance`` is deliberately not consulted: it describes the overlays rather than being replayable itself.
    patches = to_mapping(value.get(PATCH_SECTION)).get("patches")
    if isinstance(patches, list) and patches:
        return True

    def _nonempty(raw: Any) -> bool:
        if isinstance(raw, Mapping):
            return any(_nonempty(item) for item in raw.values())
        if isinstance(raw, (list, tuple, set)):
            return any(_nonempty(item) for item in raw)
        return bool(raw)

    return _nonempty(value.get(KERNEL_SECTION))


def _validate_current_recipe(knowledge: Mapping[str, Any]) -> None:
    """Refuse a record that is not the current Hyperloom Recipe contract."""
    version = knowledge.get("knowledge_schema_version")
    if not isinstance(version, int) or isinstance(version, bool) or version != CURRENT_KNOWLEDGE_SCHEMA_VERSION:
        raise RemoteRecipeValidationError(
            "record knowledge_schema_version does not match the current "
            f"Hyperloom contract ({CURRENT_KNOWLEDGE_SCHEMA_VERSION})"
        )
    if knowledge.get("record_kind") != RECORD_KIND_HYPERLOOM_RECIPE:
        raise RemoteRecipeValidationError(f"record_kind must be {RECORD_KIND_HYPERLOOM_RECIPE!r}")
    raw_value = knowledge.get("value")
    if not isinstance(raw_value, Mapping):
        raise RemoteRecipeValidationError("current Recipe is missing value")
    value = dict(raw_value)
    for section in RECIPE_SECTIONS:
        if not isinstance(value.get(section), Mapping):
            raise RemoteRecipeValidationError(f"current Recipe is missing value.{section}")
    raw_patches = to_mapping(value.get(PATCH_SECTION)).get("patches") or []
    if not isinstance(raw_patches, list) or not all(isinstance(ref, str) for ref in raw_patches):
        raise RemoteRecipeValidationError(f"current Recipe value.{PATCH_SECTION}.patches must be a flat string list")
    for ref in raw_patches:
        validate_relative_path(ref)


def knowledge_to_warm_recipe(document: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and project the current Hyperloom Recipe contract for PRELUDE."""
    knowledge = to_mapping(document.get("knowledge")) or dict(document)
    _validate_current_recipe(knowledge)
    session_id = str(document.get("session_id") or "")
    validated_gain = to_float(knowledge.get("interactivity_gain_pct", knowledge.get("validated_e2e_gain")), 0.0)
    view = to_mapping(document.get("view"))
    replayable = view.get("replayable") is not False
    row = {
        "canonical_id": str(document.get("canonical_id") or ""),
        "best_throughput": to_float(knowledge.get("optimized_throughput"), 0.0),
        "validated_gain_pct": validated_gain,
        "what_worked": list(knowledge.get("what_worked") or []),
        "what_failed": list(knowledge.get("what_failed") or []),
        "remaining_gaps": list(knowledge.get("remaining_gaps") or []),
        "lessons": list(knowledge.get("lessons") or []),
        "pitfalls": list(knowledge.get("pitfalls") or []),
        "sessions": ([{"session_id": session_id, "gain_pct": validated_gain}] if session_id else []),
        "provenance": to_mapping(knowledge.get("provenance")),
        "gfx_arch": str(knowledge.get("gfx_arch") or ""),
        "remote_session_id": session_id,
        "remote_schema_version": int(document.get("schema_version") or 2),
        "knowledge_schema_version": CURRENT_KNOWLEDGE_SCHEMA_VERSION,
        "record_kind": RECORD_KIND_HYPERLOOM_RECIPE,
        "view": view,
        "view_source": str(view.get("source") or "current"),
        "replayable": replayable,
        "replay_material_available": (replayable and has_replay_material(document)),
        "replay_disabled_reason": str(view.get("replay_disabled_reason") or ""),
    }
    for key, value in to_mapping(knowledge.get("workload_shape")).items():
        if key in SHAPE_KEYS:
            resolved = optional_positive_int(value)
            if resolved is not None:
                row[key] = resolved
    return row


__all__ = [
    "CURRENT_KNOWLEDGE_SCHEMA_VERSION",
    "RECORD_KIND_HYPERLOOM_RECIPE",
    "SHAPE_KEYS",
    "has_replay_material",
    "knowledge_to_warm_recipe",
]
