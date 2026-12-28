# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for the 7-tuple recipe-snapshot canonical_id derivation."""

from __future__ import annotations

import importlib
import sys
import types

import pytest

from hyperloom.recipe_kb.identity import (
    DEFAULT_FRAMEWORK_SLUG,
    DEFAULT_FRAMEWORK_VERSION_SLUG,
    DEFAULT_HARDWARE_SLUG,
    DEFAULT_MODEL_SLUG,
    DEFAULT_PRECISION_SLUG,
    KbTopology,
    RecipeIdentity,
    detect_framework_version,
    kb_hardware_slug,
    recipe_canonical_id,
)


def test_canonical_id_shape_is_mhfvp_with_inference_prefix() -> None:
    """``inference:{model}:{hw}:{fw}:{fwver}:{precision}:{model_type}:{arch}`` — eight segments."""
    cid = recipe_canonical_id(
        RecipeIdentity(
            model="Qwen3-30B-A3B",
            hardware="MI355X",
            framework_name="sglang",
            framework_version="0.4.5",
            precision="fp8",
        )
    )
    assert cid == "inference:qwen3-30b-a3b:mi355x:sglang:unknown_model_type:unknown_arch:0.4.5:fp8"
    assert cid.split(":") == [
        "inference",
        "qwen3-30b-a3b",
        "mi355x",
        "sglang",
        "unknown_model_type",
        "unknown_arch",
        "0.4.5",
        "fp8",
    ]


def test_canonical_id_lowercases_every_component() -> None:
    cid = recipe_canonical_id(
        RecipeIdentity(
            model="DEEPSEEK-R1",
            hardware="MI300X",
            framework_name="VLLM",
            framework_version="0.6.0+ROCM",
            precision="BF16",
        )
    )
    assert cid.startswith("inference:")
    parts = cid.split(":")[1:]
    for part in parts:
        assert part == part.lower(), part


def test_canonical_id_basenames_path_style_model() -> None:
    """A path-style ``--model`` must converge on the same canonical_id as the bare name."""
    cid_path = recipe_canonical_id(
        RecipeIdentity(
            model="/path/models/Qwen3-30B-A3B",
            hardware="mi355x",
            framework_name="sglang",
            framework_version="0.4.5",
            precision="fp8",
        )
    )
    cid_bare = recipe_canonical_id(
        RecipeIdentity(
            model="Qwen3-30B-A3B",
            hardware="mi355x",
            framework_name="sglang",
            framework_version="0.4.5",
            precision="fp8",
        )
    )
    assert cid_path == cid_bare


_QWEN_SNAPSHOT = "/mnt/hf_cache/models--Qwen--Qwen3-14B-FP8/snapshots/9a283b4a5efbc09ce247e0ae5b02b744739e525a"
_DEEPSEEK_SNAPSHOT = (
    "/mnt/hf_cache/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/314113f8a7dadb388215396ba5fbee2c610a04d6"
)


def _model_segment(model: str) -> str:
    return recipe_canonical_id(
        RecipeIdentity(model=model, hardware="mi355x", framework_name="vllm", framework_version="v", precision="fp8")
    ).split(":")[1]


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        (_QWEN_SNAPSHOT, "qwen3-14b-fp8"),
        (f"{_QWEN_SNAPSHOT}/", "qwen3-14b-fp8"),
        ("Qwen/Qwen3-14B-FP8", "qwen3-14b-fp8"),
        ("/shared_nfs/hyperloom/models/Qwen3-14B-FP8", "qwen3-14b-fp8"),
        ("Qwen3-14B-FP8", "qwen3-14b-fp8"),
        (_DEEPSEEK_SNAPSHOT, "deepseek-v4.1-flash"),
        ("/scratch/checkpoints/my-finetune", "my-finetune"),
    ],
)
def test_canonical_id_names_a_hugging_face_cache_snapshot_by_its_repo(model: str, expected: str) -> None:
    """A hub-cache snapshot's basename is a commit hash; the id names the repo, as its hub id or a local copy does."""
    assert _model_segment(model) == expected


def test_canonical_id_names_a_local_checkpoint_by_its_path_not_its_config(tmp_path) -> None:
    """A checkpoint that keeps its base model's ``_name_or_path`` is still filed under its own directory name."""
    checkpoint = tmp_path / "my-finetune"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text('{"_name_or_path": "Qwen/Qwen3-14B-FP8"}', encoding="utf-8")

    assert _model_segment(str(checkpoint)) == "my-finetune"


def test_canonical_id_is_keyword_only() -> None:
    """Positional args must raise ``TypeError`` — prevents accidental re-ordering."""
    # Splat a runtime-built arg list to keep the positional drift a runtime check.
    bad_positional_args = ["m", "h", "f", "v", "p"]
    with pytest.raises(TypeError):
        RecipeIdentity(*bad_positional_args)  # type: ignore[misc]


def test_canonical_id_normalises_whitespace_and_slashes() -> None:
    """Whitespace and embedded ``/`` inside any slug become ``_``."""
    cid = recipe_canonical_id(
        RecipeIdentity(
            model="A B",
            hardware="mi 355x",
            framework_name="sg lang",
            framework_version="0.4 5",
            precision="fp 8",
        )
    )
    assert cid == "inference:a_b:mi_355x:sg_lang:unknown_model_type:unknown_arch:0.4_5:fp_8"


def test_canonical_id_substitutes_defaults_for_each_empty_component() -> None:
    from hyperloom.recipe_kb.identity import (
        DEFAULT_MODEL_TYPE_SLUG,
        DEFAULT_ARCHITECTURES_SLUG,
    )

    cid = recipe_canonical_id(
        RecipeIdentity(
            model="",
            hardware="",
            framework_name="",
            framework_version="",
            precision="",
        )
    )
    assert cid == (
        f"inference:"
        f"{DEFAULT_MODEL_SLUG}:"
        f"{DEFAULT_HARDWARE_SLUG}:"
        f"{DEFAULT_FRAMEWORK_SLUG}:"
        f"{DEFAULT_MODEL_TYPE_SLUG}:"
        f"{DEFAULT_ARCHITECTURES_SLUG}:"
        f"{DEFAULT_FRAMEWORK_VERSION_SLUG}:"
        f"{DEFAULT_PRECISION_SLUG}"
    )


def test_canonical_id_treats_whitespace_only_as_empty() -> None:
    """Whitespace-only is logically empty — must fall back to the default slug."""
    cid = recipe_canonical_id(
        RecipeIdentity(
            model="   ",
            hardware="\t",
            framework_name="",
            framework_version="\n",
            precision="",
        )
    )
    assert DEFAULT_MODEL_SLUG in cid
    assert DEFAULT_HARDWARE_SLUG in cid
    assert DEFAULT_FRAMEWORK_VERSION_SLUG in cid


def test_canonical_id_partial_defaults_keep_explicit_components() -> None:
    """Explicit components survive verbatim; only missing slots get defaults."""
    from hyperloom.recipe_kb.identity import (
        DEFAULT_MODEL_TYPE_SLUG,
        DEFAULT_ARCHITECTURES_SLUG,
    )

    cid = recipe_canonical_id(
        RecipeIdentity(
            model="m",
            hardware="",
            framework_name="sglang",
            framework_version="",
            precision="fp8",
        )
    )
    parts = cid.split(":")
    assert parts == [
        "inference",
        "m",
        DEFAULT_HARDWARE_SLUG,
        "sglang",
        DEFAULT_MODEL_TYPE_SLUG,
        DEFAULT_ARCHITECTURES_SLUG,
        DEFAULT_FRAMEWORK_VERSION_SLUG,
        "fp8",
    ]


def test_canonical_id_defaults_empty_architecture_list() -> None:
    from hyperloom.recipe_kb.identity import DEFAULT_ARCHITECTURES_SLUG

    cid = recipe_canonical_id(
        RecipeIdentity(
            model="m",
            hardware="h",
            framework_name="sglang",
            architectures=[],
            framework_version="v",
            precision="p",
        )
    )
    assert cid.split(":")[5] == DEFAULT_ARCHITECTURES_SLUG


def test_detect_framework_version_returns_default_for_blank_framework_name() -> None:
    assert detect_framework_version("") == DEFAULT_FRAMEWORK_VERSION_SLUG
    assert detect_framework_version("   ") == DEFAULT_FRAMEWORK_VERSION_SLUG


def test_detect_framework_version_returns_default_for_unknown_framework_name() -> None:
    """Frameworks not in the allow-list never trigger an import."""
    assert detect_framework_version("not-a-real-framework_name") == (DEFAULT_FRAMEWORK_VERSION_SLUG)


def test_detect_framework_version_reads_dunder_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Synthesise a fake package and confirm ``__version__`` is read + slugged."""
    fake = types.ModuleType("vllm")
    fake.__version__ = "0.6.3+rocm"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", fake)
    assert importlib.import_module("vllm") is fake
    detected = detect_framework_version("vllm")
    assert detected == "0.6.3+rocm"


def test_detect_framework_version_falls_back_to_VERSION_constant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Falls back to ``VERSION`` when ``__version__`` is absent (PEP 396)."""
    fake = types.ModuleType("sglang")
    # No __version__ — only VERSION.
    fake.VERSION = "0.4.5"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sglang", fake)
    assert detect_framework_version("sglang") == "0.4.5"


def test_detect_framework_version_returns_default_on_import_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Import failure must not raise — the helper is best-effort."""
    monkeypatch.delitem(sys.modules, "atom", raising=False)

    real_import_module = importlib.import_module

    def _fake_import_module(name: str, *a, **kw):
        if name == "atom":
            raise ImportError("simulated: atom not installed")
        return real_import_module(name, *a, **kw)

    monkeypatch.setattr(importlib, "import_module", _fake_import_module)
    assert detect_framework_version("atom") == DEFAULT_FRAMEWORK_VERSION_SLUG


def test_detect_framework_version_strips_dunder_version_whitespace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stray-whitespace ``__version__`` must produce a well-formed slug."""
    fake = types.ModuleType("vllm")
    fake.__version__ = "  0.6.0\n"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", fake)
    assert detect_framework_version("vllm") == "0.6.0"


def test_kb_hardware_slug_default_shape_unchanged() -> None:
    """KB keys of the default shape (dense, whole card) stay byte-for-byte identical."""
    gpu = "MI300X"
    assert kb_hardware_slug(gpu, KbTopology()) == gpu
    assert kb_hardware_slug(gpu, KbTopology(ep=1, partition_mode="SPX")) == gpu


def test_kb_hardware_slug_separates_a_divided_card_from_a_whole_one() -> None:
    """SPX and CPX share a GPU type but are different machines; the key has to say so."""
    assert kb_hardware_slug("MI300X", KbTopology(partition_mode="CPX")) == "MI300X_cpx"
    assert kb_hardware_slug("MI300X", KbTopology(partition_mode="DPX")) == "MI300X_dpx"
    assert kb_hardware_slug("MI300X", KbTopology(partition_mode="QPX")) == "MI300X_qpx"


def test_kb_hardware_slug_treats_the_default_shape_as_no_shape() -> None:
    """Anything that would re-key a historical row has to be omitted, not encoded."""
    # One partition IS the whole card, so SPX must be indistinguishable from a mode nobody published.
    assert kb_hardware_slug("MI300X", KbTopology(partition_mode="SPX")) == "MI300X"
    assert kb_hardware_slug("MI300X", KbTopology(partition_mode="")) == "MI300X"
    # A mode this build does not know is not a licence to invent a key for it.
    assert kb_hardware_slug("MI300X", KbTopology(partition_mode="TPX")) == "MI300X"


def test_kb_hardware_slug_encodes_single_node_expert_parallelism() -> None:
    """``ep`` is fixed at launch and invalidates a config across splits."""
    assert kb_hardware_slug("MI300X", KbTopology(ep=8)) == "MI300X_ep8"
    assert kb_hardware_slug("MI300X", KbTopology(ep=8, partition_mode="CPX")) == "MI300X_ep8_cpx"
    # Dense is the default, so ep<=1 stays silent and keeps the historical key.
    assert kb_hardware_slug("MI300X", KbTopology(ep=1)) == "MI300X"
    assert kb_hardware_slug("MI300X", KbTopology(ep=0)) == "MI300X"


def test_recipe_canonical_id_changes_only_the_agentx_scheme() -> None:
    from hyperloom.recipe_kb.identity import (
        RecipeIdentity,
        recipe_canonical_id,
    )

    kwargs = {
        "model": "m",
        "hardware": "h",
        "framework_name": "f",
        "model_type": "mt",
        "architectures": "a",
        "framework_version": "v",
        "precision": "p",
    }
    inference = recipe_canonical_id(RecipeIdentity(**kwargs))
    agentx = recipe_canonical_id(RecipeIdentity(**kwargs), scheme="agentx")
    assert inference == "inference:m:h:f:mt:a:v:p"
    assert agentx == "agentx:m:h:f:mt:a:v:p"
    assert inference.split(":", 1)[1] == agentx.split(":", 1)[1]
