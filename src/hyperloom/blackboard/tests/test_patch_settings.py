# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The tuning values a recipe's patches read from the environment: what counts as one, and the line a brief gives it."""

from __future__ import annotations

import pytest

from hyperloom.blackboard.patch_settings import PatchScan, PatchSetting, scan_patch, setting_lines
from hyperloom.contracts.recipe import ComponentPatches, LaunchConfig, PatchRef, Recipe

IMAGE = "sha256:" + "a" * 64
READ = '    min_tokens = int(os.environ.get("HL_MIN_TOKENS", "4096"))'


def _diff(target: str, *added: str, removed: tuple[str, ...] = ()) -> str:
    lines = [*(f"-{line}" for line in removed), *(f"+{line}" for line in added)]
    return f"--- a/{target}\n+++ b/{target}\n@@ -1,{len(removed)} +1,{len(added)} @@\n" + "\n".join(lines) + "\n"


def _recipe(*stacks: tuple[str, tuple[str, ...]], envs: dict[str, str] | None = None) -> Recipe:
    """A recipe whose components each carry the patches named, a patch's name standing for its sha256."""

    components = tuple(
        ComponentPatches(
            component,
            f"https://example.test/{component}",
            "f" * 40,
            tuple(PatchRef(f"patch/{component}/{name}.patch", name * 64) for name in names),
        )
        for component, names in stacks
    )
    return Recipe(IMAGE, LaunchConfig(envs=envs or {}), components)


@pytest.mark.parametrize(
    ("line", "found"),
    [
        (READ, PatchSetting("HL_MIN_TOKENS", "4096")),
        ('    splits = int(os.getenv("HL_SPLITS", 8))', PatchSetting("HL_SPLITS", "8")),
        ('    share = float(os.environ.get("HL_RESERVE_SHARE", "0.25"))', PatchSetting("HL_RESERVE_SHARE", "0.25")),
        ("    HL_RESERVE_MB_PER_TOKEN = EnvFloat(1.5)", PatchSetting("HL_RESERVE_MB_PER_TOKEN", "1.5")),
        ("    SGLANG_HEADS_PER_BLOCK: EnvInt = EnvInt(None)", PatchSetting("SGLANG_HEADS_PER_BLOCK", "None")),
    ],
)
def test_a_numeric_value_a_patch_reads_from_the_environment_is_a_setting(line: str, found: PatchSetting) -> None:
    assert scan_patch(_diff("pkg/kernel.py", line)) == PatchScan((found,))


@pytest.mark.parametrize(
    ("line", "found"),
    [
        ('    splits = int(os.getenv("HL_SPLITS", "1"))', PatchSetting("HL_SPLITS", "1")),
        ("    HL_SPLITS = EnvInt(1)", PatchSetting("HL_SPLITS", "1")),
        ('    floor = int(os.environ.get("HL_MIN_TOKENS", 0))', PatchSetting("HL_MIN_TOKENS", "0")),
        ("    HL_MIN_TOKENS = EnvInt(0)", PatchSetting("HL_MIN_TOKENS", "0")),
        ('    if os.environ.get("HL_FUSED_INTER", "0") == "1":', PatchSetting("HL_FUSED_INTER", "0")),
    ],
)
def test_a_default_of_0_or_1_is_a_setting_like_any_other_however_it_is_read(line: str, found: PatchSetting) -> None:
    """It may be a switch, or a count or a threshold that starts there: the read does not say which, so the brief
    lists it and its reader tells them apart."""

    assert scan_patch(_diff("pkg/kernel.py", line)) == PatchScan((found,))


def test_a_read_written_over_several_lines_is_a_setting() -> None:
    call = (
        "    window = int(",
        "        os.environ.get(",
        '            "HL_DRAFT_WINDOW",',
        '            "512",',
        "        )",
        "    )",
    )

    assert scan_patch(_diff("pkg/draft.py", *call)).added == (PatchSetting("HL_DRAFT_WINDOW", "512"),)


@pytest.mark.parametrize(
    "line",
    [
        "SPLIT_KV_THRESHOLD = 8192",
        "_FP8_WIDE_HEAD_TILE_MIN_TOKENS = 1024",
        "WARP_SIZE = 64",
        "PAGE_SIZE = 16",
        "MIN_TORCH_VERSION = (2, 4)",
        "_WIDE_TILE_MIN_TOKENS = envs.SGLANG_WIDE_TILE_MIN_TOKENS.get()",
        '    table = os.environ.get("HL_TABLE", "tuned.csv")',
        '    on = os.environ.get("HL_FAST_PATH", "true")',
        '    os.environ.setdefault("HL_MIN_TOKENS", "4096")',
        "    HL_FAST_PATH = EnvBool(False)",
        '    HL_DTYPE = EnvStr("bfloat16")',
    ],
)
def test_a_constant_and_a_setting_that_is_no_number_are_not_settings(line: str) -> None:
    """A constant's name cannot tell a tuning value from a fact of the hardware, so none is taken for a setting."""

    assert scan_patch(_diff("pkg/kernel.py", line)) == PatchScan()


@pytest.mark.parametrize(
    "target", ["pkg/tests/test_kernel.py", "tests/conftest.py", "pkg/test_kernel.py", "pkg/kernel.cpp"]
)
def test_only_python_the_server_runs_is_read(target: str) -> None:
    assert scan_patch(_diff(target, READ)) == PatchScan()


def test_a_patch_names_the_settings_its_removed_lines_defined_also_in_a_file_it_deletes() -> None:
    edited = _diff("pkg/kernel.py", removed=(READ,))
    deleted = f"--- a/pkg/old.py\n+++ /dev/null\n@@ -1,1 +0,0 @@\n-{READ}\n"

    assert scan_patch(edited) == scan_patch(deleted) == PatchScan(removed=frozenset({"HL_MIN_TOKENS"}))


def test_a_recipes_settings_are_listed_by_name_with_their_default_their_component_and_what_the_recipe_sets() -> None:
    scans = {
        "a" * 64: scan_patch(_diff("pkg/kernel.py", READ, "    HL_HEADS = EnvInt(None)")),
        "b" * 64: scan_patch(_diff("aiter/ops.py", '    splits = int(os.getenv("AITER_SPLITS", "8"))')),
    }
    recipe = _recipe(("sglang", ("a",)), ("aiter", ("b",)), envs={"HL_MIN_TOKENS": "2048", "OTHER": "1"})

    assert setting_lines(recipe, scans) == (
        "AITER_SPLITS: default 8 in a patch of aiter; the recipe does not set it",
        "HL_HEADS: no default in a patch of sglang; the recipe does not set it",
        "HL_MIN_TOKENS: default 4096 in a patch of sglang; the recipe sets 2048",
    )
    assert setting_lines(_recipe(), {}) == ()


def test_a_later_patch_of_the_stack_changes_a_settings_default_or_removes_it() -> None:
    first = scan_patch(_diff("pkg/kernel.py", READ, '    splits = int(os.getenv("HL_SPLITS", "8"))'))
    retuned = scan_patch(_diff("pkg/kernel.py", READ.replace("4096", "1024"), removed=(READ,)))
    dropped = scan_patch(_diff("pkg/kernel.py", "    min_tokens = 1024", removed=(READ.replace("4096", "1024"),)))
    scans = {"a" * 64: first, "b" * 64: retuned, "c" * 64: dropped}

    assert setting_lines(_recipe(("sglang", ("a", "b"))), scans) == (
        "HL_MIN_TOKENS: default 1024 in a patch of sglang; the recipe does not set it",
        "HL_SPLITS: default 8 in a patch of sglang; the recipe does not set it",
    )
    assert setting_lines(_recipe(("sglang", ("a", "b", "c"))), scans) == (
        "HL_SPLITS: default 8 in a patch of sglang; the recipe does not set it",
    )
