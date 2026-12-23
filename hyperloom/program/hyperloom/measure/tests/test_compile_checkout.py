# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A component is found by what its layout lies over: its installed package, the pinned checkout of its upstream
that ``FRAMEWORK_REPO_PATH`` names, or the session's snapshot of the operator's checkout. A checkout's files are measured
only by a native build, so a compile without one refuses a patch to any of them, naming the path, and never looks for a
package that is not there. A snapshot's root is laid in every test, patched or not."""

from __future__ import annotations

from pathlib import Path

import pytest

from hyperloom.contracts.recipe import RecipeDelta
from hyperloom.measure.compile import (
    COMPONENT_LAYOUTS,
    EnvironmentCompiler,
    LocalBlobStore,
    PatchApplyError,
    UnsupportedComponentError,
    locate_installed_package,
    locate_source,
)
from hyperloom.common.outside_facts.component_layout import ComponentLayoutSpec
from hyperloom.measure.tests._recipes import IMAGE, git_patch, put_patch, recipe_with, write_tree
from hyperloom.measure.tests._user_trees import CUSTOM, operator_checkout, snapshot
from hyperloom.measure.user_tree import USER_TREE_ENV, UserTree

LLAMACPP = COMPONENT_LAYOUTS["llamacpp"]
CHECKOUT_FILES = {
    "ggml/src/ggml-cuda/mmq.cuh": "a\n",
    "src/llama.cpp": "a\n",
    "include/llama.h": "a\n",
    "common/common.cpp": "a\n",
    "tools/server/server.cpp": "a\n",
    "docs/build.md": "a\n",
}


@pytest.fixture()
def checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = write_tree(tmp_path / "llama.cpp", CHECKOUT_FILES)
    monkeypatch.setenv("FRAMEWORK_REPO_PATH", str(root))
    return root


def test_a_checkout_layout_is_found_at_the_framework_checkout(checkout):
    found = locate_source(LLAMACPP)

    assert (found.import_name, found.path, found.dist_name, found.dist_version) == (
        "llamacpp",
        checkout.resolve(),
        None,
        None,
    )


def test_a_package_layout_is_found_where_the_image_installs_it(checkout):
    layout = ComponentLayoutSpec.single("pytest", "pytest")

    assert locate_source(layout) == locate_installed_package(layout)


def test_a_checkout_is_not_found_when_no_framework_checkout_is_named(monkeypatch):
    monkeypatch.delenv("FRAMEWORK_REPO_PATH", raising=False)

    with pytest.raises(UnsupportedComponentError, match="FRAMEWORK_REPO_PATH names none"):
        locate_source(LLAMACPP)


def test_a_framework_checkout_of_another_project_is_not_the_components(tmp_path, monkeypatch):
    other = write_tree(tmp_path / "sglang", {"python/sglang/__init__.py": "", "src/x.c": ""})
    monkeypatch.setenv("FRAMEWORK_REPO_PATH", str(other))

    with pytest.raises(
        UnsupportedComponentError, match=r"is not a checkout of llamacpp: it has no \['ggml', 'include'"
    ):
        locate_source(LLAMACPP)


@pytest.mark.parametrize(
    ("path", "message"),
    [
        ("ggml/src/ggml-cuda/mmq.cuh", "is a native or binary file (ggml/*)"),
        ("docs/build.md", "is outside the installed package (ggml/, src/, include/, common/, tools/server/)"),
    ],
)
def test_a_compile_without_native_builds_refuses_every_change_to_a_checkout(tmp_path, checkout, path, message):
    blobs = LocalBlobStore(tmp_path / "blobs")
    patch = git_patch(tmp_path / "up", {path: "a\n"}, {path: "b\n"})
    recipe = recipe_with((put_patch(blobs, "p.patch", patch),), component="llamacpp")

    with pytest.raises(PatchApplyError) as refused:
        EnvironmentCompiler(blobs=blobs, active_image_digest=IMAGE).compile(recipe, RecipeDelta())

    assert f"{path!r} {message}" in str(refused.value)


@pytest.fixture()
def user_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> UserTree:
    """A session's snapshot of an operator's checkout, which the checkout no longer matches."""
    checkout = operator_checkout(tmp_path, {"run.py": "steps = 1\n", "csrc/ops.cu": "a\n"})
    tree = snapshot(checkout, tmp_path / "user-tree")
    (checkout / "run.py").write_text("steps = 9\n")
    monkeypatch.setenv(USER_TREE_ENV, str(tree.directory))
    monkeypatch.setenv("FRAMEWORK_REPO_PATH", str(checkout))
    return tree


def _compile_custom(tmp_path: Path, before: dict[str, str], after: dict[str, str]) -> tuple:
    blobs = LocalBlobStore(tmp_path / "blobs")
    patches = (put_patch(blobs, "p.patch", git_patch(tmp_path / "up", before, after)),) if after else ()
    return (
        EnvironmentCompiler(blobs=blobs, active_image_digest=IMAGE)
        .compile(recipe_with(patches, component=CUSTOM), RecipeDelta())
        .roots
    )


def test_a_tree_layout_is_found_at_the_session_s_snapshot_never_at_the_operator_s_checkout(user_tree, monkeypatch):
    found = locate_source(COMPONENT_LAYOUTS[CUSTOM])

    assert (found.path, found.dist_name, found.dist_version) == (user_tree.path, "custom_tree", user_tree.sha256)
    monkeypatch.delenv(USER_TREE_ENV)
    with pytest.raises(UnsupportedComponentError, match="names no snapshot of the operator's checkout"):
        locate_source(COMPONENT_LAYOUTS[CUSTOM])


def test_every_test_of_a_tree_lays_its_root_and_a_patch_applies_to_the_snapshot(tmp_path, user_tree):
    (base,) = _compile_custom(tmp_path, {}, {})
    (patched,) = _compile_custom(tmp_path, {"run.py": "steps = 1\n"}, {"run.py": "steps = 2\n"})

    assert (base.kind, base.import_name, base.dist_name, base.dist_version, base.entries) == (
        "tree",
        "custom_tree",
        "custom_tree",
        user_tree.sha256,
        (),
    )
    assert patched.kind == "tree" and [(entry.path, entry.op) for entry in patched.entries] == [("run.py", "upsert")]


def test_a_change_to_a_native_file_of_a_tree_is_refused(tmp_path, user_tree):
    with pytest.raises(PatchApplyError, match=r"'csrc/ops.cu' is a native or binary file \(\*\.cu\)"):
        _compile_custom(tmp_path, {"csrc/ops.cu": "a\n"}, {"csrc/ops.cu": "b\n"})
