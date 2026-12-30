# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from hyperloom.contracts.measurement import AttachmentRef
from hyperloom.contracts.recipe import (
    ComponentChange,
    ConfigDelta,
    KernelArtifact,
    KernelKind,
    PatchRef,
    Recipe,
    RecipeDelta,
    RecipeError,
)
from hyperloom.measure.compile import (
    BaseImageMismatchError,
    BlobError,
    CompileError,
    EnvironmentCompiler,
    KernelLoadError,
    LocalBlobStore,
    PackageBase,
    PatchApplyError,
    UnsupportedComponentError,
    locate_installed_package,
    patch_targets,
)
from hyperloom.common.outside_facts.component_layout import ComponentLayoutSpec
from hyperloom.measure.attachments import place_attachments, substitute
from hyperloom.measure.framework.rows import DEFAULT_TABLE_PLACEHOLDER
from hyperloom.measure.spec import Attachment
from hyperloom.measure.tests._recipes import IMAGE, PREFIX, git_patch, put_patch, recipe_with, sha, write_tree
from hyperloom.measure.tests.tunableop_table import NODE_CARDS, TUNABLEOP_ENV, TUNABLEOP_TABLE, tunableop_reads

OLD_A = "def f():\n    return 1\n\n\ndef g():\n    return 2\n"
NEW_A = "def f():\n    return 10\n\n\ndef g():\n    return 2\n"


@pytest.fixture()
def blobs(tmp_path: Path) -> LocalBlobStore:
    return LocalBlobStore(tmp_path / "blobs")


@pytest.fixture()
def base(tmp_path: Path) -> PackageBase:
    root = write_tree(tmp_path / "image" / "sglang", {"srt/a.py": OLD_A, "srt/old.py": "x = 1\n", "__init__.py": ""})
    return PackageBase("sglang", root, "sglang", "0.5.4")


def locator_for(base: PackageBase, calls: list[ComponentLayoutSpec] | None = None):
    def locate(layout: ComponentLayoutSpec) -> PackageBase:
        if calls is not None:
            calls.append(layout)
        return base

    return locate


def compile_with(recipe, delta, blobs, base):
    return EnvironmentCompiler(blobs=blobs, active_image_digest=IMAGE, locator=locator_for(base)).compile(recipe, delta)


def patch_of(tmp_path: Path, name: str, before, after) -> bytes:
    prefixed = lambda files: {f"{PREFIX}/{rel}": text for rel, text in files.items()}  # noqa: E731
    return git_patch(tmp_path / name, prefixed(before), prefixed(after))


def test_patch_becomes_an_upsert_entry_and_the_base_stays_untouched(tmp_path, blobs, base):
    patch = patch_of(tmp_path, "p1", {"srt/a.py": OLD_A}, {"srt/a.py": NEW_A})
    recipe = recipe_with((put_patch(blobs, "a.patch", patch),))

    env = compile_with(recipe, RecipeDelta(), blobs, base)

    (root,) = env.roots
    assert (root.id, root.import_name, root.dist_version) == ("sglang", "sglang", "0.5.4")
    (entry,) = root.entries
    assert (entry.path, entry.op, entry.mode) == ("srt/a.py", "upsert", "0644")
    assert blobs.get(entry.blob) == NEW_A.encode()
    assert (base.path / "srt/a.py").read_text() == OLD_A
    assert env.to_document()["roots"][0]["entries"][0]["blob"] == f"sha256:{sha(NEW_A.encode())}"


def test_stack_applies_in_order_and_records_creates_and_deletes(tmp_path, blobs, base):
    first = patch_of(tmp_path, "p1", {"srt/a.py": OLD_A}, {"srt/a.py": NEW_A, "srt/new.py": "y = 2\n"})
    second = patch_of(
        tmp_path, "p2", {"srt/a.py": NEW_A, "srt/old.py": "x = 1\n"}, {"srt/a.py": "z = 3\n", "srt/old.py": None}
    )
    refs = (put_patch(blobs, "1.patch", first), put_patch(blobs, "2.patch", second))

    env = compile_with(recipe_with(refs), RecipeDelta(), blobs, base)

    entries = {entry.path: entry for entry in env.roots[0].entries}
    assert set(entries) == {"srt/a.py", "srt/new.py", "srt/old.py"}
    assert blobs.get(entries["srt/a.py"].blob) == b"z = 3\n"
    assert entries["srt/old.py"].op == "delete"


def test_a_patch_made_against_other_source_is_refused_not_skipped(tmp_path, blobs, base):
    drifted = patch_of(tmp_path, "p", {"srt/a.py": "something else\n"}, {"srt/a.py": "patched\n"})
    recipe = recipe_with((put_patch(blobs, "d.patch", drifted),))

    with pytest.raises(PatchApplyError, match="d.patch does not apply to the installed package"):
        compile_with(recipe, RecipeDelta(), blobs, base)


def test_a_patch_that_reaches_outside_the_package_is_refused(tmp_path, blobs, base):
    outside = git_patch(tmp_path / "p", {"test/t.py": "a\n"}, {"test/t.py": "b\n"})
    recipe = recipe_with((put_patch(blobs, "o.patch", outside),))

    with pytest.raises(PatchApplyError, match="outside the installed package"):
        compile_with(recipe, RecipeDelta(), blobs, base)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n", "not a git patch"),
        (b"diff --git a/python/sglang/x.bin b/python/sglang/x.bin\nGIT binary patch\nliteral 0\n", "binary"),
        (b"diff --git a/python/sglang/l b/python/sglang/l\nnew file mode 120000\n", "symbolic links"),
        (b"diff --git a/python/sglang/../../etc/x b/python/sglang/../../etc/x\n", "unsafe path"),
        (b"\xff\xfe", "not UTF-8"),
    ],
)
def test_patches_that_cannot_be_applied_faithfully_are_refused(blobs, base, data, message):
    recipe = recipe_with((put_patch(blobs, "x.patch", data),))

    with pytest.raises(PatchApplyError, match=message):
        compile_with(recipe, RecipeDelta(), blobs, base)


def test_the_targets_of_a_patch_are_the_files_below_the_prefix_it_reads_or_writes_each_named_once(tmp_path):
    before = {f"{PREFIX}/a.py": "a\n", f"{PREFIX}/srt/old.py": "x = 1\n"}
    after = {f"{PREFIX}/a.py": "b\n", f"{PREFIX}/srt/old.py": None, f"{PREFIX}/srt/new.py": "y = 2\n"}
    text = git_patch(tmp_path / "p", before, after).decode()

    assert patch_targets(text, PREFIX, "x.patch") == ["a.py", "srt/new.py", "srt/old.py"]
    assert patch_targets(text, "", "x.patch") == [f"{PREFIX}/{path}" for path in ("a.py", "srt/new.py", "srt/old.py")]
    assert patch_targets("diff --git a/pkg//a.py b/pkg/a.py\n", "pkg", "x.patch") == ["a.py"]


@pytest.mark.parametrize(
    ("text", "prefix", "message"),
    [
        (
            "diff --git a/python/sglang/a.py b/python/sglang/a.py\n",
            "python/other",
            r"x\.patch: 'python/sglang/a\.py' is outside the installed package \(python/other/\); "
            "a runner cannot apply it to the image",
        ),
        ("diff --git a/pkg b/pkg\n", "pkg", r"x\.patch: 'pkg' is outside the installed package \(pkg/\)"),
        ("diff --git a/pkg/../x.py b/pkg/../x.py\n", "pkg", r"x\.patch: unsafe path 'pkg/\.\./x\.py'"),
        ("diff --git a//etc/x b//etc/x\n", "", r"x\.patch: unsafe path '/etc/x'"),
        ("diff --git a/pkg/a b.py b/pkg/a b.py\n", "pkg", r"x\.patch: cannot read the file names of 'diff --git "),
        ("--- a/x\n+++ b/x\n", "pkg", r"x\.patch: not a git patch \(no 'diff --git' header\)"),
    ],
    ids=["another-package", "the-prefix-itself", "dot-dot", "absolute", "a-name-with-a-space", "no-header"],
)
def test_a_patch_whose_targets_cannot_be_named_below_the_prefix_is_refused(text, prefix, message):
    with pytest.raises(PatchApplyError, match=message):
        patch_targets(text, prefix, "x.patch")


def test_a_patch_blob_that_is_missing_or_tampered_is_refused(tmp_path, blobs, base):
    patch = patch_of(tmp_path, "p", {"srt/a.py": OLD_A}, {"srt/a.py": NEW_A})
    ref = put_patch(blobs, "a.patch", patch)
    with pytest.raises(BlobError, match="not in the blob store"):
        compile_with(recipe_with((PatchRef(ref.path, "c" * 64),)), RecipeDelta(), blobs, base)

    blob = blobs.root / ref.sha256
    blob.chmod(0o644)
    blob.write_bytes(patch + b"\n")
    with pytest.raises(BlobError, match="does not hash to its address"):
        compile_with(recipe_with((ref,)), RecipeDelta(), blobs, base)


def test_blobs_are_written_once_and_read_only(blobs):
    address = blobs.put(b"data")
    assert blobs.put(b"data") == address
    assert (blobs.root / address).stat().st_mode & 0o222 == 0


def test_other_base_image_is_refused(blobs, base):
    with pytest.raises(BaseImageMismatchError, match="base image .* is not the active framework image"):
        compile_with(Recipe(base_image_digest="sha256:" + "d" * 64), RecipeDelta(), blobs, base)


def test_only_the_base_image_is_compared_a_runtime_snapshot_names_no_image(blobs, base):
    recipe = Recipe(base_image_digest=IMAGE, runtime_snapshot="sha256:" + "d" * 64)

    compiled = compile_with(recipe, RecipeDelta(), blobs, base)
    assert not compiled.roots and not compiled.attachments


def test_digest_with_repository_name_matches_the_active_image(blobs, base):
    recipe = Recipe(base_image_digest=f"registry.example/fw@{IMAGE}", runtime_snapshot=IMAGE)

    compiled = compile_with(recipe, RecipeDelta(), blobs, base)
    assert not compiled.roots and not compiled.attachments


def test_delta_that_does_not_fit_is_a_recipe_error_from_the_contract(blobs, base):
    delta = RecipeDelta(components=(ComponentChange("sglang", remove_patches=("patch/none.patch",)),))

    with pytest.raises(RecipeError, match="has no patches"):
        compile_with(recipe_with(), delta, blobs, base)


def test_every_refusal_is_a_recipe_error():
    for error in (PatchApplyError, BaseImageMismatchError, UnsupportedComponentError, BlobError, KernelLoadError):
        assert issubclass(error, CompileError) and issubclass(error, RecipeError)


def test_component_without_a_layout_is_refused(tmp_path, blobs, base):
    patch = patch_of(tmp_path, "p", {"srt/a.py": OLD_A}, {"srt/a.py": NEW_A})
    recipe = recipe_with((put_patch(blobs, "a.patch", patch),), component="mystery")

    with pytest.raises(UnsupportedComponentError, match="no package layout"):
        compile_with(recipe, RecipeDelta(), blobs, base)


def kernel(**metadata) -> KernelArtifact:
    return KernelArtifact(KernelKind.GEMM, "bf16", "kernel/gemm.csv", sha("table".encode()), metadata)


LOAD = {"load": {"via": "env_file", "env": "AITER_CONFIG_GEMM_BF16"}}


def test_gemm_table_is_attached_and_loaded_through_its_variable(blobs, base):
    blobs.put(b"table")
    delta = RecipeDelta(add_kernels=(kernel(**LOAD),))

    env = compile_with(recipe_with(), delta, blobs, base)

    (attachment,) = env.attachments
    assert attachment == AttachmentRef(attachment.id, "file", sha(b"table"))
    assert env.envs == {"AITER_CONFIG_GEMM_BF16": "${HL_ATTACH:" + attachment.id + "}"}
    assert env.recipe.kernels == (kernel(**LOAD),)


ROWS_ONLY = {"load": {**LOAD["load"], "rows_only": True}}


def test_a_rows_only_table_is_loaded_behind_the_default_table_of_its_variable(blobs, base):
    blobs.put(b"table")

    env = compile_with(recipe_with(), RecipeDelta(add_kernels=(kernel(**ROWS_ONLY),)), blobs, base)

    (attachment,) = env.attachments
    assert env.envs == {"AITER_CONFIG_GEMM_BF16": f"{DEFAULT_TABLE_PLACEHOLDER}:${{HL_ATTACH:{attachment.id}}}"}
    assert kernel(**ROWS_ONLY) != kernel(**LOAD), "the same bytes loaded as rows are another artifact"


@pytest.mark.parametrize(
    ("load", "message"),
    [
        ({"via": "env_file", "env": TUNABLEOP_ENV, "rows_only": True}, "only an aiter table variable"),
        ({**LOAD["load"], "rows_only": "yes"}, "rows_only must be true or false"),
    ],
    ids=["a-variable-that-loads-one-whole-file", "not-a-bool"],
)
def test_rows_only_where_there_is_no_default_table_to_lay_the_rows_over_is_refused(blobs, base, load, message):
    blobs.put(b"table")

    with pytest.raises(KernelLoadError, match=message):
        compile_with(recipe_with(), RecipeDelta(add_kernels=(kernel(load=load),)), blobs, base)


@pytest.mark.parametrize("home", ["run", "run.1"], ids=["plain_directory", "directory_with_a_dot"])
def test_a_tunableop_table_is_placed_under_the_file_name_each_device_reads(tmp_path, blobs, base, home):
    blobs.put(TUNABLEOP_TABLE)
    load = {"load": {"via": "env_file", "env": TUNABLEOP_ENV}}
    artifact = KernelArtifact(KernelKind.GEMM, "qwen3-8b", "kernel/g.csv", sha(TUNABLEOP_TABLE), load)

    env = compile_with(recipe_with(), RecipeDelta(add_kernels=(artifact,)), blobs, base)
    placed = place_attachments(
        [Attachment(a.id, a.kind, f"sha256:{a.sha256}", "0" * 64) for a in env.attachments],
        tmp_path / home / "attach",
        lambda address: blobs.get(address.removeprefix("sha256:")),
    )
    value = substitute(env.envs[TUNABLEOP_ENV], placed)

    assert {a.sha256 for a in env.attachments} == {sha(TUNABLEOP_TABLE)}, "one blob, however many files carry it"
    assert Path(value).read_bytes() == TUNABLEOP_TABLE, "the variable names a file that exists"
    for ordinal in range(NODE_CARDS):
        assert tunableop_reads(value, ordinal).read_bytes() == TUNABLEOP_TABLE, f"device {ordinal} finds no table"


def test_an_aiter_table_is_still_one_file_named_without_an_extension(blobs, base):
    blobs.put(b"table")

    env = compile_with(recipe_with(), RecipeDelta(add_kernels=(kernel(**LOAD),)), blobs, base)

    assert [a.id for a in env.attachments] == [f"k-{sha(b'table')[:16]}"]


@pytest.mark.parametrize(
    ("artifact", "message"),
    [
        (kernel(), "metadata.load is missing"),
        (kernel(load={"via": "dir"}), "unknown load via 'dir'"),
        (kernel(load={"via": "env_file", "env": "not a name"}), "must name an environment variable"),
        (
            KernelArtifact(KernelKind.FUSION, "f", "kernel/f.py", sha(b"table"), LOAD),
            "no loading convention for fusion",
        ),
    ],
)
def test_kernel_without_a_supported_way_to_load_is_refused(blobs, base, artifact, message):
    blobs.put(b"table")

    with pytest.raises(KernelLoadError, match=message):
        compile_with(recipe_with(), RecipeDelta(add_kernels=(artifact,)), blobs, base)


def test_kernel_blob_must_exist_and_its_variable_must_be_free(blobs, base):
    with pytest.raises(BlobError, match="not in the blob store"):
        compile_with(recipe_with(), RecipeDelta(add_kernels=(kernel(**LOAD),)), blobs, base)

    blobs.put(b"table")
    clash = RecipeDelta(
        config=ConfigDelta(envs={"AITER_CONFIG_GEMM_BF16": "/tmp/mine.csv"}), add_kernels=(kernel(**LOAD),)
    )
    with pytest.raises(KernelLoadError, match="already set"):
        compile_with(recipe_with(), clash, blobs, base)


def test_same_recipe_and_change_compile_once(tmp_path, blobs, base):
    patch = patch_of(tmp_path, "p", {"srt/a.py": OLD_A}, {"srt/a.py": NEW_A})
    recipe = recipe_with((put_patch(blobs, "a.patch", patch),))
    calls: list[ComponentLayoutSpec] = []
    compiler = EnvironmentCompiler(blobs, IMAGE, locator_for(base, calls))

    first = compiler.compile(recipe, RecipeDelta())
    assert compiler.compile(recipe, RecipeDelta()) is first
    assert len(calls) == 1
    assert compiler.compile(recipe, RecipeDelta(config=ConfigDelta(server_args="--x 1"))) is not first


def test_locator_accepts_site_packages_and_refuses_trees_outside_the_image(tmp_path, monkeypatch):
    site = write_tree(tmp_path / "lib" / "site-packages", {"site_installed/__init__.py": ""})
    shared = write_tree(tmp_path / "shared", {"shared_only/__init__.py": ""})
    monkeypatch.syspath_prepend(str(site))
    monkeypatch.syspath_prepend(str(shared))
    try:
        found = locate_installed_package(ComponentLayoutSpec.single("site_installed", "site_installed"))
        assert found.path == (site / "site_installed").resolve()
        with pytest.raises(UnsupportedComponentError, match="neither installed in site-packages"):
            locate_installed_package(ComponentLayoutSpec.single("shared_only", "shared_only"))
        with pytest.raises(UnsupportedComponentError, match="is not installed"):
            locate_installed_package(ComponentLayoutSpec.single("absent_pkg", "absent_pkg"))
    finally:
        for name in ("site_installed", "shared_only"):
            sys.modules.pop(name, None)
