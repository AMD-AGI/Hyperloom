# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Native builds of vLLM with a stand-in compiler: a stack that edits vLLM's ``csrc`` is planned by vLLM's own recipe
over the rule pack's layout of vLLM, built out of process from ``<sources>/vllm/<ref>``, laid in the farm and imported
from it. A native source inside the ``vllm`` package, which the package compiles at run time, is an ordinary package
file; a compiled file, which a build makes, is refused with native builds or without.

What vLLM shares with every native component (a ``.cu`` edit built and laid in the farm, a broken ``.cu``, a change to
the build definition, no native plan, a Python-only stack) runs over both kits in ``test_native_builds.py``."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from hyperloom.contracts.recipe import ComponentPatches, Recipe, RecipeDelta
from hyperloom.measure.compile import EnvironmentCompiler, PatchApplyError, UnsupportedComponentError
from hyperloom.measure.tests._recipes import IMAGE
from hyperloom_multibranch.toolbox.tests import vllm_support as vllm
from hyperloom_multibranch.toolbox.tests.test_native_builds import Rig

EDITED_CU = "__global__ void reshape_and_cache() { /* faster */ }\n"
KERNEL = '#include <hip/hip_runtime.h>\nextern "C" __global__ void custom_gemm() {}\n'


def plain_compiler(rig: Rig) -> EnvironmentCompiler:
    """The compiler of a session with no native builds configured: the rule pack's layout of vLLM alone."""
    return EnvironmentCompiler(rig.blobs, IMAGE, lambda layout: rig.image.package(), {"vllm": vllm.LAYOUT})


@pytest.fixture
def rig(tmp_path: Path) -> Rig:
    return Rig(tmp_path, kit=vllm)


def test_a_header_edit_alone_is_a_build_with_no_package_files(rig: Rig) -> None:
    compiled = rig.compiler.compile(
        rig.recipe(rig.patch({"csrc/ops.h": "void act(int);\n"}, {"csrc/ops.h": "void act();\n"})), RecipeDelta()
    )

    ((root,), (need,)) = compiled.roots, compiled.builds
    assert (root.kind, root.entries, need.inputs.component) == ("runtime", (), "vllm")


@pytest.mark.parametrize("path", ["vllm/_custom_gemm.hip", "vllm/kernels/custom.cu", "vllm/kernels/custom.cpp"])
def test_a_source_the_package_compiles_at_run_time_is_laid_as_a_package_file_and_builds_nothing(
    rig: Rig, path: str
) -> None:
    """A native source inside the ``vllm`` package that the package compiles at run time is kept:
    ``vllm/_custom_gemm.hip`` beside the Python that hipcc-compiles it when it runs."""
    stack = rig.recipe(rig.patch({path: KERNEL, vllm.PY_FILE: "SCALE = 2\n"}, {vllm.PY_FILE: vllm.BASE_PY}))
    relative = path.removeprefix("vllm/")

    for compiler in (rig.compiler, plain_compiler(rig)):
        compiled = compiler.compile(stack, RecipeDelta())

        assert [(r.kind, sorted(e.path for e in r.entries)) for r in compiled.roots] == [
            ("package", sorted([relative, "envs.py"]))
        ]
        assert compiled.builds == ()


@pytest.mark.parametrize(
    ("path", "pattern"),
    [("csrc/rocm/custom_gemm.hip", "csrc/*.hip"), ("csrc/custom.cu", "csrc/*.cu"), ("csrc/custom.cpp", "csrc/*.cpp")],
)
def test_a_source_below_csrc_is_a_native_build_and_without_a_native_plan_is_refused(
    rig: Rig, path: str, pattern: str
) -> None:
    stack = rig.recipe(rig.patch({path: KERNEL}, {vllm.PY_FILE: vllm.BASE_PY}))

    compiled = rig.compiler.compile(stack, RecipeDelta())

    ((root,), (need,)) = compiled.roots, compiled.builds
    assert (root.kind, root.entries, need.inputs.component) == ("runtime", (), "vllm")
    with pytest.raises(PatchApplyError, match=re.escape(f"{path!r} is a native or binary file ({pattern}) of vllm")):
        plain_compiler(rig).compile(stack, RecipeDelta())


@pytest.mark.parametrize(
    ("path", "pattern"), [("CMakeLists.txt", "CMakeLists.txt"), ("vllm/sub/CMakeLists.txt", "CMakeLists.txt")]
)
def test_without_a_native_plan_a_build_file_is_refused_wherever_it_lies(rig: Rig, path: str, pattern: str) -> None:
    stack = rig.recipe(rig.patch({path: "text\n", vllm.PY_FILE: "SCALE = 2\n"}, {vllm.PY_FILE: vllm.BASE_PY}))

    with pytest.raises(PatchApplyError, match=re.escape(f"{path!r} is a native or binary file ({pattern}) of vllm")):
        plain_compiler(rig).compile(stack, RecipeDelta())


COMPILED = [
    ("vllm/.custom_cache/custom_gemm.co", "*.co"),
    ("vllm/_custom_gemm.hsaco", "*.hsaco"),
    ("vllm/_C.abi3.so", "*.so"),
    ("vllm/lib/libcustom.so.1", "*.so.*"),
    ("csrc/prebuilt.so", "*.so"),
    ("csrc/rocm/attention.o", "*.o"),
]


@pytest.mark.parametrize(("path", "pattern"), COMPILED)
def test_a_compiled_file_is_refused_with_native_builds_or_without_naming_its_pattern(
    rig: Rig, path: str, pattern: str
) -> None:
    """A compiled file is what a build makes: a text patch to one is no source change, so it starts no vLLM build."""
    stack = rig.recipe(rig.patch({path: "text\n", vllm.PY_FILE: "SCALE = 2\n"}, {vllm.PY_FILE: vllm.BASE_PY}))

    with pytest.raises(PatchApplyError, match=re.escape(f"{path!r} is a build product of vllm ({pattern})")):
        rig.compiler.compile(stack, RecipeDelta())
    with pytest.raises(PatchApplyError, match=re.escape(f"{path!r} is a native or binary file ({pattern}) of vllm")):
        plain_compiler(rig).compile(stack, RecipeDelta())


@pytest.mark.parametrize(("path", "pattern"), COMPILED)
def test_a_compiled_file_beside_a_csrc_change_is_refused_and_never_laid_in_its_build(
    rig: Rig, path: str, pattern: str
) -> None:
    stack = rig.recipe(rig.patch({path: "text\n", vllm.ACT_CU: EDITED_CU}))

    with pytest.raises(PatchApplyError, match=re.escape(f"{path!r} is a build product of vllm ({pattern})")):
        rig.compiler.compile(stack, RecipeDelta())


def test_a_makefile_starts_no_vllm_build_and_is_refused_like_any_file_outside_the_package(rig: Rig) -> None:
    """vLLM has no top-level Makefile and its build reads none: a Makefile is no source of it."""
    stack = rig.recipe(rig.patch({"Makefile": "all:\n", vllm.PY_FILE: "SCALE = 2\n"}, {vllm.PY_FILE: vllm.BASE_PY}))

    for compiler in (rig.compiler, plain_compiler(rig)):
        with pytest.raises(PatchApplyError, match=re.escape("'Makefile' is outside the installed package (vllm/)")):
            compiler.compile(stack, RecipeDelta())


def test_a_vllm_ref_with_no_checkout_under_sources_vllm_is_refused(rig: Rig) -> None:
    (patch,) = rig.recipe(rig.patch({vllm.ACT_CU: EDITED_CU})).components[0].patches
    other = Recipe(
        base_image_digest=IMAGE,
        components=(ComponentPatches("vllm", "https://github.com/vllm-project/vllm", "e" * 40, (patch,)),),
    )

    with pytest.raises(UnsupportedComponentError, match=f"vllm at {'e' * 40} has no upstream checkout"):
        rig.compiler.compile(other, RecipeDelta())
