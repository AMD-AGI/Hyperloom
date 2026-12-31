# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The native recipes: sgl-kernel and vLLM placed by the rule pack, budgeted and preflighted by ``targeted_build``'s
recipes; llama.cpp built from its pinned checkout with a torch-free preflight."""

from __future__ import annotations

import os
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from hyperloom.build_runtime import isolation
from hyperloom.measure.runner.native import recipes
from hyperloom.measure.runner.native.recipes import (
    NATIVE_BUILD_REFUSE,
    RECIPE_FACTORIES,
    llamacpp_recipe,
    native_recipes,
    rocm_variables,
    sgl_kernel_recipe,
    vllm_recipe,
)
from hyperloom.measure.runner.native.tests import _native as native_bench
from hyperloom.build_runtime.build_actions import BuildResult
from hyperloom.build_runtime.targeted_build import SglKernelBuild, VllmBuild


def test_the_sgl_kernel_recipe_builds_where_the_rule_pack_places_the_package() -> None:
    recipe = sgl_kernel_recipe()

    assert (recipe.source_dir, recipe.package_dir, recipe.outputs) == (
        "python/sglang/kernels/aot",
        "python",
        ("sgl_kernel/*.so",),
    )
    assert (recipe.budget_sec, recipe.max_jobs) == (60 * 60, 8)
    assert recipe.commands("/py", "gfx942", "") == [["/py", "setup_rocm.py", "build_ext", "--inplace"]]
    assert recipe.layout().refused_by("python/sglang/kernels/aot/setup_rocm.py") == "setup_rocm.py"
    assert set(NATIVE_BUILD_REFUSE) == set(recipe.layout().refuse)


def test_a_failed_runner_preflight_is_the_builders_problem(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    failed = BuildResult(ok=False, failure_class="preflight_disk", failure_summary="2.0 GB free, 8.0 GB needed")
    monkeypatch.setattr(SglKernelBuild, "preflight", lambda self: failed)

    checked = sgl_kernel_recipe().preflight(tmp_path, "gfx942")

    assert (checked.problem, checked.toolchain) == ("preflight_disk: 2.0 GB free, 8.0 GB needed", {})


def test_a_passed_runner_preflight_reports_the_toolchain(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def passed(self: SglKernelBuild) -> None:
        assert self.gpu_arch == "gfx942"
        self.abi = {"torch_version": "2.9.0+rocm7.0", "hip_version": "7.0.1"}

    monkeypatch.setattr(SglKernelBuild, "preflight", passed)

    checked = recipes.sgl_kernel_recipe().preflight(tmp_path, "gfx942")

    assert (checked.problem, dict(checked.toolchain)) == (None, {"torch": "2.9.0+rocm7.0", "hip": "7.0.1"})


def test_the_vllm_recipe_builds_at_the_top_of_the_repository_where_the_rule_pack_places_the_package() -> None:
    recipe = vllm_recipe()

    assert (recipe.component, recipe.import_name, recipe.source_dir, recipe.package_dir, recipe.outputs) == (
        "vllm",
        "vllm",
        "",
        "",
        ("vllm/*.so",),
    )
    assert (recipe.budget_sec, recipe.max_jobs) == (5400, VllmBuild.default_max_jobs)
    assert recipe.commands("/py", "gfx942", "") == [["/py", "setup.py", "build_ext", "--inplace"]]
    for definition in ("setup.py", "CMakeLists.txt", "cmake/utils.cmake"):
        assert recipe.layout().refused_by(definition) is not None, definition


def test_the_vllm_compile_is_given_the_arch_and_the_rocm_root_as_the_single_lineage_build_names_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SECRET_TOKEN", "not for the compile")
    for name in ("ROCM_HOME", "CUDA_HOME", "ROCM_PATH", "HIP_PATH"):
        monkeypatch.delenv(name, raising=False)

    environment = vllm_recipe().environment("gfx950", tmp_path)

    assert environment["PYTORCH_ROCM_ARCH"] == "gfx950" and environment["MAX_JOBS"] == "8"
    assert {environment[n] for n in ("CUDA_HOME", "ROCM_HOME", "ROCM_PATH", "HIP_HOME")} == {"/opt/rocm"}
    assert "SECRET_TOKEN" not in environment


def test_the_compile_is_given_the_images_library_search_path_where_it_is_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib")
    assert vllm_recipe().environment("gfx950", tmp_path)["LD_LIBRARY_PATH"].endswith("_rocm_sdk_devel/lib")

    monkeypatch.delenv("LD_LIBRARY_PATH")
    assert "LD_LIBRARY_PATH" not in vllm_recipe().environment("gfx950", tmp_path)


@pytest.mark.parametrize(
    ("environ", "root"),
    [
        ({"ROCM_PATH": "/r/path", "CUDA_HOME": "/r/cuda"}, "/r/cuda"),
        ({"ROCM_HOME": " ", "HIP_PATH": "/r/hip"}, "/r/hip"),
        ({}, "/opt/rocm"),
    ],
    ids=["first-set-wins", "blank-is-unset", "default"],
)
def test_the_rocm_root_is_the_first_variable_set(environ: dict[str, str], root: str) -> None:
    assert rocm_variables(environ) == dict.fromkeys(("CUDA_HOME", "ROCM_HOME", "ROCM_PATH", "HIP_HOME"), root)


def test_a_failed_vllm_runner_preflight_is_the_builders_problem(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    failed = BuildResult(ok=False, failure_class="preflight_disk", failure_summary="5.0 GB free, 20.0 GB needed")
    monkeypatch.setattr(VllmBuild, "preflight", lambda self: failed)

    checked = vllm_recipe().preflight(tmp_path, "gfx950")

    assert (checked.problem, checked.toolchain) == ("preflight_disk: 5.0 GB free, 20.0 GB needed", {})


def _vllm_runner_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    def passed(self: VllmBuild) -> None:
        assert (self.gpu_arch, self.disk_gb) == ("gfx950", 20.0)
        self.abi = {"torch_version": "2.9.0+rocm7.0", "hip_version": "7.0.1"}

    monkeypatch.setattr(VllmBuild, "preflight", passed)


def test_a_passed_vllm_preflight_reports_the_toolchain(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _vllm_runner_passes(monkeypatch)
    monkeypatch.setattr(recipes.shutil, "which", lambda tool: f"/usr/bin/{tool}")

    checked = vllm_recipe().preflight(tmp_path, "gfx950")

    assert (checked.problem, dict(checked.toolchain)) == (None, {"torch": "2.9.0+rocm7.0", "hip": "7.0.1"})


def test_a_vllm_builder_without_cmake_or_ninja_fails_as_the_machine(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _vllm_runner_passes(monkeypatch)
    monkeypatch.setattr(recipes.shutil, "which", lambda tool: None if tool == "ninja" else f"/usr/bin/{tool}")

    checked = vllm_recipe().preflight(tmp_path, "gfx950")

    assert checked.problem == "preflight_toolchain: ninja not on PATH; vLLM's build runs them"


def test_every_factory_makes_its_components_recipe() -> None:
    made = native_recipes()

    assert set(made) == set(RECIPE_FACTORIES) == {"sgl_kernel", "vllm", "llamacpp"}
    assert {component: recipe.component for component, recipe in made.items()} == {c: c for c in made}


def test_a_components_recipe_is_the_one_its_factory_makes(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stand-in recipe reaches the session and the build child alike by pointing the component's factory at it."""
    monkeypatch.setitem(RECIPE_FACTORIES, "llamacpp", f"{native_bench.__name__}:{native_bench.stepped_recipe.__name__}")

    made = native_recipes(("-DX=1",), (Path("/dep"),))

    assert made["llamacpp"] == replace(native_bench.stepped_recipe(), configure_args=("-DX=1",), reads=(Path("/dep"),))
    assert made["vllm"] == vllm_recipe()


def test_the_llamacpp_build_is_position_independent() -> None:
    configure = llamacpp_recipe().commands("python3", "gfx1201", "c" * 40)[0]

    assert "-DCMAKE_POSITION_INDEPENDENT_CODE=ON" in configure


def test_the_operators_cmake_arguments_end_the_llamacpp_configure_step_and_are_part_of_the_key() -> None:
    ref, given = "c" * 40, ("-DGGML_HIP_GRAPHS=OFF", "-Ddep_DIR=/opt/dep {gfx}")
    plain, made = native_recipes()["llamacpp"], native_recipes(given, (Path("/dep"),))
    argued = made["llamacpp"]

    assert plain == llamacpp_recipe() and plain.build_version(ref) == f"llamacpp/3+{ref}"
    configure, compile_step = plain.commands("python3", "gfx1201", ref)
    assert argued.commands("python3", "gfx1201", ref) == [[*configure, *given], compile_step]
    others = ((), given[:1], given[::-1], (given[0], *given[1].split()))
    assert argued.build_version(ref) not in {native_recipes(other)["llamacpp"].build_version(ref) for other in others}
    assert argued.build_version(ref).startswith(f"llamacpp/3+{ref} ")
    assert argued.build_version(ref) == replace(argued, reads=()).build_version(ref)
    assert made["vllm"] == vllm_recipe()


@pytest.mark.parametrize("free_gb", [11, 9], ids=["enough-disk", "too-little-disk"])
def test_the_llamacpp_preflight_needs_ten_gb_and_records_cmake_ninja_and_the_rocm_roots_clang(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, free_gb: int
) -> None:
    tools, rocm = tmp_path / "bin", tmp_path / "rocm"
    (rocm / "llvm" / "bin").mkdir(parents=True)
    tools.mkdir()
    for path, version in (
        (tools / "cmake", "cmake version 3.28.3"),
        (tools / "ninja", "1.11.1"),
        (rocm / "llvm" / "bin" / "clang++", "AMD clang version 19.0.0git"),
    ):
        path.write_text(f'#!/bin/sh\necho "{version}"\n')
        path.chmod(0o755)
    for name in ("ROCM_HOME", "CUDA_HOME", "HIP_PATH"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ROCM_PATH", str(rocm))
    monkeypatch.setenv("PATH", f"{tools}{os.pathsep}{os.environ['PATH']}")
    usage = shutil.disk_usage(tmp_path)
    monkeypatch.setattr(isolation, "DISK_MIN_GB", 0.0)
    monkeypatch.setattr(isolation.shutil, "disk_usage", lambda path: usage._replace(free=free_gb * 1024**3))

    checked = llamacpp_recipe().preflight(tmp_path / "scratch", "gfx1100")

    if free_gb == 11:
        assert (checked.problem, dict(checked.toolchain)) == (
            None,
            {"cmake": "cmake version 3.28.3", "ninja": "1.11.1", "hip_clang": "AMD clang version 19.0.0git"},
        )
    else:
        assert checked.problem is not None and checked.problem.startswith("preflight_disk: insufficient disk")
        assert checked.toolchain == {}


def test_the_llamacpp_compile_is_given_the_rocm_root_and_its_clang(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("ROCM_HOME", "CUDA_HOME", "HIP_PATH"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ROCM_PATH", "/r/rocm")

    environment = llamacpp_recipe().environment("gfx1100", tmp_path)

    assert (environment["ROCM_PATH"], environment["HIPCXX"]) == ("/r/rocm", "/r/rocm/llvm/bin/clang++")
    assert environment["MAX_JOBS"] == "32"
