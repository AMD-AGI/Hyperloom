# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The BLAS kernel directories a llama.cpp server built against an image's ROCm is told (``blas_kernel_envs``)."""

from __future__ import annotations

from pathlib import Path

from hyperloom.measure.runner.native.recipes import native_recipes
from hyperloom.toolbox.native_builds import HIPBLASLT_KERNELS_ENV, ROCBLAS_KERNELS_ENV, blas_kernel_envs

_RECIPES = native_recipes()


def _image(root: Path, *archs: str) -> Path:
    """A ``site-packages`` whose ROCm is installed as Python packages, with hipBLASLt kernels for ``archs``."""
    libraries = root / "_rocm_sdk_libraries" / "lib"
    (libraries / "rocblas" / "library").mkdir(parents=True)
    for arch in archs:
        (libraries / "hipblaslt" / "library" / arch).mkdir(parents=True)
    return root


def test_a_llamacpp_session_on_rocm_packages_is_told_both_kernel_directories(tmp_path: Path) -> None:
    image = _image(tmp_path, "gfx1100", "gfx1201")

    envs = blas_kernel_envs(image, "gfx1201", [_RECIPES["llamacpp"]])

    libraries = image / "_rocm_sdk_libraries" / "lib"
    assert envs == {
        ROCBLAS_KERNELS_ENV: str(libraries / "rocblas" / "library"),
        HIPBLASLT_KERNELS_ENV: str(libraries / "hipblaslt" / "library" / "gfx1201"),
    }


def test_a_session_whose_builds_link_no_image_blas_is_left_alone(tmp_path: Path) -> None:
    """A framework installed in the image loads the kernels its own packages carry."""
    image = _image(tmp_path, "gfx1201")

    assert blas_kernel_envs(image, "gfx1201", [_RECIPES["vllm"], _RECIPES["sgl_kernel"]]) == {}


def test_an_image_whose_rocm_is_not_python_packages_is_left_alone(tmp_path: Path) -> None:
    assert blas_kernel_envs(tmp_path, "gfx1201", [_RECIPES["llamacpp"]]) == {}


def test_an_architecture_the_image_has_no_hipblaslt_kernels_for_gets_rocblas_only(tmp_path: Path) -> None:
    image = _image(tmp_path, "gfx942")

    assert blas_kernel_envs(image, "gfx1201", [_RECIPES["llamacpp"]]) == {
        ROCBLAS_KERNELS_ENV: str(image / "_rocm_sdk_libraries" / "lib" / "rocblas" / "library"),
    }
