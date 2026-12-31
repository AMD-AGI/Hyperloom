# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What the build service derives and hands over, stated as literals: the key of a stack and of a module build, each
recipe's commands, version and environment, the factories a build child imports a recipe by, and the job and the plan
a compile is handed. The keys name entries of a store that outlives a release, so none of these may move."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from hyperloom.common.outside_facts.component_layout import ComponentLayoutSpec
from hyperloom.contracts.recipe import ComponentPatches
from hyperloom.measure import farm as farm_module
from hyperloom.measure.compile import COMPONENT_LAYOUTS, LocalBlobStore
from hyperloom.measure.jit.modules import read_config
from hyperloom.measure.jit.native.key import BuildInputs
from hyperloom.measure.jit.native.needs import EnvEntry, EnvRoot
from hyperloom.measure.jit.native.store import BuildInfraError
from hyperloom.measure.runner.native import aiter_modules
from hyperloom.measure.runner.native.aiter_modules import (
    AITER_COMPONENT,
    AITER_RECIPE_FACTORY,
    MODULES_FILE,
    AiterModules,
    aiter_module_recipe,
)
from hyperloom.measure.runner.native.builder import BuildMachine, plan
from hyperloom.measure.runner.native.isolated import JOB_FILE, STAGED_FILE, IsolatedBuilds, Isolation
from hyperloom.measure.runner.native.planning import NativePlanner, NativeSite
from hyperloom.measure.runner.native.recipes import (
    RECIPE_FACTORIES,
    llamacpp_recipe,
    native_recipes,
    sgl_kernel_recipe,
    vllm_recipe,
)
from hyperloom.measure.runner.native.tests import _aiter_standin as standin
from hyperloom.measure.runner.native.tests import _native as native_bench
from hyperloom.measure.runner.native.tests._native import (
    BUILDER_IMAGE,
    COMPONENT,
    KERNEL,
    OUTPUT,
    Bench,
    image_root,
    stepped_recipe,
    upstream_tree,
)
from hyperloom.measure.tests._recipes import COMMIT, IMAGE
from hyperloom.rounds.runtime_environment import FRAMEWORK_PYTHON_ENV
from hyperloom_common.jsonio import canonical_json
from hyperloom_common.rocm import ROCM_ROOT_VARIABLES

PATCHED = "int kernel(void) { return 2; }\n"
REF = "c" * 40


def test_the_key_of_a_stack_names_its_image_its_recipe_and_the_sources_it_leaves(tmp_path: Path) -> None:
    bench = Bench(tmp_path)

    inputs, root = plan(bench.request(bench.patch({KERNEL: PATCHED})), bench.blobs)

    assert [entry.to_document() for entry in root.entries] == [
        {
            "path": "src/kernel.c",
            "op": "upsert",
            "blob": f"sha256:{hashlib.sha256(PATCHED.encode()).hexdigest()}",
            "mode": "0644",
        }
    ]
    assert inputs.document() == {
        "schema": "hyperloom.native-build/v1",
        "image": IMAGE,
        "builder_image": BUILDER_IMAGE,
        "component": "fakepkg",
        "gfx": "gfx942",
        "native_digest": "4b7dc0538fe883419694a9cda266402216e1e29534e477c4ac081a753acdd22a",
        "recipe_version": "fake/1",
    }
    sha256_of_document = "3ae507fcfec754385c1b738c88a7ab1bc2b8ed886395463c4d84996b31870f1b"
    assert inputs.key == sha256_of_document


def test_the_llamacpp_compile_is_a_cmake_configure_and_a_build_of_its_two_targets() -> None:
    assert llamacpp_recipe().commands("python3", "gfx1100", REF) == [
        [
            "cmake",
            "-S",
            ".",
            "-B",
            "build",
            "-G",
            "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DBUILD_SHARED_LIBS=OFF",
            "-DCMAKE_POSITION_INDEPENDENT_CODE=ON",
            "-DGGML_HIP=ON",
            "-DGGML_HIP_GRAPHS=ON",
            "-DLLAMA_CURL=OFF",
            "-DGGML_NATIVE=OFF",
            "-DLLAMA_BUILD_TESTS=ON",
            "-DLLAMA_USE_PREBUILT_UI=OFF",
            "-DFETCHCONTENT_FULLY_DISCONNECTED=ON",
            "-DAMDGPU_TARGETS=gfx1100",
            f"-DLLAMA_BUILD_COMMIT={REF}",
            "-DLLAMA_BUILD_NUMBER=0",
        ],
        ["cmake", "--build", "build", "--target", "llama-server", "test-backend-ops", "-j", "32"],
    ]
    recipe = llamacpp_recipe()
    assert (recipe.package_dir, recipe.outputs, recipe.executables) == (
        "build",
        (),
        ("bin/llama-server", "bin/test-backend-ops"),
    )
    assert (recipe.against_image, recipe.image_blas_kernels, recipe.max_output_bytes) == (False, True, 2 * 1024**3)


def test_a_build_version_names_the_recipe_a_pinned_commit_and_the_operators_arguments() -> None:
    argued = native_recipes(("-DGGML_HIP_GRAPHS=OFF", "-Ddep_DIR=/opt/dep {gfx}"))["llamacpp"]

    assert argued.build_version(REF) == f"llamacpp/3+{REF} -DGGML_HIP_GRAPHS=OFF '-Ddep_DIR=/opt/dep {{gfx}}'"
    assert llamacpp_recipe().build_version(REF) == f"llamacpp/3+{REF}"
    assert (sgl_kernel_recipe().build_version(REF), vllm_recipe().build_version(REF)) == ("sgl_kernel/1", "vllm/1")
    assert aiter_module_recipe().build_version("") == "aiter_jit/2"


def test_a_build_child_imports_each_recipe_by_its_factory() -> None:
    assert RECIPE_FACTORIES == {
        "sgl_kernel": "hyperloom.measure.runner.native.recipes:sgl_kernel_recipe",
        "vllm": "hyperloom.measure.runner.native.recipes:vllm_recipe",
        "llamacpp": "hyperloom.measure.runner.native.recipes:llamacpp_recipe",
    }
    assert AITER_RECIPE_FACTORY == "hyperloom.measure.runner.native.aiter_modules:aiter_module_recipe"


def test_each_compile_is_given_its_own_environment_and_nothing_else(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("LD_LIBRARY_PATH", *ROCM_ROOT_VARIABLES):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PATH", "/usr/bin")
    monkeypatch.setenv("HYPERLOOM_TEST_SERVICE_TOKEN", "SECRET")
    confined = {"PATH": "/usr/bin", "HOME": str(tmp_path), "TMPDIR": str(tmp_path), "LC_ALL": "C.UTF-8"}
    rocm = dict.fromkeys(("CUDA_HOME", "ROCM_HOME", "ROCM_PATH", "HIP_HOME"), "/opt/rocm")

    assert sgl_kernel_recipe().environment("gfx942", tmp_path) == {
        **confined,
        "MAX_JOBS": "8",
        "AMDGPU_TARGET": "gfx942",
    }
    assert vllm_recipe().environment("gfx950", tmp_path) == {
        **confined,
        "MAX_JOBS": "8",
        **rocm,
        "PYTORCH_ROCM_ARCH": "gfx950",
    }
    assert llamacpp_recipe().environment("gfx1100", tmp_path) == {
        **confined,
        "MAX_JOBS": "32",
        **rocm,
        "HIPCXX": "/opt/rocm/llvm/bin/clang++",
        "AMDGPU_TARGET": "gfx1100",
    }
    assert aiter_module_recipe().environment("gfx950", tmp_path) == {**confined, "MAX_JOBS": "8", "GPU_ARCHS": "gfx950"}


def test_the_compile_of_aiters_modules_runs_aiters_own_build_in_the_laid_tree() -> None:
    recipe = aiter_module_recipe()

    assert (recipe.component, recipe.import_name, recipe.source_dir, recipe.package_dir, recipe.outputs) == (
        "aiter",
        "aiter",
        "",
        "jit",
        ("*.so",),
    )
    (step,) = recipe.steps
    assert (step[:4], step[5:]) == (("{python}", "-I", "-B", "-c"), ("hyperloom-aiter-modules.json",))
    assert (recipe.against_image, recipe.executables, recipe.max_jobs, recipe.max_output_bytes) == (
        False,
        (),
        8,
        2 * 1024**3,
    )
    assert (recipe.budget_sec, recipe.gfx_variable) == (2400, "GPU_ARCHS")


def test_the_build_child_is_handed_a_job_and_stages_a_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    layout = ComponentLayoutSpec.single(COMPONENT, f"native/python/{COMPONENT}", native=("*.c",))
    monkeypatch.setitem(COMPONENT_LAYOUTS, COMPONENT, layout)
    bench = Bench(tmp_path)
    upstream = upstream_tree(tmp_path / "sources" / COMPONENT / COMMIT)
    image = image_root(tmp_path / "site-packages")
    recipes = {COMPONENT: replace(stepped_recipe(), configure_args=("-DZ=1",))}
    machine = BuildMachine(IMAGE, BUILDER_IMAGE, "gfx942")
    planner = NativePlanner(NativeSite(machine, recipes, tmp_path / "sources", image), bench.blobs)
    patch = bench.patch({KERNEL: PATCHED})
    planned = planner(ComponentPatches(COMPONENT, "https://example.invalid/fake.git", COMMIT, (patch,)))
    factory = f"{native_bench.__name__}:{stepped_recipe.__name__}"
    runner = IsolatedBuilds(planner, bench.blobs, Isolation((), None), {COMPONENT: factory})
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    assert planned is not None

    staged = runner(planned.inputs)(scratch)

    work = scratch / "work"
    assert json.loads((work / JOB_FILE).read_text(encoding="utf-8")) == {
        "factory": "hyperloom.measure.runner.native.tests._native:stepped_recipe",
        "configure_args": ["-DZ=1"],
        "machine": {
            "image_digest": IMAGE,
            "builder_image_digest": BUILDER_IMAGE,
            "gfx_arch": "gfx942",
            "python": sys.executable,
        },
        "tracked": str(upstream / "native"),
        "image_root": str(image),
        "laid": ["src/kernel.c"],
        "environment": {},
        "upstream_ref": COMMIT,
    }
    document = json.loads((work / STAGED_FILE).read_text(encoding="utf-8"))
    output = {"path": OUTPUT, "sha256": staged.outputs[0].sha256, "size": 36, "mode": "0644"}
    assert document == {
        "status": "ready",
        "outputs": [output],
        "toolchain": {"compiler": "stand-in", "gfx": "gfx942", "max_jobs": "1"},
        "log": staged.log,
        "failure": "",
    }
    assert staged.toolchain == {"compiler": "stand-in", "gfx": "gfx942", "max_jobs": "1", "isolation": "none"}
    assert (staged.staging, (work / "blobs" / output["sha256"]).is_file()) == (work, True)


@pytest.fixture
def aiter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The stand-in aiter image, found by the module plan and the farm as the image's."""
    package = standin.aiter_image(tmp_path / "image")
    for module in (aiter_modules, farm_module):
        monkeypatch.setattr(module, "locate_package", lambda name, python, cwd: package.parent / name)
    monkeypatch.setattr(farm_module, "installed_version", standin.installed_version)
    return package


def _module_plan(tmp_path: Path, environ: dict[str, str]) -> tuple[NativePlanner, LocalBlobStore, AiterModules]:
    blobs = LocalBlobStore(tmp_path / "blobs")
    machine = BuildMachine(IMAGE, BUILDER_IMAGE, "gfx950", sys.executable)
    planner = NativePlanner(NativeSite(machine, {}, tmp_path / "sources", tmp_path / "image-root"), blobs)
    return planner, blobs, AiterModules(planner, environ=environ)


def test_the_key_of_a_module_build_names_the_patched_files_the_modules_and_the_variables_its_build_reads(
    tmp_path: Path, aiter: Path
) -> None:
    planner, blobs, modules = _module_plan(tmp_path, {"ENABLE_CK": "0", "HOME": "/root", "GPU_ARCHS": "gfx942"})
    blob = blobs.put(b"// patched k.cu\n")
    roots = (
        EnvRoot("aiter", "aiter", "amd-aiter", standin.VERSION, ()),
        EnvRoot(
            "aiter.meta",
            "aiter_meta",
            "amd-aiter",
            standin.VERSION,
            (EnvEntry("csrc/kernels/other.cu", "delete"), EnvEntry(standin.KERNEL, "upsert", blob, "0644")),
        ),
        EnvRoot("sglang", "sglang", None, None, (EnvEntry("x.py", "upsert", blob, "0644"),)),
    )
    config = read_config(aiter / "jit" / "optCompilerConfig.json")

    built = modules(roots, config, {standin.OTHER, standin.MODULE, "not_an_entry"})

    document = {
        "files": [
            ["aiter.meta", standin.KERNEL, "upsert", blob, "0644"],
            ["aiter.meta", "csrc/kernels/other.cu", "delete", "", ""],
        ],
        "modules": [standin.MODULE, standin.OTHER],
        "environment": {"ENABLE_CK": "0", FRAMEWORK_PYTHON_ENV: os.path.realpath(sys.executable)},
    }
    digest = hashlib.sha256(canonical_json(document).encode()).hexdigest()
    assert built is not None and built.modules == {standin.MODULE, standin.OTHER}
    assert built.inputs == BuildInputs(IMAGE, BUILDER_IMAGE, "aiter", "gfx950", digest, "aiter_jit/2")
    assert modules(roots, config, {"not_an_entry"}) is None, "nothing aiter builds by name: no build"


def test_the_compile_of_a_module_build_is_handed_its_plan_and_the_variables_it_was_keyed_by(
    tmp_path: Path, aiter: Path
) -> None:
    planner, blobs, modules = _module_plan(tmp_path, {"ENABLE_CK": "0"})
    config = read_config(aiter / "jit" / "optCompilerConfig.json")
    image = (EnvRoot("aiter", "aiter", "amd-aiter", standin.VERSION, ()),)
    built = modules(image, config, {standin.MODULE})
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    assert built is not None

    staged = IsolatedBuilds(planner, blobs, Isolation((), None), {AITER_COMPONENT: standin.FACTORY})(built.inputs)(
        scratch
    )

    tree = scratch / "work" / "tree"
    assert json.loads((tree / MODULES_FILE).read_text(encoding="utf-8")) == {
        "modules": [standin.MODULE],
        "jit": "jit",
        "package": "site/aiter",
        "meta": "site/aiter_meta",
        "merge_hook": "hyperloom-aiter-merge-hook.py",
        "merged": "aiter_configs",
    }
    assert (tree / "hyperloom-aiter-merge-hook.py").is_file()
    assert staged.toolchain == {
        "compiler": "stand-in",
        "gfx": "gfx950",
        "max_jobs": "8",
        "env_ENABLE_CK": "0",
        f"env_{FRAMEWORK_PYTHON_ENV}": os.path.realpath(sys.executable),
        "isolation": "none",
    }
    (output,) = staged.outputs
    built = (scratch / "work" / "blobs" / output.sha256).read_bytes()
    assert (output.path, built) == (f"{standin.MODULE}.so", standin.built("gfx950", standin.IMAGE_KERNEL, "0"))
    job = json.loads((scratch / "work" / JOB_FILE).read_text(encoding="utf-8"))
    assert job["environment"] == {"ENABLE_CK": "0", FRAMEWORK_PYTHON_ENV: os.path.realpath(sys.executable)}
    assert (job["tracked"], job["image_root"], job["laid"], job["upstream_ref"]) == (
        str(tree),
        str(tree / "site" / "aiter" / "jit"),
        [],
        "",
    )
    assert (job["factory"], job["configure_args"]) == (standin.FACTORY, [])


def test_the_tree_of_a_module_build_names_the_image_directories_its_links_point_into(
    tmp_path: Path, aiter: Path
) -> None:
    """A sandboxed compile reads the farm's untouched files through its links, so it is told where they point."""
    planner, blobs, modules = _module_plan(tmp_path, {})
    image = (EnvRoot("aiter", "aiter", "amd-aiter", standin.VERSION, ()),)
    built = modules(image, read_config(aiter / "jit" / "optCompilerConfig.json"), {standin.MODULE})
    work = tmp_path / "work"
    work.mkdir()
    assert built is not None

    laid = planner.planned(built.inputs)(blobs, work)

    tree = work / "tree"
    core = tree / "site" / "aiter" / "jit" / "core.py"
    assert core.is_symlink() and laid.linked
    assert any(Path(os.path.realpath(core)).is_relative_to(path) for path in laid.linked)
    assert (laid.tracked, laid.image_root, laid.laid, laid.upstream_ref) == (
        tree,
        tree / "site" / "aiter" / "jit",
        frozenset(),
        "",
    )


def test_a_module_build_whose_image_or_tree_cannot_be_read_is_the_machines_failure(
    tmp_path: Path, aiter: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    planner, blobs, modules = _module_plan(tmp_path, {})
    config = read_config(aiter / "jit" / "optCompilerConfig.json")
    image = (EnvRoot("aiter", "aiter", "amd-aiter", standin.VERSION, ()),)
    built = modules(image, config, {standin.MODULE})
    runner = IsolatedBuilds(planner, blobs, Isolation((), None), {AITER_COMPONENT: standin.FACTORY})
    assert built is not None

    def unlaid(*args: object, **kwargs: object) -> None:
        raise farm_module.FarmError("the image's aiter is not a package")

    for stand_in, says in (
        (unlaid, "the tree of aiter's modules cannot be laid: the image's aiter is not a package"),
        (lambda *args, **kwargs: None, "the tree of aiter's modules has no meta directory"),
    ):
        scratch = tmp_path / f"scratch-{says[-9:]}"
        scratch.mkdir()
        monkeypatch.setattr(aiter_modules, "build_farm", stand_in)
        with pytest.raises(BuildInfraError) as failed:
            runner(built.inputs)(scratch)
        assert str(failed.value) == says

    def nowhere(name: str, python: str, cwd: Path) -> Path:
        raise farm_module.FarmError("python3 cannot import aiter")

    monkeypatch.setattr(aiter_modules, "locate_package", nowhere)
    with pytest.raises(BuildInfraError) as failed:
        _module_plan(tmp_path / "again", {})[2](image, config, {standin.MODULE})
    assert str(failed.value) == "the image's aiter cannot be found: python3 cannot import aiter"
