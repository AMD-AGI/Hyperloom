# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The modules an image's own tables need and its ``aiter/jit`` lacks: which they are, and the prewarm that builds them on
CPU and installs them into the image, over the stand-in aiter."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import stat
import sys
import time
from collections.abc import Mapping
from pathlib import Path

import pytest

from hyperloom.measure import farm as farm_module
from hyperloom.measure.jit.native.store import BuildInfraError
from hyperloom.measure.jit.prewarmed import unlike_prewarmed
from hyperloom.measure.jit.session import link_prebuilt
from hyperloom.measure.runner.native import aiter_modules, prewarm
from hyperloom.measure.runner.native.aiter_modules import MODULES_FILE
from hyperloom.measure.runner.native.builder import BuildMachine, tree_dir
from hyperloom.measure.runner.native.isolated import ISOLATION_UID, JOB_FILE, Isolation
from hyperloom.measure.runner.native.prewarm import PrewarmError, isolated_builder
from hyperloom.measure.runner.native.tests import _aiter_standin as standin
from hyperloom.measure.runner.native.tests._bwrap_compile import bwrap_compile_isolation
from hyperloom.rounds.aiter_jit import (
    AITER_PREWARM_MANIFEST,
    read_prewarm_manifest,
    tuned_tables_sha256,
)

GFX = "gfx950"
#: A second table module, generated from another variable's table.
BLOCKSCALE = "module_gemm_blockscale"
BLOCKSCALE_VARIABLE = "AITER_CONFIG_GEMM_A8W8_BLOCKSCALE"
#: The card's CU count a prewarm builds for, and the tables of every table module of :func:`image`.
CU_NUM = 256
TABLES = (standin.TABLE_VARIABLE, BLOCKSCALE_VARIABLE)
#: A table module aiter cannot build by name (it fetches a third-party checkout): left to the launch.
FETCHING = "module_gemm_fetching"


def image(root: Path, *, missing: tuple[str, ...] = (standin.MODULE, BLOCKSCALE, FETCHING)) -> Path:
    """The stand-in aiter with two more table modules; ``missing`` are not in its ``aiter/jit``."""
    package = standin.aiter_image(root)
    config = json.loads((package / "jit" / "optCompilerConfig.json").read_text(encoding="utf-8"))
    generator = standin.GENERATOR.replace(standin.TABLE_VARIABLE, BLOCKSCALE_VARIABLE)
    config[BLOCKSCALE] = {**standin.entry("k.cu"), "blob_gen_cmd": generator}
    config[FETCHING] = {**config[standin.MODULE], "third_party": ["'ck'"]}
    (package / "jit" / "optCompilerConfig.json").write_text(json.dumps(config), encoding="utf-8")
    for name in (BLOCKSCALE, FETCHING):
        (package / "jit" / f"{name}.so").write_text("image build", encoding="utf-8")
    for name in missing:
        (package / "jit" / f"{name}.so").unlink()
    return package


class StandIn:
    """A builder that writes ``built:<name>`` for every module it is asked for, or fails as told."""

    def __init__(self, *, fail: Exception | None = None, skip: frozenset[str] = frozenset()) -> None:
        self.calls: list[frozenset[str]] = []
        self.fail, self.skip = fail, skip

    def __call__(self, package: Path, modules: frozenset[str], scratch: Path) -> Mapping[str, Path]:
        self.calls.append(modules)
        if self.fail is not None:
            raise self.fail
        built = {}
        for name in sorted(modules - self.skip):
            built[name] = scratch / f"{name}.so"
            built[name].write_bytes(b"\x7fELF built:" + name.encode())
        return built


def jit_listing(package: Path) -> dict[str, bytes]:
    jit = package / "jit"
    return {path.name: path.read_bytes() for path in sorted(jit.iterdir()) if path.is_file()}


def test_the_module_exports_the_prewarm_and_its_builders() -> None:
    """The prewarm names the modules it builds and leaves in its report: no export names them for a test alone."""
    assert sorted(prewarm.__all__) == [
        "ModuleBuilder",
        "PrewarmError",
        "PrewarmReport",
        "build_environment",
        "isolated_builder",
        "preflight_build",
        "prewarm",
    ]


@pytest.mark.parametrize(
    ("tables", "built", "left"),
    [
        (list(TABLES), (standin.MODULE, BLOCKSCALE), (FETCHING,)),
        ([standin.TABLE_VARIABLE], (standin.MODULE,), (FETCHING,)),
        ([BLOCKSCALE_VARIABLE], (BLOCKSCALE,), ()),
    ],
    ids=["every-table", "one-table", "another-table"],
)
def test_the_table_modules_the_image_lacks_are_built_or_left_and_no_other_module_is(
    tmp_path: Path, tables: list[str], built: tuple[str, ...], left: tuple[str, ...]
) -> None:
    package = image(tmp_path / "image")
    (package / "jit" / f"{standin.OTHER}.so").unlink()
    builder = StandIn()

    report = prewarm.prewarm(package, builder, gfx=GFX, cu_num=CU_NUM, tables=tables)

    assert builder.calls == [frozenset(built)], "only the tables' modules the image lacks that aiter builds by name"
    assert report.built == built and report.left == left and report.present == () and not report.failure
    assert not (package / "jit" / f"{standin.OTHER}.so").exists(), "a module no tuned table generates is not built"


def test_an_image_that_lacks_no_table_module_has_nothing_built(tmp_path: Path) -> None:
    builder = StandIn()

    report = prewarm.prewarm(image(tmp_path / "full", missing=()), builder, gfx=GFX, cu_num=CU_NUM, tables=TABLES)

    assert builder.calls == [] and report.built == () and report.left == ()
    assert report.present == (standin.MODULE, BLOCKSCALE, FETCHING)


def test_an_image_whose_module_config_cannot_be_read_says_so_rather_than_nothing_missing(tmp_path: Path) -> None:
    package = image(tmp_path / "image")
    (package / "jit" / "optCompilerConfig.json").unlink()
    builder = StandIn()

    report = prewarm.prewarm(package, builder, gfx=GFX, cu_num=CU_NUM, tables=TABLES)

    assert report.failure.startswith("the module config cannot be read: [Errno 2]") and builder.calls == []
    assert report.built == () and report.present == () and report.left == ()


def test_prewarm_builds_what_is_missing_installs_it_with_a_manifest_and_a_rerun_does_nothing(tmp_path: Path) -> None:
    package = image(tmp_path / "image")
    builder = StandIn()

    report = prewarm.prewarm(package, builder, gfx=GFX, cu_num=CU_NUM, tables=TABLES)

    assert builder.calls == [frozenset({standin.MODULE, BLOCKSCALE})], "only what is missing and buildable by name"
    assert report.built == (standin.MODULE, BLOCKSCALE) and report.left == (FETCHING,) and not report.failure
    assert report.present == ()
    jit = package / "jit"
    assert (jit / f"{standin.MODULE}.so").read_bytes() == b"\x7fELF built:" + standin.MODULE.encode()
    assert not (jit / f"{FETCHING}.so").exists(), "a module aiter cannot build by name is left to the launch"
    entries = read_prewarm_manifest(jit)
    assert set(entries) == {standin.MODULE, BLOCKSCALE}
    for name, entry in entries.items():
        assert entry["sha256"] == hashlib.sha256((jit / f"{name}.so").read_bytes()).hexdigest()
        assert entry["gfx"] == GFX and entry["built_at"].endswith("Z")
        assert entry["tables_sha256"] == tuned_tables_sha256(package / "configs")
    assert report.manifest == str(jit / AITER_PREWARM_MANIFEST)
    assert not [path.name for path in jit.iterdir() if path.name.startswith(".")], "no temporary file is left"

    before = jit_listing(package)
    again = prewarm.prewarm(package, builder, gfx=GFX, cu_num=CU_NUM, tables=TABLES)

    assert len(builder.calls) == 1, "a rerun builds nothing"
    assert again.built == () and again.present == (standin.MODULE, BLOCKSCALE) and again.left == (FETCHING,)
    assert jit_listing(package) == before


@pytest.mark.parametrize(("directory", "installed"), [(0o755, 0o644), (0o750, 0o640), (0o700, 0o600)])
def test_the_installed_modules_and_their_manifest_are_read_by_whoever_reads_the_jit_directory(
    tmp_path: Path, directory: int, installed: int
) -> None:
    package = image(tmp_path / "image")
    jit = package / "jit"
    jit.chmod(directory)

    report = prewarm.prewarm(package, StandIn(), gfx=GFX, cu_num=CU_NUM, tables=TABLES)

    names = [f"{standin.MODULE}.so", f"{BLOCKSCALE}.so", AITER_PREWARM_MANIFEST]
    assert not report.failure and [stat.S_IMODE((jit / name).stat().st_mode) for name in names] == [installed] * 3
    text = (jit / AITER_PREWARM_MANIFEST).read_text(encoding="utf-8")
    document = json.loads(text)
    assert text == json.dumps(document, indent=2, sort_keys=True)
    assert [entry["name"] for entry in document["modules"]] == sorted([standin.MODULE, BLOCKSCALE])
    assert all(
        set(entry)
        == {"name", "sha256", "tables_sha256", "gfx", "cu_num", "build_variables", "build_environment", "built_at"}
        for entry in document["modules"]
    )
    assert set(document) == {"schema", "modules"}


def test_the_cpu_build_runner_builds_nothing_for_modules_aiter_cannot_build_by_name(tmp_path, monkeypatch) -> None:
    rig = CpuRig(tmp_path, monkeypatch)
    scratch = tmp_path / "scratch"
    scratch.mkdir()

    assert rig.builder(rig.package, frozenset({"module_with_no_entry"}), scratch) == {}
    assert not (scratch / "build").exists(), "nothing was laid or compiled"


def test_a_rerun_after_one_more_module_went_missing_keeps_the_earlier_manifest_entries(tmp_path: Path) -> None:
    package = image(tmp_path / "image", missing=(standin.MODULE,))
    builder = StandIn()
    prewarm.prewarm(package, builder, gfx=GFX, cu_num=CU_NUM, tables=TABLES)
    (package / "jit" / f"{BLOCKSCALE}.so").unlink()

    report = prewarm.prewarm(package, builder, gfx=GFX, cu_num=CU_NUM, tables=TABLES)

    assert builder.calls[-1] == frozenset({BLOCKSCALE}) and report.built == (BLOCKSCALE,)
    assert set(read_prewarm_manifest(package / "jit")) == {standin.MODULE, BLOCKSCALE}


@pytest.mark.parametrize(
    ("builder", "named"),
    [
        (StandIn(fail=BuildInfraError("the builder failed its preflight")), "BuildInfraError"),
        (StandIn(fail=PrewarmError("the build failed: compile_error")), "compile_error"),
        (StandIn(skip=frozenset({BLOCKSCALE})), f"the build made no {BLOCKSCALE}"),
    ],
    ids=["machine", "compile", "incomplete"],
)
def test_a_failed_build_leaves_the_image_unchanged_and_says_why(tmp_path: Path, builder: StandIn, named: str) -> None:
    package = image(tmp_path / "image")
    before = jit_listing(package)

    report = prewarm.prewarm(package, builder, gfx=GFX, cu_num=CU_NUM, tables=TABLES)

    assert named in report.failure and report.built == ()
    assert jit_listing(package) == before


def test_an_install_that_fails_part_way_leaves_no_module_and_no_temporary_file(tmp_path: Path, monkeypatch) -> None:
    package = image(tmp_path / "image")
    before = jit_listing(package)
    copy = prewarm.shutil.copyfile

    def full_disk(source: Path, target: Path) -> None:
        if Path(source).name == f"{BLOCKSCALE}.so":
            raise OSError(28, "No space left on device")
        copy(source, target)

    monkeypatch.setattr(prewarm.shutil, "copyfile", full_disk)
    report = prewarm.prewarm(package, StandIn(), gfx=GFX, cu_num=CU_NUM, tables=TABLES)

    assert report.failure == "OSError: [Errno 28] No space left on device" and report.built == ()
    assert jit_listing(package) == before, "the module copied before the failure is not installed either"


def test_a_manifest_of_another_schema_lists_nothing(tmp_path: Path) -> None:
    manifest = tmp_path / AITER_PREWARM_MANIFEST
    manifest.write_text(json.dumps({"schema": "other/1", "modules": [{"name": "m"}]}), "utf-8")
    assert read_prewarm_manifest(tmp_path) == {}
    manifest.write_text("not json", "utf-8")
    assert read_prewarm_manifest(tmp_path) == {}


class CpuRig:
    """The CPU build runner of touched modules over the stand-in aiter, its compile under ``isolation`` (by default no
    user change: the test's own)."""

    def __init__(
        self,
        tmp: Path,
        monkeypatch: pytest.MonkeyPatch,
        located: Path | None = None,
        isolation: Isolation = Isolation((), None),
    ) -> None:
        self.package = standin.aiter_image(tmp / "image")
        (self.package / "jit" / f"{standin.MODULE}.so").unlink()
        found = located or self.package
        locate = lambda name, python, cwd: found.parent / name  # noqa: E731
        for module in (aiter_modules, farm_module, prewarm):
            monkeypatch.setattr(module, "locate_package", locate)
        machine = BuildMachine("prewarm", "prewarm", GFX, sys.executable)
        self.builder = isolated_builder(machine, isolation=lambda: isolation, factory=standin.FACTORY, environ={})


def test_the_cpu_build_runner_builds_the_missing_modules_from_the_images_own_tree(tmp_path, monkeypatch) -> None:
    rig = CpuRig(tmp_path, monkeypatch)

    report = prewarm.prewarm(rig.package, rig.builder, gfx=GFX, cu_num=CU_NUM, tables=TABLES)

    assert report.built == (standin.MODULE,) and not report.failure
    built = (rig.package / "jit" / f"{standin.MODULE}.so").read_bytes()
    assert built == standin.built(GFX, standin.IMAGE_KERNEL), "built for the target from the image's k.cu"
    assert set(read_prewarm_manifest(rig.package / "jit")) == {standin.MODULE}


@pytest.mark.agent_isolation
def test_under_bubblewrap_the_cpu_build_runner_builds_the_missing_modules_from_the_images_own_tree(
    tmp_path, monkeypatch
) -> None:
    """The farm the compile builds from lies in its work directory and links into the image's aiter, which the sandbox
    shows read-only."""
    rig = CpuRig(tmp_path, monkeypatch, isolation=bwrap_compile_isolation(monkeypatch))

    report = prewarm.prewarm(rig.package, rig.builder, gfx=GFX, cu_num=CU_NUM, tables=TABLES)

    assert (report.built, report.failure) == ((standin.MODULE,), "")
    built = (rig.package / "jit" / f"{standin.MODULE}.so").read_bytes()
    assert built == standin.built(GFX, standin.IMAGE_KERNEL), "built for the target from the image's k.cu"


def test_the_compile_is_handed_its_plan_and_its_job_readable_by_their_owner_alone(tmp_path, monkeypatch) -> None:
    """The compile owns the work directory it is given, so no other user need read what it is told to build."""
    rig = CpuRig(tmp_path, monkeypatch)
    scratch = tmp_path / "scratch"
    scratch.mkdir()

    built = rig.builder(rig.package, frozenset({standin.MODULE}), scratch)

    staging = built[standin.MODULE].parent.parent
    plan, job = tree_dir(staging) / MODULES_FILE, staging / JOB_FILE
    assert [stat.S_IMODE(path.stat().st_mode) for path in (plan, job)] == [0o600, 0o600]


@pytest.mark.parametrize(
    ("uid", "mode"), [(None, 0o700), (os.getuid(), 0o701)], ids=["own-user-or-bubblewrap", "another-user"]
)
def test_only_a_compile_as_another_user_is_let_through_the_scratch(tmp_path, monkeypatch, uid, mode) -> None:
    rig = CpuRig(tmp_path, monkeypatch)
    machine = BuildMachine("prewarm", "prewarm", GFX, sys.executable)
    builder = isolated_builder(
        machine, isolation=lambda: Isolation((), uid, ISOLATION_UID), factory=standin.FACTORY, environ={}
    )
    scratch = tmp_path / "scratch"
    scratch.mkdir(mode=0o700)
    scratch.chmod(0o700)

    assert standin.MODULE in builder(rig.package, frozenset({standin.MODULE}), scratch)

    assert stat.S_IMODE(scratch.stat().st_mode) == mode


def test_the_cpu_build_merges_a_models_tables_below_its_own_tree_not_in_the_images_tmp(tmp_path, monkeypatch) -> None:
    rig = CpuRig(tmp_path, monkeypatch)
    model = rig.package / "configs" / "model_configs" / "qwen3_a8w8_tuned_gemm.csv"
    model.parent.mkdir()
    model.write_text("M,N,K\n7,8,9\n", encoding="utf-8")

    report = prewarm.prewarm(rig.package, rig.builder, gfx=GFX, cu_num=CU_NUM, tables=TABLES)

    assert not report.failure, "the image's /tmp/aiter_configs is not the build user's to write"
    assert report.built == (standin.MODULE,)


def test_a_compile_error_of_the_cpu_build_installs_nothing_and_names_the_error(tmp_path, monkeypatch) -> None:
    rig = CpuRig(tmp_path, monkeypatch)
    (rig.package.parent / standin.KERNEL).write_text("#error the image's tree does not compile\n", encoding="utf-8")
    before = jit_listing(rig.package)

    report = prewarm.prewarm(rig.package, rig.builder, gfx=GFX, cu_num=CU_NUM, tables=TABLES)

    assert report.failure.startswith("PrewarmError: the build failed: compile_error: the compile exited 1")
    assert "the image's tree does not compile" in report.failure
    assert jit_listing(rig.package) == before


def test_the_cpu_build_runner_refuses_an_interpreter_that_imports_another_aiter(tmp_path, monkeypatch) -> None:
    other = standin.aiter_image(tmp_path / "other")
    rig = CpuRig(tmp_path, monkeypatch, located=other)
    before = jit_listing(rig.package)

    report = prewarm.prewarm(rig.package, rig.builder, gfx=GFX, cu_num=CU_NUM, tables=TABLES)

    assert report.failure == f"PrewarmError: {sys.executable} imports aiter from {other}, not from {rig.package}"
    assert jit_listing(rig.package) == before


def _a8w8_image(root: Path, *, built_from: str) -> Path:
    """The stand-in aiter with its table module named as aiter's ``module_gemm_a8w8`` (``AITER_CONFIG_GEMM_A8W8``'s
    table), that module missing, and a table with a row for a gfx950 of 256 CUs and one for a gfx942 of 80."""
    package = standin.aiter_image(root)
    config_file = package / "jit" / "optCompilerConfig.json"
    config = json.loads(config_file.read_text(encoding="utf-8"))
    config["module_gemm_a8w8"] = config.pop(standin.MODULE)
    config_file.write_text(json.dumps(config), encoding="utf-8")
    (package / "jit" / f"{standin.MODULE}.so").unlink()
    (package / "configs" / "a8w8_tuned_gemm.csv").write_text(
        f"gfx,cu_num,M,N,K,kernelName\ngfx950,256,1,2,3,{built_from}_card\ngfx942,80,1,2,3,{built_from}_other\n",
        encoding="utf-8",
    )
    return package


@pytest.mark.parametrize(("cu_num", "kernels", "installed"), [(256, "k_card", True), (256, "k_other", False)])
def test_a_build_for_a_cards_cu_count_is_installed_only_when_it_covers_that_cards_rows(
    tmp_path: Path, cu_num: int, kernels: str, installed: bool
) -> None:
    """aiter compiles the rows of the build's ``(gfx, CU_NUM)`` only; a module that lacks one of them is what the launch
    preflight moves aside again, so it is not installed. A row of another GPU's is no reason to refuse it."""
    package = _a8w8_image(tmp_path / "image", built_from="k")

    def builder(_package: Path, modules: frozenset[str], scratch: Path) -> Mapping[str, Path]:
        (scratch / "module_gemm_a8w8.so").write_bytes(b"\x7fELF " + kernels.encode())
        return {"module_gemm_a8w8": scratch / "module_gemm_a8w8.so"}

    report = prewarm.prewarm(package, builder, gfx=GFX, cu_num=cu_num, tables=["AITER_CONFIG_GEMM_A8W8"])

    jit = package / "jit"
    if installed:
        assert report.built == ("module_gemm_a8w8",) and not report.failure
        assert read_prewarm_manifest(jit)["module_gemm_a8w8"]["cu_num"] == cu_num
    else:
        assert report.built == () and not (jit / "module_gemm_a8w8.so").exists()
        assert report.failure == (
            "PrewarmError: the built modules lack kernels of gfx950/256 rows of a8w8_tuned_gemm.csv"
        )


_A4W4 = "module_gemm_a4w4_blockscale"
_A4W4_CK = "a4w4_blockscale_256x64x128x128_16x16_16x16_8x32x1_8x32x1_1x32x1x8_8_2x2_intrawave_v3"


@pytest.mark.parametrize(("kernels", "installed"), [(_A4W4_CK, True), ("another_ck_kernel", False)])
def test_an_a4w4_build_is_held_to_the_ck_kernels_of_the_narrow_n_overlay_not_its_triton_and_flydsl_ones(
    tmp_path: Path, kernels: str, installed: bool
) -> None:
    """aiter's narrow-N overlay of the a4w4 table (``model_configs/narrow_n_a4w4_blockscale_tuned_gemm.csv``, no libtype
    column) selects Triton and FlyDSL kernels that its CK codegen leaves out of the module, and the CK kernels they fall
    back to, which it builds in: the module is installed when it holds those, whatever the overlay's own kernels."""
    package = image(tmp_path / "image", missing=(standin.MODULE,))
    config_file = package / "jit" / "optCompilerConfig.json"
    config = json.loads(config_file.read_text(encoding="utf-8"))
    entry = config.pop(standin.MODULE)
    config[_A4W4] = {
        **entry,
        "blob_gen_cmd": standin.GENERATOR.replace(standin.TABLE_VARIABLE, "AITER_CONFIG_GEMM_A4W4"),
    }
    config_file.write_text(json.dumps(config), encoding="utf-8")
    (package / "configs" / "a4w4_blockscale_tuned_gemm.csv").write_text(
        "gfx,cu_num,M,N,K,kernelId,splitK,us,kernelName,tflops,bw,errRatio\n"
        "gfx950,256,32,800,5120,21,0,9.9035,_ZN5aiter41f4gemm_bf16_per1x32Fp4_BpreShuffle_32x128E,26.47,220.24,0.0\n",
        encoding="utf-8",
    )
    overlays = package / "configs" / "model_configs"
    overlays.mkdir(exist_ok=True)
    (overlays / "narrow_n_a4w4_blockscale_tuned_gemm.csv").write_text(
        "gfx,cu_num,M,N,K,kernelId,splitK,us,kernelName,tflops,bw,errRatio,fallbackKernelName,fallbackSplitK\n"
        "gfx950,256,96,512,7168,-1,0,7.3241,triton_preshuffle_bm32_bn128_bk256_ks8_w4_wpe2_s3_g1_mi16_cmcg,96.21,310.94,"
        f"0.01,{_A4W4_CK},0\n"
        "gfx950,256,32,256,4096,-1,0,5.1356,flydsl_mxpsh_32x32x256_F4_F4_B16_w4_x0_sk8,13.07,118.04,0.01,,0\n",
        encoding="utf-8",
    )

    def builder(_package: Path, modules: frozenset[str], scratch: Path) -> Mapping[str, Path]:
        (scratch / f"{_A4W4}.so").write_bytes(b"\x7fELF " + kernels.encode())
        return {_A4W4: scratch / f"{_A4W4}.so"}

    report = prewarm.prewarm(package, builder, gfx=GFX, cu_num=256, tables=["AITER_CONFIG_GEMM_A4W4"])

    if installed:
        assert report.built == (_A4W4,) and not report.failure
    else:
        assert report.built == () and not (package / "jit" / f"{_A4W4}.so").exists()
        assert report.failure == (
            "PrewarmError: the built modules lack kernels of gfx950/256 rows of narrow_n_a4w4_blockscale_tuned_gemm.csv"
        )


def test_the_launch_preflights_build_runs_in_this_process_with_its_report_as_a_mapping(tmp_path, monkeypatch) -> None:
    """What the measure runner hands the launch preflight for the modules it moved aside: the prewarm, for the card's CU
    count, with the image's interpreter."""
    package = _a8w8_image(tmp_path / "image", built_from="k")
    seen: dict[str, object] = {}

    def builder_for(machine: BuildMachine, *, environ: Mapping[str, str] | None = None) -> prewarm.ModuleBuilder:
        seen.update(gfx=machine.gfx_arch, python=machine.python, cu=(environ or {}).get("CU_NUM"))

        def build(_package: Path, modules: frozenset[str], scratch: Path) -> Mapping[str, Path]:
            (scratch / "module_gemm_a8w8.so").write_bytes(b"\x7fELF k_card")
            return {"module_gemm_a8w8": scratch / "module_gemm_a8w8.so"}

        return build

    monkeypatch.setattr(prewarm, "isolated_builder", builder_for)

    report = prewarm.preflight_build(package, ["AITER_CONFIG_GEMM_A8W8"], GFX, 256)

    assert seen == {"gfx": GFX, "python": "python3", "cu": "256"}
    assert set(report) == {"built", "present", "left", "failure", "manifest", "seconds"}
    assert report["manifest"] == str(package / "jit" / AITER_PREWARM_MANIFEST) and report["seconds"] >= 0
    assert report["built"] == ("module_gemm_a8w8",) and report["failure"] == ""
    assert read_prewarm_manifest(package / "jit")["module_gemm_a8w8"]["cu_num"] == 256


def test_the_build_runs_under_what_a_tests_server_has_with_the_cards_cu_count() -> None:
    """The build takes the runner's environment, which a test's server inherits, whatever a variable's name
    (``FLATMM_HIP_CLANG_PATH``, ``ENABLE_CK``, ``CC``), less the GPU masks and credentials; ``CU_NUM`` is the card's,
    ``GPU_ARCHS`` the build's own target."""
    runner = {
        "FLATMM_HIP_CLANG_PATH": "/custom/llvm/bin",
        "ENABLE_CK": "0",
        "CC": "/usr/bin/gcc-13",
        "GPU_ARCHS": "gfx942",
        "CU_NUM": "304",
        "HIP_CLANG_PATH": "/opt/rocm/llvm/bin",
        "AITER_LOG_MORE": "1",
        "ROCM_PATH": "/opt/rocm",
        "LD_LIBRARY_PATH": "/opt/rocm/lib",
        "PATH": "/usr/bin",
    }
    masks_and_secrets = {"HIP_VISIBLE_DEVICES": "0,1", "ROCR_VISIBLE_DEVICES": "0", "OPENAI_API_KEY": "sk-secret"}

    built = prewarm.build_environment({**runner, **masks_and_secrets}, 256)

    assert built == {**runner, "CU_NUM": "256"}


def test_the_preflight_build_runs_under_a_tests_environment_and_records_what_the_build_read(
    tmp_path, monkeypatch
) -> None:
    """A variable the build reads (``FLATMM_HIP_CLANG_PATH``, ``ENABLE_CK``) is built under as the environment has it,
    and recorded, so a test whose server sets it otherwise builds its own."""
    package = _a8w8_image(tmp_path / "image", built_from="k")
    config_file = package / "jit" / "optCompilerConfig.json"
    config = json.loads(config_file.read_text(encoding="utf-8"))
    config["module_gemm_a8w8"]["hip_clang_path"] = "os.environ.get('FLATMM_HIP_CLANG_PATH')"
    config_file.write_text(json.dumps(config), encoding="utf-8")
    for name, value in {"FLATMM_HIP_CLANG_PATH": "/custom/llvm/bin", "ENABLE_CK": "0", "AITER_LOG_MORE": "1"}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("CU_NUM", raising=False)
    built_under: list[Mapping[str, str]] = []

    def builder_for(machine: BuildMachine, *, environ: Mapping[str, str] | None = None) -> prewarm.ModuleBuilder:
        built_under.append(dict(environ or {}))

        def build(_package: Path, modules: frozenset[str], scratch: Path) -> Mapping[str, Path]:
            (scratch / "module_gemm_a8w8.so").write_bytes(b"\x7fELF k_card")
            return {"module_gemm_a8w8": scratch / "module_gemm_a8w8.so"}

        return build

    monkeypatch.setattr(prewarm, "isolated_builder", builder_for)

    report = prewarm.preflight_build(package, ["AITER_CONFIG_GEMM_A8W8"], GFX, 256)

    assert report["built"] == ("module_gemm_a8w8",)
    [environ] = built_under
    assert environ["CU_NUM"] == "256" and environ["AITER_LOG_MORE"] == "1"
    assert environ["FLATMM_HIP_CLANG_PATH"] == "/custom/llvm/bin" and environ["ENABLE_CK"] == "0"
    entry = read_prewarm_manifest(package / "jit")["module_gemm_a8w8"]
    assert {"FLATMM_HIP_CLANG_PATH", "ENABLE_CK", "GPU_ARCHS"} <= set(entry["build_variables"])
    assert entry["build_environment"] == {"FLATMM_HIP_CLANG_PATH": "/custom/llvm/bin", "ENABLE_CK": "0"}
    assert entry["cu_num"] == 256 and entry["gfx"] == GFX
    same = {"AITER_LOG_MORE": "1", "FLATMM_HIP_CLANG_PATH": "/custom/llvm/bin", "ENABLE_CK": "0"}
    assert unlike_prewarmed(package / "jit", [same], GFX) == frozenset()
    without = {name: value for name, value in same.items() if name != "FLATMM_HIP_CLANG_PATH"}
    assert unlike_prewarmed(package / "jit", [without], GFX) == {"module_gemm_a8w8"}


def test_a_test_that_starts_while_a_module_is_installed_links_none_or_the_whole_module(tmp_path, monkeypatch) -> None:
    """The copy into the image's ``aiter/jit`` is half written when a test's start lists the directory (the hook runs
    the linker then): it must find no module of that name, never the half."""
    package = image(tmp_path / "image")
    whole = b"\x7fELF built:" + standin.MODULE.encode() + b" " + b"k" * 4096
    copy = prewarm.shutil.copyfile
    seen: list[bytes | None] = []

    def copy_with_a_test_starting_halfway(source: Path, target: Path) -> None:
        data = Path(source).read_bytes()
        Path(target).write_bytes(data[: len(data) // 2])
        content = tmp_path / f"test-{len(seen)}"
        content.mkdir()
        link_prebuilt(package / "jit", content, frozenset())
        linked = content / f"{standin.MODULE}.so"
        seen.append(linked.read_bytes() if linked.exists() else None)
        copy(source, target)

    def builder(_package: Path, modules: frozenset[str], scratch: Path) -> Mapping[str, Path]:
        built = {name: scratch / f"{name}.so" for name in modules}
        for name, path in built.items():
            path.write_bytes(whole if name == standin.MODULE else b"\x7fELF built:" + name.encode())
        return built

    monkeypatch.setattr(prewarm.shutil, "copyfile", copy_with_a_test_starting_halfway)
    report = prewarm.prewarm(package, builder, gfx=GFX, cu_num=CU_NUM, tables=TABLES)

    assert report.built == (standin.MODULE, BLOCKSCALE) and len(seen) == 2
    assert all(found in (None, whole) for found in seen), "a test linked a half-written module"
    assert (package / "jit" / f"{standin.MODULE}.so").read_bytes() == whole


@pytest.mark.parametrize(
    ("skip", "level", "said"),
    [
        (frozenset(), logging.INFO, f"aiter prewarm installed {standin.MODULE}, {BLOCKSCALE}"),
        (
            frozenset({BLOCKSCALE}),
            logging.WARNING,
            "aiter prewarm installed nothing; the launch builds at its first prefill: PrewarmError: the build made no "
            f"{BLOCKSCALE}",
        ),
    ],
    ids=["installed", "failed"],
)
def test_the_prewarm_says_what_it_installed_or_why_nothing_and_how_long_it_took(
    tmp_path, caplog, skip: frozenset[str], level: int, said: str
) -> None:
    package = image(tmp_path / "image")
    stand_in = StandIn(skip=skip)

    def builder(_package: Path, modules: frozenset[str], scratch: Path) -> Mapping[str, Path]:
        time.sleep(0.05)
        return stand_in(_package, modules, scratch)

    caplog.set_level(logging.INFO, logger=prewarm.logger.name)
    report = prewarm.prewarm(package, builder, gfx=GFX, cu_num=CU_NUM, tables=TABLES)

    last = caplog.records[-1]
    assert (last.levelno, last.getMessage()) == (level, said)
    assert 0.05 <= report.seconds < 60 and report.seconds == round(report.seconds, 3)
    nothing = prewarm.prewarm(image(tmp_path / "full", missing=()), stand_in, gfx=GFX, cu_num=CU_NUM, tables=TABLES)
    assert caplog.records[-1] is last and nothing.built == (), "a prewarm with nothing to build says nothing"


def test_the_build_says_what_it_builds_for_which_card_and_how_long_before_it_starts(tmp_path, caplog) -> None:
    package = image(tmp_path / "image")
    said_before: list[list[str]] = []

    def builder(_package: Path, modules: frozenset[str], scratch: Path) -> Mapping[str, Path]:
        said_before.append([record.getMessage() for record in caplog.records if record.levelno == logging.WARNING])
        return StandIn()(_package, modules, scratch)

    caplog.set_level(logging.WARNING)
    prewarm.prewarm(package, builder, gfx=GFX, cu_num=256, tables=TABLES)

    [said] = said_before
    assert said == [
        f"aiter prewarm: building {standin.MODULE}, {BLOCKSCALE} for {GFX}/256 on CPU, about 130 s "
        "(each module's typical build on a card)"
    ]
