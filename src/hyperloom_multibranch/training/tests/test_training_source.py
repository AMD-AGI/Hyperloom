# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The Primus checkout as the specialists' source: laid out as a tree with its nested Megatron-LM and Primus-Turbo,
edited in a branch worktree, checked by compiling, and the worktree's patch applied where a training test runs."""

import subprocess
from pathlib import Path

import pytest

from hyperloom.common.outside_facts.component_layout import LayoutSpecError, parse_layout
from hyperloom.measure.compile import COMPONENT_LAYOUTS, LocalBlobStore
from hyperloom_multibranch.specialist.precheck import CheckFailed, compile_change
from hyperloom_multibranch.specialist.worktree import SourceBase
from hyperloom_multibranch.training.planner import PatchFile
from hyperloom_multibranch.training.staging import stage_tree


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd, check=True, capture_output=True
    )


@pytest.fixture
def checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "Primus"
    nested = {
        "third_party/Megatron-LM": {"megatron/core/dispatch.py": "FAST = False\n"},
        "third_party/Primus-Turbo": {
            "primus_turbo/triton/activation/swiglu_kernel.py": "BLOCK = 128\n",
            "csrc/kernels/deep_ep/intranode.cu": "// dispatch\n",
            "tests/pytorch/ops/test_activation.py": "def test_swiglu(): pass\n",
        },
        "third_party/aiter": {
            "aiter/ops/mha.py": "def _flash_attn_backward(): pass\n",
            "aiter_meta/csrc/cpp_itfs/mha_bwd.cu": "// bwd\n",
            "aiter_meta/3rdparty/composable_kernel/include/ck_tile/ops/fmha/pipeline/block_fmha_bwd.hpp": "// pipeline\n",
            "aiter_meta/3rdparty/composable_kernel/example/ck_tile/01_fmha/generate.py": "print()\n",
            "aiter_meta/hsa/fmha_bwd.co": "binary\n",
        },
    }
    for repo, files in nested.items():
        for path, text in files.items():
            (root / repo / path).parent.mkdir(parents=True, exist_ok=True)
            (root / repo / path).write_text(text)
        _git(root / repo, "init", "-q")
        _git(root / repo, "add", "-A")
        _git(root / repo, "commit", "-qm", repo)
    for path, text in {
        "primus/core/runtime.py": "STEPS = 1\n",
        "primus/configs/models/gpt.yaml": "layers: 24\n",
        "runner/helpers/envs/MI325X.sh": "export A=1\n",
        "examples/megatron/configs/MI325X/gpt.yaml": "global_batch_size: 640\n",
    }.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(text)
    (root / "untracked.txt").write_text("stays out\n")
    _git(root, "init", "-q")
    _git(root, "add", "primus", "runner", "examples")
    _git(root, "commit", "-qm", "primus")
    monkeypatch.setenv("FRAMEWORK_REPO_PATH", str(root))
    return root


@pytest.fixture
def worktree(checkout: Path, tmp_path: Path):
    base = SourceBase(tmp_path / "source")
    base.build(("primus",))
    tree = base.worktree("b1", tmp_path / "b1" / "worktree")
    tree.sync("root", ())
    return tree


def test_the_source_base_lays_out_the_trees_sections_with_the_nested_megatron_and_turbo_files(worktree):
    assert (worktree.path / "primus/core/runtime.py").read_text() == "STEPS = 1\n"
    assert (worktree.path / "third_party/Megatron-LM/megatron/core/dispatch.py").read_text() == "FAST = False\n"
    turbo = worktree.path / "third_party/Primus-Turbo"
    assert (turbo / "primus_turbo/triton/activation/swiglu_kernel.py").read_text() == "BLOCK = 128\n"
    assert (turbo / "tests/pytorch/ops/test_activation.py").exists()
    assert (turbo / "csrc/kernels/deep_ep/intranode.cu").read_text() == "// dispatch\n"
    assert (worktree.path / "runner/helpers/envs/MI325X.sh").exists()
    assert not (worktree.path / "examples").exists()
    assert not (worktree.path / "untracked.txt").exists()
    assert worktree.holds("primus")


def test_a_section_below_a_gitfile_naming_nothing_is_laid_out_from_the_repository_that_holds_it(checkout, tmp_path):
    ck = checkout / "third_party/aiter/aiter_meta/3rdparty/composable_kernel"
    (ck / ".git").write_text("gitdir: ../../.git/modules/3rdparty/composable_kernel\n")
    base = SourceBase(tmp_path / "source")
    base.build(("primus",))
    tree = base.worktree("b1", tmp_path / "b1" / "worktree")
    tree.sync("root", ())
    laid = tree.path / "third_party/aiter/aiter_meta/3rdparty/composable_kernel"
    assert (laid / "include/ck_tile/ops/fmha/pipeline/block_fmha_bwd.hpp").read_text() == "// pipeline\n"
    assert not (laid / ".git").exists()


def test_a_change_across_primus_megatron_and_turbo_is_one_patch_that_applies_where_the_test_runs(
    worktree, checkout, tmp_path
):
    kernel = "third_party/Primus-Turbo/primus_turbo/triton/activation/swiglu_kernel.py"
    (worktree.path / "primus/core/runtime.py").write_text("STEPS = 2\n")
    (worktree.path / "third_party/Megatron-LM/megatron/core/dispatch.py").write_text("FAST = True\n")
    (worktree.path / kernel).write_text("BLOCK = 256\n")
    assert compile_change(worktree, "primus") == 3
    blobs = LocalBlobStore(tmp_path / "blobs")
    sha = blobs.put(worktree.diff("primus").encode())
    staging = tmp_path / "staging"
    stage_tree(checkout, staging, (PatchFile("primus", f"patch/primus/{sha}.patch", sha),), blobs)
    assert (staging / "primus/core/runtime.py").read_text() == "STEPS = 2\n"
    assert (staging / "third_party/Megatron-LM/megatron/core/dispatch.py").read_text() == "FAST = True\n"
    assert (staging / kernel).read_text() == "BLOCK = 256\n"
    assert (staging / "third_party/Primus-Turbo/csrc/kernels/deep_ep/intranode.cu").exists()
    assert (checkout / "primus/core/runtime.py").read_text() == "STEPS = 1\n"


def test_the_tree_check_refuses_a_change_that_does_not_compile(worktree):
    (worktree.path / "primus/core/runtime.py").write_text("STEPS = (\n")
    with pytest.raises(CheckFailed, match="does not compile"):
        compile_change(worktree, "primus")


@pytest.mark.parametrize(
    ("path", "taken"),
    [
        ("primus/backends/megatron/patches/moe.py", True),
        ("third_party/Megatron-LM/megatron/core/transformer/moe/router.py", True),
        ("runner/helpers/envs/MI325X.sh", True),
        ("primus/configs/models/megatron/gpt_oss_20B.yaml", True),
        ("examples/megatron/configs/MI325X/gpt_oss_20B-BF16-pretrain.yaml", False),
        ("primus/backends/ext/_C.so", False),
        ("third_party/Primus-Turbo/primus_turbo/pytorch/ops/grouped_gemm.py", True),
        ("third_party/Primus-Turbo/primus_turbo/triton/grouped_gemm/grouped_gemm_kernel.py", True),
        ("third_party/Primus-Turbo/csrc/kernels/deep_ep/intranode.cu", True),
        ("third_party/Primus-Turbo/tests/pytorch/ops/test_hl_swiglu.py", True),
        ("third_party/Primus-Turbo/benchmark/ops/bench_swiglu.py", False),
        (
            "third_party/aiter/aiter_meta/3rdparty/composable_kernel/include/ck_tile/ops/fmha/pipeline/block_fmha_bwd.hpp",
            True,
        ),
        ("third_party/aiter/aiter_meta/csrc/cpp_itfs/mha_bwd.cu", True),
        ("third_party/aiter/aiter_meta/hsa/fmha_bwd.co", False),
        ("third_party/Primus-Turbo/primus_turbo/lib/libprimus_turbo_kernels.so", False),
    ],
)
def test_the_primus_layout_takes_its_sections_and_refuses_the_recipes_and_compiled_files(path, taken):
    spec = COMPONENT_LAYOUTS["primus"].spec
    accepted = spec.place(path) is not None and spec.refused_by(path) is None and spec.native_by(path) is None
    assert accepted is taken


def test_a_tree_lies_over_the_checkout_in_every_section_or_none():
    body = {
        "import_name": "primus",
        "sections": [{"prefix": "primus", "base": "tree"}, {"prefix": "runner", "base": "package"}],
        "refuse": [],
        "native": [],
        "generated": [],
    }
    with pytest.raises(LayoutSpecError, match="lies over the tree in every section or in none"):
        parse_layout("x", body)
    body["sections"][1]["base"] = "tree"
    assert parse_layout("x", body).source_base == "tree"


@pytest.fixture
def maxtext_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "Primus-maxtext"
    nested = {
        "third_party/maxtext": {
            "src/maxtext/layers/moe.py": "CHUNKS = 1\n",
            "src/maxtext/configs/models/mixtral-8x7b.yml": "base_num_decoder_layers: 32\n",
            "tests/unit/moe_test.py": "def test_moe(): pass\n",
        },
        "third_party/Primus-Turbo": {
            "primus_turbo/jax/lax/grouped_gemm.py": "BACKEND = 'hipblaslt'\n",
            "csrc/jax/grouped_gemm.cpp": "// ffi\n",
            "tests/jax/lax/test_grouped_gemm.py": "def test_grouped_gemm(): pass\n",
        },
    }
    for repo, files in nested.items():
        for path, text in files.items():
            (root / repo / path).parent.mkdir(parents=True, exist_ok=True)
            (root / repo / path).write_text(text)
        _git(root / repo, "init", "-q")
        _git(root / repo, "add", "-A")
        _git(root / repo, "commit", "-qm", repo)
    for path, text in {
        "primus/backends/maxtext/env_spec.py": "LEVEL = 3\n",
        "runner/helpers/envs/MI355X.sh": "export A=1\n",
        "examples/maxtext/configs/MI355X/mixtral.yaml": "per_device_batch_size: 11\n",
    }.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(text)
    _git(root, "init", "-q")
    _git(root, "add", "primus", "runner", "examples")
    _git(root, "commit", "-qm", "primus")
    monkeypatch.setenv("FRAMEWORK_REPO_PATH", str(root))
    return root


def test_a_maxtext_checkout_is_laid_out_with_maxtexts_package_and_turbo_and_its_change_applies_where_the_test_runs(
    maxtext_checkout, tmp_path
):
    base = SourceBase(tmp_path / "source")
    base.build(("primus_maxtext",))
    tree = base.worktree("b1", tmp_path / "b1" / "worktree")
    tree.sync("root", ())
    moe = "third_party/maxtext/src/maxtext/layers/moe.py"
    gemm = "third_party/Primus-Turbo/primus_turbo/jax/lax/grouped_gemm.py"
    assert (tree.path / moe).read_text() == "CHUNKS = 1\n"
    assert (tree.path / "third_party/Primus-Turbo/tests/jax/lax/test_grouped_gemm.py").exists()
    assert not (tree.path / "third_party/maxtext/tests").exists()
    assert not (tree.path / "examples").exists()
    (tree.path / moe).write_text("CHUNKS = 2\n")
    (tree.path / gemm).write_text("BACKEND = 'flydsl'\n")
    (tree.path / "primus/backends/maxtext/env_spec.py").write_text("LEVEL = 1\n")
    assert compile_change(tree, "primus_maxtext") == 3
    blobs = LocalBlobStore(tmp_path / "blobs")
    sha = blobs.put(tree.diff("primus_maxtext").encode())
    staging = tmp_path / "staging"
    stage_tree(maxtext_checkout, staging, (PatchFile("primus_maxtext", f"patch/{sha}.patch", sha),), blobs)
    assert (staging / moe).read_text() == "CHUNKS = 2\n"
    assert (staging / gemm).read_text() == "BACKEND = 'flydsl'\n"
    assert (staging / "primus/backends/maxtext/env_spec.py").read_text() == "LEVEL = 1\n"


@pytest.mark.parametrize(
    ("path", "taken"),
    [
        ("primus/backends/maxtext/patches/moe_patches.py", True),
        ("runner/helpers/envs/MI355X.sh", True),
        ("third_party/maxtext/src/maxtext/layers/attentions.py", True),
        ("third_party/maxtext/tests/unit/moe_test.py", False),
        ("third_party/Primus-Turbo/primus_turbo/flydsl/grouped_gemm.py", True),
        ("third_party/Primus-Turbo/tests/jax/lax/test_hl_grouped_gemm.py", True),
        ("third_party/Primus-Turbo/primus_turbo/jax/_C.cpython-312-x86_64-linux-gnu.so", False),
        ("third_party/Megatron-LM/megatron/core/transformer/moe/router.py", False),
        ("examples/maxtext/configs/MI355X/qwen3_30B_A3B-bf16-pretrain.yaml", False),
    ],
)
def test_the_primus_maxtext_layout_takes_its_sections_and_refuses_the_rest(path, taken):
    spec = COMPONENT_LAYOUTS["primus_maxtext"].spec
    accepted = spec.place(path) is not None and spec.refused_by(path) is None and spec.native_by(path) is None
    assert accepted is taken
