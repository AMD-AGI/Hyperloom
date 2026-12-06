# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import json
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from hyperloom.common.perf_metric import GRADED_OUTPUT
from hyperloom.contracts.measurement import FailureClass, Purpose, TestKind, TestRequest, Validity
from hyperloom.contracts.recipe import (
    ComponentChange,
    ComponentPatches,
    ConfigDelta,
    KernelArtifact,
    KernelKind,
    LaunchConfig,
    PatchRef,
    Recipe,
    RecipeDelta,
    RecipeError,
)
from hyperloom.measure.compile import LocalBlobStore
from hyperloom_multibranch.contracts.gate import ResultUnverified
from hyperloom_multibranch.toolbox.attempts import RUNNER_LOST, MeasurementRefused, TestJob
from hyperloom_multibranch.training.backends import MAXTEXT, MEGATRON
from hyperloom_multibranch.training.executor import (
    PATCH_FAILED,
    TRAINING_FAILED,
    TrainingExecutor,
    TrainingSetup,
    TrainingTimeouts,
)
from hyperloom_multibranch.training.planner import (
    KERNEL_TEST_REQUIRED,
    PatchFile,
    TrainingJob,
    TrainingPlanner,
    training_job,
)
from hyperloom_multibranch.training.staging import PatchDoesNotApply, stage_tree
from hyperloom_multibranch.training.transport import LocalTransport, RunOutcome, ScriptRun

FAKE_BENCH = Path(__file__).with_name("fake_bench.sh")
DIGEST = "sha256:" + "a" * 64
ROOT_PATCH = b"""diff --git a/marker.txt b/marker.txt
--- a/marker.txt
+++ b/marker.txt
@@ -1 +1 @@
-base
+patched
"""
NESTED_PATCH = b"""diff --git a/third_party/Megatron-LM/megatron/core.py b/third_party/Megatron-LM/megatron/core.py
--- a/third_party/Megatron-LM/megatron/core.py
+++ b/third_party/Megatron-LM/megatron/core.py
@@ -1 +1 @@
-FAST = False
+FAST = True
"""


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd, check=True, capture_output=True
    )


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    """A Primus-like checkout: a git repository holding the bench script, with a nested Megatron-LM repository."""
    root = tmp_path / "Primus"
    nested = root / "third_party" / "Megatron-LM"
    (nested / "megatron").mkdir(parents=True)
    (nested / "megatron" / "core.py").write_text("FAST = False\n")
    _git(nested, "init", "-q")
    _git(nested, "add", "-A")
    _git(nested, "commit", "-qm", "megatron")
    (root / "marker.txt").write_text("base\n")
    shutil.copy(FAKE_BENCH, root / "bench.sh")
    _git(root, "init", "-q")
    _git(root, "add", "marker.txt", "bench.sh")
    _git(root, "commit", "-qm", "primus")
    return root


@pytest.fixture
def blobs(tmp_path: Path) -> LocalBlobStore:
    return LocalBlobStore(tmp_path / "blobs")


def _patch(blobs: LocalBlobStore, data: bytes, component: str = "primus") -> PatchFile:
    sha = blobs.put(data)
    return PatchFile(component, f"patch/{component}/{sha}.patch", sha)


def _recipe(server_args: str = "", envs: dict[str, str] | None = None, **fields: object) -> Recipe:
    return Recipe(DIGEST, launch=LaunchConfig(server_args=server_args, envs=envs or {}), **fields)


def test_a_recipes_launch_config_becomes_the_scripts_overrides_and_environment(blobs):
    sha = blobs.put(ROOT_PATCH)
    component = ComponentPatches(
        "primus", "https://github.com/AMD-AGI/Primus", "b" * 40, (PatchRef(f"patch/primus/{sha}.patch", sha),)
    )
    recipe = _recipe("--micro_batch_size 2 --recompute_granularity=full", {"KNOB": "1"}, components=(component,))
    job = training_job(recipe, MEGATRON)
    assert job.args == ("--micro_batch_size", "2", "--recompute_granularity=full")
    assert job.envs == {"KNOB": "1"}
    assert job.patches == (PatchFile("primus", f"patch/primus/{sha}.patch", sha),)
    assert job.recipe_digest == recipe.digest()


def test_a_maxtext_session_pins_the_attention_backwards_fp32_accumulation():
    with pytest.raises(RecipeError, match="the session pins NVTE_CK_IS_V3_ATOMIC_FP32"):
        training_job(_recipe(envs={"NVTE_CK_IS_V3_ATOMIC_FP32": "0"}), MAXTEXT)
    assert training_job(_recipe(envs={"NVTE_CK_IS_V3_ATOMIC_FP32": "0"}), MEGATRON).envs


def test_an_environment_value_may_hold_spaces():
    flags = "--xla_gpu_enable_pipelined_all_gather=true --xla_gpu_all_gather_combine_threshold_bytes=1073741824"
    assert training_job(_recipe(envs={"XLA_FLAGS": flags}), MAXTEXT).envs == {"XLA_FLAGS": flags}


def test_the_planner_plans_the_parent_with_the_requests_delta(blobs):
    request = TestRequest(
        kind=TestKind.TEST,
        purpose=Purpose.EXPLORE,
        branch_id="b1",
        parent_commit="c0",
        delta=RecipeDelta(config=ConfigDelta(server_args="--micro_batch_size 2", envs={"KNOB": "2"})),
    )
    planned = TrainingPlanner(blobs, MEGATRON).plan(request, _recipe("--recompute_num_layers 4"))
    assert planned.args == ("--recompute_num_layers", "4", "--micro_batch_size", "2")
    assert planned.envs == {"KNOB": "2"}


@pytest.mark.parametrize(
    ("recipe", "why"),
    [
        (_recipe('--moe_config {"a":1}'), "cannot be passed to the training script"),
        (_recipe(envs={"HL_MODE": "loss"}), "cannot set 'HL_MODE'"),
        (_recipe("--micro_batch_size 2 --lr 1e-3"), "the session pins lr"),
        (_recipe("--global-batch-size=1024"), "the session pins global_batch_size"),
        (_recipe(envs={"TOKENIZED_DATA_PATH": "/x"}), "cannot set 'TOKENIZED_DATA_PATH'"),
        (_recipe(envs={"HL_CONFIG": "examples/other.yaml"}), "cannot set 'HL_CONFIG'"),
        (_recipe(envs={"HL_DATA": "/x"}), "cannot set 'HL_DATA'"),
        (_recipe(envs={"KNOB": "a\nb"}), "cannot be passed to the training script: one line"),
        (
            Recipe(DIGEST, launch=LaunchConfig(remove_args=("--seq_length",))),
            "removes no argument",
        ),
        (
            _recipe(kernels=(KernelArtifact(KernelKind.GEMM, "bf16 4096x14336", "kernel/gemm/tuned.csv", "e" * 64),)),
            "runs no kernel artifact",
        ),
    ],
    ids=[
        "json-value",
        "reserved-env",
        "pinned-lr",
        "pinned-gbs-dashed",
        "reserved-data",
        "reserved-recipe",
        "reserved-loss-data",
        "env-newline",
        "removed-arg",
        "kernel",
    ],
)
def test_a_recipe_the_script_cannot_be_given_is_refused(recipe, why):
    with pytest.raises(RecipeError, match=why):
        training_job(recipe, MEGATRON)


@pytest.mark.parametrize(
    ("server_args", "pinned"),
    [
        ("--per_device_batch_size 7 --gradient_accumulation_steps 2 --remat_policy full", ""),
        ("--micro_batch_size 2 --ici_fsdp_parallelism 8", ""),
        ("--steps 100", "steps"),
        ("--learning_rate 1e-3", "learning_rate"),
        ("--capacity_factor=-1", "capacity_factor"),
        ("--dataset_type hf", "dataset_type"),
        ("--metrics_file /tmp/m.jsonl", "metrics_file"),
    ],
    ids=["batch-for-accumulation", "megatron-name-free", "steps", "lr", "dropless", "data", "measurement"],
)
def test_a_maxtext_session_pins_what_a_maxtext_step_trains(server_args, pinned):
    if pinned:
        with pytest.raises(RecipeError, match=f"the session pins {pinned}"):
            training_job(_recipe(server_args), MAXTEXT)
    else:
        assert training_job(_recipe(server_args), MAXTEXT).args == tuple(server_args.split())


MAXTEXT_MODEL_PATCH = b"""diff --git a/third_party/maxtext/src/maxtext/configs/models/mixtral-8x7b.yml b/third_party/maxtext/src/maxtext/configs/models/mixtral-8x7b.yml
--- a/third_party/maxtext/src/maxtext/configs/models/mixtral-8x7b.yml
+++ b/third_party/maxtext/src/maxtext/configs/models/mixtral-8x7b.yml
@@ -1 +1 @@
-base_num_decoder_layers: 32
+base_num_decoder_layers: 16
"""
MAXTEXT_MOE_PATCH = b"""diff --git a/third_party/maxtext/src/maxtext/layers/moe.py b/third_party/maxtext/src/maxtext/layers/moe.py
--- a/third_party/maxtext/src/maxtext/layers/moe.py
+++ b/third_party/maxtext/src/maxtext/layers/moe.py
@@ -1 +1 @@
-CHUNKS = 1
+CHUNKS = 2
"""


@pytest.mark.parametrize(("data", "refused"), [(MAXTEXT_MODEL_PATCH, True), (MAXTEXT_MOE_PATCH, False)])
def test_a_patch_to_maxtexts_own_configurations_is_refused_and_one_to_its_layers_is_planned(blobs, data, refused):
    sha = blobs.put(data)
    change = ComponentChange("primus_maxtext", add_patches=(PatchRef(f"patch/primus_maxtext/{sha}.patch", sha),))
    request = TestRequest(
        kind=TestKind.TEST,
        purpose=Purpose.EXPLORE,
        branch_id="b1",
        parent_commit="c0",
        delta=RecipeDelta(components=(change,)),
    )
    parent = _recipe(components=(ComponentPatches("primus_maxtext", "https://github.com/AMD-AGI/Primus", "b" * 40),))
    if refused:
        with pytest.raises(RecipeError, match="maxtext/configs/models/mixtral-8x7b.yml, which define"):
            TrainingPlanner(blobs, MAXTEXT).plan(request, parent)
    else:
        assert TrainingPlanner(blobs, MAXTEXT).plan(request, parent).patches[0].sha256 == sha


MODEL_CONFIG_PATCH = b"""diff --git a/primus/configs/models/megatron/gpt_oss_20B.yaml b/primus/configs/models/megatron/gpt_oss_20B.yaml
--- a/primus/configs/models/megatron/gpt_oss_20B.yaml
+++ b/primus/configs/models/megatron/gpt_oss_20B.yaml
@@ -1 +1 @@
-num_layers: 24
+num_layers: 12
"""


@pytest.mark.parametrize(("data", "refused"), [(MODEL_CONFIG_PATCH, True), (NESTED_PATCH, False)])
def test_a_patch_to_the_model_or_recipe_configuration_is_refused_and_a_source_patch_is_planned(blobs, data, refused):
    sha = blobs.put(data)
    change = ComponentChange("primus", add_patches=(PatchRef(f"patch/primus/{sha}.patch", sha),))
    request = TestRequest(
        kind=TestKind.TEST,
        purpose=Purpose.EXPLORE,
        branch_id="b1",
        parent_commit="c0",
        delta=RecipeDelta(components=(change,)),
    )
    parent = _recipe(components=(ComponentPatches("primus", "https://github.com/AMD-AGI/Primus", "b" * 40),))
    if refused:
        with pytest.raises(RecipeError, match="primus/configs/models/megatron/gpt_oss_20B.yaml, which define"):
            TrainingPlanner(blobs, MEGATRON).plan(request, parent)
    else:
        assert TrainingPlanner(blobs, MEGATRON).plan(request, parent).patches[0].sha256 == sha


TURBO_KERNEL_PATCH = b"""diff --git a/third_party/Primus-Turbo/primus_turbo/triton/activation/swiglu_kernel.py b/third_party/Primus-Turbo/primus_turbo/triton/activation/swiglu_kernel.py
--- a/third_party/Primus-Turbo/primus_turbo/triton/activation/swiglu_kernel.py
+++ b/third_party/Primus-Turbo/primus_turbo/triton/activation/swiglu_kernel.py
@@ -1 +1 @@
-BLOCK = 64
+BLOCK = 256
"""
TURBO_CSRC_PATCH = b"""diff --git a/third_party/Primus-Turbo/csrc/kernels/deep_ep/intranode.cu b/third_party/Primus-Turbo/csrc/kernels/deep_ep/intranode.cu
--- a/third_party/Primus-Turbo/csrc/kernels/deep_ep/intranode.cu
+++ b/third_party/Primus-Turbo/csrc/kernels/deep_ep/intranode.cu
@@ -1 +1 @@
-constexpr int kWarps = 8;
+constexpr int kWarps = 16;
"""
AITER_PATCH = b"""diff --git a/third_party/aiter/aiter_meta/csrc/cpp_itfs/mha_bwd.cu b/third_party/aiter/aiter_meta/csrc/cpp_itfs/mha_bwd.cu
--- a/third_party/aiter/aiter_meta/csrc/cpp_itfs/mha_bwd.cu
+++ b/third_party/aiter/aiter_meta/csrc/cpp_itfs/mha_bwd.cu
@@ -1 +1 @@
-// bwd
+// faster bwd
"""
TURBO_TEST_PATCH = b"""diff --git a/third_party/Primus-Turbo/tests/pytorch/ops/test_hl_swiglu.py b/third_party/Primus-Turbo/tests/pytorch/ops/test_hl_swiglu.py
new file mode 100644
--- /dev/null
+++ b/third_party/Primus-Turbo/tests/pytorch/ops/test_hl_swiglu.py
@@ -0,0 +1 @@
+def test_swiglu_at_gpt_oss_shapes(): pass
"""
TURBO_HELPER_PATCH = b"""diff --git a/third_party/Primus-Turbo/tests/pytorch/ops/gemm_shapes_helper.py b/third_party/Primus-Turbo/tests/pytorch/ops/gemm_shapes_helper.py
--- a/third_party/Primus-Turbo/tests/pytorch/ops/gemm_shapes_helper.py
+++ b/third_party/Primus-Turbo/tests/pytorch/ops/gemm_shapes_helper.py
@@ -1 +1 @@
-SHAPES = ()
+SHAPES = ((65536, 2880),)
"""


@pytest.mark.parametrize(
    ("patches", "tests"),
    [
        ((TURBO_KERNEL_PATCH,), None),
        ((TURBO_KERNEL_PATCH, TURBO_HELPER_PATCH), None),
        ((TURBO_CSRC_PATCH,), None),
        ((AITER_PATCH,), None),
        ((TURBO_CSRC_PATCH, TURBO_TEST_PATCH), ("tests/pytorch/ops/test_hl_swiglu.py",)),
        ((TURBO_KERNEL_PATCH, TURBO_TEST_PATCH), ("tests/pytorch/ops/test_hl_swiglu.py",)),
        ((TURBO_TEST_PATCH,), ("tests/pytorch/ops/test_hl_swiglu.py",)),
        ((NESTED_PATCH,), ()),
    ],
    ids=[
        "kernel-alone",
        "kernel-and-helper",
        "csrc-alone",
        "aiter-alone",
        "csrc-and-test",
        "kernel-and-test",
        "test-alone",
        "no-turbo",
    ],
)
def test_a_primus_turbo_change_must_bring_a_test_which_its_job_runs_as_the_kernel_check(blobs, patches, tests):
    refs = []
    for data in patches:
        sha = blobs.put(data)
        refs.append(PatchRef(f"patch/primus/{sha}.patch", sha))
    request = TestRequest(
        kind=TestKind.TEST,
        purpose=Purpose.EXPLORE,
        branch_id="b1",
        parent_commit="c0",
        delta=RecipeDelta(components=(ComponentChange("primus", add_patches=tuple(refs)),)),
    )
    parent = _recipe(components=(ComponentPatches("primus", "https://github.com/AMD-AGI/Primus", "b" * 40),))
    if tests is None:
        with pytest.raises(RecipeError, match=KERNEL_TEST_REQUIRED):
            TrainingPlanner(blobs, MEGATRON).plan(request, parent)
    else:
        assert TrainingPlanner(blobs, MEGATRON).plan(request, parent).kernel_tests == tests


def test_staging_applies_the_patch_stack_to_a_copy_and_a_restage_undoes_it(checkout, blobs, tmp_path):
    staging = tmp_path / "staging"
    stage_tree(checkout, staging, (_patch(blobs, ROOT_PATCH), _patch(blobs, NESTED_PATCH)), blobs)
    assert (staging / "marker.txt").read_text() == "patched\n"
    assert (staging / "third_party/Megatron-LM/megatron/core.py").read_text() == "FAST = True\n"
    assert not (staging / ".git").exists() and not (staging / "third_party/Megatron-LM/.git").exists()
    assert (checkout / "marker.txt").read_text() == "base\n"
    stage_tree(checkout, staging, (), blobs)
    assert (staging / "marker.txt").read_text() == "base\n"
    assert (staging / "third_party/Megatron-LM/megatron/core.py").read_text() == "FAST = False\n"


def test_a_patch_that_does_not_apply_names_itself(checkout, blobs, tmp_path):
    patch = _patch(blobs, ROOT_PATCH)
    with pytest.raises(PatchDoesNotApply, match=f"primus patch {patch.path}"):
        stage_tree(checkout, tmp_path / "staging", (patch, patch), blobs)


def _setup(checkout: Path, tmp_path: Path, **timeouts: int) -> TrainingSetup:
    return TrainingSetup(
        checkout, "bench.sh", "mi325x", 8, tmp_path / "session" / "MB-toolbox", TrainingTimeouts(**timeouts)
    )


def _executor(checkout, tmp_path, blobs, transport=None, **timeouts: int) -> TrainingExecutor:
    setup = _setup(checkout, tmp_path, **timeouts)
    return TrainingExecutor(setup, transport or LocalTransport(setup.toolbox_dir / "runs"), blobs)


def _job(environment: object, accuracy: bool = False, request_id: str = "t1") -> TestJob:
    request = TestRequest(
        kind=TestKind.TEST,
        purpose=Purpose.CONFIRM if accuracy else Purpose.EXPLORE,
        branch_id="b1",
        parent_commit="c0",
        request_id=request_id,
        accuracy=accuracy,
        **({"retest_of": "t0"} if accuracy else {}),
    )
    return TestJob(request, 1, (), 0, environment)


async def test_an_explore_runs_the_patched_tree_once_for_throughput(checkout, tmp_path, blobs):
    job = TrainingJob(("--micro_batch_size", "2"), {"KNOB": "7"}, (_patch(blobs, ROOT_PATCH),))
    executor = _executor(checkout, tmp_path, blobs)
    result = await executor.run(_job(job))
    assert result.validity is Validity.SUCCEEDED
    assert result.rounds[0].metrics[GRADED_OUTPUT] == 17584.0
    assert result.rounds[0].metrics["peak_mem_gb"] == 135.6
    assert result.loss_curve is None
    assert result.output_dir == "MB-toolbox/tests/t1"
    written = json.loads((tmp_path / "session" / result.output_dir / "perf" / "result.json").read_text())
    assert (written["hl_mode"], written["args"], written["knob"], written["marker"]) == (
        "perf",
        "--micro_batch_size 2",
        "7",
        "patched",
    )
    assert not (tmp_path / "session" / result.output_dir / "loss").exists()
    assert result.sandbox.backend == "local" and result.sandbox.gpu_count == 8
    listed = json.loads((tmp_path / "session" / result.output_dir / "manifest.json").read_text())["files"]
    assert {"perf/result.json", "perf/train.log", "perf/output.log"} <= set(listed)
    assert result.manifest_sha256
    await executor.reverify(result)


async def test_a_test_that_runs_its_accuracy_round_runs_the_loss_check_too(checkout, tmp_path, blobs):
    result = await _executor(checkout, tmp_path, blobs).run(_job(TrainingJob(()), accuracy=True))
    assert result.validity is Validity.SUCCEEDED
    assert result.loss_curve is not None and result.loss_curve.iterations == tuple(range(1, 11))
    assert result.loss_curve.loss[0] == 12.28918
    assert dict(result.loss_curve.gradients)["output_layer.weight"] == 2.22523


KERNEL_TESTS = ("tests/pytorch/ops/test_hl_swiglu.py", "tests/pytorch/ops/test_activation.py")


async def test_a_confirm_of_a_kernel_change_runs_its_kernel_tests_before_throughput_and_loss(checkout, tmp_path, blobs):
    executor = _executor(checkout, tmp_path, blobs)
    result = await executor.run(_job(TrainingJob((), kernel_tests=KERNEL_TESTS), accuracy=True))
    assert result.validity is Validity.SUCCEEDED and result.rounds and result.loss_curve is not None
    assert result.kernel_check is not None and result.kernel_check.ok and result.kernel_check.tests == 2
    kept = tmp_path / "session" / result.output_dir
    assert json.loads((kept / "kernel_check" / "result.json").read_text())["ran"] == list(KERNEL_TESTS)
    await executor.reverify(result)
    tampered = replace(result, kernel_check=replace(result.kernel_check, failed=1, passed=1))
    with pytest.raises(ResultUnverified, match="kernel check"):
        await executor.reverify(tampered)


async def test_an_explore_of_a_kernel_change_runs_no_kernel_check(checkout, tmp_path, blobs):
    result = await _executor(checkout, tmp_path, blobs).run(_job(TrainingJob((), kernel_tests=KERNEL_TESTS)))
    assert result.validity is Validity.SUCCEEDED and result.kernel_check is None


async def test_a_failing_kernel_test_is_recorded_and_a_check_that_ran_none_fails_the_candidate(
    checkout, tmp_path, blobs
):
    failing = TrainingJob((), {"FAKE_KERNEL": "fail"}, kernel_tests=KERNEL_TESTS)
    result = await _executor(checkout, tmp_path, blobs).run(_job(failing, accuracy=True, request_id="k1"))
    assert result.validity is Validity.SUCCEEDED and result.kernel_check is not None
    assert not result.kernel_check.ok and "grad_x mismatch" in result.kernel_check.failures[0]
    empty = TrainingJob((), {"FAKE_KERNEL": "none"}, kernel_tests=KERNEL_TESTS)
    result = await _executor(checkout, tmp_path, blobs).run(_job(empty, accuracy=True, request_id="k2"))
    assert (result.validity, result.failure_class) == (Validity.CANDIDATE_FAILED, FailureClass.CANDIDATE)
    assert result.failure_reason.startswith(f"{TRAINING_FAILED}: kernel_check run")


async def test_a_loss_run_that_wrote_no_gradient_norms_fails_the_candidate(checkout, tmp_path, blobs):
    job = _job(TrainingJob((), {"FAKE_NO_GRADS": "1"}), accuracy=True)
    result = await _executor(checkout, tmp_path, blobs).run(job)
    assert (result.validity, result.failure_class) == (Validity.CANDIDATE_FAILED, FailureClass.CANDIDATE)
    assert result.failure_reason == f"{TRAINING_FAILED}: the loss run wrote no gradient norms"


@pytest.mark.parametrize(
    ("envs", "timeouts", "validity", "failure", "reason"),
    [
        ({"FAKE_FAIL": "oom"}, {}, Validity.CANDIDATE_FAILED, FailureClass.CANDIDATE, "out of memory"),
        ({"FAKE_FAIL": "hang"}, {"perf_sec": 2}, Validity.MEASUREMENT_FAILED, FailureClass.UNCLEAR, "timeout"),
        ({"FAKE_TPS": "0"}, {}, Validity.CANDIDATE_FAILED, FailureClass.CANDIDATE, "no throughput"),
    ],
    ids=["oom", "hang", "no-throughput"],
)
async def test_a_failed_run_is_the_candidates_or_unclear(
    checkout, tmp_path, blobs, envs, timeouts, validity, failure, reason
):
    result = await _executor(checkout, tmp_path, blobs, **timeouts).run(_job(TrainingJob((), envs)))
    assert (result.validity, result.failure_class) == (validity, failure)
    assert reason in result.failure_reason
    assert result.failure_reason.startswith(TRAINING_FAILED) is (failure is FailureClass.CANDIDATE)
    assert not result.rounds


async def test_a_candidate_whose_patch_does_not_apply_fails_without_running(checkout, tmp_path, blobs):
    patch = _patch(blobs, ROOT_PATCH)
    result = await _executor(checkout, tmp_path, blobs).run(_job(TrainingJob((), {}, (patch, patch))))
    assert (result.validity, result.failure_class) == (Validity.CANDIDATE_FAILED, FailureClass.CANDIDATE)
    assert result.failure_reason.startswith(PATCH_FAILED)


class _LostTransport:
    name = "rgpu"
    node = "node-1"

    def __init__(self) -> None:
        self.runs: list[ScriptRun] = []
        self.cold = True

    def start(self) -> bool:
        return self.cold

    def run(self, tree: Path, script: str, run: ScriptRun) -> RunOutcome:
        self.runs.append(run)
        if run.tag.startswith("warmup"):
            return RunOutcome(0, None, self.node, "r-warm")
        return RunOutcome(125, None, self.node, lost="rgpu: the session ended")

    def kill(self, tag: str) -> None:
        pass

    def close(self) -> None:
        pass


async def test_a_run_the_transport_lost_is_an_infrastructure_failure(checkout, tmp_path, blobs):
    result = await _executor(checkout, tmp_path, blobs, _LostTransport()).run(_job(TrainingJob(())))
    assert (result.validity, result.failure_class) == (Validity.MEASUREMENT_FAILED, FailureClass.INFRA)
    assert result.failure_reason.startswith(RUNNER_LOST)
    assert result.sandbox.node_name == "node-1"


async def test_a_cold_node_is_warmed_once_before_the_first_test(checkout, tmp_path, blobs):
    transport = _LostTransport()
    executor = _executor(checkout, tmp_path, blobs, transport)
    await executor.start()
    assert [(run.tag, run.mode) for run in transport.runs] == [("warmup-perf", "perf"), ("warmup-loss", "loss")]
    assert {tuple(run.envs.items()) for run in transport.runs} == {(("HL_ITERS", "10"),)}


async def test_a_result_is_reverified_against_the_outputs_its_runs_left(checkout, tmp_path, blobs):
    executor = _executor(checkout, tmp_path, blobs)
    result = await executor.run(_job(TrainingJob(()), accuracy=True))
    await executor.reverify(result)
    tampered = replace(result, loss_curve=replace(result.loss_curve, nan_iterations=1))
    with pytest.raises(ResultUnverified, match="loss curve is not its run's"):
        await executor.reverify(tampered)
    kept = tmp_path / "session" / result.output_dir
    with pytest.raises(ResultUnverified, match="not the one the result names"):
        await executor.reverify(replace(result, manifest_sha256="0" * 64))
    (kept / "loss" / "train.log").write_text("edited\n")
    with pytest.raises(ResultUnverified, match="loss/train.log changed since the test wrote it"):
        await executor.reverify(result)
    again = await executor.run(_job(TrainingJob(()), request_id="t2"))
    (tmp_path / "session" / again.output_dir / "perf" / "result.json").unlink()
    with pytest.raises(ResultUnverified, match="result.json"):
        await executor.reverify(again)


async def test_a_job_not_planned_for_training_is_refused(checkout, tmp_path, blobs):
    with pytest.raises(MeasurementRefused, match="not planned as a training test"):
        await _executor(checkout, tmp_path, blobs).run(_job(object()))


def _profile_job(request_id: str = "p1") -> TestJob:
    request = TestRequest(
        kind=TestKind.PROFILE, purpose=Purpose.PROFILE, branch_id="b1", parent_commit="c0", request_id=request_id
    )
    return TestJob(request, 1, (), 0, TrainingJob(()))


async def test_a_profile_reports_where_the_profiled_iterations_gpu_time_went(checkout, tmp_path, blobs):
    executor = _executor(checkout, tmp_path, blobs)
    result = await executor.run(_profile_job())
    assert result.validity is Validity.SUCCEEDED and not result.rounds
    assert result.profile_location == "MB-toolbox/tests/p1/profile/profile.md"
    report = (tmp_path / "session" / result.profile_location).read_text()
    assert "| gemm | 55.6% |" in report and "| communication | 16.7% |" in report
    assert "| `aten::mm` | GEMM | (4096, 2880) bf16, (2880, 5760) bf16 | 1 |" in report
    assert (tmp_path / "session/MB-toolbox/tests/p1/profile/tracelens/unified_perf_summary.csv").is_file()
    written = json.loads((tmp_path / "session" / "MB-toolbox/tests/p1/profile/result.json").read_text())
    assert written["hl_mode"] == "profile"
    await executor.reverify(result)


async def test_a_profile_whose_run_left_no_trace_fails_as_the_profilers(checkout, tmp_path, blobs, monkeypatch):
    monkeypatch.setenv("FAKE_NO_TRACE", "1")
    result = await _executor(checkout, tmp_path, blobs).run(_profile_job("p2"))
    assert (result.validity, result.failure_class) == (Validity.MEASUREMENT_FAILED, FailureClass.INFRA)
    assert result.failure_reason.startswith("profiler_snapshot_failed")


async def test_a_local_run_withdrawn_before_it_started_is_killed_once_it_starts(checkout, tmp_path, blobs):
    setup = _setup(checkout, tmp_path)
    transport = LocalTransport(setup.toolbox_dir / "runs")
    transport.kill("w1-perf")
    outcome = transport.run(checkout, "bench.sh", ScriptRun("perf", (), {"FAKE_FAIL": "hang"}, 30, "w1-perf"))
    assert outcome.exit_code != 0
