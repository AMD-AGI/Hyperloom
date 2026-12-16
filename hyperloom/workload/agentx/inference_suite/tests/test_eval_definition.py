# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Contract of the eval definition: what its digest covers, where the served context comes from, and the refusal."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from inference_suite.compose import RoundFacts, compose
from inference_suite.contracts import (
    BaseLaunch,
    EvalDefinition,
    EvalProbe,
    FailedStep,
    LaunchDelta,
    RunLayout,
    SuiteConfig,
)
from inference_suite.contracts.launch import Launch, LaunchArg, LayerSource, VersionCheck
from inference_suite.eval.definition import (
    PROMPT_ROOM_TOKENS,
    EvalPlan,
    EvalRefusal,
    StagedEval,
    definition_digest,
    plan_eval,
    served_context,
)
from inference_suite.eval import definition as eval_definition
from inference_suite.eval import run as eval_run
from inference_suite.eval.run import EvalRequest
from inference_suite.frameworks import Framework, framework_facts
from inference_suite.tests.test_base_launch_contract import _base
from inference_suite.tests.test_compose import _llamacpp_compose
from inference_suite.tests.test_config_contract import _config, _eval, _eval_round

_FACTS = RoundFacts(config_sha256="d" * 64, installed_version="0.5.23", version_check=VersionCheck.PASSED)


def _round(config: SuiteConfig, base: BaseLaunch | None = None, **server_changes) -> tuple[SuiteConfig, Launch]:
    base = _base() if base is None else base
    server = replace(config.server, base=replace(config.server.base, digest=base.digest()), **server_changes)
    config = replace(config, server=server)
    launch = compose(config, base, _FACTS)
    assert isinstance(launch, Launch), launch
    return config, launch


@pytest.fixture
def staged(tmp_path: Path) -> StagedEval:
    task = tmp_path / "gsm8k.yaml"
    task.write_text("task: gsm8k\n", encoding="utf-8")
    return StagedEval(task_yaml=task, lm_eval_version="0.4.9.2")


def _plan(config: SuiteConfig, staged: StagedEval, tmp_path: Path, **server_changes) -> EvalPlan | EvalRefusal:
    config, launch = _round(config, **server_changes)
    return plan_eval(config, launch, staged, RunLayout(tmp_path / "run"))


def _accepted(config: SuiteConfig, staged: StagedEval, tmp_path: Path, **server_changes) -> EvalPlan:
    plan = _plan(config, staged, tmp_path, **server_changes)
    assert isinstance(plan, EvalPlan), plan
    return plan


def test_the_probe_thresholds_come_from_the_config_into_the_definition_and_the_request(staged, tmp_path):
    probe = EvalProbe(enabled=True, min_samples=48, length_ratio=0.6)
    plan = _accepted(replace(_eval_round(), eval=_eval(probe=probe)), staged, tmp_path)

    assert plan.definition.probe == probe
    request = plan.request
    assert (request.probe_enabled, request.probe_min_samples, request.probe_length_ratio) == (True, 48, 0.6)
    other = _accepted(replace(_eval_round(), eval=_eval(probe=replace(probe, length_ratio=0.7))), staged, tmp_path)
    assert other.digest != plan.digest


def test_the_definition_records_what_the_score_depends_on(staged, tmp_path):
    plan = _accepted(_eval_round(), staged, tmp_path)
    definition = plan.definition

    assert definition.max_length == 65536
    assert (definition.concurrency, definition.limit, definition.num_fewshot) == (32, 200, 5)
    assert definition.max_tokens_cap == plan.request.max_tokens == 4096
    assert definition.lm_eval_version == "0.4.9.2"
    assert definition.chat_template_sha256 is None
    assert plan.digest == definition_digest(EvalDefinition.from_document(definition.to_document()))
    assert plan.digest.startswith("sha256:")


def test_a_changed_task_file_is_another_definition(staged, tmp_path):
    before = _accepted(_eval_round(), staged, tmp_path).digest
    staged.task_yaml.write_text("task: gsm8k\nnum_fewshot: 8\n", encoding="utf-8")

    assert _accepted(_eval_round(), staged, tmp_path).digest != before


def test_the_definition_says_whether_the_round_applied_a_golden_layer(staged, tmp_path):
    assert _accepted(_config(eval=_eval()), staged, tmp_path).definition.golden_applied is True
    config, launch = _round(_eval_round(), base=_base(golden_al=None))
    plan = plan_eval(config, launch, staged, RunLayout(tmp_path / "bare"))
    assert isinstance(plan, EvalPlan) and plan.definition.golden_applied is False


def test_the_last_context_flag_of_the_final_argv_is_the_served_context(staged, tmp_path):
    user = LaunchDelta(args_add=("--context-length", "16384"))

    assert _accepted(_eval_round(), staged, tmp_path, user=user).definition.max_length == 16384


@pytest.mark.parametrize(
    ("served", "max_tokens"),
    [(16384, 4096), (6144, 6144 - PROMPT_ROOM_TOKENS), (PROMPT_ROOM_TOKENS, PROMPT_ROOM_TOKENS // 2)],
)
def test_the_completion_budget_is_what_the_served_context_leaves_after_the_prompt_room(
    staged, tmp_path, served, max_tokens
):
    user = LaunchDelta(args_add=("--context-length", str(served)))

    plan = _accepted(_eval_round(), staged, tmp_path, user=user)

    assert (plan.definition.max_length, plan.request.max_tokens) == (served, max_tokens)
    assert plan.definition.max_tokens_cap == max_tokens


def test_a_smaller_completion_cap_fits_a_smaller_context(staged, tmp_path):
    user = LaunchDelta(args_add=("--context-length", "16384"))

    plan = _accepted(replace(_eval_round(), eval=_eval(max_tokens_cap=2048)), staged, tmp_path, user=user)

    assert (plan.definition.max_length, plan.request.max_tokens) == (16384, 2048)


def _model_dir(tmp_path: Path, config: dict[str, object]) -> Path:
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return model


def test_without_a_context_flag_the_model_native_context_is_served(staged, tmp_path):
    model = _model_dir(tmp_path, {"text_config": {"max_position_embeddings": 131072}})
    (model / "tokenizer_config.json").write_text(json.dumps({"chat_template": "{{ messages }}"}), encoding="utf-8")

    plan = _accepted(_eval_round(), staged, tmp_path, model_path=str(model), user=LaunchDelta())

    assert plan.definition.max_length == 131072
    assert plan.definition.chat_template_sha256 is not None
    assert plan.request.model_dir == str(model)


def test_an_unknown_served_context_is_refused(staged, tmp_path):
    model = _model_dir(tmp_path, {"architectures": ["X"]})

    refusal = _plan(_eval_round(), staged, tmp_path, model_path=str(model), user=LaunchDelta())

    assert isinstance(refusal, EvalRefusal)
    assert refusal.step is FailedStep.EVAL_CONTEXT_TOO_SHORT
    assert "an unknown context" in refusal.detail


def test_the_plan_writes_its_definition_and_request_and_names_its_process(staged, tmp_path):
    plan = _accepted(_eval_round(), staged, tmp_path)
    layout = RunLayout(tmp_path / "run")
    request_file = tmp_path / "eval_request.json"

    plan.write(layout, request_file)
    invocation = plan.invocation("/staged/lm-eval/bin/python", request_file)

    written = EvalDefinition.from_document(json.loads(layout.eval_definition.read_text(encoding="utf-8")))
    assert definition_digest(written) == plan.digest == invocation.definition_digest
    assert EvalRequest.from_document(json.loads(request_file.read_text(encoding="utf-8"))) == plan.request
    assert invocation.argv[:3] == ("/staged/lm-eval/bin/python", "-I", "-c")
    assert invocation.argv[-1] == str(request_file)
    assert (plan.request.output_dir, plan.request.probe_file) == (str(layout.eval_dir), str(layout.eval_probe))


@pytest.mark.parametrize("flag", ["-c", "--ctx-size"])
def test_a_llamacpp_launch_serves_the_context_either_spelling_of_its_flag_sets(tmp_path, flag):
    (tmp_path / "m.gguf").write_text("")
    launch = _llamacpp_compose(tmp_path)
    launch = replace(launch, args=(*launch.args, LaunchArg(flag, ("32768",), LayerSource.BASE)))

    assert served_context(launch, tmp_path) == 32768


def _llamacpp_launch(tmp_path: Path, *extra: LaunchArg) -> Launch:
    model_dir = tmp_path / "gguf"
    model_dir.mkdir(exist_ok=True)
    (model_dir / "m.gguf").write_text("")
    launch = _llamacpp_compose(model_dir)
    assert isinstance(launch, Launch), launch
    return replace(launch, args=(*launch.args, *extra))


@pytest.mark.parametrize("slot_flag", ["-np", "--parallel"])
def test_a_llamacpp_launch_divides_served_context_across_its_request_slots(tmp_path, slot_flag):
    launch = _llamacpp_launch(
        tmp_path,
        LaunchArg("-c", ("65536",), LayerSource.BASE),
        LaunchArg(slot_flag, ("16",), LayerSource.BASE),
    )

    assert served_context(launch, tmp_path / "gguf") == 4096


def test_the_last_request_slots_flag_wins_for_per_slot_context(tmp_path):
    launch = _llamacpp_launch(
        tmp_path,
        LaunchArg("-c", ("65536",), LayerSource.BASE),
        LaunchArg("-np", ("16",), LayerSource.BASE),
        LaunchArg("--parallel", ("8",), LayerSource.USER),
    )

    assert served_context(launch, tmp_path / "gguf") == 8192


@pytest.mark.parametrize("raw_slots", ["0", "-1", "auto"])
def test_a_non_positive_or_invalid_request_slots_value_leaves_the_full_context(tmp_path, raw_slots):
    launch = _llamacpp_launch(
        tmp_path,
        LaunchArg("-c", ("32768",), LayerSource.BASE),
        LaunchArg("-np", (raw_slots,), LayerSource.BASE),
    )

    assert served_context(launch, tmp_path / "gguf") == 32768


def test_different_llamacpp_slot_counts_produce_distinct_eval_definitions_and_budgets(staged, tmp_path):
    def _plan_llamacpp(ctx: str, slots: str, name: str) -> EvalPlan:
        launch = _llamacpp_launch(
            tmp_path,
            LaunchArg("-c", (ctx,), LayerSource.BASE),
            LaunchArg("-np", (slots,), LayerSource.USER),
        )
        config = replace(_eval_round(), server=replace(_eval_round().server, model_path=str(tmp_path / "gguf")))
        plan = plan_eval(config, launch, staged, RunLayout(tmp_path / name))
        assert isinstance(plan, EvalPlan), plan
        return plan

    plan_8 = _plan_llamacpp("65536", "8", "run_8")
    plan_16 = _plan_llamacpp("65536", "16", "run_16")
    plan_32 = _plan_llamacpp("65536", "32", "run_32")
    plan_131k_16 = _plan_llamacpp("131072", "16", "run_131k_16")

    assert (plan_8.definition.max_length, plan_8.definition.max_tokens_cap, plan_8.request.max_tokens) == (
        8192,
        4096,
        4096,
    )
    assert (plan_16.definition.max_length, plan_16.definition.max_tokens_cap, plan_16.request.max_tokens) == (
        4096,
        2048,
        2048,
    )
    assert (plan_32.definition.max_length, plan_32.definition.max_tokens_cap, plan_32.request.max_tokens) == (
        2048,
        1024,
        1024,
    )
    assert len({plan_8.digest, plan_16.digest, plan_32.digest}) == 3
    assert plan_131k_16.digest == plan_8.digest

    layout = RunLayout(tmp_path / "run_16")
    plan_16.write(layout, tmp_path / "run_16" / "eval_request.json")
    written = json.loads(layout.eval_definition.read_text(encoding="utf-8"))
    assert (written["max_length"], written["max_tokens_cap"]) == (4096, 2048)


@pytest.mark.parametrize(("ctx", "slots"), [("8", "16"), ("16", "16")])
def test_a_per_slot_context_too_short_for_any_completion_budget_is_refused(staged, tmp_path, ctx, slots):
    launch = _llamacpp_launch(
        tmp_path,
        LaunchArg("-c", (ctx,), LayerSource.BASE),
        LaunchArg("-np", (slots,), LayerSource.USER),
    )
    config = replace(_eval_round(), server=replace(_eval_round().server, model_path=str(tmp_path / "gguf")))

    refusal = plan_eval(config, launch, staged, RunLayout(tmp_path / "run"))

    assert isinstance(refusal, EvalRefusal)
    assert refusal.step is FailedStep.EVAL_CONTEXT_TOO_SHORT
    assert "too short" in refusal.detail


@pytest.mark.parametrize(
    ("extra_args", "expected_context"),
    [
        (
            (
                LaunchArg("-c", ("32768",), LayerSource.BASE),
                LaunchArg("-np", ("8",), LayerSource.BASE),
                LaunchArg("-kvu", (), LayerSource.BASE),
            ),
            32768,
        ),
        (
            (
                LaunchArg("-c", ("32768",), LayerSource.BASE),
                LaunchArg("-np", ("8",), LayerSource.BASE),
                LaunchArg("--kv-unified", (), LayerSource.BASE),
            ),
            32768,
        ),
        (
            (
                LaunchArg("-c", ("32768",), LayerSource.BASE),
                LaunchArg("-np", ("8",), LayerSource.BASE),
                LaunchArg("-kvu", (), LayerSource.BASE),
                LaunchArg("-no-kvu", (), LayerSource.USER),
            ),
            4096,
        ),
        (
            (
                LaunchArg("-c", ("32768",), LayerSource.BASE),
                LaunchArg("-np", ("8",), LayerSource.BASE),
                LaunchArg("--no-kv-unified", (), LayerSource.BASE),
                LaunchArg("--kv-unified", (), LayerSource.USER),
            ),
            32768,
        ),
        (
            (
                LaunchArg("-c", ("65536",), LayerSource.BASE),
                LaunchArg("--kv-unified-per-slot", ("4096",), LayerSource.BASE),
            ),
            4096,
        ),
        (
            (
                LaunchArg("-c", ("32768",), LayerSource.BASE),
                LaunchArg("-np", ("8",), LayerSource.BASE),
                LaunchArg("-kvu", (), LayerSource.BASE),
                LaunchArg("--kv-unified-per-slot", ("8192",), LayerSource.USER),
            ),
            8192,
        ),
        (
            (
                LaunchArg("-c", ("32768",), LayerSource.BASE),
                LaunchArg("-np", ("16",), LayerSource.BASE),
                LaunchArg("--kv-unified-per-slot", ("8192",), LayerSource.USER),
            ),
            2048,
        ),
    ],
)
def test_llamacpp_kv_unified_and_per_slot_cap_control_served_context(tmp_path, extra_args, expected_context):
    launch = _llamacpp_launch(tmp_path, *extra_args)

    assert served_context(launch, tmp_path / "gguf") == expected_context


def test_llamacpp_kvu_preserves_full_context_budget_in_plan_eval(staged, tmp_path):
    launch = _llamacpp_launch(
        tmp_path,
        LaunchArg("-c", ("32768",), LayerSource.BASE),
        LaunchArg("-np", ("8",), LayerSource.BASE),
        LaunchArg("-kvu", (), LayerSource.BASE),
    )
    config = replace(_eval_round(), server=replace(_eval_round().server, model_path=str(tmp_path / "gguf")))

    plan = plan_eval(config, launch, staged, RunLayout(tmp_path / "run_kvu"))

    assert isinstance(plan, EvalPlan), plan
    assert (plan.definition.max_length, plan.definition.max_tokens_cap, plan.request.max_tokens) == (32768, 4096, 4096)


@pytest.mark.parametrize(
    "framework, flag",
    [(Framework.SGLANG, "--context-length"), (Framework.VLLM, "--max-model-len"), (Framework.ATOM, "--max-model-len")],
)
def test_each_serving_framework_names_its_context_flag(framework, flag):
    assert framework_facts(framework).server_flags.context_length.aliases == (flag,)


def test_the_eval_process_runs_the_tree_the_definition_was_read_from(staged, tmp_path):
    plan = _accepted(_eval_round(), staged, tmp_path)
    request_file = tmp_path / "request.json"
    request_file.write_text("{}", encoding="utf-8")

    done = subprocess.run(
        plan.invocation(sys.executable, request_file).argv, capture_output=True, text=True, check=False, cwd=tmp_path
    )

    # The isolated child ignores PYTHONPATH, so only its argv can point it at the tree whose model class was hashed.
    assert "EvalRequestError" in done.stderr, done.stderr
    assert str(Path(eval_run.__file__).resolve()) in done.stderr


def test_a_suite_in_one_directory_with_what_it_imports_is_run_by_the_program_it_always_was(
    staged, tmp_path, monkeypatch
):
    # The suite's own directory is the first the eval process is given, and the only one where the app is in one.
    assert eval_definition._SOURCE_ROOTS[0] == Path(eval_run.__file__).resolve().parents[2]
    monkeypatch.setattr(eval_definition, "_SOURCE_ROOTS", (Path("/app/site-packages"),))
    plan = _accepted(_eval_round(), staged, tmp_path)

    argv = plan.invocation("/staged/lm-eval/bin/python", tmp_path / "request.json").argv

    assert argv == (
        "/staged/lm-eval/bin/python",
        "-I",
        "-c",
        eval_run.EVAL_ENTRY,
        "/app/site-packages",
        str(tmp_path / "request.json"),
    )


def test_a_suite_whose_imports_are_in_other_directories_names_them_all_to_its_eval_process(
    staged, tmp_path, monkeypatch
):
    monkeypatch.setattr(eval_definition, "_SOURCE_ROOTS", (Path("/app/tools"), Path("/app/libs")))
    plan = _accepted(_eval_round(), staged, tmp_path)

    argv = plan.invocation("/staged/lm-eval/bin/python", tmp_path / "request.json").argv

    assert argv[:3] == ("/staged/lm-eval/bin/python", "-I", "-c")
    assert argv[3:] == (
        eval_run.EVAL_ENTRY_FOLDERS,
        os.pathsep.join(["/app/tools", "/app/libs"]),
        str(tmp_path / "request.json"),
    )


def test_the_program_for_several_directories_imports_from_each_the_first_first(tmp_path):
    # A stand-in suite whose eval imports a module of the second directory, as the suite imports the app's others.
    suite, others = tmp_path / "tools", tmp_path / "libs"
    (suite / "inference_suite" / "eval").mkdir(parents=True)
    (suite / "inference_suite" / "__init__.py").write_text("", encoding="utf-8")
    (suite / "inference_suite" / "eval" / "__init__.py").write_text("", encoding="utf-8")
    (suite / "inference_suite" / "eval" / "run.py").write_text(
        "import sys\nimport beside_the_suite\n\n\n"
        "def main():\n    print(__file__, beside_the_suite.__file__, *sys.argv[1:], sep='\\n')\n",
        encoding="utf-8",
    )
    others.mkdir()
    (others / "beside_the_suite.py").write_text("", encoding="utf-8")
    folders = os.pathsep.join([str(suite), str(others)])

    done = subprocess.run(
        [sys.executable, "-I", "-c", eval_run.EVAL_ENTRY_FOLDERS, folders, "request.json"],
        capture_output=True,
        text=True,
        check=False,
        cwd=tmp_path,
    )

    assert done.stdout.splitlines() == [
        str(suite / "inference_suite" / "eval" / "run.py"),
        str(others / "beside_the_suite.py"),
        "request.json",
    ], done.stderr
