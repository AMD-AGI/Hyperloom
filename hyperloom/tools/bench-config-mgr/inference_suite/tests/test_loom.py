# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""AMD Loom's ``loom-serve`` as a round's server: a native program that reads ``--flag=value`` only, binds one
``--listen`` address, answers to its model card's ``model.id``, takes its cards from HRX's assignment rather than
ROCr's mask, and serves chat completions only. The help fixture is the ``--help=all`` of loom-serve 0.3.0."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from hyperloom_common.visible_devices import ROCR_LEVEL_VARS
from inference_suite.compose import Refusal, compose
from inference_suite.contracts import ProfileConfig, WorkloadKind
from inference_suite.contracts.base_launch import Workload
from inference_suite.contracts.config import PromptDataset
from inference_suite.contracts.launch import Launch, LaunchArg, LayerSource
from inference_suite.framework_probe import probe_install
from inference_suite.frameworks import Framework, LoadApi, ModelFileError, framework_facts
from inference_suite.load.fixed import DATASET_CLIENT, ClientPass, ClientTarget, ClientTool, client_argv
from inference_suite.parser_check import RefusedFlag, check
from inference_suite.recipe.shell_launch import parse_shell_launch
from inference_suite.runtime.gpus import GpuAssignmentError, gpu_assignment
from inference_suite.server_log import READY_MARKERS
from inference_suite.tests.test_base_launch_contract import _base
from inference_suite.tests.test_compose import _FACTS
from inference_suite.tests.test_config_contract import _FIXED, _config
from inference_suite.tests.recorded import RECORDED

_HELP = RECORDED / "loom" / "loom-serve-help-all.txt"
_ASSIGNMENT = "linux_device:226:128"


def _package(root: Path, model_id: str = "Qwen/Qwen3.5-9B") -> Path:
    (root / "model.json").write_text(json.dumps({"model": {"id": model_id}, "presets": {"chat": {}}}))
    return root


def _loom_compose(model_path: Path, args: tuple[str, ...] = ("--pool_backing", "fixed")) -> Launch | Refusal:
    query = replace(_base().query, framework="loom", workload=Workload.FIXED, tp=None, isl=1024, osl=512)
    base = _base(query=query, framework="loom", entrypoint=("loom-serve",), args=args, golden_al=None)
    config = _config(workload=WorkloadKind.FIXED, agentx=None, fixed=_FIXED, profile=ProfileConfig(False))
    served = framework_facts(Framework.LOOM).served_name(str(model_path))
    server = replace(
        config.server,
        base=replace(config.server.base, digest=base.digest()),
        model_path=str(model_path),
        served_model_name=served,
    )
    return compose(replace(config, server=server), base, replace(_FACTS, gpu_assignment=_ASSIGNMENT))


@pytest.fixture
def launch(tmp_path: Path) -> Launch:
    composed = _loom_compose(_package(tmp_path))
    assert isinstance(composed, Launch), composed
    return composed


def test_the_server_argv_joins_every_value_to_its_flag_and_binds_one_listen_address(launch, tmp_path):
    server = _config().server

    assert launch.argv[0] == "loom-serve"
    assert f"--model={tmp_path}" in launch.argv
    assert f"--listen={server.host}:{server.port}" in launch.argv
    assert "--pool_backing=fixed" in launch.argv
    assert not {"--model", "--listen", "--pool_backing", "--host", "--port"} & set(launch.argv)


def test_the_server_takes_no_served_name_flag_and_answers_to_its_model_card(launch, tmp_path):
    assert not {"--served-model-name", "--alias"} & {arg.flag for arg in launch.args}
    assert framework_facts(Framework.LOOM).served_name(str(tmp_path)) == "Qwen/Qwen3.5-9B"


def test_a_model_card_that_names_no_model_is_refused(tmp_path):
    (tmp_path / "model.json").write_text(json.dumps({"presets": {}}))

    with pytest.raises(ModelFileError, match="names no model.id"):
        framework_facts(Framework.LOOM).served_name(str(tmp_path))
    with pytest.raises(ModelFileError, match="cannot be read"):
        framework_facts(Framework.LOOM).served_name(str(tmp_path / "missing"))


def _deployment(root: Path, document: dict) -> Path:
    (root / "deployment.json").write_text(json.dumps(document))
    return root


def test_a_package_with_a_deployment_document_is_served_from_it_under_its_name(tmp_path):
    root = _deployment(
        _package(tmp_path),
        {"name": "qwen-deep-queue", "model": {"path": "model.json"}, "definition": {"pending_requests": 128}},
    )
    composed = _loom_compose(root)

    assert isinstance(composed, Launch), composed
    assert f"--model={root / 'deployment.json'}" in composed.argv
    assert framework_facts(Framework.LOOM).served_name(str(root)) == "qwen-deep-queue"


def test_a_deployment_document_that_names_no_deployment_is_refused(tmp_path):
    root = _deployment(_package(tmp_path), {"model": {"path": "model.json"}})

    with pytest.raises(ModelFileError, match="names no name"):
        framework_facts(Framework.LOOM).served_name(str(root))


def test_other_frameworks_answer_to_the_name_the_round_gives_them(tmp_path):
    assert framework_facts(Framework.VLLM).served_name(str(tmp_path)) == str(tmp_path)


def test_the_guard_assigns_the_cards_through_hrx_beside_the_rocr_mask(launch):
    sources = {entry.name: entry for entry in launch.env_sources}

    assert (sources["HAL_AMD_GPU_ASSIGNMENT"].value, sources["HAL_AMD_GPU_ASSIGNMENT"].source) == (
        _ASSIGNMENT,
        LayerSource.GUARD,
    )
    assert ROCR_LEVEL_VARS[0] in sources


def test_a_launch_script_keeps_its_flags_and_leaves_the_address_to_the_runner():
    script = (
        "loom-serve --model=/models/Qwen3.5-9B '--device=amdgpu://?completion_spin_ns=4294967295' "
        "--pool_backing=fixed --listen=0.0.0.0:8080\n"
    )
    lifted = parse_shell_launch(script, framework="loom")

    assert lifted.model == "/models/Qwen3.5-9B"
    assert lifted.args == ("--device=amdgpu://?completion_spin_ns=4294967295", "--pool_backing=fixed")
    assert lifted.stripped == ("--listen",)


def test_a_value_carrying_equals_signs_reaches_the_server_whole(tmp_path):
    composed = _loom_compose(_package(tmp_path), args=("--device", "amdgpu://?completion_spin_ns=4294967295"))

    assert isinstance(composed, Launch), composed
    assert "--device=amdgpu://?completion_spin_ns=4294967295" in composed.argv


def _server(root: Path, *, help_text: str | None = None, version: str = "") -> dict[str, str]:
    """A stand-in ``loom-serve`` on a PATH of its own: the captured ``--help=all``, or ``version`` for ``--version``."""
    bin_dir = root / "bin"
    bin_dir.mkdir()
    program = bin_dir / "loom-serve"
    body = f'/bin/cat "{_HELP}"' if help_text is None else f"printf %s {help_text!r}"
    program.write_text(
        f'#!/bin/sh\ncase "$1" in\n  --version) printf %s {version!r} ;;\n  --help=all) {body} ;;\n'
        '  *) echo "FLAGS ERROR" >&2; exit 1 ;;\nesac\n'
    )
    program.chmod(0o755)
    return {"PATH": str(bin_dir)}


def test_the_version_is_read_from_its_own_banner(tmp_path):
    env = _server(tmp_path, version="loom-serve 0.3.0 (commit e2c41a720363911c04606ce0f4417e2d55630352)\n")

    assert probe_install(str(tmp_path / "no-python"), Framework.LOOM, env, cwd=tmp_path).version == "0.3.0"


def _with(launch: Launch, *args: tuple[str, tuple[str, ...]]) -> Launch:
    """``launch``'s own flags, the base's and the guard's (the shared compose fixture's other layers carry sglang
    flags), with ``args`` added as the candidate's."""
    own = tuple(arg for arg in launch.args if arg.source in (LayerSource.BASE, LayerSource.GUARD))
    return replace(launch, args=own + tuple(LaunchArg(flag, values, LayerSource.USER) for flag, values in args))


def test_flags_its_full_help_lists_pass_with_or_without_a_default(tmp_path, launch):
    env = _server(tmp_path)
    listed = (("--device", ("amdgpu://0",)), ("--parameter_mode", ("file",)), ("--workers", ("4",)))

    assert check(_with(launch, *listed), "unused", env, cwd=tmp_path) is None


def test_a_flag_it_does_not_take_is_refused_naming_its_layer(tmp_path, launch):
    env = _server(tmp_path)
    refusal = check(_with(launch, ("--max_batch", ("16",)), ("--workers", ("4",))), "unused", env, cwd=tmp_path)

    assert refusal is not None
    assert refusal.flags == (RefusedFlag("--max_batch", LayerSource.USER),)


def test_the_fixed_load_sends_random_prompts_as_chat_through_the_suites_own_client():
    tool = ClientTool("python", "/staged", framework_facts(Framework.LOOM).load_api)
    argv = client_argv(
        tool, ClientTarget("http://127.0.0.1:8080", "/m", "Qwen/Qwen3.5-9B"), _FIXED, ClientPass(0, 4, None)
    )

    assert tool.api is LoadApi.CHAT
    assert argv[1] == str(DATASET_CLIENT)
    assert argv[argv.index("--random-input-len") + 1] == str(_FIXED.isl)
    assert argv[argv.index("--random-range-ratio") + 1] == str(_FIXED.random_range_ratio)
    assert argv[argv.index("--tokenizer") + 1] == "/m"
    assert argv[argv.index("--max-tokens") + 1] == str(_FIXED.osl)
    assert "--dataset" not in argv


def test_a_dataset_workload_warms_up_on_random_chat_prompts_and_measures_the_dataset():
    tool = ClientTool("python", "/staged", framework_facts(Framework.LOOM).load_api)
    target = ClientTarget("http://127.0.0.1:8080", "/m", "Qwen/Qwen3.5-9B")
    workload = replace(_FIXED, dataset=PromptDataset("/prompts.jsonl"))
    warmup = client_argv(tool, target, workload, ClientPass(1, 2, None))
    measured = client_argv(tool, target, workload, ClientPass(0, 4, Path("/r/result.json")))

    assert warmup[1] == measured[1] == str(DATASET_CLIENT)
    assert "--random-input-len" in warmup and not {"--dataset", "--result"} & set(warmup)
    assert measured[measured.index("--dataset") + 1] == "/prompts.jsonl" and "--random-input-len" not in measured


def test_its_ready_event_is_a_ready_marker():
    line = '{"event":"ready","address":"127.0.0.1:8080","models":1}'
    assert any(marker in line for marker in READY_MARKERS)


def _topology(root: Path, nodes: dict[int, tuple[int, int]]) -> Path:
    """A KFD tree whose node ``n`` has ``gpu_id`` and ``drm_render_minor`` ``nodes[n]``; gpu_id 0 is a CPU."""
    (root / "proc").mkdir(parents=True)
    for node, (gpu_id, minor) in nodes.items():
        directory = root / "topology" / "nodes" / str(node)
        directory.mkdir(parents=True)
        (directory / "gpu_id").write_text(f"{gpu_id}\n")
        (directory / "properties").write_text(f"cpu_cores_count 0\ndrm_render_minor {minor}\nvendor_id 4098\n")
    return root


def test_the_assignment_names_each_card_by_its_render_node_in_the_rounds_order(tmp_path):
    kfd = _topology(tmp_path, {0: (0, 0), 1: (17620, 128), 2: (3301, 136), 10: (4402, 144)})

    assert gpu_assignment([2, 0], kfd=kfd) == "linux_device:226:144,linux_device:226:128"


def test_a_card_the_topology_does_not_hold_cannot_be_assigned(tmp_path):
    kfd = _topology(tmp_path, {0: (0, 0), 1: (17620, 128)})

    with pytest.raises(GpuAssignmentError, match="GPUs 1 are not visible"):
        gpu_assignment([1], kfd=kfd)
