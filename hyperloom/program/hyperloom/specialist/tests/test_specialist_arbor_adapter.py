# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Arbor's adapter: the config it writes for a branch's spec, what it refuses before Arbor starts, the launch it
serves Arbor, its map and its dossier, and, where a checkout of the real engine is at hand, that engine's own reading
of what the adapter wrote."""

import ast
import asyncio
import errno
import importlib
import json
import os
import shlex
import shutil
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import replace
from functools import partial
from pathlib import Path

import pytest

import hyperloom
from hyperloom.common.agentx_objective import AgentXObjective
from hyperloom.common.engine_location import ENGINE_MARKERS
from hyperloom.common.outside_facts.component_layout import ComponentLayoutSpec
from hyperloom.common.perf_metric import DECODE_SPEED_P50, GRADED_INTVTY_P50, TOTAL_TOKEN_THROUGHPUT
from hyperloom.contracts.blackboard.records import OpShares
from hyperloom.launch.frozen_base import FrozenBase, server_argv, server_base
from hyperloom.launch.server_args import harness_flag_change_reason
from hyperloom.measure.compile import (
    PackageBase,
    PackageLocator,
    UnsupportedComponentError,
)
from hyperloom.measure.surface import measurement_envs
from hyperloom.rounds.suite.rounds import TOOL_CACHE_ENV
from hyperloom.session import base as session_base
from hyperloom.session.base import freeze_session_base, served_launch
from hyperloom.session.settings import Workload
from hyperloom.specialist import arbor_adapter, arbor_dossier
from hyperloom.specialist.agent_manifest import REFUSED_FILE, AgentManifest
from hyperloom.specialist.agent_onboarding import PROFILE_FILE, make_ready, root_profile
from hyperloom.specialist.agent_spec import AgentSpec
from hyperloom.specialist.arbor_adapter import (
    ADAPTER,
    ARBOR_PYTHON,
    DOSSIER_DIR,
    INSTALL,
    MAP_FILE,
    OBJECTIVE_KEY,
    OBJECTIVE_MODULE,
    PLAN_FILE,
    SECRET_ENV_MODULE,
    SESSION_DOSSIER_DIRS,
    SET_MAP_FILE,
    TPOT_P50,
    arbor_config,
    arbor_manifest,
    bench_command,
    carry_dossier,
    dossier_name,
    dossier_notes,
    generate_directions,
    host_rules,
    identity,
    link_built,
    pass_dossier,
    refusals,
    set_map,
    split_directions,
)
from hyperloom.specialist.component_agent import (
    BRANCH_RUN,
    DOSSIER_PASS,
    ENTRY_POINT_GROUP,
    AgentCheckout,
    AgentRefused,
    ComponentAgent,
    SplitFailed,
    exit_reason,
    mapped,
    read_launch,
    refused_reasons,
)
from hyperloom.specialist.gate_client import read_gate_client
from hyperloom.specialist.runtime import PreflightFailed
from hyperloom.specialist.tests.test_specialist_gate_client import _agentx_session
from hyperloom.specialist.worktree import SKIPPED
from hyperloom.tests.agent_rig import (
    CLIENT,
    CONFIG_FILE,
    MAP,
    MODEL,
    PORT,
    SESSION_DIR,
    START_TABLE_PARTS,
    TABLE_ENV,
    Onboarder,
    Process,
    Sandbox,
    _git,
    _setup,
    _spec,
    _write,
)
from hyperloom.tests.arbor_rig import (
    CHECKOUT_FILES,
    GATED_COMPONENT,
    LAUNCH,
    NO_BYTECODE_ENV,
    REASONS,
    _arbor_repo,
    engine_config_errors,
    engine_python,
    install_arbor,
    real_engine,
)
from hyperloom.tests.base_records import MODEL_ID, TOKEN, base_record, frozen_credential_base, write_record
from hyperloom_common.checkout import checkout_of
from inference_suite.contracts import AgentxResult, PromptDataset, Redacted, RunStatus
from inference_suite.contracts.launch import unlaunchable_flags
from inference_suite.contracts.report import AGENTX_COUNT_KEYS, AGENTX_LATENCY_KEYS, AGENTX_THROUGHPUT_KEYS
from inference_suite.pins import INFERENCEX_CLIENT_COMMIT


@pytest.fixture(autouse=True)
def arbor_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    install_arbor(monkeypatch)


def _filled(command: str, port: int, out: str) -> str:
    """``command`` as Arbor fills a host's bench command (arbor/component.py's ``fill_bench``)."""
    return command.replace("{port}", str(port)).replace("{out}", shlex.quote(out))


def test_the_adapter_imports_nothing_from_the_preflight_that_takes_its_manifest() -> None:
    tree = ast.parse(Path(arbor_adapter.__file__).read_text())
    imported = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}

    assert "hyperloom.specialist.agent_onboarding" not in imported


@pytest.mark.parametrize("missing", ["", *ENGINE_MARKERS])
def test_an_arbor_checkout_is_known_by_its_component_mode_its_entry_point_and_its_host_contract(
    tmp_path: Path, missing: str
) -> None:
    checkout = _write(tmp_path / "checkout", CHECKOUT_FILES)
    if missing:
        (checkout / missing).unlink()

    assert arbor_adapter.ADAPTER.recognises(checkout) == (not missing)


def test_arbor_s_config_follows_from_the_spec_on_the_serving_pack_in_component_mode(tmp_path: Path) -> None:
    spec, checkout = _spec(tmp_path), tmp_path / "checkout"
    session = checkout / SESSION_DIR

    config = arbor_config(spec, checkout, BRANCH_RUN)

    validator = checkout / "packs" / "serving" / "validator"
    assert (config["pack"], config["mode"], config["docker_container"]) == ("serving", "component", "@host")
    assert (config["framework"], config["model_path"], config["tp"]) == ("vllm", MODEL, 2)
    assert config["model_name"] == "Qwen/Qwen3-14B-FP8"
    assert config["server_flags"] == "--max-num-seqs 128 --tensor-parallel-size 2"
    assert config["server_env"] == {
        arbor_adapter.ACCURACY_FLOOR_ENV: "0.5",
        "VLLM_ROCM_USE_AITER": "1",
        TABLE_ENV: os.pathsep.join(START_TABLE_PARTS),
    }
    assert config["bench_script"] == str(validator / "bench.sh")
    assert config["correctness_script"] == str(validator / "correctness.sh")
    assert (config["workspace_root"], config["session_root"]) == (spec.workspace, str(session))
    assert (config["port"], config["gpu_ids"]) == (PORT, [0, 1])
    assert (config["concurrency"], config["isl"], config["osl"]) == (8, 1024, 1024)
    assert config["component"] == {
        "host": "hyperloom-mb",
        "deadline": 1793244000,
        "root": spec.root,
        "outbox": "keeps",
        "notes": spec.knowledge,
        "bench_command": bench_command(spec.client),
    }


def test_a_spec_with_no_client_runs_the_pack_s_bench_on_a_server_named_by_its_model_path(tmp_path: Path) -> None:
    config = arbor_config(_spec(tmp_path, client="", knowledge=""), tmp_path / "checkout", BRANCH_RUN)

    assert config["model_name"] == MODEL
    assert "bench_command" not in config["component"] and "notes" not in config["component"]


#: A recipe's own SGLang arguments for a GLM-like MoE model, served at TP4 and EP4.
GLM_ARGS = "--mem-fraction-static 0.85 --chunked-prefill-size 16384"


@pytest.mark.parametrize(
    ("args", "tp", "ep", "flags"),
    [
        ("", 2, 1, "--tp-size 2"),
        (GLM_ARGS, 4, 4, f"{GLM_ARGS} --tp-size 4 --ep-size 4"),
        ("", 4, 3, "--tp-size 4"),
    ],
    ids=["tp2", "glm-tp4-ep4", "ep-not-dividing-tp"],
)
def test_an_sglang_server_is_launched_at_the_workload_s_tp_and_ep(
    tmp_path: Path, args: str, tp: int, ep: int, flags: str
) -> None:
    spec = _spec(tmp_path, framework="sglang", server_args=args, tp=tp, ep=ep)

    config = arbor_config(spec, tmp_path / "checkout", BRANCH_RUN)

    assert (config["server_flags"], config["tp"]) == (flags, tp)


@pytest.mark.parametrize(
    "args",
    [
        "--tp 4",
        "--tp-size 4",
        "--tensor-parallel-size 4",
        "--tp=4",
        "--tp-size=4",
        "--tensor-parallel-size=4",
        "--tp-size 4 --ep 4",
        "--tp-size 4 --ep-size=4",
        "--tp-size 4 --expert-parallel-size 4",
    ],
)
def test_an_sglang_size_the_recipe_sets_in_any_spelling_is_not_set_again(tmp_path: Path, args: str) -> None:
    ep = 4 if "--e" in args else 1
    spec = _spec(tmp_path, framework="sglang", server_args=args, tp=4, ep=ep)

    assert arbor_config(spec, tmp_path / "checkout", BRANCH_RUN)["server_flags"] == args


@pytest.mark.parametrize(
    ("args", "flags"),
    [("", "--tensor-parallel-size 4"), ("-tp 4", "-tp 4"), ("--tensor-parallel-size=4", "--tensor-parallel-size=4")],
    ids=["plain-baseline-root", "short-spelling", "equals-spelling"],
)
def test_a_vllm_server_names_its_tp_so_a_plain_baseline_root_is_not_refused(
    tmp_path: Path, args: str, flags: str
) -> None:
    # A vLLM root with no launch of its own would give Arbor empty server_flags, which it refuses.
    spec = _spec(tmp_path, server_args=args, tp=4, ep=4)

    config = arbor_config(spec, tmp_path / "checkout", BRANCH_RUN)

    assert (config["framework"], config["server_flags"], config["tp"]) == ("vllm", flags, 4)


def test_empty_server_flags_are_refused_with_why(tmp_path: Path) -> None:
    config = {**arbor_config(_spec(tmp_path), tmp_path / "checkout", BRANCH_RUN), "server_flags": " "}

    assert any(reason.startswith("no server_flags:") for reason in refusals(config))


def test_the_gate_s_client_is_arbor_s_bench_command_with_only_its_port_and_result_dir_left_to_fill() -> None:
    client = CLIENT.stage(PORT, Path("/mb/a1/agent/mb-bench"))

    command = bench_command(client)

    warmup, measured = command.split(" && ")
    assert "--base-url http://0.0.0.0:{port} " in warmup and "--base-url http://0.0.0.0:{port} " in measured
    assert "--result-dir {out} " in measured
    assert "--num-prompts 16 " in warmup, "the client's warm-up requests are kept"
    words = shlex.split(client.replace("http://0.0.0.0:31110", "http://0.0.0.0:8123"))
    words[words.index("--result-dir") + 1] = "/s/iter_3/host bench"
    assert shlex.split(_filled(command, 8123, "/s/iter_3/host bench")) == words


def test_the_gate_s_client_for_a_prompt_dataset_saves_its_result_file_under_the_directory_arbor_fills() -> None:
    """The fixed load's client for a prompt dataset names the file it saves (``--result FILE``) and no directory: an
    engine branch of a session on a dataset was refused at its preflight for it."""
    asked = replace(CLIENT, workload=replace(CLIENT.workload, dataset=PromptDataset("/data/prompts.jsonl")))
    client = asked.stage(PORT, Path("/mb/a1/agent/mb-bench"))

    command = bench_command(client)

    warmup, measured = command.split(" && ")
    assert "--base-url http://0.0.0.0:{port} " in warmup and "--base-url http://0.0.0.0:{port} " in measured
    assert measured.endswith("--result {out}/inferencex_result.json") and "{out}" not in warmup
    assert "--dataset /data/prompts.jsonl " in measured, "the prompts the gate sends are the agent's too"
    words = shlex.split(client.replace("http://0.0.0.0:31110", "http://0.0.0.0:8123"))
    words[words.index("--result") + 1] = "/s/iter_3/host bench/inferencex_result.json"
    assert shlex.split(_filled(command, 8123, "/s/iter_3/host bench")) == words


@pytest.mark.parametrize(
    ("client", "templated"),
    [
        (
            "python3 c.py --base-url http://0.0.0.0:31110 --result=/mb/out/r.json",
            "python3 c.py --base-url http://0.0.0.0:{port} --result={out}/r.json",
        ),
        (
            "python3 c.py --port 31110 --result '/mb/a b/my result.json'",
            "python3 c.py --port {port} --result {out}/'my result.json'",
        ),
        (
            "python3 bench.py --base-url=http://127.0.0.1:31110/v1 --result-dir='/mb/a b' --num-warmups 4",
            "python3 bench.py --base-url=http://127.0.0.1:{port}/v1 --result-dir={out} --num-warmups 4",
        ),
        (
            "vllm bench serve --port 31110 --save-result --result-dir /mb/out",
            "vllm bench serve --port {port} --save-result --result-dir {out}",
        ),
        (
            "python3 b.py --base-url http://0.0.0.0:31110 --num-prompts 16 > /dev/null && "
            "python3 b.py --base-url http://0.0.0.0:31110 --result-dir /mb/out",
            "python3 b.py --base-url http://0.0.0.0:{port} --num-prompts 16 > /dev/null && "
            "python3 b.py --base-url http://0.0.0.0:{port} --result-dir {out}",
        ),
    ],
    ids=["result-file-joined", "result-file-quoted", "joined", "port", "warm-up-first"],
)
def test_a_client_s_port_and_result_dir_are_templated_in_every_form_it_gives_them(client: str, templated: str) -> None:
    assert bench_command(client) == templated


@pytest.mark.parametrize(
    ("client", "said"),
    [
        ("python3 bench.py --base-url http://0.0.0.0:31110", "names no --result-dir"),
        ("python3 -m inference_suite run --config /mb/c.yaml", "names no --result-dir, --result or --run-dir"),
        ("python3 bench.py --result-dir /mb/out", "names no port"),
        ("python3 c.py --result /mb/out/r.json", "names no port"),
        ("python3 c.py --base-url http://0.0.0.0:31110 --result /mb/out/", "names no file"),
        ("python3 c.py --base-url http://0.0.0.0:31110 --result=/mb/out/..", "names no file"),
        ("python3 c.py --base-url http://0.0.0.0:31110 --result", "ends at --result"),
        ("python3 bench.py --base-url http://0.0.0.0 --result-dir /mb/out", "names no port"),
        ("python3 bench.py --base-url http://0.0.0.0:31110 --result-dir $OUT", "expands variables"),
        ("python3 bench.py --base-url 'http://0.0.0.0:31110 --result-dir /mb/out", "word by word"),
        ("python3 bench.py --base-url http://0.0.0.0:31110 --result-dir", "ends at --result-dir"),
    ],
)
def test_a_client_arbor_could_not_fill_is_refused_with_why(client: str, said: str) -> None:
    with pytest.raises(AgentRefused, match=said):
        bench_command(client)


def _agentx_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """The gate's AgentX client staged for an agent on :data:`PORT`, as MB gives it to an AgentX session's Arbor."""

    monkeypatch.setenv(TOOL_CACHE_ENV, str(tmp_path / "tools"))
    canonical, _ = _agentx_session(tmp_path, tmp_path / "tools")
    return read_gate_client(canonical, canonical.parent.parent, 4800).stage(PORT, tmp_path / "agent" / "mb-bench")


def test_the_gate_s_agentx_round_is_arbor_s_bench_command_with_only_its_run_dir_left_to_fill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _agentx_client(tmp_path, monkeypatch)

    command = bench_command(client)

    assert command.endswith(" --run-dir {out}") and "{port}" not in command
    words = shlex.split(client)
    words[words.index("--run-dir") + 1] = "/s/iter_3/host bench"
    assert shlex.split(_filled(command, PORT, "/s/iter_3/host bench")) == words


def test_an_agentx_arbor_on_the_session_s_base_measures_with_the_gate_s_round_and_needs_no_bench_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = write_record(tmp_path / "record" / "base_launch.json")
    client = _agentx_client(tmp_path, monkeypatch)
    spec = replace(
        _spec(tmp_path, launch=str(record), workload=AGENTX_WORKLOAD, metric=GRADED_INTVTY_P50),
        server_args="",
        envs={},
        client=client,
        client_seconds=4800.0,
    )

    config = arbor_config(spec, tmp_path / "checkout", BRANCH_RUN)

    component = config["component"]
    assert component["bench_command"] == bench_command(client)
    assert component["phase_minutes"] == {"bench": 80}
    assert config["server_env"] == {arbor_adapter.ACCURACY_FLOOR_ENV: "0.5", **read_launch(record).server_env}
    assert engine_config_errors(config) == [] and _arbor_start_check(config) == []


def test_a_client_bounded_by_the_agent_s_own_cap_leaves_arbor_s_phase_minutes_alone(tmp_path: Path) -> None:
    assert "phase_minutes" not in arbor_config(_spec(tmp_path), tmp_path / "checkout", BRANCH_RUN)["component"]


def test_arbor_s_session_is_the_directory_its_manifest_s_snapshots_name(tmp_path: Path) -> None:
    spec, checkout = _spec(tmp_path), _write(tmp_path / "checkout", CHECKOUT_FILES)

    manifest = arbor_manifest(spec, AgentCheckout("git@host:org/arbor", "abc123", checkout), BRANCH_RUN)

    assert manifest.snapshots is not None
    session = checkout / manifest.snapshots.session
    assert Path(manifest.config["session_root"]) == session.absolute() and session.is_dir()
    assert manifest.snapshots_outbox == f"{SESSION_DIR}/keeps"
    assert (manifest.config_file, manifest.launch, manifest.resume) == (CONFIG_FILE, LAUNCH, LAUNCH)
    assert manifest.install == INSTALL and manifest.keep is None and manifest.config_source is None
    assert manifest.ledger is not None and manifest.ledger.path == f"{SESSION_DIR}/ledger.jsonl"
    assert (manifest.ledger.kind, manifest.ledger.text) == ("type", "claim")
    assert AgentManifest.read(json.loads(json.dumps(manifest.to_document()))) == manifest


def _located(installed: Path) -> PackageLocator:
    def locate(layout: ComponentLayoutSpec) -> PackageBase:
        return PackageBase(layout.import_name, installed, "vllm", "0.27.1.dev5+gf46a9dfe2")

    return locate


def test_the_workspace_is_given_the_installed_framework_s_built_files_and_keeps_them_out_of_its_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = {"config.py": "max_num_seqs = 64\n", "_C.abi3.so": "elf", "attention/_moe_C.abi3.so": "elf"}
    installed = _write(tmp_path / "site-packages" / "vllm", {**files, "__pycache__/config.cpython-314.pyc": "pyc"})
    spec, checkout = _spec(tmp_path), _write(tmp_path / "checkout", CHECKOUT_FILES)
    workspace = Path(spec.workspace)
    (workspace / ".git" / "info" / "exclude").write_text("".join(f"{pattern}\n" for pattern in SKIPPED))
    monkeypatch.setattr(arbor_adapter, "locate_installed_package", _located(installed))

    arbor_manifest(spec, AgentCheckout("arbor", "abc123", checkout), BRANCH_RUN)

    assert (workspace / "vllm" / "_C.abi3.so").resolve() == (installed / "_C.abi3.so").resolve()
    assert (workspace / "vllm" / "attention" / "_moe_C.abi3.so").is_symlink()
    assert (workspace / "vllm" / "config.py").read_text() == "max_num_seqs = 128\n"
    assert not (workspace / "vllm" / "__pycache__").exists()
    assert _git(workspace, "status", "--porcelain") == ""
    assert link_built(workspace, "vllm") == 0


def test_a_branch_given_the_session_s_dossier_finds_it_in_its_checkout_where_arbor_looks_one_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dossier = _write(tmp_path / "pass" / "docs" / "dossier" / "qwen3-8b", {"README.md": "# the pass's\n"})
    spec, checkout = _spec(tmp_path, dossier=str(dossier)), _write(tmp_path / "checkout", CHECKOUT_FILES)
    monkeypatch.setattr(arbor_adapter, "locate_installed_package", _located(tmp_path / "none"))

    bare = arbor_config(spec, checkout, BRANCH_RUN)["directives"]
    arbor_manifest(spec, AgentCheckout("arbor", "abc123", checkout), BRANCH_RUN)
    (dossier / "README.md").write_text("# edited after\n")
    told = arbor_manifest(spec, AgentCheckout("arbor", "abc123", checkout), BRANCH_RUN).config["directives"]

    carried = checkout / DOSSIER_DIR / dossier_name(spec)
    assert (carried / "README.md").read_text() == "# the pass's\n"  # a copy there stays
    assert [path.name for path in (checkout / DOSSIER_DIR).iterdir()] == [carried.name], "under Arbor's name alone"
    # The agent is told where it is: Arbor's start does not say a dossier is there, and its lookup lists them all.
    assert bare == host_rules(spec), "no dossier in the checkout yet: no rule for one"
    assert told[:-1] == bare and told[-1].startswith(arbor_adapter.HOST_RULE)
    assert f"at {DOSSIER_DIR}/{carried.name}, from this session's own runs" in told[-1]
    assert "Read it before your first change" in told[-1] and "write no second one" in told[-1]


@pytest.mark.parametrize("model", [MODEL, "/models/Org--Some_Model-v1.5 (FP8).", "/models/..."])
def test_the_name_a_carried_dossier_gets_is_the_one_a_real_arbor_gives_the_campaign_s_dossier(
    tmp_path: Path, model: str
) -> None:
    spec = replace(_spec(tmp_path), model=model)
    script = "import sys; from arbor.chapters import slug; print(slug(sys.argv[1]))"

    assert dossier_name(spec) == engine_python(script, identity(spec)).strip()
    assert arbor_config(spec, tmp_path / "checkout", BRANCH_RUN)["identity"] == identity(spec)


def test_a_model_served_from_a_hugging_face_snapshot_names_the_campaign_by_its_repo(tmp_path: Path) -> None:
    snapshots = "/hf/hub/models--Qwen--Qwen3-14B-FP8/snapshots"
    spec = _spec(tmp_path)

    served = [replace(spec, model=f"{snapshots}/{digit * 40}") for digit in "ab"]

    names = {(identity(each), dossier_name(each)) for each in served}
    assert names == {("hyperloom-mb Qwen3-14B-FP8", "hyperloom-mb-qwen3-14b-fp8")}, "one model, whatever its snapshot"


def test_a_dossier_copied_half_way_is_no_dossier_and_the_next_start_copies_it_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = {"README.md": "# the pass's\n", "profile.md": "p\n", "parts/kernels.md": "k\n"}
    dossier = _write(tmp_path / "pass" / "qwen3-8b", files)
    checkout = _arbor_repo(tmp_path)
    copied, whole = [], shutil.copyfileobj

    def full_disk(*args: object) -> None:
        if copied:
            raise OSError(errno.ENOSPC, "no space left")
        copied.append(whole(*args))

    with monkeypatch.context() as failing:
        failing.setattr(shutil, "copyfileobj", full_disk)
        with pytest.raises(OSError, match="no space left"):
            carry_dossier(checkout, dossier, "named")
    assert pass_dossier(checkout, checkout / SESSION_DIR) is None, "nothing passes for the dossier"
    _write(checkout / arbor_dossier._COPYING, {"README.md": "# a killed start's\n", "stale.md": "s\n"})

    carry_dossier(checkout, dossier, "named")

    made = checkout / DOSSIER_DIR / "named"
    assert {str(path.relative_to(made)): path.read_text() for path in made.rglob("*") if path.is_file()} == files
    assert not (checkout / arbor_dossier._COPYING).exists()


def test_a_link_in_a_dossier_is_carried_as_the_link_whether_it_leads_out_of_it_or_nowhere(tmp_path: Path) -> None:
    dossier = _write(tmp_path / "pass" / "qwen3-8b", {"README.md": "# the pass's\n", "parts/kernels.md": "k\n"})
    outside = _write(tmp_path / "outside", {"private.txt": "not the dossier's\n"}) / "private.txt"
    links = {"out": str(outside), "gone": "never-written.md", "kernels": "parts"}
    for name, leads in links.items():
        (dossier / name).symlink_to(leads)
    checkout = _arbor_repo(tmp_path)

    carry_dossier(checkout, dossier)

    carried = checkout / DOSSIER_DIR / "qwen3-8b"
    assert {name: os.readlink(carried / name) for name in links} == links
    assert (carried / "kernels" / "kernels.md").read_text() == "k\n"


def test_a_dossier_that_is_gone_is_noted_unless_the_checkout_already_has_a_copy(tmp_path: Path) -> None:
    dossier = _write(tmp_path / "pass" / "docs" / "dossier" / "qwen3-8b", {"README.md": "# the pass's\n"})
    checkout, gone = _arbor_repo(tmp_path), str(tmp_path / "gone" / "qwen3-8b")
    said = f"the dossier pass's dossier {gone} is not there: started without a dossier"

    assert dossier_notes(checkout, str(dossier)) == dossier_notes(checkout, None) == dossier_notes(checkout, "") == ()
    assert dossier_notes(checkout, gone) == (said,)
    carry_dossier(checkout, dossier)
    assert dossier_notes(checkout, gone) == (), "the copy an earlier start made is the same dossier"


def test_a_dossier_that_is_gone_is_noted_where_git_cannot_tell_a_copy_from_the_dossiers_arbor_ships(
    tmp_path: Path,
) -> None:
    # No repository here, so git lists nothing it tracks: each dossier Arbor ships would pass for a copy.
    checkout, gone = _write(tmp_path / "checkout", CHECKOUT_FILES), str(tmp_path / "gone" / "qwen3-8b")
    _write(checkout / DOSSIER_DIR / "shipped", {"README.md": "# Arbor's own\n"})

    assert arbor_dossier.shipped(checkout) is None
    assert dossier_notes(checkout, gone) == (
        f"the dossier pass's dossier {gone} is not there: started without a dossier",
    )
    assert pass_dossier(checkout, checkout / SESSION_DIR) == checkout / DOSSIER_DIR / "shipped", "as before"


def test_the_dossier_a_run_wrote_is_found_in_its_session_or_its_checkout_and_never_one_arbor_ships(
    tmp_path: Path,
) -> None:
    checkout = _arbor_repo(tmp_path)
    _write(checkout / DOSSIER_DIR / "shipped", {"README.md": "# Arbor's own\n"})
    _git(checkout, "add", ".")
    _git(checkout, "commit", "-q", "-m", "a dossier Arbor ships")
    session = checkout / SESSION_DIR
    assert pass_dossier(checkout, session) is None  # the shipped one is not the run's, and the session has none

    # Its agent, working from its session, writes it under one of two directories there; which is its own choice.
    for number, directory in enumerate(SESSION_DOSSIER_DIRS, 1):
        index = _write(session / directory / f"qwen3-8b-{number}", {"README.md": "# the run's\n"}) / "README.md"
        os.utime(index, (index.stat().st_mtime + number, index.stat().st_mtime + number))
        assert pass_dossier(checkout, session) == index.parent  # the one written last
    (session / "dossier" / "notes").mkdir()  # a directory with no index is no dossier
    in_checkout = _write(checkout / DOSSIER_DIR / "qwen3-8b", {"README.md": "# written in the checkout\n"})
    later = (in_checkout / "README.md").stat().st_mtime + 60
    os.utime(in_checkout / "README.md", (later, later))
    assert pass_dossier(checkout, session) == in_checkout


async def test_a_branch_whose_dossier_is_gone_starts_without_one_and_says_so(tmp_path: Path) -> None:
    gone = str(tmp_path / "pass" / "docs" / "dossier" / "qwen3-8b")
    plan = _write(tmp_path / "shares", {"share-1.json": json.dumps(MAP)}) / "share-1.json"

    ready = await make_ready(
        str(_arbor_repo(tmp_path)),
        _spec(tmp_path, plan=str(plan), dossier=gone),
        tmp_path / "agent",
        _setup(Sandbox([Process(None)]), None),
    )

    assert ready.notes == (f"the dossier pass's dossier {gone} is not there: started without a dossier",)
    assert not (ready.source_dir / DOSSIER_DIR / "qwen3-8b").exists()


def test_a_framework_not_installed_or_with_no_layout_links_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing(layout: ComponentLayoutSpec) -> PackageBase:
        raise UnsupportedComponentError(f"package {layout.import_name} is not installed in this image")

    monkeypatch.setattr(arbor_adapter, "locate_installed_package", missing)
    assert link_built(tmp_path, "vllm") == 0
    monkeypatch.setattr(arbor_adapter, "locate_installed_package", _located(tmp_path))
    assert link_built(tmp_path, "no-such-framework") == 0
    assert list(tmp_path.iterdir()) == []


def test_arbor_s_install_checks_each_import_it_needs_as_arbor_before_installing_it() -> None:
    """Each import is checked after Arbor's own, with ``ARBOR_SITE`` set as Arbor's commands have it, so a module pip
    installed out of the interpreter's reach counts as there only for an Arbor that reads it."""
    assert ARBOR_PYTHON == 'env ARBOR_SETTINGS=/dev/null ${PIP_TARGET:+"ARBOR_SITE=$PIP_TARGET"} python3'
    assert INSTALL[1:3] == (
        f"{ARBOR_PYTHON} -c 'import arbor, yaml' 2>/dev/null || python3 -m pip install --quiet pyyaml",
        f"{ARBOR_PYTHON} -c 'import arbor, claude_agent_sdk' 2>/dev/null"
        " || python3 -m pip install --quiet claude-agent-sdk",
    )
    assert "(3, 11)" in INSTALL[0] and INSTALL[-1].startswith(
        f"{ARBOR_PYTHON} -c 'import arbor, yaml, claude_agent_sdk' ||"
    )


def test_arbor_s_commands_read_no_settings_file_of_the_user_running_them(tmp_path: Path) -> None:
    """A user's ``~/.arbor/settings.env`` would set ``ARBOR_*`` values MB's preflight refuses in the environment (a
    roll, a review gate, another agent backend); Arbor's commands point the file at an empty one, which Arbor reads as
    no settings, where an empty value would fall back to the user's file."""
    shown = subprocess.run(
        ["sh", "-c", ARBOR_PYTHON.replace(" python3", " sh -c 'echo \"$ARBOR_SETTINGS\"'")],
        env={"PATH": os.environ["PATH"], "HOME": str(tmp_path), "ARBOR_SETTINGS": str(tmp_path / "user.env")},
        capture_output=True,
        text=True,
        check=True,
    )

    assert shown.stdout.strip() == "/dev/null"


async def test_the_root_s_op_shares_reach_arbor_s_profile_as_mb_writes_them_beside_the_adapter_s_config(
    tmp_path: Path,
) -> None:
    shares = {"gemm": 41.5, "attention": 22.0, "all_reduce": 9.0}
    plan = _write(tmp_path / "shares", {"share-1.json": json.dumps(MAP)}) / "share-1.json"
    spec = _spec(tmp_path, plan=str(plan))
    spec = replace(spec, root_shares=OpShares(spec.root, "prelude-1", "p1", shares))
    sandbox = Sandbox([Process(None)])

    ready = await make_ready(str(_arbor_repo(tmp_path)), spec, tmp_path / "agent", _setup(sandbox, None))

    component = json.loads((ready.source_dir / CONFIG_FILE).read_text())["component"]
    profile = ready.source_dir / SESSION_DIR / PROFILE_FILE
    assert component["profile"] == str(profile)
    document = json.loads(profile.read_text())
    assert (document["commit"], document["job"], document["shares"]) == (spec.root, "prelude-1", shares)
    assert component["plan"] == str(ready.source_dir.absolute() / PLAN_FILE) and component["host"] == "hyperloom-mb"
    assert component["bench_command"] == bench_command(spec.client) and component["notes"] == spec.knowledge


def test_the_branch_s_share_of_the_directions_is_arbor_s_plan_carried_into_its_checkout(tmp_path: Path) -> None:
    plan = tmp_path / "shares" / "share-2.json"
    _write(plan.parent, {plan.name: json.dumps({"directions": [{"id": "m-attn", "kind": "increment", "title": "a"}]})})
    checkout = _write(tmp_path / "checkout", CHECKOUT_FILES)

    manifest = arbor_manifest(_spec(tmp_path, plan=str(plan)), AgentCheckout("arbor", "abc123", checkout), BRANCH_RUN)

    carried = checkout.absolute() / PLAN_FILE
    assert manifest.config["component"]["plan"] == str(carried)
    assert carried.read_text(encoding="utf-8") == plan.read_text(encoding="utf-8")
    assert "profile" not in manifest.config["component"]


def test_arbor_runs_the_pack_the_spec_names_and_one_its_checkout_lacks_is_refused(tmp_path: Path) -> None:
    own = {
        "packs/agentx-other-1/pack.yaml": "name: agentx-other-1\n",
        "packs/agentx-other-1/validator/bench.sh": "#!/usr/bin/env bash\n",
        "packs/agentx-other-1/validator/correctness.sh": "#!/usr/bin/env bash\n",
    }
    checkout = _write(tmp_path / "checkout", {**CHECKOUT_FILES, **own})
    spec = _spec(tmp_path)

    config = arbor_config(replace(spec, pack="agentx-other-1"), checkout, BRANCH_RUN)
    missing = arbor_config(replace(spec, pack="agentx-gone"), checkout, BRANCH_RUN)

    assert config["pack"] == "agentx-other-1"
    assert config["bench_script"] == str(checkout / "packs" / "agentx-other-1" / "validator" / "bench.sh")
    assert not [reason for reason in refusals(config) if "pack" in reason or "script" in reason]
    assert any("agentx-gone" in reason and "pack.yaml" in reason for reason in refusals(missing))
    assert arbor_config(spec, checkout, BRANCH_RUN)["pack"] == "serving"


#: Arbor's arbor/objective.py as far as the adapter reads it: the forms opt_objective takes. v0.9.6 added the
#: structured one; v0.9.5 knew both AgentX metrics by name only.
OBJECTIVE_STRUCTURED = 'FORMS = ("text", "structured")\n'
OBJECTIVE_NAMED = 'KNOWN = {"e2e_norm_intvty_p50": ("max", ""), "total_token_throughput": ("max", "")}\n'


#: Each objective's guards as Arbor is asked to hold them at a noise band of 4 %: MB's name of a metric is Arbor's key,
#: but for the decode speed, which Arbor holds on the time per token it is the inverse of.
GUARDS_ASKED = {
    AgentXObjective.P50_INTERACTIVITY: [
        {"metric": "e2e_norm_intvty_p90", "band_pct": 4.0},
        {"metric": "total_token_throughput", "band_pct": 4.0},
        {"metric": "tpot_p50_s", "direction": "min", "band_pct": pytest.approx(4.0 / 0.96)},
    ],
    AgentXObjective.TOTAL_TOKEN_THROUGHPUT: [
        {"metric": "e2e_norm_intvty_p90", "band_pct": 4.0},
        {"metric": "e2e_norm_intvty_p50", "band_pct": 4.0},
    ],
}


def _engine_objective(asked: Mapping[str, object]) -> dict[str, object]:
    """The real Arbor's reading of a structured opt_objective (arbor/objective.py's ``structured``)."""

    script = (
        "import json, sys; from arbor import objective; print(json.dumps(objective.structured(json.load(sys.stdin))))"
    )
    return json.loads(engine_python(script, given=asked))


@pytest.mark.parametrize("objective", list(AgentXObjective))
def test_arbor_keeps_on_the_agentx_session_s_rule_its_objective_bar_and_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, objective: AgentXObjective
) -> None:
    monkeypatch.setenv("HYPERLOOM_PERF_NOISE_PCT", "4")
    spec = _spec(tmp_path, workload=AGENTX_WORKLOAD, metric=objective.metric)

    asked = arbor_config(spec, tmp_path / "checkout", BRANCH_RUN)[OBJECTIVE_KEY]

    assert asked == {"metric": objective.metric, "bar_pct": 2.0, "guards": GUARDS_ASKED[objective]}
    assert [guard["metric"] for guard in asked["guards"]] == [
        arbor_adapter.ARBOR_METRICS[guard.metric] for guard in objective.guards
    ]
    read = _engine_objective(asked)
    assert (read["metric"], read["direction"], read["bar_pct"]) == (objective.metric, "max", 2.0)
    assert read["guards"] == [{"direction": "max", **guard} for guard in GUARDS_ASKED[objective]]


def test_the_decode_speed_is_guarded_on_the_time_per_token_at_the_bound_mb_s_band_sets() -> None:
    # MB holds the decode speed, the inverse of the time per token, no more than the band under the parent's.
    band, parent = 5.0, 0.02
    slowest = 1 / ((1 / parent) * (1 - band / 100))

    guard = arbor_adapter._arbor_guard(DECODE_SPEED_P50, band)

    assert (guard["metric"], guard["direction"]) == (TPOT_P50, "min")
    assert parent * (1 + guard["band_pct"] / 100) == pytest.approx(slowest)
    assert arbor_adapter._arbor_guard(GRADED_INTVTY_P50, band) == {"metric": "e2e_norm_intvty_p50", "band_pct": band}


def test_a_session_on_output_throughput_keeps_its_pack_s_objective(tmp_path: Path) -> None:
    assert OBJECTIVE_KEY not in arbor_config(_spec(tmp_path), tmp_path / "checkout", BRANCH_RUN)


@pytest.mark.parametrize(
    ("objective", "refused"),
    [(OBJECTIVE_STRUCTURED, False), (OBJECTIVE_NAMED, True), (None, True)],
    ids=["v0.9.6", "v0.9.5", "older"],
)
@pytest.mark.parametrize("metric", [GRADED_INTVTY_P50, TOTAL_TOKEN_THROUGHPUT])
def test_an_arbor_without_the_structured_objective_is_refused_naming_the_release_it_needs(
    tmp_path: Path, objective: str | None, refused: bool, metric: str
) -> None:
    files = {**CHECKOUT_FILES, **({OBJECTIVE_MODULE: objective} if objective else {})}
    checkout = _write(tmp_path / "checkout", files)
    launch = _launch_file(tmp_path, RESOLVED)
    run = partial(
        arbor_manifest,
        replace(_spec(tmp_path), workload=AGENTX_WORKLOAD, metric=metric, client="", launch=launch),
        AgentCheckout("arbor", "abc", checkout),
        BRANCH_RUN,
    )

    if refused:
        with pytest.raises(AgentRefused, match="has no structured opt_objective: it needs Arbor v0.9.6 or later"):
            run()
    else:
        assert run().config[OBJECTIVE_KEY]["metric"] == metric


READS_LM_EVAL_PYTHON = '"${LM_EVAL_PYTHON:-python3}" -m lm_eval --model local-completions\n'
RUNS_LM_EVAL = "HF_HUB_OFFLINE=0 lm_eval --model local-completions\n"


@pytest.mark.parametrize(
    ("check", "on_path", "given", "refused"),
    [
        (READS_LM_EVAL_PYTHON, False, True, False),
        (RUNS_LM_EVAL, False, False, True),
        (RUNS_LM_EVAL, True, False, False),
        ("# no lm_eval here\nexit 0\n", False, False, False),
    ],
)
def test_a_pack_s_check_is_given_the_staged_lm_eval_when_it_reads_it_and_refused_when_it_has_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, check: str, on_path: bool, given: bool, refused: bool
) -> None:
    checkout = _write(tmp_path / "checkout", {**CHECKOUT_FILES, "packs/serving/validator/correctness.sh": check})
    monkeypatch.setenv(TOOL_CACHE_ENV, str(tmp_path / "tools"))
    monkeypatch.setattr(arbor_adapter.shutil, "which", lambda name: f"/usr/bin/{name}" if on_path else None)
    spec = _spec(tmp_path)

    config = arbor_config(spec, checkout, BRANCH_RUN)

    staged = tmp_path / "tools" / "inferencex" / INFERENCEX_CLIENT_COMMIT / "lm-eval-python" / "bin" / "python3"
    assert config["server_env"].get("LM_EVAL_PYTHON") == (str(staged) if given else None)
    if refused:
        with pytest.raises(AgentRefused, match="runs lm_eval from the PATH, where there is none"):
            arbor_manifest(spec, AgentCheckout("arbor", "abc", checkout), BRANCH_RUN)
    else:
        arbor_manifest(spec, AgentCheckout("arbor", "abc", checkout), BRANCH_RUN)


def test_arbor_runs_the_validator_scripts_its_pack_names(tmp_path: Path) -> None:
    """Arbor's agentx pack names validator/bench_agentx.sh; a config with validator/bench.sh is refused as no file."""
    own = {
        "packs/agentx/pack.yaml": "name: agentx\nvalidator:\n  bench: validator/bench_agentx.sh\n"
        "  correctness: validator/correctness.sh\n",
        "packs/agentx/validator/bench_agentx.sh": "#!/usr/bin/env bash\n",
        "packs/agentx/validator/correctness.sh": "#!/usr/bin/env bash\n",
    }
    checkout = _write(tmp_path / "checkout", {**CHECKOUT_FILES, **own})

    config = arbor_config(replace(_spec(tmp_path), pack="agentx"), checkout, BRANCH_RUN)

    validator = checkout / "packs" / "agentx" / "validator"
    assert config["bench_script"] == str(validator / "bench_agentx.sh")
    assert config["correctness_script"] == str(validator / "correctness.sh")
    assert not [reason for reason in refusals(config) if "pack" in reason or "script" in reason]
    unread = _write(tmp_path / "other", {"packs/x/pack.yaml": "validator: [\n"})
    assert arbor_adapter.validator_script(unread / "packs" / "x", "bench", "validator/bench.sh") == "validator/bench.sh"


def test_the_python_arbor_needs_is_the_one_its_checkout_names(tmp_path: Path) -> None:
    """A checkout from Arbor v0.9.5 on names 3.10 (serving images ship it); one without the name needs 3.11."""
    check = next(command for command in arbor_adapter.INSTALL if "PYTHON_MIN" in command)
    code = check.split(" -c ", 1)[1].strip("'")
    named = _write(tmp_path / "named", {"arbor/version.py": "PYTHON_MIN: tuple[int, int] = (3, 10)\n"})
    later = _write(tmp_path / "later", {"arbor/version.py": "PYTHON_MIN: tuple[int, int] = (9, 0)\n"})
    older = _write(tmp_path / "older", {"arbor/__init__.py": ""})

    def run(cwd: Path) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, "-c", code], cwd=cwd, capture_output=True, text=True)

    assert run(named).returncode == 0
    assert "Arbor needs Python 9.0 or newer" in run(later).stderr
    assert (run(older).returncode == 0) == (sys.version_info[:2] >= (3, 11))


def test_an_arbor_that_does_not_read_arbor_site_is_told_the_release_it_needs(tmp_path: Path) -> None:
    """What the install's last command runs once Arbor's imports failed: it says why for an Arbor that leaves the
    directory pip installed into off its import path, and nothing for one that put it there."""
    site = tmp_path / "site-packages"
    site.mkdir()
    reads = 'import os, sys\nsys.path.insert(0, os.environ["ARBOR_SITE"])\n'
    unread = _write(tmp_path / "unread", {"arbor/__init__.py": ""})
    read = _write(tmp_path / "read", {"arbor/__init__.py": reads})

    def explained(checkout: Path) -> subprocess.CompletedProcess:
        env = {**os.environ, arbor_adapter.SITE_ENV: str(site)}
        check = [sys.executable, "-c", arbor_adapter._SITE_UNREAD]
        return subprocess.run(check, cwd=checkout, env=env, capture_output=True, text=True)

    assert (explained(read).returncode, explained(unread).returncode) == (0, 1)
    said = f"so it cannot import what pip installed in {site}: it needs Arbor v0.9.2.1 or later"
    assert said in explained(unread).stderr


#: A launch resolved from an InferenceX AgentX recipe, as a launch file.
RESOLVED = {
    "server_flags": "--mem-fraction-static 0.8 --chunked-prefill-size 16384",
    "server_env": {"SGLANG_SIMULATE_ACC_LEN": "3", "VLLM_ROCM_USE_AITER": "0"},
    "model_name": "Qwen/Qwen3.8-Flash-Next",
}
AGENTX_WORKLOAD = {"kind": "agentx", "conc": 8}


def _launch_file(tmp_path: Path, document: object) -> str:
    path = tmp_path / "launch.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return str(path)


def test_a_launch_file_is_served_with_the_recipe_s_launch_added_to_it(tmp_path: Path) -> None:
    launch = _launch_file(tmp_path, RESOLVED)
    spec = _spec(tmp_path, framework="sglang", server_args="--max-running-requests 64", tp=1, client="", launch=launch)

    config = arbor_config(spec, tmp_path / "checkout", BRANCH_RUN)

    flags = f"{RESOLVED['server_flags']} --max-running-requests 64 --tp-size 1"
    envs = {
        arbor_adapter.ACCURACY_FLOOR_ENV: "0.5",
        "SGLANG_SIMULATE_ACC_LEN": "3",
        "VLLM_ROCM_USE_AITER": "1",
        TABLE_ENV: os.pathsep.join(START_TABLE_PARTS),
    }
    assert (config["server_flags"], config["server_env"]) == (flags, envs)
    assert config["model_name"] == "Qwen/Qwen3.8-Flash-Next"
    assert "bench_command" not in config["component"]


def test_a_launch_file_flag_the_recipe_removes_is_not_served(tmp_path: Path) -> None:
    launch = _launch_file(tmp_path, RESOLVED)
    spec = _spec(tmp_path, framework="sglang", server_args="", tp=1, client="", launch=launch)
    spec = replace(spec, remove_args=("--chunked-prefill-size",))

    config = arbor_config(spec, tmp_path / "checkout", BRANCH_RUN)

    assert config["server_flags"] == "--mem-fraction-static 0.8 --tp-size 1"


def test_arbor_is_held_to_mb_s_accuracy_floor_unless_the_launch_or_the_recipe_sets_its_own(tmp_path: Path) -> None:
    # Without a floor the serving pack books every iteration whose accuracy it must judge as invalid; MB's eval and the
    # pack's score one model points apart, so the floor is MB's absolute one, not its baseline less its tolerance.
    floor, spec = arbor_adapter.ACCURACY_FLOOR_ENV, _spec(tmp_path)
    given = replace(spec, launch=_launch_file(tmp_path, {**RESOLVED, "server_env": {floor: "0.85"}}))
    recipe = replace(spec, envs={**spec.envs, floor: "0.8"})

    configs = [arbor_config(each, tmp_path / "checkout", BRANCH_RUN) for each in (spec, given, recipe)]

    assert [config["server_env"][floor] for config in configs] == ["0.5", "0.85", "0.8"]


def test_arbor_is_given_mb_s_rules_as_directives_the_dossier_copies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The benchmark's rules are considered in validation, and are part of the dossier.
    monkeypatch.delenv("HYPERLOOM_PERF_NOISE_PCT", raising=False)
    spec = _spec(tmp_path)
    agentx = replace(spec, workload={"kind": "agentx", "conc": 8}, metric=GRADED_INTVTY_P50)

    rules = arbor_config(spec, tmp_path / "checkout", BRANCH_RUN)["directives"]
    agentx_rules = arbor_config(agentx, tmp_path / "checkout", BRANCH_RUN)["directives"]

    assert all(rule.startswith(arbor_adapter.HOST_RULE) for rule in (*rules, *agentx_rules))
    fixed, kept, launch, accuracy = rules
    assert launch == agentx_rules[2]
    assert "a flag is '-' or '--', a letter or digit, then letters, digits, '_', '.' and '-'" in launch
    assert unlaunchable_flags(["--some-config.its.list+=one"]), "MB's own check refuses a flag that appends"
    assert not unlaunchable_flags(["--some-config", '{"its": {"list": ["one"]}}']), "and takes its JSON value"
    assert "A value that begins with '-' is a number with a digit next (-1, -0.5, never -.5)" in launch
    for word in (["--some-option", "-.5"], ["--some-option=-.5"]):
        assert unlaunchable_flags(word), "a value that begins with '-' and no digit reads as a flag, after '=' too"
    assert not unlaunchable_flags(["--some-option", "-1"]) and not unlaunchable_flags(["--some-option=-0.5"])
    assert "inferencex at concurrency 8, isl 1024, osl 1024" in fixed
    owned = fixed.split("A change never sets ")[1].split(": MB owns them")[0].split(", ")
    assert measurement_envs(owned) == owned and {"ISL", "CONC", "DATASET_PATH"} <= set(owned)
    harness = "the server's prefix cache off, or back on where the launch turns it off"
    switch = "(--no-enable-prefix-caching, --enable-prefix-caching)"
    refused = "MB refuses a keep that changes it when it imports the keep"
    assert all(f"{harness} {switch}" in rule and refused in rule for rule in (fixed, agentx_rules[0]))
    off, on = arbor_adapter.HARNESS_FLAGS
    assert harness_flag_change_reason("", off), "MB's own check refuses the cache turned off"
    assert harness_flag_change_reason(off, f"{off} {on}"), "and turned back on over a launch that turns it off"
    assert "output_throughput" in kept and "a second measurement confirms" in kept
    agentx_kept = agentx_rules[1]
    assert "in one measurement, which is final unless a guard" in agentx_kept and "second" not in agentx_kept
    assert "bar of +2%" in agentx_kept and "output" not in agentx_kept
    assert "e2e_norm_intvty_p90 and total_token_throughput and decode_speed_p50 within 5% of the parent" in agentx_kept
    assert "decode_speed_p50 (1000 / the median TPOT in ms) also within 5% of the root's" in agentx_kept
    assert "at least 0.5" in accuracy and "at most 0.05" in accuracy
    assert "the root it measures itself" in accuracy
    assert len(agentx_rules) == 4 and "error rate stays at or under 10%" in agentx_rules[3]
    assert not [rule for rule in agentx_rules if "agentx." in rule or "run_status" in rule], "bench_read holds both"
    total = host_rules(replace(agentx, metric=TOTAL_TOKEN_THROUGHPUT))
    assert "e2e_norm_intvty_p90 and e2e_norm_intvty_p50 within 5% of the parent, and" in total[1]
    assert "output" not in total[1] and "the root's" not in total[1], "only the P50 objective guards the decode speed"
    assert not [rule for rule in total if "agentx." in rule]
    unmeasured = host_rules(replace(agentx, client=""))
    assert len(unmeasured) == 4 and "error rate stays at or under 10%" in unmeasured[-1]


#: MB's AgentX round as the gate stages it, enough of it for the adapter.
AGENTX_CLIENT = "python -m inference_suite run --config /s/mb-bench.yaml --run-dir /s/mb-bench"


@pytest.mark.parametrize("metric", [GRADED_INTVTY_P50, TOTAL_TOKEN_THROUGHPUT])
def test_an_agentx_arbor_given_mb_s_round_has_its_harness_read_the_round_s_report_by_path(
    tmp_path: Path, metric: str
) -> None:
    spec = _spec(tmp_path, workload=AGENTX_WORKLOAD, metric=metric, client=AGENTX_CLIENT)

    config = arbor_config(spec, tmp_path / "checkout", BRANCH_RUN)

    read = config["component"]["bench_read"]
    guarded = {TPOT_P50: "agentx.latency_seconds.tpot_p50"} if metric == GRADED_INTVTY_P50 else {}
    assert read == {
        "file": "report.json",
        "keys": {
            "e2e_norm_intvty_p50": "agentx.e2e_norm_intvty.p50",
            "total_token_throughput": "agentx.throughput.total_tokens_per_second",
            "e2e_norm_intvty_p90": "agentx.e2e_norm_intvty.p90",
            "output_throughput": "agentx.throughput.output_tokens_per_second",
            **guarded,
        },
        "require": {"run_status": "completed", "agentx.stopped_by_threshold": False, "agentx.fast_mode": False},
    }
    asked = config[OBJECTIVE_KEY]
    assert {asked["metric"], *(guard["metric"] for guard in asked["guards"])} <= set(read["keys"])
    assert engine_config_errors(config) == []


#: What :func:`_agentx_report`'s round reads for each metric Arbor's harness is given a path to, by Arbor's key.
REPORTED = {
    "e2e_norm_intvty_p50": 30.0,
    "e2e_norm_intvty_p90": 20.0,
    "total_token_throughput": 9000.0,
    "output_throughput": 100.0,
    TPOT_P50: 0.5,
}


def _agentx_report(status: RunStatus, stopped_by_threshold: bool = False) -> dict[str, object]:
    """A round's report.json, its AgentX section as the round writes it, with the numbers a stopped round keeps."""

    agentx = AgentxResult(
        counts={**dict.fromkeys(AGENTX_COUNT_KEYS, 10), "dropped_total": 0},
        throughput={**dict.fromkeys(AGENTX_THROUGHPUT_KEYS, 100.0), "total_tokens_per_second": 9000.0},
        latency_seconds=dict.fromkeys(AGENTX_LATENCY_KEYS, 0.5),
        e2e_norm_intvty={"p50": 30.0, "p90": 20.0},
        stopped_by_threshold=stopped_by_threshold,
        fast_mode=False,
        dataset_cache_hit=None,
    )
    return {"run_status": status.value, "agentx": agentx.to_document()}


def _read_report(read: Mapping[str, object], metric: str, report: Mapping[str, object], out: Path) -> dict:
    """What the real Arbor's bench_read block (arbor/policy/claude_loop.py) books for one replay's ``report``."""

    out.mkdir(parents=True)
    (out / "report.json").write_text(json.dumps(report))
    dest = out / "bench.json"
    script = (
        "import json, sys; from arbor.policy import claude_loop; a = json.load(sys.stdin);"
        " print(claude_loop._read_block(a['out'], a['dest'], a['read'], [a['metric']]))"
    )
    block = engine_python(script, given={"out": str(out), "dest": str(dest), "read": read, "metric": metric})
    subprocess.run(["bash", "-c", block], cwd=out, check=True, capture_output=True)
    return json.loads(dest.read_text())


@pytest.mark.parametrize("metric", [GRADED_INTVTY_P50, TOTAL_TOKEN_THROUGHPUT])
def test_arbor_s_harness_books_a_completed_round_and_not_one_mb_s_gate_refuses(tmp_path: Path, metric: str) -> None:
    config = arbor_config(
        _spec(tmp_path, workload=AGENTX_WORKLOAD, metric=metric, client=AGENTX_CLIENT), tmp_path / "c", BRANCH_RUN
    )
    read = config["component"]["bench_read"]

    completed = _read_report(read, metric, _agentx_report(RunStatus.COMPLETED), tmp_path / "completed")
    partial = _read_report(read, metric, _agentx_report(RunStatus.PARTIAL), tmp_path / "partial")
    stopped = _read_report(read, metric, _agentx_report(RunStatus.COMPLETED, True), tmp_path / "stopped")

    assert completed == {"status": "ok", "source": "bench_command", **{key: REPORTED[key] for key in read["keys"]}}
    assert partial == {"status": "failed", "error": 'bench_read: run_status is "partial", not "completed"'}
    assert stopped["status"] == "failed" and "agentx.stopped_by_threshold is true, not false" in stopped["error"]


def test_only_an_agentx_arbor_measured_by_mb_s_round_has_its_report_read_by_path(tmp_path: Path) -> None:
    inferencex = _spec(tmp_path, client=AGENTX_CLIENT)
    agentx = replace(inferencex, workload=AGENTX_WORKLOAD, metric=GRADED_INTVTY_P50)
    specs = [inferencex, replace(agentx, client="")]

    components = [arbor_config(spec, tmp_path / "checkout", BRANCH_RUN)["component"] for spec in specs]

    assert [("bench_command" in each, "bench_read" in each) for each in components] == [
        (True, False),
        (False, False),
    ]


def test_arbor_is_told_its_source_changes_cannot_be_kept_when_the_spec_says_why(tmp_path: Path) -> None:
    spec = _spec(tmp_path)
    unkept = replace(spec, source_unkept="vllm is installed from a wheel")

    rules = arbor_config(unkept, tmp_path / "checkout", BRANCH_RUN)["directives"]

    assert rules[:-1] == host_rules(spec)
    assert rules[-1].startswith(arbor_adapter.HOST_RULE)
    assert "vllm is installed from a wheel" in rules[-1] and "launch flags" in rules[-1]


def test_arbor_s_accuracy_tolerance_is_the_drop_mb_s_rule_allows(tmp_path: Path) -> None:
    # Arbor measures the root's full GSM8K itself and holds a numerics change to it less this tolerance, on its own
    # eval's scale: MB's rule allows ACCURACY_THRESHOLD under the root, so Arbor allows the same.
    config = arbor_config(_spec(tmp_path), tmp_path / "checkout", BRANCH_RUN)

    assert config["policy"] == {"accuracy_tolerance": 0.05}


def test_an_agentx_branch_served_no_launch_is_refused_before_arbor_starts(tmp_path: Path) -> None:
    checkout = _write(tmp_path / "checkout", {**CHECKOUT_FILES, OBJECTIVE_MODULE: OBJECTIVE_STRUCTURED})
    spec = _spec(tmp_path, framework="sglang", server_args="", workload=AGENTX_WORKLOAD, metric=GRADED_INTVTY_P50)

    with pytest.raises(AgentRefused, match="served no launch to add it to"):
        arbor_manifest(spec, AgentCheckout("arbor", "abc123", checkout), BRANCH_RUN)


@pytest.fixture
def agentx_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FrozenBase:
    """An AgentX session's frozen base, its resolution from the recipe sources standing in as :func:`base_record`."""

    monkeypatch.setattr(session_base, "resolve_server_base", lambda _: base_record())
    workload = Workload(MODEL_ID, "vllm", 2, 8, "fp8", "mi355x", None)
    return freeze_session_base(tmp_path / "toolbox", workload, "")


def test_an_agentx_arbor_given_no_launch_is_served_the_session_s_frozen_base_and_its_start_check_passes(
    tmp_path: Path, agentx_session: FrozenBase
) -> None:
    checkout = _write(tmp_path / "checkout", {**CHECKOUT_FILES, OBJECTIVE_MODULE: OBJECTIVE_STRUCTURED})
    served = served_launch(agentx_session, "")
    spec = replace(
        _spec(tmp_path, launch=served, workload=AGENTX_WORKLOAD, metric=GRADED_INTVTY_P50), server_args="", envs={}
    )

    arbor_manifest(spec, AgentCheckout("arbor", "abc123", checkout), BRANCH_RUN)
    config = arbor_config(spec, checkout, BRANCH_RUN)

    base = server_base(agentx_session.launch)
    assert _shell_argv(config["server_flags"]) == list(server_argv(agentx_session.launch))
    assert config["server_env"] == {arbor_adapter.ACCURACY_FLOOR_ENV: "0.5", **base.env}
    assert config["component"]["base_launch"] == {
        "path": str(agentx_session.path),
        "digest": agentx_session.launch.digest(),
    }
    assert _arbor_start_check(config) == []


def _credential_spec(tmp_path: Path, frozen: FrozenBase) -> AgentSpec:
    served = served_launch(frozen, "")
    return replace(
        _spec(tmp_path, launch=served, workload=AGENTX_WORKLOAD, metric=GRADED_INTVTY_P50), server_args="", envs={}
    )


def test_a_frozen_base_s_credential_is_served_to_arbor_from_the_host_and_its_start_check_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frozen = frozen_credential_base(tmp_path, monkeypatch)
    monkeypatch.setenv("HF_TOKEN", TOKEN)

    spec = _credential_spec(tmp_path, frozen)
    config = arbor_config(spec, tmp_path / "checkout", BRANCH_RUN)

    lent = frozen.launch.env["HF_TOKEN"]
    assert isinstance(lent, Redacted)
    assert config["server_env"]["HF_TOKEN"] == {"sha256": lent.sha256}  # its digest: the config is a file
    assert TOKEN not in json.dumps(config)
    assert config["component"]["base_launch"]["path"] == str(frozen.path)
    assert _arbor_start_check(config) == []
    # A recipe that sets the lent name does not put a value in the digest's place.
    recipe = replace(spec, envs={"HF_TOKEN": "hf_from_a_recipe", "SGLANG_A": "1"})
    served = arbor_config(recipe, tmp_path / "checkout", BRANCH_RUN)["server_env"]
    assert (served["HF_TOKEN"], served["SGLANG_A"]) == ({"sha256": lent.sha256}, "1")


def test_a_lent_credential_is_given_only_to_an_arbor_that_takes_it_by_its_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frozen = frozen_credential_base(tmp_path, monkeypatch)
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    monkeypatch.setattr(arbor_adapter, "locate_installed_package", _located(tmp_path / "none"))
    spec = _credential_spec(tmp_path, frozen)
    takes = _write(tmp_path / "takes", {**CHECKOUT_FILES, OBJECTIVE_MODULE: OBJECTIVE_STRUCTURED})
    older = _write(tmp_path / "older", {**CHECKOUT_FILES, OBJECTIVE_MODULE: OBJECTIVE_STRUCTURED})
    (older / SECRET_ENV_MODULE).unlink()

    manifest = arbor_manifest(spec, AgentCheckout("arbor", "abc123", takes), BRANCH_RUN)
    with pytest.raises(AgentRefused) as refused:
        arbor_manifest(spec, AgentCheckout("arbor", "abc123", older), BRANCH_RUN)

    assert manifest.config["server_env"]["HF_TOKEN"] == {"sha256": frozen.launch.env["HF_TOKEN"].sha256}
    assert TOKEN not in json.dumps(manifest.to_document())
    assert ADAPTER.lends_by_digest
    [reason] = refused.value.reasons
    assert reason.startswith("the launch lends HF_TOKEN, which MB gives Arbor by its digest and never by its value")
    assert TOKEN not in reason


def test_a_frozen_base_s_credential_the_host_does_not_hold_is_refused_before_arbor_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frozen = frozen_credential_base(tmp_path, monkeypatch)
    monkeypatch.delenv("HF_TOKEN", raising=False)

    with pytest.raises(AgentRefused, match="HF_TOKEN is redacted in the base and the host holds no value of it"):
        arbor_config(_credential_spec(tmp_path, frozen), tmp_path / "checkout", BRANCH_RUN)


def test_an_agentx_arbor_given_a_launch_file_is_served_it_over_the_frozen_base(
    tmp_path: Path, agentx_session: FrozenBase
) -> None:
    checkout = _write(tmp_path / "checkout", {**CHECKOUT_FILES, OBJECTIVE_MODULE: OBJECTIVE_STRUCTURED})
    served = served_launch(agentx_session, _launch_file(tmp_path, RESOLVED))
    spec = _spec(
        tmp_path, framework="sglang", server_args="", launch=served, workload=AGENTX_WORKLOAD, metric=GRADED_INTVTY_P50
    )

    manifest = arbor_manifest(spec, AgentCheckout("arbor", "abc123", checkout), BRANCH_RUN)

    assert manifest.config["server_flags"] == f"{RESOLVED['server_flags']} --tp-size 2"
    assert "base_launch" not in manifest.config["component"]


def _arbor_start_check(config: Mapping[str, object]) -> list[str]:
    """What the real Arbor's own start check (arbor/base_launch.py) refuses ``config`` for."""

    script = (
        "import json, sys; from arbor import base_launch; print(json.dumps(base_launch.check(json.load(sys.stdin))[1]))"
    )
    return json.loads(engine_python(script, given=config))


def _shell_argv(flags: str) -> list[str]:
    """The words a POSIX shell passes a server launched with ``flags``, as Arbor launches one through bash."""

    script = f"{shlex.quote(sys.executable)} -c 'import json, sys; print(json.dumps(sys.argv[1:]))' {flags}"
    return json.loads(subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True).stdout)


def _arbor_split(flags: str) -> list[str]:
    """``flags`` as the real Arbor's ``split_flags`` (arbor/base_launch.py), the split its start check reads."""

    script = "import json, sys; from arbor import base_launch; print(json.dumps(base_launch.split_flags(sys.argv[1])))"
    return json.loads(engine_python(script, flags))


#: The record's server argv, its JSON value compact, as the server is to receive it.
RECORD_ARGV = [
    *("--tensor-parallel-size", "2", "--max-num-seqs", "128", "--chat-template", "a b"),
    *("--speculative-config", '{"method":"mtp","num_speculative_tokens":3}'),
]


@pytest.mark.parametrize(
    ("recipe", "argv"),
    [
        ("", []),
        ('--compilation-config {"level": 3}', ["--compilation-config", '{"level":3}']),
        ('--override-generation-config={"t":1}', ['--override-generation-config={"t":1}']),
        ('--served-model-name="m 1"', ["--served-model-name=m 1"]),
        ('--override-generation-config {"stop": ["a b"]}', ["--override-generation-config", '{"stop":["a b"]}']),
    ],
)
def test_a_flag_reaches_the_server_arbor_launches_through_a_shell_as_its_words(
    tmp_path: Path, recipe: str, argv: list[str]
) -> None:
    record = write_record(tmp_path / "record" / "base_launch.json")
    spec = replace(_spec(tmp_path, launch=str(record)), server_args=recipe, envs={})

    flags = arbor_config(spec, tmp_path / "checkout", BRANCH_RUN)["server_flags"]

    assert _shell_argv(flags) == [*RECORD_ARGV, *argv]
    assert _arbor_split(flags) == _shell_argv(flags)


def test_arbor_s_own_start_check_passes_a_branch_served_a_record_on_the_base(tmp_path: Path) -> None:
    # The record names no served model and no client: the gate's client gives both.
    record = write_record(tmp_path / "record" / "base_launch.json")
    spec = replace(_spec(tmp_path, launch=str(record)), server_args="", envs={})

    config = arbor_config(spec, tmp_path / "checkout", BRANCH_RUN)

    assert config["model_name"] == "Qwen/Qwen3-14B-FP8"
    assert config["component"]["bench_command"] == bench_command(spec.client)
    assert config["component"]["base_launch"]["path"] == str(record)
    assert _arbor_start_check(config) == []


@pytest.mark.parametrize(
    "layer",
    [
        {"server_args": "--enable-chunked-prefill"},
        {"server_args": "--max-num-seqs 256"},
        {"envs": {"VLLM_ROCM_USE_AITER": "0"}},
        {"remove_args": ("--max-num-seqs",)},
    ],
    ids=["new-flag", "changed-flag", "changed-env", "removed-flag"],
)
def test_a_branch_whose_root_recipe_adds_to_the_record_starts_without_the_base_check(
    tmp_path: Path, layer: dict[str, object]
) -> None:
    # A root a Recipe KB champion was replayed onto serves more than the base; Arbor's check compares the whole launch.
    record = write_record(tmp_path / "record" / "base_launch.json")
    spec = replace(_spec(tmp_path, launch=str(record)), **{"server_args": "", "envs": {}, **layer})

    config = arbor_config(spec, tmp_path / "checkout", BRANCH_RUN)

    assert "base_launch" not in config["component"]
    assert _arbor_start_check(config) == []


def test_a_golden_layer_s_token_mode_is_served_to_arbor_as_the_root_runs_it(tmp_path: Path) -> None:
    simulated = {
        "SGLANG_SIMULATE_ACC_LEN": "3.48",
        "SGLANG_SIMULATE_ACC_METHOD": "match-expected",
        "SGLANG_SIMULATE_ACC_TOKEN_MODE": "real-draft-token",
    }
    base = base_record()
    base = base_record(golden_al=replace(base.golden_al, env=simulated))
    record = write_record(tmp_path / "record" / "base_launch.json", base)
    spec = replace(_spec(tmp_path, launch=str(record)), server_args="", envs={})

    config = arbor_config(spec, tmp_path / "checkout", BRANCH_RUN)

    assert read_launch(record).server_env == {**base.env, **simulated}
    assert _arbor_start_check(config) == []


@pytest.mark.parametrize(
    ("plan", "said"),
    [("shares/share-1.json", "not an absolute path"), ("/nonexistent/share-1.json", "cannot be read")],
)
def test_a_plan_arbor_could_not_read_is_refused(tmp_path: Path, plan: str, said: str) -> None:
    config = arbor_config(_spec(tmp_path, plan=plan), tmp_path / "checkout", BRANCH_RUN)

    assert any(said in reason for reason in refusals(config))


def test_the_dossier_pass_stops_at_the_map_in_a_session_of_its_own_and_takes_no_plan(tmp_path: Path) -> None:
    spec = _spec(tmp_path, plan="/shares/share-1.json")
    checkout = _write(tmp_path / "checkout", CHECKOUT_FILES)

    manifest = arbor_manifest(spec, AgentCheckout("arbor", "abc123", checkout), DOSSIER_PASS)

    component = manifest.config["component"]
    assert component["stop_at"] == "map" and "plan" not in component and "profile" not in component
    assert (checkout / DOSSIER_PASS.session_dir).is_dir()
    assert manifest.config_file == DOSSIER_PASS.config_file and manifest.snapshots is not None
    assert manifest.snapshots.session == DOSSIER_PASS.session_dir != SESSION_DIR


def test_what_arbor_refuses_at_its_start_is_refused_before_it_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = _spec(tmp_path, deadline=0.0, root="f" * 40)
    config = arbor_config(spec, tmp_path / "empty-checkout", BRANCH_RUN)
    config = {**config, "docker_container": "arbor-c", "component": {**config["component"], "x": 1}}

    monkeypatch.setenv("ARBOR_ROLL", "1")
    reasons = refusals(config)

    expected = [
        "the component block has keys Arbor does not: x",
        "no deadline: component.deadline is 0",
        "docker_container is 'arbor-c', not @host",
        "ARBOR_ROLL=1 is set",
        "bench_script",
        "correctness_script",
        "the pack 'serving' has no pack.yaml",
        f"component.root {'f' * 40} is not a commit of the workspace {spec.workspace}",
    ]
    assert len(reasons) == len(expected) and all(said in reason for said, reason in zip(expected, reasons))


#: An Arbor older than its first release, v0.9.0: no review gate.
UNGATED_COMPONENT = (
    'BLOCK_KEYS = ("host", "deadline", "seconds", "notes", "bench_command", "outbox", "phase_minutes",\n'
    '              "root", "plan", "stop_at", "profile")\n'
)


@pytest.mark.parametrize(
    ("component", "review", "block", "top"),
    [
        (GATED_COMPONENT, "host", "host", None),
        (GATED_COMPONENT, "off", None, False),
        (GATED_COMPONENT, "", None, None),
        (UNGATED_COMPONENT, "host", None, None),
        (UNGATED_COMPONENT, "off", None, None),
        ("# no component mode here\n", "host", None, None),
    ],
)
def test_the_review_gate_is_handed_over_only_to_an_arbor_that_has_one(
    tmp_path: Path, component: str, review: str, block: str | None, top: bool | None
) -> None:
    checkout = _write(tmp_path / "checkout", {**CHECKOUT_FILES, "arbor/component.py": component})

    config = arbor_config(_spec(tmp_path, review=review), checkout, BRANCH_RUN)

    assert arbor_adapter.has_review_gate(checkout) == ("review" in component)
    assert config["component"].get("review") == block and config.get("review_gate") == top
    assert not [reason for reason in refusals(config) if "component" in reason and "review" in reason]


def test_a_review_by_anyone_but_the_host_is_refused(tmp_path: Path) -> None:
    config = arbor_config(_spec(tmp_path), tmp_path / "checkout", BRANCH_RUN)
    config = {**config, "component": {**config["component"], "review": "operator"}}

    assert "component.review is 'operator', not 'host'" in refusals(config)


async def test_an_arbor_checkout_is_made_ready_by_the_adapter_without_the_onboarding_model(tmp_path: Path) -> None:
    repo, process = _arbor_repo(tmp_path), Process(None)
    sandbox, onboard = Sandbox([process]), Onboarder([])

    ready = await make_ready(str(repo), _spec(tmp_path), tmp_path / "agent", _setup(sandbox, onboard))

    assert onboard.prompts == [] and ready.process is process
    config = json.loads((ready.source_dir / CONFIG_FILE).read_text())
    assert config == dict(ready.manifest.config) and config["component"]["host"] == "hyperloom-mb"
    assert "profile" not in config["component"], "the session's root has no profile"
    assert [command for command, _cwd, _env in sandbox.ran] == [*INSTALL, LAUNCH]
    assert all(cwd == ready.source_dir for _command, cwd, _env in sandbox.ran)


async def test_an_arbor_given_why_no_source_change_can_be_kept_is_told_so_and_made_ready_as_told(
    tmp_path: Path,
) -> None:
    spec = replace(_spec(tmp_path), source_unkept="the image's vllm names no upstream commit")

    ready = await make_ready(
        str(_arbor_repo(tmp_path)), spec, tmp_path / "agent", _setup(Sandbox([Process(None)]), None)
    )

    directives = json.loads((ready.source_dir / CONFIG_FILE).read_text())["directives"]
    assert any(spec.source_unkept in rule for rule in directives)
    assert ready.source_unkept == spec.source_unkept


async def test_a_config_the_adapter_refuses_fails_the_preflight_in_one_attempt_with_every_reason(
    tmp_path: Path,
) -> None:
    sandbox, onboard, waits = Sandbox([]), Onboarder([]), []
    spec = _spec(tmp_path, deadline=0.0, root="f" * 40)

    with pytest.raises(PreflightFailed) as failed:
        await make_ready(str(_arbor_repo(tmp_path)), spec, tmp_path / "agent", _setup(sandbox, onboard, waits))

    [line] = failed.value.reasons
    assert line.startswith("attempt 1: Arbor would refuse the config written for it: no deadline")
    assert f"component.root {'f' * 40} is not a commit of the workspace" in line
    assert sandbox.ran == [] and onboard.prompts == [] and waits == []
    assert failed.value.in_sandbox is False, "nothing ran in the sandbox: it says nothing of where the branch is"


async def test_a_client_arbor_could_not_fill_fails_the_preflight_in_one_attempt(tmp_path: Path) -> None:
    sandbox, waits = Sandbox([]), []
    spec = _spec(tmp_path, client="python3 bench.py --base-url http://0.0.0.0:31110")

    with pytest.raises(PreflightFailed, match="names no --result-dir") as failed:
        await make_ready(str(_arbor_repo(tmp_path)), spec, tmp_path / "agent", _setup(sandbox, Onboarder([]), waits))

    assert len(failed.value.reasons) == 1 and sandbox.ran == [] and waits == []


class _RefusingSandbox(Sandbox):
    """Starts Arbor as one that refuses its config: its session's refusal file says why."""

    async def start(self, command: str, cwd: Path, env: Mapping[str, str]) -> Process:
        refused = {"reasons": REASONS, "ts": "2026-10-29T00:00:00Z"}
        (cwd / SESSION_DIR / REFUSED_FILE).write_text(json.dumps(refused), encoding="utf-8")
        return await super().start(command, cwd, env)


async def test_arbor_refusing_its_config_as_it_starts_fails_the_preflight_with_its_reasons_in_one_attempt(
    tmp_path: Path,
) -> None:
    process = Process(2, "[arbor] refusing to start: component.plan[0]: m-attn: no title\n")
    sandbox, waits = _RefusingSandbox([process]), []

    with pytest.raises(PreflightFailed) as failed:
        await make_ready(str(_arbor_repo(tmp_path)), _spec(tmp_path), tmp_path / "agent", _setup(sandbox, None, waits))

    assert failed.value.reasons == (f"attempt 1: `{LAUNCH}` refused its config: {'; '.join(REASONS)}",)
    assert process.killed and waits == []
    assert failed.value.in_sandbox is False, "a refused config is the config's, wherever it was launched"


def test_a_refusal_file_s_reasons_are_read_in_order_and_none_is_empty(tmp_path: Path) -> None:
    path = tmp_path / REFUSED_FILE
    assert refused_reasons(path) == ""
    path.write_text(json.dumps({"reasons": REASONS, "ts": "2026-10-29T00:00:00Z"}))
    assert refused_reasons(path) == "; ".join(REASONS)
    path.write_text("{")
    assert refused_reasons(path) == ""


@pytest.mark.parametrize(("exit_file", "ended"), [(None, False), ("done", False), ("mapped", True)])
def test_a_dossier_pass_ended_mapped_only_when_its_exit_file_says_so(
    tmp_path: Path, exit_file: str | None, ended: bool
) -> None:
    if exit_file is not None:
        (tmp_path / "component_exit.json").write_text(json.dumps({"reason": exit_file, "detail": "m-attn, m-moe"}))

    assert mapped(tmp_path) is ended


@pytest.mark.parametrize(
    ("content", "said"),
    [
        (None, "it wrote no exit reason"),
        ("{", "its exit reason cannot be read: "),
        (json.dumps({"reason": ""}), "its exit file names no reason: {'reason': ''}"),
        (json.dumps({"reason": "deadline"}), "deadline"),
    ],
)
def test_arbor_s_exit_reason_is_its_exit_file_s_or_what_is_wrong_with_the_file(
    tmp_path: Path, content: str | None, said: str
) -> None:
    path = tmp_path / "component_exit.json"
    if content is not None:
        path.write_text(content)

    assert exit_reason(path).startswith(said)


async def test_a_map_is_split_into_one_plan_per_share_by_arbor_s_command_line(tmp_path: Path) -> None:
    checkout = _write(tmp_path / "checkout", CHECKOUT_FILES)
    map_file = _write(tmp_path / "pass", {"directions.json": json.dumps(MAP)}) / "directions.json"

    shares = await split_directions(checkout, map_file, 2, tmp_path / "shares")

    assert shares == (tmp_path / "shares" / "share-1.json", tmp_path / "shares" / "share-2.json")
    dealt = [[entry["id"] for entry in json.loads(share.read_text())["directions"]] for share in shares]
    assert dealt == [["m-attn", "m-allreduce"], ["m-moe"]]
    with pytest.raises(SplitFailed, match="3 independent groups for 4 shares"):
        await split_directions(checkout, map_file, 4, tmp_path / "four")


async def test_arbor_s_directions_command_reads_no_settings_file_of_the_user_running_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arbor reads its settings file on import (``arbor/__init__.py``); this one refuses any but the empty one.
    reads = (
        'import os, sys\nif os.environ.get("ARBOR_SETTINGS") != "/dev/null":\n    sys.exit("read a settings file")\n'
    )
    checkout = _write(tmp_path / "checkout", {**CHECKOUT_FILES, "arbor/__init__.py": reads})
    map_file = _write(tmp_path / "pass", {"directions.json": json.dumps(MAP)}) / "directions.json"
    monkeypatch.setenv("ARBOR_SETTINGS", str(tmp_path / "user.env"))

    shares = await split_directions(checkout, map_file, 2, tmp_path / "shares")

    assert len(shares) == 2


#: A directions command that says which process it is and then does not end.
_STANDS = (
    'import os, pathlib, sys, time\npathlib.Path(sys.argv[-1] + ".pid").write_text(str(os.getpid()))\ntime.sleep(600)\n'
)


def _ended(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


async def _started(marker: Path) -> int:
    for _ in range(200):
        if marker.is_file() and marker.read_text():
            return int(marker.read_text())
        await asyncio.sleep(0.05)
    raise AssertionError("the directions command did not start")


async def test_a_directions_command_that_does_not_end_is_ended_at_its_limit_and_the_split_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkout = _write(tmp_path / "checkout", {**CHECKOUT_FILES, "arbor/directions.py": _STANDS})
    map_file = _write(tmp_path / "pass", {"directions.json": json.dumps(MAP)}) / "directions.json"
    monkeypatch.setattr(arbor_adapter, "DIRECTIONS_SECONDS", 5.0)

    with pytest.raises(SplitFailed, match="had not ended after 5 s"):
        await split_directions(checkout, map_file, 2, tmp_path / "shares")

    assert _ended(await _started(tmp_path / "shares.pid")), "the command was ended, not left behind"


async def test_a_split_that_is_cancelled_leaves_no_directions_command_behind(tmp_path: Path) -> None:
    checkout = _write(tmp_path / "checkout", {**CHECKOUT_FILES, "arbor/directions.py": _STANDS})
    map_file = _write(tmp_path / "pass", {"directions.json": json.dumps(MAP)}) / "directions.json"
    split = asyncio.ensure_future(split_directions(checkout, map_file, 2, tmp_path / "shares"))
    pid = await _started(tmp_path / "shares.pid")

    split.cancel()
    with pytest.raises(asyncio.CancelledError):
        await split

    assert _ended(pid)


async def test_a_map_is_split_by_a_real_arbor_into_shares_each_a_plan_it_accepts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arbor's split runs offline, on the standard library alone.
    checkout = real_engine()
    monkeypatch.setenv(NO_BYTECODE_ENV, "1")
    assert arbor_adapter.ADAPTER.recognises(checkout)
    map_file = _write(tmp_path / "pass", {"directions.json": json.dumps(MAP)}) / "directions.json"

    shares = await split_directions(checkout, map_file, 2, tmp_path / "shares")

    dealt = [{entry["id"] for entry in json.loads(share.read_text())["directions"]} for share in shares]
    assert set().union(*dealt) == {"m-attn", "m-moe", "m-allreduce"} and not dealt[0] & dealt[1]
    with pytest.raises(SplitFailed, match="exited 1"):
        await split_directions(checkout, map_file, 4, tmp_path / "four")


def test_a_map_arbor_set_and_did_not_start_is_written_beside_its_map_file_as_a_map_of_its_own(tmp_path: Path) -> None:
    session = tmp_path / "session"
    session.mkdir()
    assert set_map(session) is None, "no map file"

    started = {"directions": MAP["directions"], "pending": None}
    (session / MAP_FILE).write_text(json.dumps(started))
    assert set_map(session) is None, "the map has started: the map file is the map"

    (session / MAP_FILE).write_text(json.dumps({"directions": [], "pending": {"directions": [], "iteration": 1}}))
    assert set_map(session) is None, "a set map of no direction is no map"

    waiting = {"directions": MAP["directions"], "source": "agent", "iteration": 1, "from": "bootstrap"}
    (session / MAP_FILE).write_text(json.dumps({"directions": [], "phase": "bootstrap", "pending": waiting}))
    written = set_map(session)

    assert written == session / SET_MAP_FILE
    assert json.loads(written.read_text()) == {"directions": MAP["directions"]}
    assert ADAPTER.set_map is set_map


async def test_a_map_arbor_set_and_did_not_start_is_split_by_a_real_arbor_as_the_started_one_would_be(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkout = real_engine()
    monkeypatch.setenv(NO_BYTECODE_ENV, "1")
    session = tmp_path / "pass"
    session.mkdir()
    waiting = {"directions": MAP["directions"], "source": "agent", "iteration": 1, "from": "bootstrap"}
    (session / MAP_FILE).write_text(json.dumps({"directions": [], "phase": "bootstrap", "pending": waiting}))
    with pytest.raises(SplitFailed, match="exited 1"):
        await split_directions(checkout, session / MAP_FILE, 2, tmp_path / "none")  # its map file alone holds no map

    written = set_map(session)
    assert written is not None
    shares = await split_directions(checkout, written, 2, tmp_path / "shares")

    dealt = [{entry["id"] for entry in json.loads(share.read_text())["directions"]} for share in shares]
    assert set().union(*dealt) == {"m-attn", "m-moe", "m-allreduce"} and not dealt[0] & dealt[1]


async def test_a_real_arbor_generates_from_the_root_s_profile_a_map_it_splits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkout = real_engine()
    monkeypatch.setenv(NO_BYTECODE_ENV, "1")
    ops = {"mla_decode_fwd": 38.0, "fused_moe_kernel": 31.0, "rccl_all_reduce": 12.0, "rmsnorm": 0.5}
    profile = root_profile(OpShares("c0ffee", "prelude-1", "p1", ops), tmp_path / "root")
    small = root_profile(OpShares("c0ffee", "prelude-1", "p1", {"rmsnorm": 0.5}), tmp_path / "small")
    assert profile is not None and small is not None

    generated = await generate_directions(checkout, profile, tmp_path / "map.json")
    shares = await split_directions(checkout, generated, 2, tmp_path / "shares")

    ids = [entry["id"] for entry in json.loads(generated.read_text())["directions"]]
    assert ids == ["m-attn", "m-moe", "m-comm"]
    dealt = [{entry["id"] for entry in json.loads(share.read_text())["directions"]} for share in shares]
    assert set().union(*dealt) == set(ids) and not dealt[0] & dealt[1]
    with pytest.raises(SplitFailed, match="exited 1"):
        await generate_directions(checkout, small, tmp_path / "none.json")


def test_a_real_arbor_launches_sglang_at_the_workload_s_tp_and_ep(tmp_path: Path) -> None:
    spec = _spec(tmp_path, framework="sglang", server_args=GLM_ARGS, tp=4, ep=4)
    config = arbor_config(spec, real_engine(), BRANCH_RUN)
    serve = (
        "import json, sys; from arbor import frameworks; c = json.load(sys.stdin);"
        " print(frameworks.get(c).serve_cmd(c, c['server_flags']))"
    )

    words = shlex.split(engine_python(serve, given=config))

    assert words[:3] == ["python3", "-m", "sglang.launch_server"]
    assert (words[words.index("--tp-size") + 1], words[words.index("--ep-size") + 1]) == ("4", "4")


def test_a_workspace_its_agent_made_a_partial_clone_fetches_nothing_as_its_root_is_checked(tmp_path: Path) -> None:
    spec = _spec(tmp_path)
    workspace, ran, transport = Path(spec.workspace), tmp_path / "ran", tmp_path / "transport"
    transport.write_text(f"#!/bin/sh\necho ran >> {ran}\nexit 1\n")
    transport.chmod(0o755)
    with (workspace / ".git" / "config").open("a") as config:
        config.write(
            f"[core]\n\trepositoryformatversion = 1\n\tsshCommand = {transport}\n"
            '[extensions]\n\tpartialClone = promisor\n[remote "promisor"]\n\turl = ssh://example.invalid/r\n'
            "\tpromisor = true\n"
        )
    missing = "f" * 40

    assert arbor_adapter._has_commit(workspace, spec.root)
    assert not arbor_adapter._has_commit(workspace, missing)
    assert arbor_dossier.shipped(workspace) == frozenset()

    assert not ran.exists(), ran.read_text()
    subprocess.run(["git", "rev-parse", "--verify", "--quiet", f"{missing}^{{commit}}"], cwd=workspace, check=False)
    assert ran.exists(), "plain git fetches the missing object through the configured transport, so the plant is live"


def test_the_project_declares_the_adapter_under_the_entry_point_group_mb_reads() -> None:
    """What makes MB find the adapter once the project is installed."""
    tomllib = pytest.importorskip("tomllib")
    pyproject = checkout_of(Path(hyperloom.__file__).resolve().parent) / "pyproject.toml"

    declared = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["entry-points"][ENTRY_POINT_GROUP]
    module, _, attribute = declared["arbor"].partition(":")
    adapter = getattr(importlib.import_module(module), attribute)

    assert list(declared) == ["arbor"] and isinstance(adapter, ComponentAgent)
    assert adapter is arbor_adapter.ADAPTER and adapter.name == "Arbor"
