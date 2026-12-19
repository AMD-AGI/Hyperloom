# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Contract of the session command line: options, defaults, validation and exit codes.

``final-only`` is the emergency recovery of a session that ended before FINAL, one killed with its machine included:
it takes that session's directory and nothing else, refuses before building anything when the directory cannot
support FINAL -- one still running included -- and holds the directory against a
second recovery while it works.

``hosted run`` maps the campaign spec a host injected onto the options of ``run`` and builds the session's settings as
``run`` does, measuring on the grant's cards and ending a CLOSE grace before the grant does, or, when the spec says
``local``, on this container's cards with no grant, sandbox or source, on the image the measurement pins name; its
agents are isolated with the hosting layer's bubblewrap or not run at all; it tells the host in ``exit.json`` that the
run is over once CLOSE ran or when nothing a restart changes keeps a session from running, and leaves the host to start
a crashed run again, which then takes over the session the first start began: it resumes it up to its first deadline
while its baseline holds, else finishes it as ``final-only`` does.

``run --measurement hosted`` measures in the sandboxes of a grant handed to it in the environment, without a campaign
spec, a run id or a state directory, refuses a missing grant variable by name and what would run on this machine, and
stops before the grant ends as ``hosted run`` does.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import errno
import json
import logging
import os
import re
import shlex
import signal
import stat
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import NoReturn

import pytest

from hyperloom.common.benchmark_config import BENCHMARK_CONFIG_ENV
from hyperloom.common.engine_location import ENV_ENGINE_ROOT, agent_source
from hyperloom.common.workload_defaults import DEFAULT_CONC, DEFAULT_ISL, DEFAULT_OSL
from hyperloom.launch.resolve import SessionLaunch
from hyperloom.common.preflight import model_catalog
from hyperloom.tests.session_fixtures import MI355X_CARD
from hyperloom.common.isolation import bwrap as bwrap_module, agent_isolation
from hyperloom_common import gpu_card
from hyperloom_common.checkout import checkout_of
from hyperloom_common.gpu_card import SESSION_CARD_ENV
from hyperloom.common.isolation.bwrap import BwrapProbe
from hyperloom_common.kb_store import KBStoreClient
from hyperloom.recipe_kb.kb_store_local import LocalKBStore
from hyperloom_common.shared_storage import current_umask
from hyperloom.common import codex_session
from hyperloom.common.env_safety import RunAs
from hyperloom_common.llm import llm_config
from hyperloom_common.llm.llm_config import (
    AGENT_BACKEND_CLAUDE,
    AGENT_BACKEND_CODEX,
    AGENT_BACKEND_ENV,
    ANTHROPIC_CREDENTIAL_ENV_ORDER,
    DEFAULT_CLAUDE_MODEL,
    DEFAULT_CODEX_MODEL,
    DEFAULT_DEEPSEEK_HARNESS_MODEL,
)
from hyperloom.common.gpu_power_settings import GPU_POWER_SAMPLING_ENV, DeclaredPowerSettings, GpuPowerSettingsError
from hyperloom.common.owner_scope import local_owner_scope
from hyperloom.common.perf_metric import GRADED_INTVTY_P50, GRADED_OUTPUT, TOTAL_TOKEN_THROUGHPUT
from hyperloom.hosted import entry as hosted_entry
from hyperloom.hosted.campaign import CampaignSpec, parse_campaign
from hyperloom.hosted.host_info import take_host_info
from hyperloom.hosted.tests.test_campaign import MINIMAL
from hyperloom.common.outside_facts.rule_pack import rule_pack_identity
from hyperloom.contracts.recipe import Recipe
from hyperloom.measure import compile as compile_module
from hyperloom.measure import points, stack_identity
from hyperloom.measure.compile import PackageBase, UnsupportedComponentError
from hyperloom.common.outside_facts.component_layout import ComponentLayoutSpec
from hyperloom.measure.declared_hardware import DeclaredHardware
from hyperloom.measure.pins import ActiveImage, PinnedImage
from hyperloom.measure.points import PointError
from hyperloom.measure.long_context.staging import cache_root
from hyperloom.measure.runner import hardware as runner_hardware
from hyperloom.measure.runner.cache_build_lock import CacheBuildError
from hyperloom.measure.runner.hardware import check_settings
from hyperloom.measure.runner.tests.test_hardware import answering, node_amd_smi
from hyperloom.measure.stack_identity import StackIdentity
from hyperloom.launch.frozen_base import base_launch_path, frozen_base
from hyperloom.measure.tests._user_trees import operator_checkout
from hyperloom.measure.user_tree import USER_TREE_DIR, USER_TREE_ENV, load_snapshot
from hyperloom.cli import session as cli, options as cli_options, gpu_power_apply, run_defaults
from hyperloom.inspector import cli as inspector_cli
from hyperloom.blackboard import LocalBlackboard
from hyperloom.contracts.blackboard import INTEGRATION_BRANCH, Role, Writer
from hyperloom.contracts.blackboard.records import BaselineRecord
from hyperloom.contracts.toolbox import WorkloadKind
from hyperloom.blackboard.codec import decode, encode
from hyperloom.blackboard.knowledge.reference_leads import INFERENCEX_REFERENCE
from hyperloom.blackboard.rsi.archive import ARCHIVE_ENV, TreeArchive
from hyperloom.scheduling.budget import (
    CLOSE_GRACE_CAP_SECONDS,
    DEFAULT_MAX_HOURS,
    ExploreCap,
    FinalWork,
)
from hyperloom.scheduling import hosted_peers
from hyperloom.scheduling import hosted_run as hosted_run_module
from hyperloom.scheduling.hosted_run import (
    GRANT_MARGIN_SECONDS,
    GrantEnd,
    final_reserve_seconds,
    hosted_resume_deadline,
    take_over_earlier_session,
)
from hyperloom.session.clock import Clock
from hyperloom.scheduling.decisions import Decision, DecisionKind, DecisionLog
from hyperloom.scheduling.final import NO_OPTIMIZATION, write_skipped
from hyperloom.scheduling.prelude import BASELINE_ESTABLISHED
from hyperloom.scheduling import review
from hyperloom.session.layout import REVIEW_DIR, SessionLayout, create_session
from hyperloom.scheduling import lifecycle
from hyperloom.scheduling import resumption
from hyperloom.scheduling.resumption import (
    PersistedRun,
    ResumeDeadline,
    ResumeRefused,
    persisted_run,
)
from hyperloom.session.image import record_stack
from hyperloom.scheduling.session_types import SessionHost, SessionOutcome
from hyperloom.common.agentx_objective import AgentXObjective
from hyperloom.rulegate.power import PowerBudget
from hyperloom.rulegate.critic import CRITIC_MAX_TOKENS, CRITIC_TIMEOUT_SECONDS
from hyperloom.session.manifest import SessionManifest, code_version, read_manifest
from hyperloom.session import llm as llm_module, local_peers, peers as peers_module, specialist_reach
from hyperloom.rounds.suite.rounds import TOOL_CACHE_ENV
from hyperloom.session.launch_isolation import LaunchIsolation, launch_isolation
from hyperloom.common.benchmark_config import AGENTX_ENV
from hyperloom.session.peers import PeerFactory, PeersUnavailable
from hyperloom.session.processes import SCHEDULER_BRANCH, ProcessRecord
from hyperloom.session.reference import ReferenceSource
from hyperloom.session.tests.checkouts import knowledge_checkout
from hyperloom.session.settings import (
    AGENT_PORT,
    DOSSIER_MINUTES,
    SHARE_MINUTES,
    InferenceXShape,
    OperatorScript,
    PlaybookMode,
    RosterCaps,
    RunSettings,
    ScriptableShape,
    Workload,
)
from hyperloom.session.base import freeze_session_base
from hyperloom.session.environment import (
    hosted_runner_cache,
    require_writable_storage,
)
from hyperloom.scheduling.stops import COMPLETED_REASONS, SessionStopReason
from hyperloom.session.specialist_reach import ProbeResult
from hyperloom.tests.agent_rig import install_stand_in
from hyperloom.tests.base_records import MODEL_ID, base_record, write_record
from hyperloom.tests.staging_rig import verified_tool_cache
from hyperloom.toolbox.local_hosted import runner_cache_dir
from inference_suite.contracts import BaseLaunch, Topology
from inference_suite.recipe import sources

#: What the session's launcher sets to name the image the session runs on.
IMAGE_VARS = ("HYPERLOOM_ACTIVE_IMAGE_REF", "HYPERLOOM_ACTIVE_IMAGE_DIGEST")
IMAGE = ("registry.example/vllm:v1", "sha256:" + "2" * 64)
WORKLOAD_ARGS = [
    "--model", "/models/Llama-3-8B", "--framework", "vllm", "--tp", "2", "--isl", "1024", "--osl", "512",
    "--conc", "16", "--precision", "fp8", "--workload", "inferencex", "--gpu-type", "mi300x",
]  # fmt: skip
#: An ownership scope of a pod that is gone: another boot, so none of its pids is a process of this environment.
ANOTHER_POD = "0" * 32 + ":1:1"
#: The same workload as an AgentX trace replay: no sequence lengths.
AGENTX_ARGS = [
    "--model", "/models/Llama-3-8B", "--framework", "vllm", "--tp", "2", "--conc", "16", "--precision", "fp8",
    "--workload", "agentx", "--gpu-type", "mi300x",
]  # fmt: skip


#: The workload the base launch record of :func:`~hyperloom.tests.base_records.write_record` was resolved
#: for.
RECORD_ARGS = [
    "--model", MODEL_ID, "--framework", "vllm", "--tp", "2", "--conc", "8", "--precision", "fp8", "--workload", "agentx",
    "--gpu-type", "mi355x",
]  # fmt: skip


#: The workload as a scriptable xDiT run: its script fixes what it makes, one image at a time.
SCRIPTABLE_ARGS = [
    "--model", "/models/FLUX.2-dev", "--framework", "xdit", "--tp", "2", "--conc", "1", "--precision", "bf16",
    "--workload", "scriptable", "--gpu-type", "mi300x", "--xdit-model-name", "black-forest-labs/FLUX.2-dev",
]  # fmt: skip


#: The round library the scheduler must not load, but for the module that says why a round is stopped and the
#: server-log readers a specialist prompt takes its rule names from; none of them holds process state.
ROUND_LIBRARY = "hyperloom.rounds."
ROUND_STATELESS_MODULES = (
    "hyperloom.rounds.round_stops",
    "hyperloom.rounds.runtime_findings",
)
IMPORT_PROBE = (
    "import sys, hyperloom.cli.session, hyperloom.scheduling.lifecycle, "
    "hyperloom.scheduling.exports; "
    f"print([m for m in sys.modules if m.startswith({ROUND_LIBRARY!r}) and m not in {ROUND_STATELESS_MODULES!r}])"
)


def _settings(*extra: str, workload: list[str] = WORKLOAD_ARGS) -> RunSettings:
    return cli_options.settings_from(cli_options.build_parser().parse_args(["run", *workload, *extra]))


def _without(args: list[str], option: str) -> list[str]:
    at = args.index(option)
    return [*args[:at], *args[at + 2 :]]


def test_help_exits_zero(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["--help"])
    assert exc.value.code == 0
    assert "usage: hyperloom " in capsys.readouterr().out


def test_reference_help_says_which_name_briefs_inferencex_reference_launches(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        cli.main(["run", "--help"])

    words = " ".join(capsys.readouterr().out.split())
    assert "leads from InferenceX's reference launches for the workload only when an InferenceX checkout" in words
    assert f"is given as --reference {INFERENCEX_REFERENCE}=DIR;" in words


def test_run_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MAX_MODEL_LEN", raising=False)

    assert _settings() == RunSettings(
        Workload(
            "/models/Llama-3-8B",
            "vllm",
            2,
            16,
            "fp8",
            "mi300x",
            InferenceXShape(1024, 512, max_model_len=1024 + 512 + 4096),
        ),
        max_hours=DEFAULT_MAX_HOURS,
        max_gpu_hours=0.0,
        max_llm_usd=0.0,
        caps=RosterCaps(max_branches=4, max_k_per_branch=4, max_parallel_tests=4),
        judge_interval_seconds=600.0,
        conc_sweep=True,
    )


def test_a_session_draws_its_playbook_unless_the_command_line_names_champion_or_challenger() -> None:
    assert _settings().playbook is PlaybookMode.AUTO
    assert _settings("--playbook", "champion").playbook is PlaybookMode.CHAMPION
    assert _settings("--playbook", "challenger").playbook is PlaybookMode.CHALLENGER
    with pytest.raises(SystemExit):
        _settings("--playbook", "favourite")


def test_run_options_override_the_defaults() -> None:
    settings = _settings(
        "--gpu-type", "mi355x", "--max-hours", "12", "--max-gpu-hours", "40", "--max-llm-usd", "25.5",
        "--max-branches", "6", "--max-parallel-tests", "3", "--max-k-per-branch", "3", "--judge-interval-sec", "120",
    )  # fmt: skip
    assert settings.workload.gpu_type == "mi355x"
    assert (settings.max_hours, settings.max_gpu_hours, settings.max_llm_usd) == (12.0, 40.0, 25.5)
    assert settings.caps == RosterCaps(6, 3, 3)
    assert settings.judge_interval_seconds == 120.0


def test_a_gpu_type_names_the_same_board_in_any_case() -> None:
    assert _settings("--gpu-type", "MI355X").workload.gpu_type == "mi355x"


@pytest.mark.parametrize("given", ["MI325X", "MI308X", "R9700", "radeon8060s"])
def test_a_session_runs_under_any_gpu_type_it_is_given(given: str) -> None:
    assert _settings("--gpu-type", given).workload.gpu_type == given.lower()


def test_a_llamacpp_session_runs_on_w7900d() -> None:
    workload = _settings("--gpu-type", "W7900D", "--framework", "llamacpp").workload

    assert (workload.gpu_type, workload.framework) == ("w7900d", "llamacpp")


def test_an_agentx_run_has_no_sequence_lengths_and_is_graded_on_p50_interactivity_at_its_conc_alone() -> None:
    workload = _settings(workload=AGENTX_ARGS).workload

    assert workload == Workload("/models/Llama-3-8B", "vllm", 2, 16, "fp8", "mi300x", None)
    assert (workload.kind, workload.metric, workload.final_sweep_concs) == (WorkloadKind.AGENTX, GRADED_INTVTY_P50, ())


@pytest.mark.parametrize("workload", [WORKLOAD_ARGS, AGENTX_ARGS], ids=["inferencex", "agentx"])
def test_a_run_is_served_at_the_ep_it_names_and_at_ep_1_by_default(workload: list[str]) -> None:
    assert _settings(workload=workload).workload.ep == 1
    assert _settings("--ep", "8", workload=workload).workload.ep == 8


@pytest.mark.parametrize("workload", [WORKLOAD_ARGS, AGENTX_ARGS], ids=["inferencex", "agentx"])
def test_a_run_gives_its_tests_servers_the_boot_budget_it_names_up_to_six_hours_and_none_by_default(
    workload: list[str],
) -> None:
    assert _settings(workload=workload).workload.boot_budget_sec is None
    assert _settings("--boot-budget-sec", "5400", workload=workload).workload.boot_budget_sec == 5400
    assert _settings("--boot-budget-sec", "21600", workload=workload).workload.boot_budget_sec == 21600


@pytest.mark.parametrize("budget", ["0", "21601"])
def test_a_boot_budget_out_of_range_is_refused_with_its_range(budget: str) -> None:
    with pytest.raises(ValueError, match=r"--boot-budget-sec must be a positive number of seconds, at most 21600"):
        _settings("--boot-budget-sec", budget)


def test_an_agentx_run_replays_the_trace_window_it_names_and_the_harness_default_otherwise() -> None:
    assert _settings(workload=AGENTX_ARGS).workload.agentx_duration_sec is None
    assert _settings("--agentx-duration-sec", "600", workload=AGENTX_ARGS).workload.agentx_duration_sec == 600


def test_an_agentx_run_is_graded_on_the_objective_it_names() -> None:
    workload = _settings("--agentx-objective", "total_token_throughput", workload=AGENTX_ARGS).workload

    assert (workload.agentx_objective, workload.metric) == (
        AgentXObjective.TOTAL_TOKEN_THROUGHPUT,
        TOTAL_TOKEN_THROUGHPUT,
    )
    assert _settings(workload=AGENTX_ARGS).workload.agentx_objective is AgentXObjective.P50_INTERACTIVITY


def test_an_inferencex_run_refuses_an_agentx_objective_naming_the_option(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["run", *WORKLOAD_ARGS, "--agentx-objective", "p50_interactivity"])

    assert exc.value.code == cli.EXIT_USAGE
    assert "--agentx-objective is not taken by an inferencex workload" in capsys.readouterr().err


def test_a_scriptable_run_asks_its_script_for_the_model_by_its_registry_name() -> None:
    workload = _settings(workload=SCRIPTABLE_ARGS).workload

    assert workload.kind is WorkloadKind.SCRIPTABLE and workload.scriptable is not None
    assert workload.scriptable.model_name == "black-forest-labs/FLUX.2-dev" and workload.inferencex is None
    assert (workload.metric, workload.final_sweep_concs, workload.integration_k) == (GRADED_OUTPUT, (), 2)
    assert workload.profiles_moved_head_on_merge and not workload.bundles_merges


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (_without(SCRIPTABLE_ARGS, "--xdit-model-name"), "--xdit-model-name is required for a scriptable workload"),
        ([*SCRIPTABLE_ARGS, "--isl", "1024"], "--isl is not taken by a scriptable workload"),
        ([*_without(SCRIPTABLE_ARGS, "--conc"), "--conc", "4"], "--conc must be 1 for a scriptable workload"),
        ([*_without(SCRIPTABLE_ARGS, "--framework"), "--framework", "vllm"], "--framework vllm ships no script"),
        (
            [*_without(SCRIPTABLE_ARGS, "--framework"), "--framework", "custom"],
            "--framework-path is required for --framework custom",
        ),
        ([*SCRIPTABLE_ARGS, "--extra-env", "STEPS=4"], "--extra-env is taken by --framework custom only"),
        (
            [*SCRIPTABLE_ARGS, "--agentx-objective", "p50_interactivity"],
            "--agentx-objective is not taken by a scriptable workload",
        ),
        ([*SCRIPTABLE_ARGS, "--conc-sweep-concs", "1,2"], "--conc-sweep-concs are a server's"),
        ([*SCRIPTABLE_ARGS, "--no-source-changes"], "--no-source-changes keeps a server's launch"),
    ],
)
def test_a_scriptable_run_refuses_what_its_script_does_not_take(args: list[str], message: str) -> None:
    with pytest.raises(ValueError, match=re.escape(message)):
        _settings(workload=args)


def test_a_framework_that_runs_a_script_runs_only_a_scriptable_workload() -> None:
    with pytest.raises(ValueError, match="--framework xdit runs a script: give --workload scriptable"):
        _settings(workload=[*_without(WORKLOAD_ARGS, "--framework"), "--framework", "xdit"])
    with pytest.raises(ValueError, match="--xdit-model-name is taken by a scriptable workload only"):
        _settings("--xdit-model-name", "black-forest-labs/FLUX.2-dev")


def _custom_args(tmp_path: Path, *extra: str) -> list[str]:
    """A scriptable run of the operator's own script: a checkout and a scripts directory with the mi300x script."""

    (tmp_path / "tree").mkdir(exist_ok=True)
    (tmp_path / "scripts").mkdir(exist_ok=True)
    (tmp_path / "scripts" / "custom_mi300x.sh").write_text("#!/bin/bash\n", encoding="utf-8")
    (tmp_path / "scripts" / "custom_mi355x.sh").write_text("#!/bin/bash\n", encoding="utf-8")
    base = _without(_without(SCRIPTABLE_ARGS, "--framework"), "--xdit-model-name")
    paths = ["--framework-path", str(tmp_path / "tree"), "--benchmark-scripts-dir", str(tmp_path / "scripts")]
    return [*base, "--framework", "custom", *paths, *extra]


def test_a_custom_run_records_the_operators_checkout_scripts_directory_and_pins_in_order(tmp_path: Path) -> None:
    workload = _settings(
        workload=_custom_args(tmp_path, "--extra-env", "TOKEN_LAYOUT=4", "--extra-env", "OUT=a=b")
    ).workload

    assert workload.kind is WorkloadKind.SCRIPTABLE and workload.scriptable is not None
    assert workload.scriptable == ScriptableShape(
        operator=OperatorScript(
            str((tmp_path / "tree").resolve()),
            str((tmp_path / "scripts").resolve()),
            (("TOKEN_LAYOUT", "4"), ("OUT", "a=b")),
        )
    )


def test_a_custom_run_records_its_pins_as_given_even_a_link_whose_name_matters(tmp_path: Path) -> None:
    """A hub snapshot's file is a link to a blob named by its hash: a pin naming it, or naming the checkout through a
    link, keeps the name it was given; only a test's relocation and binds resolve it."""
    (tmp_path / "home").symlink_to(tmp_path, target_is_directory=True)
    (tmp_path / "blobs").mkdir()
    (tmp_path / "blobs" / "0123abcd").write_text("weights")
    (tmp_path / "snapshots").mkdir()
    (tmp_path / "snapshots" / "model.safetensors").symlink_to(tmp_path / "blobs" / "0123abcd")
    weights = str(tmp_path / "snapshots" / "model.safetensors")
    path_list = f"{tmp_path / 'home' / 'tree' / 'src'}{os.pathsep}rel{os.pathsep}/opt/../opt/lib"
    pins = ["--extra-env", f"PYTHONPATH={path_list}", "--extra-env", f"WEIGHTS={weights}"]

    workload = _settings(workload=_custom_args(tmp_path, *pins)).workload

    assert workload.operator is not None
    assert workload.operator.extra_env == (("PYTHONPATH", path_list), ("WEIGHTS", weights))


def test_a_custom_run_takes_a_token_id_or_a_signed_url_as_a_pin(tmp_path: Path) -> None:
    """A log masks a ``--*-token`` flag's argument and a URL's signature, but neither is a credential to refuse."""
    gen_args = "--pad-token-id 0 --image-token 32000 --stop-token 2"
    url = "https://bucket.example/w.safetensors?sig=abc123"
    pins = ["--extra-env", f"GEN_ARGS={gen_args}", "--extra-env", f"WEIGHTS_URL={url}"]

    workload = _settings(workload=_custom_args(tmp_path, *pins)).workload

    assert workload.operator is not None
    assert workload.operator.extra_env == (("GEN_ARGS", gen_args), ("WEIGHTS_URL", url))


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--xdit-model-name", "x"], "--xdit-model-name is not taken by --framework custom, which ships no script"),
        (["--extra-env", "STEPS"], "--extra-env 'STEPS' is not NAME=VALUE"),
        (["--extra-env", "A=1", "--extra-env", "A=2"], "--extra-env 'A=2' is not NAME=VALUE with a NAME of its own"),
        (["--extra-env", "LPIPS_MAX=0.1"], "--extra-env: the scriptable param LPIPS_MAX is a threshold"),
        (["--extra-env", "TP=8"], "--extra-env: the scriptable param TP is set by the round"),
        (["--extra-env", "1X=1"], "--extra-env: "),
        (["--extra-env", "ISL=1024"], "--extra-env sets ISL, which the measurement or the options own"),
        (["--extra-env", "CUSTOM_DIR=/x"], "--extra-env sets CUSTOM_DIR, which the measurement or the options own"),
        (["--extra-env", "HF_TOKEN=hf_x"], "--extra-env sets HF_TOKEN, a credential; keep a credential in the shell"),
        (["--extra-env", "STEPS=ghp_" + "q" * 36], "--extra-env sets STEPS, a credential"),
        (["--extra-env", "GEN_ARGS=--api-key sk-" + "q" * 24], "--extra-env sets GEN_ARGS, a credential"),
    ],
)
def test_a_custom_run_refuses_what_its_script_may_not_be_given(tmp_path: Path, extra: list[str], message: str) -> None:
    with pytest.raises(ValueError, match=re.escape(message)):
        _settings(workload=_custom_args(tmp_path, *extra))


def test_a_custom_run_needs_both_of_its_directories_and_a_script_for_its_gpu_type(tmp_path: Path) -> None:
    args = _custom_args(tmp_path)
    with pytest.raises(ValueError, match="--benchmark-scripts-dir is required for --framework custom"):
        _settings(workload=_without(args, "--benchmark-scripts-dir"))
    with pytest.raises(ValueError, match="--framework-path .*missing is no directory"):
        _settings(workload=[*_without(args, "--framework-path"), "--framework-path", str(tmp_path / "missing")])
    with pytest.raises(ValueError, match=r"holds no custom_mi325x.sh and not exactly one \.sh"):
        _settings(workload=[*_without(args, "--gpu-type"), "--gpu-type", "mi325x"])


def test_the_operators_options_are_refused_beside_another_workload(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="--framework-path is taken by a scriptable workload only"):
        _settings("--framework-path", str(tmp_path))


def test_a_custom_run_is_refused_where_the_session_does_not_measure_on_this_machine_s_cards(tmp_path: Path) -> None:
    args = cli_options.build_parser().parse_args(["run", *_custom_args(tmp_path)])

    with pytest.raises(ValueError, match="only a session measured on this machine's cards reads"):
        cli_options.settings_from(args, lambda tp: 1, machine=None)


def test_a_custom_run_takes_none_of_its_options_beside_resume(tmp_path: Path) -> None:
    args = cli_options.build_parser().parse_args(["run", "--resume", str(tmp_path), "--extra-env", "STEPS=4"])

    with pytest.raises(ValueError, match="given: extra_env"):
        cli_options.refuse_options_beside_resume(args)


def test_a_resumed_custom_session_keeps_its_operators_script(tmp_path: Path) -> None:
    settings = _settings(workload=_custom_args(tmp_path, "--extra-env", "STEPS=4"))
    manifest = SessionManifest(
        code_version=code_version(),
        rule_pack=dict(rule_pack_identity()),
        session_id="MB-x",
        started_at=0.0,
        deadline=3600.0,
        settings=settings,
        metric=settings.workload.metric,
        policy_versions={},
    )
    manifest.write(tmp_path / "MB-manifest.json")

    assert read_manifest(tmp_path / "MB-manifest.json").settings.workload == settings.workload


@pytest.mark.parametrize("command", [["run", "--resume"], ["final-only"], ["conc-sweep"]], ids=lambda c: c[-1])
@pytest.mark.usefixtures("ready_environment")
def test_a_custom_session_taken_up_without_the_snapshot_it_took_is_refused_and_never_takes_one(
    command: list[str],
    agent_cli: list[RunSettings],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    swept: list[SessionLayout] = []
    monkeypatch.setattr(cli, "conc_sweep", lambda layout, *_: swept.append(layout) or 0)
    operator_checkout(tmp_path / "args", {"f.py": ""})
    settings = _settings(workload=_custom_args(tmp_path / "args"))
    layout = _ended_before_final(tmp_path / "MB-20300102T030405Z-0123abcd")
    _killed(layout, ANOTHER_POD)
    _manifest(layout, settings=encode(settings))

    assert cli.main([*command, str(layout.root)]) == cli.EXIT_FAILED

    err = " ".join(capsys.readouterr().err.split())
    assert "has no snapshot of its --framework-path checkout" in err and "start a new session" in err, err
    assert agent_cli == [] and swept == [] and not (layout.toolbox / USER_TREE_DIR).exists()


@pytest.mark.usefixtures("ready_environment", "agent_binaries")
def test_a_new_custom_session_snapshots_its_checkout_before_it_is_announced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path / "workspace"))
    monkeypatch.setenv(USER_TREE_ENV, "")
    (Path(os.environ["HL_MODEL_BASE"]) / "FLUX.2-dev").mkdir()
    operator_checkout(tmp_path, {"f.py": ""})
    announced: list[bool] = []

    def run_session(settings: RunSettings, peer_factory: PeerFactory, services: object, announce: Callable, *_: object):
        layout = SessionLayout(tmp_path / "workspace" / "MB-session")
        announce(layout, settings.workload)
        announced.append(load_snapshot(layout.toolbox / USER_TREE_DIR).origin == (tmp_path / "tree").resolve())
        return 0

    monkeypatch.setattr(cli, "run_session", run_session)

    assert cli.main(["run", *_custom_args(tmp_path)]) == 0
    assert announced == [True] and os.environ[USER_TREE_ENV].endswith(USER_TREE_DIR)


@pytest.mark.usefixtures("ready_environment", "agent_binaries")
def test_a_new_custom_session_whose_stack_cannot_be_pinned_leaves_no_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path / "workspace"))
    monkeypatch.setenv(USER_TREE_ENV, "")
    (Path(os.environ["HL_MODEL_BASE"]) / "FLUX.2-dev").mkdir()
    operator_checkout(tmp_path, {"f.py": ""})
    layout = SessionLayout(tmp_path / "workspace" / "MB-session")

    def run_session(settings: RunSettings, peer_factory: PeerFactory, services: object, announce: Callable, *_: object):
        layout.toolbox.mkdir(parents=True)
        announce(layout, settings.workload)
        return 0

    def unpinned(*_: object) -> None:
        assert (layout.toolbox / USER_TREE_DIR).is_dir(), "the stack is pinned on the snapshot"
        raise PeersUnavailable("no image")

    monkeypatch.setattr(cli, "run_session", run_session)
    monkeypatch.setattr(cli, "pin_local_image", unpinned)

    assert cli.main(["run", *_custom_args(tmp_path)]) == cli.EXIT_FAILED
    assert not layout.root.exists()


@pytest.mark.parametrize(
    ("inside", "message"),
    [
        ("--benchmark-scripts-dir", "keep the benchmark scripts outside the framework checkout"),
        ("USER_DATA_PATH", "keep the session directory outside the framework checkout"),
    ],
)
def test_a_custom_run_keeps_its_scripts_and_sessions_outside_its_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, inside: str, message: str
) -> None:
    args = _custom_args(tmp_path)
    nested = tmp_path / "tree" / "sub"
    (nested / "custom_mi300x.sh").parent.mkdir()
    (nested / "custom_mi300x.sh").write_text("#!/bin/bash\n", encoding="utf-8")
    (tmp_path / "link").symlink_to(tmp_path / "tree")
    if inside == "USER_DATA_PATH":
        monkeypatch.setenv(inside, str(tmp_path / "link" / "sub"))
    else:
        args = [*_without(args, inside), inside, str(tmp_path / "link" / "sub")]

    with pytest.raises(ValueError, match=re.escape(message)):
        _settings(workload=args)


@pytest.mark.parametrize("activated", ["PATH", "sys.prefix"])
def test_a_custom_run_refuses_a_python_environment_inside_its_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, activated: str
) -> None:
    args = _custom_args(tmp_path)
    venv = tmp_path / "tree" / ".venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python3").write_text("#!/bin/sh\n", encoding="utf-8")
    (venv / "bin" / "python3").chmod(0o755)
    if activated == "PATH":
        monkeypatch.setenv("PATH", f"{venv / 'bin'}{os.pathsep}{os.environ['PATH']}")
    else:
        monkeypatch.setattr(sys, "prefix", str(venv))

    with pytest.raises(ValueError, match="keep the environment outside the framework checkout"):
        _settings(workload=args)


def test_a_resumed_scriptable_session_keeps_its_workload(tmp_path: Path) -> None:
    settings = _settings(workload=SCRIPTABLE_ARGS)
    manifest = SessionManifest(
        code_version=code_version(),
        rule_pack=dict(rule_pack_identity()),
        session_id="MB-x",
        started_at=0.0,
        deadline=3600.0,
        settings=settings,
        metric=settings.workload.metric,
        policy_versions={},
    )
    manifest.write(tmp_path / "MB-manifest.json")

    assert read_manifest(tmp_path / "MB-manifest.json").settings.workload == settings.workload


@pytest.mark.parametrize("custom", [False, True], ids=["xdit", "custom"])
def test_a_scriptable_session_records_its_latency_budget_and_judges_every_test_on_it(
    tmp_path: Path, custom: bool
) -> None:
    asked = _custom_args(tmp_path) if custom else SCRIPTABLE_ARGS
    settings = _settings("--max-latency-ms", "1200.5", workload=asked)
    manifest = SessionManifest(
        code_version=code_version(),
        rule_pack=dict(rule_pack_identity()),
        session_id="MB-x",
        started_at=0.0,
        deadline=3600.0,
        settings=settings,
        metric=settings.workload.metric,
        policy_versions={},
    )
    manifest.write(tmp_path / "MB-manifest.json")

    resumed = read_manifest(tmp_path / "MB-manifest.json").settings.workload
    assert resumed.scriptable is not None and resumed.scriptable.latency_budget_ms == 1200.5
    assert resumed.operator == settings.workload.operator and (resumed.operator is not None) == custom
    assert local_peers.workload_rule(resumed, None).latency_budget_ms == 1200.5
    assert _settings(workload=SCRIPTABLE_ARGS).workload.scriptable.latency_budget_ms == 0.0


@pytest.mark.parametrize("workload", [WORKLOAD_ARGS, AGENTX_ARGS], ids=["inferencex", "agentx"])
def test_a_serving_workload_refuses_a_latency_budget(workload: list[str]) -> None:
    with pytest.raises(ValueError, match="--max-latency-ms is taken by a scriptable workload only"):
        _settings("--max-latency-ms", "250", workload=workload)


@pytest.mark.parametrize("value", ["0", "-5", "nan", "inf", "fast"])
def test_a_latency_budget_is_a_positive_number_of_milliseconds(value: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        cli_options.build_parser().parse_args(["run", *SCRIPTABLE_ARGS, "--max-latency-ms", value])

    assert f"expected a positive number of milliseconds, got {value!r}" in capsys.readouterr().err


def test_the_latency_budget_help_names_only_the_frameworks_a_scriptable_workload_runs() -> None:
    (subcommands,) = (a for a in cli_options.build_parser()._actions if isinstance(a, argparse._SubParsersAction))
    (budget,) = (a for a in subcommands.choices["run"]._actions if "--max-latency-ms" in a.option_strings)

    assert budget.help.startswith("Scriptable frameworks (xdit, custom) only.")


def test_a_resumed_session_keeps_the_objective_its_manifest_recorded(tmp_path: Path) -> None:
    settings = _settings("--agentx-objective", "total_token_throughput", workload=AGENTX_ARGS)
    manifest = SessionManifest(
        code_version=code_version(),
        rule_pack=dict(rule_pack_identity()),
        session_id="MB-x",
        started_at=0.0,
        deadline=3600.0,
        settings=settings,
        metric=settings.workload.metric,
        policy_versions={},
    )
    manifest.write(tmp_path / "MB-manifest.json")

    assert read_manifest(tmp_path / "MB-manifest.json").settings.workload.metric == TOTAL_TOKEN_THROUGHPUT


def test_a_manifest_written_before_the_objective_was_recorded_reads_back_on_p50_interactivity(tmp_path: Path) -> None:
    settings = _settings(workload=AGENTX_ARGS)
    document = encode(
        SessionManifest(code_version(), dict(rule_pack_identity()), "MB-x", 0.0, 3600.0, settings, "", {})
    )
    del document["settings"]["workload"]["agentx_objective"]
    _write(tmp_path / "MB-manifest.json", document)

    assert read_manifest(tmp_path / "MB-manifest.json").settings.workload.metric == GRADED_INTVTY_P50


def test_a_run_records_the_prompt_dataset_exported_when_it_starts_and_an_agentx_one_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATASET_PATH", " /data/prompts.jsonl ")

    assert _settings().workload.inferencex.dataset == "/data/prompts.jsonl"
    assert _settings(workload=AGENTX_ARGS).workload.inferencex is None


def test_a_run_records_the_context_hyperloom_optimize_settles_for_the_model_its_servers_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "Llama-3-8B").mkdir()
    (tmp_path / "Llama-3-8B" / "config.json").write_text(json.dumps({"max_position_embeddings": 32768}))
    monkeypatch.setenv("HL_MODEL_BASE", str(tmp_path))
    monkeypatch.delenv("MAX_MODEL_LEN", raising=False)
    monkeypatch.delenv("DATASET_PATH", raising=False)

    assert _settings().workload.inferencex.max_model_len == 1024 + 512 + 4096
    monkeypatch.setenv("DATASET_PATH", "/data/prompts.jsonl")
    assert _settings().workload.inferencex.max_model_len == 32768
    monkeypatch.setenv("MAX_MODEL_LEN", "10240")
    assert _settings().workload.inferencex.max_model_len == 10240
    monkeypatch.setenv("MAX_MODEL_LEN", "ten")
    with pytest.raises(ValueError, match="MAX_MODEL_LEN='ten' is invalid"):
        _settings()


def test_a_dataset_session_whose_model_is_not_on_disk_yet_says_its_context_is_a_planning_estimate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("HL_MODEL_BASE", str(tmp_path))
    monkeypatch.delenv("MAX_MODEL_LEN", raising=False)
    monkeypatch.setenv("DATASET_PATH", "/data/prompts.jsonl")

    assert _settings().workload.inferencex.max_model_len == 1024 + 512 + 4096
    assert "using a planning estimate" in capsys.readouterr().err


def test_a_manifest_written_before_the_prompt_dataset_and_context_were_recorded_reads_back_on_neither(
    tmp_path: Path,
) -> None:
    settings = _settings()
    document = encode(
        SessionManifest(code_version(), dict(rule_pack_identity()), "MB-x", 0.0, 3600.0, settings, "", {})
    )
    del document["settings"]["workload"]["inferencex"]["dataset"]
    del document["settings"]["workload"]["inferencex"]["max_model_len"]
    _write(tmp_path / "MB-manifest.json", document)

    assert read_manifest(tmp_path / "MB-manifest.json").settings.workload.inferencex == InferenceXShape(1024, 512)


def test_run_help_names_the_ep_option(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        cli.main(["run", "--help"])

    assert "--ep EP" in capsys.readouterr().out


def test_an_agentx_model_directory_is_recorded_by_its_resolved_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "models" / "Llama-3-8B").mkdir(parents=True)
    (tmp_path / "llama").symlink_to(tmp_path / "models" / "Llama-3-8B")
    monkeypatch.chdir(tmp_path)
    agentx = ["--model", "llama", *AGENTX_ARGS[2:]]
    inferencex = ["--model", "llama", *WORKLOAD_ARGS[2:]]

    assert _settings(workload=agentx).workload.model == str(tmp_path.resolve() / "models" / "Llama-3-8B")
    assert _settings(workload=inferencex).workload.model == "llama"


def test_parallel_tests_default_fills_the_machine() -> None:
    settings = cli_options.settings_from(
        cli_options.build_parser().parse_args(["run", *WORKLOAD_ARGS[:5], "8", *WORKLOAD_ARGS[6:]])
    )
    assert settings.caps.max_parallel_tests == 1


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["run"],
        ["run", *WORKLOAD_ARGS, "--tp", "0"],
        ["run", *WORKLOAD_ARGS, "--tp", "16"],
        ["run", *WORKLOAD_ARGS, "--max-parallel-tests", "5"],
        ["run", *WORKLOAD_ARGS, "--max-hours", "-1"],
        ["run", *WORKLOAD_ARGS, "--max-gpu-hours", "-1"],
        ["run", *WORKLOAD_ARGS, "--max-gpu-hours", "nan"],
        ["run", *WORKLOAD_ARGS, "--max-gpu-hours", "inf"],
        ["run", *WORKLOAD_ARGS, "--max-llm-usd", "-1"],
        ["run", *WORKLOAD_ARGS, "--max-llm-usd", "nan"],
        ["run", *WORKLOAD_ARGS, "--max-llm-usd", "inf"],
        ["run", *WORKLOAD_ARGS, "--max-branches", "0"],
        ["run", *WORKLOAD_ARGS, "--max-parallel-tests", "0"],
        ["run", *WORKLOAD_ARGS, "--judge-interval-sec", "0"],
        ["run", *WORKLOAD_ARGS, "--max-hours", "nan"],
        ["run", *WORKLOAD_ARGS, "--max-hours", "inf"],
        ["run", *WORKLOAD_ARGS, "--judge-interval-sec", "nan"],
        ["run", *WORKLOAD_ARGS, "--judge-interval-sec", "inf"],
        ["run", *WORKLOAD_ARGS, "--agent-dossier-minutes", "nan"],
        ["run", *WORKLOAD_ARGS, "--agent-dossier-minutes", "inf"],
        ["run", *WORKLOAD_ARGS, "--agent-share-minutes", "nan"],
        ["run", *WORKLOAD_ARGS, "--agent-share-minutes", "inf"],
        ["run", *WORKLOAD_ARGS, "--conc", "many"],
        ["run", *WORKLOAD_ARGS, "--workload", "sharegpt"],
        ["run", *WORKLOAD_ARGS, "--isl", "0"],
        ["run", *AGENTX_ARGS, "--isl", "1024"],
        ["run", *AGENTX_ARGS, "--osl", "512"],
        ["run", *AGENTX_ARGS, "--ep", "0"],
        ["run", *WORKLOAD_ARGS, "--ep", "0"],
        ["run", *AGENTX_ARGS, "--agentx-duration-sec", "0"],
        ["run", *WORKLOAD_ARGS, "--agentx-duration-sec", "600"],
        ["run", *WORKLOAD_ARGS, "--agentx-objective", "total_token_throughput"],
        ["run", *AGENTX_ARGS, "--agentx-objective", "output_throughput"],
        ["run", *WORKLOAD_ARGS, "--boot-budget-sec", "0"],
        ["run", *AGENTX_ARGS, "--boot-budget-sec", "-60"],
        ["run", *WORKLOAD_ARGS, "--boot-budget-sec", "21601"],
        ["run", *WORKLOAD_ARGS, "--boot-budget-sec", "1.5"],
    ],
)
def test_usage_errors_exit_two(argv: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == cli.EXIT_USAGE
    assert not any(tmp_path.iterdir())


def test_each_specialist_prompt_file_is_one_user_direction_in_order(tmp_path: Path) -> None:
    first, second = tmp_path / "first.md", tmp_path / "second.md"
    first.write_text("  Fuse the MoE gate into the router kernel.\n", encoding="utf-8")
    second.write_text("Tune the attention block size.", encoding="utf-8")

    settings = _settings("--specialist-prompt", str(first), "--specialist-prompt", str(second))

    assert settings.user_directions == ("Fuse the MoE gate into the router kernel.", "Tune the attention block size.")
    assert _settings().user_directions == ()


def test_each_autonomous_agent_is_one_agent_branch_in_order() -> None:
    settings = _settings(
        "--autonomous-agent", "https://github.com/acme/agent@v1", "--autonomous-agent", "git@github.com:acme/b.git"
    )

    assert settings.agents == ("https://github.com/acme/agent@v1", "git@github.com:acme/b.git")
    assert _settings().agents == ()


@pytest.mark.parametrize(
    "extra",
    [
        ["--autonomous-agent", "https://user:ghp_secret@github.com/acme/agent"],
        ["--autonomous-agent", "https://ghp_secret@github.com/acme/agent"],
        ["--autonomous-agent", "git+https://ghp_secret@github.com/acme/agent"],
        ["--max-branches", "1", "--autonomous-agent", "/a", "--autonomous-agent", "/b"],
    ],
)
def test_an_agent_source_with_credentials_or_one_too_many_is_a_usage_error(extra: list[str]) -> None:
    with pytest.raises(ValueError, match="--autonomous-agent"):
        _settings(*extra)


def test_the_word_engine_asks_for_the_engine_this_tree_holds_and_is_kept_as_the_word(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The word stands for a path of this machine. The session keeps the word, so that it can be carried on from
    another checkout; whoever takes the agent's checkout asks for the path then."""
    engine = tmp_path / "engine"
    (engine / "arbor").mkdir(parents=True)
    (engine / "arbor" / "__main__.py").write_text("", encoding="utf-8")
    monkeypatch.setenv(ENV_ENGINE_ROOT, str(engine))

    settings = _settings("--autonomous-agent", "engine", "--autonomous-agent", "/agents/b")

    assert settings.agents == ("engine", "/agents/b")
    assert agent_source("engine") == str(engine)
    assert agent_source("/agents/b") == "/agents/b"


def test_the_word_engine_with_no_engine_here_is_a_usage_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV_ENGINE_ROOT, str(tmp_path / "nothing"))

    with pytest.raises(ValueError, match="--autonomous-agent engine: .* is not the engine's checkout"):
        _settings("--autonomous-agent", "engine")


@pytest.mark.parametrize("source", ["ssh://git@github.com/acme/agent.git", "git@github.com:acme/agent.git@v1"])
def test_an_agent_source_whose_user_is_an_ssh_login_is_accepted(source: str) -> None:
    assert _settings("--autonomous-agent", source).agents == (source,)


def test_an_ssh_source_with_a_password_carries_credentials() -> None:
    with pytest.raises(ValueError, match="credentials"):
        _settings("--autonomous-agent", "ssh://git:secret@github.com/acme/agent.git")


def test_the_agent_directions_map_is_kept_by_its_absolute_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "map.json").write_text(json.dumps({"directions": [{"id": "m-attn", "title": "attention"}]}))

    settings = _settings("--autonomous-agent", "/agents/component", "--agent-directions", "map.json")

    assert settings.agent_directions == str(tmp_path / "map.json")
    assert _settings("--autonomous-agent", "/agents/component").agent_directions == ""


def test_the_dossier_pass_has_ninety_minutes_unless_the_run_gives_it_others_and_none_below_zero() -> None:
    assert _settings("--autonomous-agent", "/agents/component").agent_dossier_minutes == DOSSIER_MINUTES == 90.0
    assert _settings("--agent-dossier-minutes", "0").agent_dossier_minutes == 0.0
    with pytest.raises(ValueError, match=r"--agent-dossier-minutes must be 0 \(runs no dossier pass\) or positive"):
        _settings("--agent-dossier-minutes", "-5")


def test_the_shares_need_a_component_agent_iteration_s_63_minutes_by_default_and_none_below_zero() -> None:
    assert _settings("--autonomous-agent", "/agents/component").agent_share_minutes == SHARE_MINUTES == 63.0
    assert _settings("--agent-share-minutes", "0").agent_share_minutes == 0.0
    with pytest.raises(ValueError, match=r"--agent-share-minutes must be 0 \(always opens the shares\) or positive"):
        _settings("--agent-share-minutes", "-1")


def test_the_agent_pack_is_kept_by_name_and_empty_without_one() -> None:
    assert _settings("--autonomous-agent", "/agents/component", "--agent-pack", "agentx-pack").agent_pack == (
        "agentx-pack"
    )
    assert _settings("--autonomous-agent", "/agents/component").agent_pack == ""


@pytest.mark.parametrize(
    ("extra", "match"),
    [
        (["--agent-pack", "agentx-pack"], "needs an --autonomous-agent"),
        (["--autonomous-agent", "/agents/component", "--agent-pack", "packs/agentx"], "not the name of one pack"),
        (["--autonomous-agent", "/agents/component", "--agent-pack", ".."], "not the name of one pack"),
        (["--autonomous-agent", "/agents/component", "--agent-pack", ""], "not the name of one pack"),
    ],
)
def test_an_agent_pack_without_an_agent_or_not_one_directory_is_a_usage_error(extra: list[str], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _settings(*extra)


def test_the_inferencex_commit_is_kept_in_lower_case_and_is_main_s_head_without_one() -> None:
    assert _settings("--inferencex-commit", "8A76A78E41").inferencex_commit == "8a76a78e41"
    assert _settings().inferencex_commit == ""


def test_an_inferencex_commit_that_is_no_sha_is_a_usage_error() -> None:
    with pytest.raises(ValueError, match="is not a commit"):
        _settings("--inferencex-commit", "main")


def test_the_agent_launch_file_is_kept_by_its_absolute_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "launch.json").write_text(json.dumps({"server_flags": "--tp 1", "server_env": {}}))

    settings = _settings("--autonomous-agent", "/agents/component", "--agent-launch", "launch.json")

    assert settings.agent_launch == str(tmp_path / "launch.json")
    assert _settings("--autonomous-agent", "/agents/component").agent_launch == ""


def test_a_base_launch_record_given_as_an_agent_launch_is_refused_for_the_reference_script(tmp_path: Path) -> None:
    record = write_record(tmp_path / "base_launch.json")

    with pytest.raises(ValueError, match="--agent-launch .* is a base launch record; give it as --reference-script"):
        _settings("--autonomous-agent", "/agents/component", "--agent-launch", str(record))


def test_an_unfilled_template_is_a_usage_error(tmp_path: Path) -> None:
    template = (
        checkout_of(Path(__file__).resolve().parents[1])
        / "examples"
        / "program"
        / "multibranch-agent-launch"
        / "launch.template.json"
    )

    with pytest.raises(ValueError, match="--agent-launch: .*still hold the template's placeholders"):
        _settings("--autonomous-agent", "/agents/component", "--agent-launch", str(template))


@pytest.mark.parametrize(
    "agent", [[], ["--autonomous-agent", "/agents/component"]], ids=["specialists-only", "component-agent"]
)
@pytest.mark.parametrize(
    ("launch", "workload"),
    [
        (lambda path: write_record(path.with_suffix(".json")), RECORD_ARGS),
        (
            lambda path: path.write_text("vllm serve /models/Llama-3-8B --tensor-parallel-size 2\n") and path,
            WORKLOAD_ARGS,
        ),
    ],
    ids=["record", "shell"],
)
def test_a_reference_script_is_kept_by_its_absolute_path_with_or_without_an_agent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    agent: list[str],
    launch: Callable[[Path], Path],
    workload: list[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    name = launch(tmp_path / "launch.sh").name

    settings = _settings(*agent, "--reference-script", name, workload=workload)

    assert settings.reference_script == str(tmp_path / name)
    assert (settings.agent_launch, _settings(*agent).reference_script) == ("", "")


@pytest.mark.parametrize(
    ("content", "match"),
    [
        (None, "No such file"),
        ("python3 -m sglang.launch_server --tp 2\n", "has no vllm serving entrypoint"),
        ("vllm serve /models/Llama-3-8B --tensor-parallel-size $TP\n", "from shell variables"),
        ('{"schema": "hyperloom-base-launch/0"}', "a JSON launch file must be"),
        ("tampered", "base_digest_mismatch"),
    ],
    ids=["no-file", "other-framework", "shell-variable", "not-a-record", "tampered"],
)
def test_a_reference_script_that_cannot_serve_as_the_base_is_a_usage_error(
    tmp_path: Path, content: str | None, match: str
) -> None:
    path = tmp_path / "launch.sh"
    if content == "tampered":
        write_record(path, env={"VLLM_ROCM_USE_AITER": "0"})
    elif content is not None:
        path.write_text(content)

    with pytest.raises(ValueError, match=f"--reference-script {path} cannot serve as the base launch: .*({match})"):
        _settings("--reference-script", str(path))


def test_an_agent_launch_beside_a_reference_script_is_a_usage_error(tmp_path: Path) -> None:
    record = write_record(tmp_path / "base_launch.json")
    launch = tmp_path / "launch.json"
    launch.write_text(json.dumps({"server_flags": "--tp 1", "server_env": {}}))

    with pytest.raises(
        ValueError, match="--agent-launch is not taken with --reference-script: the agents are served the frozen base"
    ):
        _settings(
            "--autonomous-agent",
            "/agents/component",
            "--reference-script",
            str(record),
            "--agent-launch",
            str(launch),
            workload=RECORD_ARGS,
        )


@pytest.mark.parametrize(
    ("document", "agent", "match"),
    [
        ({"server_flags": "--tp 1", "server_env": {}}, False, "needs an --autonomous-agent"),
        ({"server_env": {}}, True, "no server_flags"),
        (None, True, "cannot be read"),
    ],
    ids=["no-agent", "no-flags", "no-file"],
)
def test_an_agent_launch_without_an_agent_or_unusable_is_a_usage_error(
    tmp_path: Path, document: object, agent: bool, match: str
) -> None:
    path = tmp_path / "launch.json"
    if document is not None:
        path.write_text(json.dumps(document))
    extra = ["--autonomous-agent", "/agents/component"] if agent else []

    with pytest.raises(ValueError, match=match):
        _settings(*extra, "--agent-launch", str(path))


def test_the_agent_port_is_the_run_s_own_or_the_shared_default() -> None:
    assert _settings("--autonomous-agent", "/agents/component", "--agent-port", "32100").agent_port == 32100
    assert _settings("--autonomous-agent", "/agents/component").agent_port == AGENT_PORT


@pytest.mark.parametrize(
    ("extra", "match"),
    [
        (["--agent-port", "32100"], "needs an --autonomous-agent"),
        (["--autonomous-agent", "/agents/component", "--agent-port", "0"], "is not a port"),
        (["--autonomous-agent", "/agents/component", "--agent-port", "65536"], "is not a port"),
    ],
    ids=["no-agent", "zero", "past-the-last-port"],
)
def test_an_agent_port_without_an_agent_or_that_is_no_port_is_a_usage_error(extra: list[str], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _settings(*extra)


def test_a_run_stops_after_its_map_only_when_asked() -> None:
    assert _settings("--autonomous-agent", "/agents/component", "--stop-after-map").stop_after_map
    assert not _settings("--autonomous-agent", "/agents/component").stop_after_map


def test_the_review_gate_is_on_unless_the_run_turns_it_off() -> None:
    assert _settings("--autonomous-agent", "/agents/component").review_gate
    assert not _settings("--autonomous-agent", "/agents/component", "--no-review-gate").review_gate


def test_a_person_shows_and_approves_a_session_s_review_and_a_second_decision_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    session, map_file = tmp_path / "MB-session", tmp_path / "directions.json"
    map_file.write_text(json.dumps({"directions": [{"id": "m-attn", "title": "attention"}]}))
    review.request(session / REVIEW_DIR, session, review.Reviewed(map_file, None, "dossier pass"), 1793500000.0)

    assert cli.main(["review", "--session", str(session), "show"]) == 0
    shown = capsys.readouterr().out
    assert "`m-attn`" in shown and "Status: pending" in shown
    assert cli.main(["review", "--session", str(session), "approve", "--by", "alice", "--note", "ok"]) == 0
    assert "approved by alice" in capsys.readouterr().out
    assert cli.main(["review", "--session", str(session), "reject"]) == review.EXIT_REFUSED
    assert "the review is already approved" in capsys.readouterr().err


def test_a_review_command_for_a_session_with_no_review_is_refused(tmp_path: Path) -> None:
    assert cli.main(["review", "--session", str(tmp_path), "show"]) == review.EXIT_REFUSED
    assert cli.main(["review", "--session", str(tmp_path), "reject", "--note", "no"]) == review.EXIT_REFUSED


def test_inspect_serves_the_session_below_the_directory_given_with_no_environment_at_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = tmp_path / "model" / "MB-session"
    session.mkdir(parents=True)
    SessionLayout(session).manifest.write_text("{}")
    served: list[tuple[Path, object]] = []
    monkeypatch.setattr(inspector_cli, "serve", lambda session_dir, options: served.append((session_dir, options)))
    for name in list(os.environ):
        monkeypatch.delenv(name)

    assert cli.main(["inspect", "--session-dir", str(tmp_path), "--replay", "--port", "0"]) == 0

    [(session_dir, options)] = served
    assert session_dir == session
    assert (options.host, options.port, options.watch.replay) == ("127.0.0.1", 0, True)


def test_inspect_help_names_its_options_and_a_missing_session_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_:
        cli.main(["inspect", "--help"])
    assert exit_.value.code == 0 and "--session-dir" in capsys.readouterr().out
    assert cli.main(["inspect", "--session-dir", str(tmp_path)]) == 2
    assert "no session (MB-manifest.json)" in capsys.readouterr().err


def test_stopping_after_the_map_without_an_agent_or_with_a_map_given_is_a_usage_error(tmp_path: Path) -> None:
    given = tmp_path / "map.json"
    given.write_text(json.dumps({"directions": [{"id": "m-attn"}]}))

    with pytest.raises(ValueError, match="needs an --autonomous-agent"):
        _settings("--stop-after-map")
    with pytest.raises(ValueError, match="already gives them"):
        _settings("--autonomous-agent", "/agents/component", "--agent-directions", str(given), "--stop-after-map")


def _reviewed(tmp_path: Path) -> tuple[Path, Path]:
    """A reviewed map and the dossier it was made with, as a ``--stop-after-map`` session keeps them."""

    given, dossier = tmp_path / "directions.json", tmp_path / "dossier" / "qwen3-8b"
    given.write_text(json.dumps({"directions": [{"id": "m-attn"}]}))
    dossier.mkdir(parents=True)
    (dossier / "README.md").write_text("# dossier\n")
    return given, dossier


def test_the_reviewed_dossier_is_kept_by_its_absolute_path_beside_its_map(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    install_stand_in(monkeypatch)
    given, _ = _reviewed(tmp_path)
    agent = ["--autonomous-agent", "/agents/component", "--agent-directions", str(given)]

    assert _settings(*agent, "--agent-dossier", "dossier/qwen3-8b").agent_dossier == str(
        tmp_path / "dossier" / "qwen3-8b"
    )
    assert _settings(*agent).agent_dossier == ""


def test_a_dossier_without_its_map_or_that_is_no_dossier_is_a_usage_error(tmp_path: Path) -> None:
    given, dossier = _reviewed(tmp_path)

    with pytest.raises(ValueError, match="with the --agent-directions map"):
        _settings("--autonomous-agent", "/agents/component", "--agent-dossier", str(dossier))
    with pytest.raises(ValueError, match="is no dossier"):
        _settings(
            "--autonomous-agent",
            "/agents/component",
            "--agent-directions",
            str(given),
            "--agent-dossier",
            str(tmp_path),
        )


@pytest.mark.parametrize(
    ("document", "agent", "match"),
    [
        ({"directions": [{"id": "m-attn"}]}, False, "needs an --autonomous-agent"),
        ({"directions": []}, True, "holds no directions"),
        ({"map": []}, True, "holds no directions"),
        (None, True, "cannot be read"),
    ],
)
def test_an_agent_directions_map_without_an_agent_or_directions_is_a_usage_error(
    tmp_path: Path, document: object, agent: bool, match: str
) -> None:
    path = tmp_path / "map.json"
    path.write_text("{not json" if document is None else json.dumps(document))
    agents = ["--autonomous-agent", "/agents/component"] if agent else []

    with pytest.raises(ValueError, match=match):
        _settings(*agents, "--agent-directions", str(path))


def test_source_changes_are_kept_unless_the_command_line_holds_the_session_to_launch_configuration() -> None:
    assert _settings().source_changes is True
    assert _settings("--no-source-changes").source_changes is False


def test_a_session_held_to_launch_configuration_takes_no_autonomous_agent() -> None:
    with pytest.raises(ValueError, match="--no-source-changes is not taken with --autonomous-agent"):
        _settings("--no-source-changes", "--autonomous-agent", "/agents/a")


def test_a_session_held_to_launch_configuration_lends_no_dev_sandbox() -> None:
    with pytest.raises(ValueError, match="--no-source-changes is not taken with --dev-leases"):
        _settings("--no-source-changes", "--dev-leases", "1")
    assert _settings("--no-source-changes", "--dev-leases", "0").dev_leases == 0


def test_the_manifest_keeps_a_session_held_to_launch_configuration() -> None:
    held = replace(_settings(), source_changes=False)
    assert decode(RunSettings, encode(held)).source_changes is False


def test_a_resume_takes_its_sessions_setting_and_no_source_changes_option_beside_it() -> None:
    args = cli_options.build_parser().parse_args(["run", "--resume", "MB-session", "--no-source-changes"])
    with pytest.raises(ValueError, match="and no other option but .*; given: source_changes"):
        cli_options.refuse_options_beside_resume(args)


def test_dev_leases_lend_specialists_dev_sandboxes_and_default_to_none() -> None:
    assert _settings().dev_leases == 0
    assert _settings("--dev-leases", "2").dev_leases == 2
    with pytest.raises(ValueError, match="--dev-leases"):
        _settings("--dev-leases", "-1")


def test_each_reference_is_a_named_directory_pinned_at_the_commit_it_was_taken_from(tmp_path: Path) -> None:
    commit = knowledge_checkout(tmp_path / "notes-repo", "gemm.md")

    settings = _settings("--reference", f"kernel-notes={tmp_path / 'notes-repo'}")

    assert settings.references == (ReferenceSource("kernel-notes", str(tmp_path / "notes-repo"), commit),)
    assert _settings().references == ()


def test_the_same_reference_name_twice_exits_two_before_creating_anything(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    knowledge_checkout(tmp_path / "notes-repo", "gemm.md")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setenv("USER_DATA_PATH", str(workspace))
    spec = f"kernel-notes={tmp_path / 'notes-repo'}"

    with pytest.raises(SystemExit) as exc:
        cli.main(["run", *WORKLOAD_ARGS, "--reference", spec, "--reference", spec])

    assert exc.value.code == cli.EXIT_USAGE
    assert "--reference is given one NAME twice" in capsys.readouterr().err
    assert not any(workspace.iterdir())


def _prompt_file(tmp_path: Path, name: str, text: str | bytes | None) -> str:
    """A prompt file holding ``text``; none is written for ``None``."""

    path = tmp_path / name
    if isinstance(text, bytes):
        path.write_bytes(text)
    elif text is not None:
        path.write_text(text, encoding="utf-8")
    return str(path)


@pytest.mark.parametrize(
    ("files", "extra", "error"),
    [
        ([("missing.md", None)], [], "cannot be read"),
        ([("empty.md", " \n")], [], "is empty"),
        ([("binary.md", b"\xff\xfe")], [], "cannot be read"),
        ([("a.md", "a"), ("b.md", "b")], ["--max-branches", "1"], "given 2 times, more than --max-branches 1"),
    ],
)
def test_a_bad_specialist_prompt_exits_two_before_creating_anything(
    files: list[tuple[str, str | bytes | None]],
    extra: list[str],
    error: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setenv("USER_DATA_PATH", str(workspace))
    argv = [arg for name, text in files for arg in ("--specialist-prompt", _prompt_file(prompts, name, text))]

    with pytest.raises(SystemExit) as exc:
        cli.main(["run", *WORKLOAD_ARGS, *argv, *extra])

    assert exc.value.code == cli.EXIT_USAGE
    assert error in capsys.readouterr().err
    assert not any(workspace.iterdir())


#: The launch paths of a hosted run as they record once every launch they make on this host is isolated.
ISOLATED = {
    True: LaunchIsolation(agent_isolation.ACCOUNT, agent_isolation.BWRAP, agent_isolation.BWRAP, True, ()),
    False: LaunchIsolation(agent_isolation.ACCOUNT, "hosted", "hosted", True, ()),
}
#: How a hosted run's start was told it launches on this host: ``local`` for each start.
LaunchesAsked = list[bool]


@pytest.fixture(autouse=True)
def isolated_launches(monkeypatch: pytest.MonkeyPatch) -> LaunchesAsked:
    """A hosted run's every launch on this host is isolated (:data:`ISOLATED`), so its start's check passes; the
    tests of that check put the real record back."""

    asked: LaunchesAsked = []

    def isolation(*, local: bool) -> LaunchIsolation:
        asked.append(local)
        return ISOLATED[local]

    monkeypatch.setattr(hosted_run_module, "launch_isolation", isolation)
    return asked


#: The models the stand-in Anthropic gateway's catalog lists: only Claude's, so a session that asked it about a Codex
#: or DeepSeek Harness model would be refused.
GATEWAY_CATALOG = frozenset({DEFAULT_CLAUDE_MODEL})
#: Every provider variable a developer's shell may carry into a test.
PROVIDER_VARS = (
    *ANTHROPIC_CREDENTIAL_ENV_ORDER,
    "ANTHROPIC_BASE_URL",
    "ANTHROPIC_CUSTOM_HEADERS",
    "OPENAI_BASE_URL",
    "OPENAI_API_KEY",
    "OPENAI_CUSTOM_HEADERS",
    "DEEPSEEK_API_KEY",
    "DEEPSEEK_BASE_URL",
)


@pytest.fixture(autouse=True)
def operator_env(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """The checkout ``cli.main`` reads ``.env`` from, empty, in place of the developer's, and no kernel-agent env file;
    an Anthropic key on its official endpoint, whose catalog lists :data:`GATEWAY_CATALOG`; and whatever the command
    loads into the environment dropped when the test ends. Yields the checkout."""

    saved = dict(os.environ)
    checkout = tmp_path_factory.mktemp("checkout")
    monkeypatch.setenv("REPO_ROOT", str(checkout))
    monkeypatch.setenv("KERNEL_AGENT_ENV", str(checkout / "no-kernel-agent.env.sh"))
    for name in PROVIDER_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr(model_catalog, "_probe_llm_catalog", lambda **_: set(GATEWAY_CATALOG))
    yield checkout
    os.environ.clear()
    os.environ.update(saved)


@pytest.fixture(autouse=True)
def eight_cards(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory) -> None:
    """This machine shows eight cards, none of them left at power settings a killed command applied (the records are
    looked for in an empty directory, not this host's), and the operator names no AgentX switch or benchmark YAML."""

    monkeypatch.setattr(gpu_power_apply, "GPU_POWER_LEDGER_DIR", tmp_path_factory.mktemp("gpu-power-records"))
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    monkeypatch.delenv(AGENTX_ENV, raising=False)
    monkeypatch.delenv(BENCHMARK_CONFIG_ENV, raising=False)
    monkeypatch.delenv("DATASET_PATH", raising=False)


@pytest.mark.parametrize(
    ("workload", "switch"),
    [(WORKLOAD_ARGS, "1"), (WORKLOAD_ARGS, "true"), (AGENTX_ARGS, "0"), (AGENTX_ARGS, ""), (AGENTX_ARGS, "maybe")],
)
def test_an_agentx_switch_that_contradicts_the_workload_exits_two(
    workload: list[str],
    switch: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    monkeypatch.setenv(AGENTX_ENV, switch)

    with pytest.raises(SystemExit) as exc:
        cli.main(["run", *workload])

    assert exc.value.code == cli.EXIT_USAGE
    assert AGENTX_ENV in capsys.readouterr().err
    assert not any(tmp_path.iterdir())


@pytest.mark.parametrize("workload", [WORKLOAD_ARGS, AGENTX_ARGS])
def test_a_benchmark_yaml_the_operator_names_exits_two(
    workload: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    monkeypatch.setenv(BENCHMARK_CONFIG_ENV, "/operator/benchmark.yaml")

    with pytest.raises(SystemExit) as exc:
        cli.main(["run", *workload])

    assert exc.value.code == cli.EXIT_USAGE
    assert BENCHMARK_CONFIG_ENV in capsys.readouterr().err
    assert not any(tmp_path.iterdir())


@pytest.fixture
def ready_environment(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory) -> None:
    """No unread KB URL, no KB Store, so a local Recipe KB outside the test's workspace, the launcher's image named, the
    InferenceX client staged in the application's tool cache, a model the price sheet lists, a writable RSI archive
    and runner cache outside the test's workspace, the framework's package installed in the image, the workloads'
    checkpoints under ``HL_MODEL_BASE``, and eight MI355Xs on this machine, whose card the session publishes and
    leaves unpublished afterwards and whose power settings no test reads unless it says what they are."""

    monkeypatch.setattr(gpu_card, "read_cards", lambda: [MI355X_CARD] * 8)
    monkeypatch.setattr(runner_hardware, "check_settings", lambda declared, environ: runner_hardware.SettingsCheck())
    monkeypatch.setenv(SESSION_CARD_ENV, "")
    for name in ("HYPERLOOM_KB_URL", AGENT_BACKEND_ENV):
        monkeypatch.delenv(name, raising=False)
    for name, value in zip(IMAGE_VARS, IMAGE):
        monkeypatch.setenv(name, value)
    verified_tool_cache(tmp_path_factory.mktemp("inference-suite-tools"), monkeypatch)
    monkeypatch.delenv("KB_STORE_URL", raising=False)
    monkeypatch.delenv("KB_STORE_TOKEN", raising=False)
    monkeypatch.setenv("KNOWLEDGE_LOCAL_ROOT", str(tmp_path_factory.mktemp("knowledge")))
    monkeypatch.setenv("CLAUDE_MODEL", DEFAULT_CLAUDE_MODEL)
    monkeypatch.setenv(ARCHIVE_ENV, str(tmp_path_factory.mktemp("rsi-archive")))
    monkeypatch.setenv("HYPERLOOM_RUNNER_CACHE", str(tmp_path_factory.mktemp("runner-cache")))
    installed = PackageBase("vllm", tmp_path_factory.mktemp("site-packages") / "vllm", "vllm", "0.0.0")
    monkeypatch.setattr(compile_module, "locate_installed_package", lambda layout: installed)
    models = tmp_path_factory.mktemp("models")
    for name in ("Llama-3-8B", "llama"):
        (models / name).mkdir()
    monkeypatch.setenv("HL_MODEL_BASE", str(models))


@pytest.fixture
def agent_binaries(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory) -> None:
    """Stand-ins for both agent CLIs first on ``PATH``."""

    bin_dir = tmp_path_factory.mktemp("bin")
    for backend in (AGENT_BACKEND_CLAUDE, AGENT_BACKEND_CODEX):
        stand_in = bin_dir / backend
        stand_in.write_text("#!/bin/sh\nexit 0\n")
        stand_in.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")


@pytest.fixture
def agent_cli(agent_binaries: None, monkeypatch: pytest.MonkeyPatch) -> list[RunSettings]:
    """The :func:`agent_binaries`; returns the settings of every session the command would run, which runs none."""

    runs: list[RunSettings] = []

    def run_session(
        settings: RunSettings,
        peer_factory: PeerFactory,
        services: object,
        announce: object = None,
        grant: GrantEnd | None = None,
    ) -> int:
        runs.append(settings)
        EXPLORE_CAPS.append(None if grant is None else grant.explore_cap)
        return 0

    def final_only(
        persisted: PersistedRun,
        ready: cli.ReadySession,
        *,
        restart: bool = False,
        grant: GrantEnd | None = None,
        announce: object = None,
    ) -> int:
        runs.append(persisted.settings)
        FINISHED_AS_RESTART.append(restart)
        return 0

    def resume(
        persisted: PersistedRun,
        ready: cli.ReadySession,
        until: ResumeDeadline,
        grant: GrantEnd | None,
        announce: object = None,
    ) -> int:
        runs.append(persisted.settings)
        RESUMED_TO.append(until.until)
        EXTENDED_SECONDS.append(until.extended_seconds)
        EXPLORE_CAPS.append(None if grant is None else grant.explore_cap)
        return 0

    EXPLORE_CAPS.clear()
    FINISHED_AS_RESTART.clear()
    RESUMED_TO.clear()
    EXTENDED_SECONDS.clear()
    monkeypatch.setattr(cli, "run_session", run_session)
    monkeypatch.setattr(cli, "final_only", final_only)
    monkeypatch.setattr(cli, "resume", resume)
    return runs


#: The EXPLORE cap each session :func:`agent_cli` noted was given.
EXPLORE_CAPS: list[ExploreCap | None] = []
#: Whether each finish :func:`agent_cli` noted was a restart's.
FINISHED_AS_RESTART: list[bool] = []
#: The deadline of each resume :func:`agent_cli` noted.
RESUMED_TO: list[float] = []
#: The seconds ``--extend-hours`` gave each resume :func:`agent_cli` noted.
EXTENDED_SECONDS: list[float] = []


@pytest.mark.usefixtures("ready_environment")
def test_a_ready_environment_runs_the_session_on_the_model_backed_specialists(
    agent_cli: list[RunSettings], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))

    assert cli.main(["run", *WORKLOAD_ARGS]) == 0

    assert agent_cli == [_settings()]


@pytest.mark.usefixtures("ready_environment", "agent_cli")
def test_the_specialists_inherit_gateway_headers_with_their_credential_references_expanded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The agent CLI sends ``ANTHROPIC_CUSTOM_HEADERS`` as written, so a ``${VAR}`` it inherits reaches the gateway as
    literal text and every specialist turn is refused."""
    key_var = "_".join(("ANTHROPIC", "API", "KEY"))
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    monkeypatch.setenv(key_var, "ak-gateway-token")
    monkeypatch.setenv("ANTHROPIC_CUSTOM_HEADERS", f"Ocp-Apim-Subscription-Key: ${{{key_var}}}")

    assert cli.main(["run", *WORKLOAD_ARGS]) == 0

    assert os.environ["ANTHROPIC_CUSTOM_HEADERS"] == "Ocp-Apim-Subscription-Key: ak-gateway-token"


def _private_file(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    path.chmod(0o600)
    return path


@pytest.mark.usefixtures("ready_environment")
def test_a_run_takes_what_the_shell_leaves_unset_from_the_checkouts_dotenv_and_the_kernel_agent_env_file(
    agent_cli: list[RunSettings],
    operator_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    for name in ("ANTHROPIC_API_KEY", "KB_STORE_URL", "KB_STORE_TOKEN", "GITHUB_TOKEN", "KERNELFORGE_PROJECT_ROOT"):
        monkeypatch.delenv(name, raising=False)
    dotenv = {
        "ANTHROPIC_API_KEY": "dotenv-key",
        "CLAUDE_MODEL": "claude-the-shell-overrides",
        "KB_STORE_URL": "https://kb.invalid",
        "KB_STORE_TOKEN": "kb-token",
        "GITHUB_TOKEN": "gh-token",
    }
    _private_file(operator_env / ".env", "".join(f"{name}={value}\n" for name, value in dotenv.items()))
    kernel_env = _private_file(
        operator_env / "kernel-agent.env.sh", "export KERNELFORGE_PROJECT_ROOT=/opt/kernelforge\n"
    )
    monkeypatch.setenv("KERNEL_AGENT_ENV", str(kernel_env))

    assert cli.main(["run", *WORKLOAD_ARGS]) == 0

    assert len(agent_cli) == 1
    assert {name: os.environ.get(name) for name in (*dotenv, "KERNELFORGE_PROJECT_ROOT")} == {
        **dotenv,
        "CLAUDE_MODEL": DEFAULT_CLAUDE_MODEL,
        "KERNELFORGE_PROJECT_ROOT": "/opt/kernelforge",
    }
    captured = capsys.readouterr()
    assert captured.out == "", "stdout carries the session directory alone"
    names = "ANTHROPIC_API_KEY, GITHUB_TOKEN, KB_STORE_TOKEN, KB_STORE_URL"
    assert f"loaded 4 missing var(s) from {operator_env / '.env'} (env wins): {names}\n" in captured.err
    assert not any(value in captured.err for value in ("dotenv-key", "kb-token", "gh-token")), "names, never values"


@pytest.mark.parametrize(
    "command",
    [["run", *WORKLOAD_ARGS], ["run", "--resume", "SESSION"], ["final-only", "SESSION"], ["conc-sweep", "SESSION"]],
    ids=["run", "resume", "final-only", "conc-sweep"],
)
def test_every_local_command_reads_the_operator_environment_before_anything_else(
    command: list[str],
    operator_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A kernel-agent env file another account can write is refused before the session directory is even read."""
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    kernel_env = _private_file(
        operator_env / "kernel-agent.env.sh", "export KERNELFORGE_PROJECT_ROOT=/opt/kernelforge\n"
    )
    kernel_env.chmod(0o620)
    monkeypatch.setenv("KERNEL_AGENT_ENV", str(kernel_env))
    argv = [str(tmp_path / "no-such-session") if word == "SESSION" else word for word in command]

    assert cli.main(argv) == cli.EXIT_FAILED

    captured = capsys.readouterr()
    assert f"cannot run a session, Preflight: ERROR — refusing the kernel-agent env file {kernel_env}" in captured.err
    assert captured.out == ""
    assert not any(tmp_path.iterdir())


def test_a_hosted_run_reads_no_dotenv(operator_env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A host injects the hosted run's environment; the checkout's .env is not the run's."""
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    _private_file(operator_env / ".env", "GITHUB_TOKEN=gh-token\n")
    monkeypatch.setattr(cli, "hosted_run", lambda: 0)

    assert cli.main(["hosted", "run"]) == 0

    assert "GITHUB_TOKEN" not in os.environ


@pytest.mark.parametrize(
    ("environment", "catalog", "said"),
    [
        (
            {"OPENAI_BASE_URL": "https://gateway.invalid/v1"},
            GATEWAY_CATALOG,
            "Conflicting LLM credentials: OPENAI_BASE_URL is set without an OPENAI_API_KEY",
        ),
        ({"ANTHROPIC_API_KEY": None}, GATEWAY_CATALOG, "Missing required credential(s)"),
        (
            {"CLAUDE_MODEL": "claude-unlisted"},
            GATEWAY_CATALOG,
            "the gateway's model catalog does not list the model 'claude-unlisted'",
        ),
        ({}, None, "the gateway's model catalog cannot be read"),
    ],
    ids=["cross-provider-pairing", "no-credential", "model-not-in-catalog", "catalog-unreadable"],
)
@pytest.mark.usefixtures("ready_environment")
def test_llm_access_the_gateway_would_refuse_fails_before_anything_is_created(
    environment: dict[str, str | None],
    catalog: frozenset[str] | None,
    said: str,
    agent_cli: list[RunSettings],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    for name, value in environment.items():
        if value is None:
            monkeypatch.delenv(name)
        else:
            monkeypatch.setenv(name, value)
    monkeypatch.setattr(model_catalog, "_probe_llm_catalog", lambda **_: None if catalog is None else set(catalog))

    assert cli.main(["run", *WORKLOAD_ARGS]) == cli.EXIT_FAILED

    captured = capsys.readouterr()
    assert "cannot run a session" in captured.err and said in captured.err
    assert captured.out == ""
    assert agent_cli == [] and not any(tmp_path.iterdir())


@pytest.mark.usefixtures("ready_environment")
def test_a_claude_session_on_a_subscription_token_asks_no_other_sides_catalog(
    agent_cli: list[RunSettings], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A subscription token authenticates no catalog request, and the OpenAI side's catalog is not the one the Claude
    CLI is served from: an OpenAI key beside the token must not get the session refused for a Claude model the OpenAI
    side does not list."""
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "sk-ant-oat01-test")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-test")
    monkeypatch.setattr(model_catalog, "_probe_llm_catalog", lambda **_: {"gpt-5"})

    assert cli.main(["run", *WORKLOAD_ARGS]) == 0

    assert len(agent_cli) == 1


@pytest.mark.parametrize("url", ["http://127.0.0.1:24680", ""])
@pytest.mark.usefixtures("ready_environment")
def test_a_workspace_that_still_sets_the_kb_url_is_warned_once_that_it_is_no_longer_read(
    url: str,
    agent_cli: list[RunSettings],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    monkeypatch.setenv("HYPERLOOM_KB_URL", url)
    monkeypatch.setenv("HYPERLOOM_KB_TOKEN", "workspace-token")

    with caplog.at_level(logging.WARNING, logger=cli.__name__):
        assert cli.main(["run", *WORKLOAD_ARGS]) == 0

    told = [(record.levelno, record.getMessage()) for record in caplog.records if "HYPERLOOM_KB" in record.getMessage()]
    assert told == ([(logging.WARNING, "HYPERLOOM_KB_URL is set and is no longer read")] if url else [])
    # The session runs all the same.
    assert agent_cli == [_settings()]


@pytest.mark.parametrize(("workload", "switch"), [(AGENTX_ARGS, None), (AGENTX_ARGS, "1"), (WORKLOAD_ARGS, "0")])
@pytest.mark.usefixtures("ready_environment")
def test_an_agentx_switch_that_agrees_with_the_workload_runs_the_session(
    workload: list[str],
    switch: str | None,
    agent_cli: list[RunSettings],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    if switch is not None:
        monkeypatch.setenv(AGENTX_ENV, switch)

    assert cli.main(["run", *workload]) == 0

    assert agent_cli == [_settings(workload=workload)]


@pytest.mark.usefixtures("ready_environment", "agent_cli")
def test_run_without_the_agent_cli_fails_loudly_before_creating_anything(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path / "workspace"))
    monkeypatch.setenv("PATH", str(tmp_path / "empty-bin"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))

    assert cli.main(["run", *WORKLOAD_ARGS]) == cli.EXIT_FAILED

    captured = capsys.readouterr()
    assert "CLI the specialists run is not on PATH" in captured.err
    assert captured.out == ""
    assert not any(tmp_path.iterdir())


@pytest.mark.usefixtures("ready_environment")
def test_run_finds_the_claude_cli_where_install_sh_installed_it_off_path(
    agent_cli: list[RunSettings],
    tmp_path: Path,
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path_factory.mktemp("home")
    installed = home / ".local" / "bin"
    installed.mkdir(parents=True)
    (installed / AGENT_BACKEND_CLAUDE).write_text("#!/bin/sh\nexit 0\n")
    (installed / AGENT_BACKEND_CLAUDE).chmod(0o755)
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path_factory.mktemp("empty-bin")))
    monkeypatch.setenv("HOME", str(home))

    assert cli.main(["run", *WORKLOAD_ARGS]) == 0

    assert agent_cli == [_settings()]


@pytest.mark.usefixtures("ready_environment", "agent_binaries")
def test_a_canonical_measurement_that_cannot_be_taken_fails_like_the_other_start_up_refusals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    for name in (*local_peers.workload_environment(_settings().workload), BENCHMARK_CONFIG_ENV):
        monkeypatch.setenv(name, "")
    refusal = "the canonical measurement runs sglang_mi355x.sh from the InferenceX checkout, which has no such file"

    def no_launcher(*args: object, **kwargs: object) -> object:
        raise PointError(refusal)

    monkeypatch.setattr(points, "default_canonical", no_launcher)

    assert cli.main(["run", *WORKLOAD_ARGS]) == cli.EXIT_FAILED

    captured = capsys.readouterr()
    assert (
        captured.err.splitlines()[-1]
        == f"{cli_options.PROG}: cannot run a session, the canonical measurement cannot be taken: {refusal}"
    )
    session_dir = Path(captured.out.splitlines()[0])
    assert session_dir.is_dir() and tmp_path in session_dir.parents


@pytest.mark.usefixtures("ready_environment", "agent_cli")
@pytest.mark.parametrize("workload", [WORKLOAD_ARGS, AGENTX_ARGS], ids=["inferencex", "agentx"])
def test_a_tool_cache_without_the_staged_client_fails_loudly_before_creating_anything(
    workload: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path / "workspace"))
    monkeypatch.setenv(TOOL_CACHE_ENV, str(tmp_path / "no-tools"))

    assert cli.main(["run", *workload]) == cli.EXIT_FAILED

    captured = capsys.readouterr()
    assert f"no inference_suite staging that verifies is in {tmp_path / 'no-tools'}" in captured.err
    assert captured.out == ""
    assert not (tmp_path / "workspace").exists()


#: The software stack of this machine, which a session whose launcher names no image runs on.
STACK = StackIdentity("vllm", "0.9.0", {"python": "3.12.3", "vllm.version": "0.9.0", "vllm.record": "a" * 64})


@pytest.fixture
def unnamed_image(monkeypatch: pytest.MonkeyPatch) -> None:
    """The launcher names no image, and this machine's software stack is :data:`STACK`."""

    for name in IMAGE_VARS:
        monkeypatch.delenv(name)
    monkeypatch.setattr(stack_identity, "stack_identity", lambda framework: STACK)


@pytest.mark.usefixtures("ready_environment", "agent_binaries", "unnamed_image")
def test_a_local_run_whose_launcher_names_no_image_runs_on_the_stack_and_records_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path / "workspace"))
    hosts: list[object] = []

    def run_session(
        settings: RunSettings, peer_factory: PeerFactory, services: object, announce: Callable, *_: object
    ) -> int:
        announce(SessionLayout(tmp_path / "MB-session"), settings.workload)
        hosts.append(peer_factory.args[0])  # type: ignore[attr-defined]
        return 0

    monkeypatch.setattr(cli, "run_session", run_session)

    assert cli.main(["run", *WORKLOAD_ARGS]) == 0

    on_stack = ActiveImage(STACK.ref, STACK.digest)
    assert [host.image for host in hosts] == [on_stack]  # type: ignore[attr-defined]
    assert {name: os.environ[name] for name in IMAGE_VARS} == on_stack.env(), "every later reader reads the stack"
    assert f"the session runs on the stack image {STACK.ref}@{STACK.digest}" in caplog.text
    recorded = json.loads(SessionLayout(tmp_path / "MB-session").stack_identity.read_text())
    assert recorded == {"ref": STACK.ref, "digest": STACK.digest, "facts": dict(STACK.facts)}


@pytest.mark.usefixtures("ready_environment", "unnamed_image")
def test_a_hosted_run_whose_launcher_names_no_image_fails_loudly_before_creating_anything(
    handed: Started, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["run", *WORKLOAD_ARGS, "--measurement", "hosted"]) == cli.EXIT_FAILED

    captured = capsys.readouterr()
    assert "measurement image cannot be pinned" in captured.err and all(name in captured.err for name in IMAGE_VARS)
    assert captured.out == "" and not handed.sessions
    assert not (tmp_path / "workspace").exists()


@pytest.mark.parametrize("command", [["run", "--resume"], ["final-only"], ["conc-sweep"]], ids=lambda c: c[-1])
@pytest.mark.usefixtures("ready_environment", "unnamed_image")
def test_a_session_taken_up_on_another_stack_than_its_root_is_refused_before_it_tests_anything(
    command: list[str],
    agent_cli: list[RunSettings],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    swept: list[SessionLayout] = []
    monkeypatch.setattr(cli, "conc_sweep", lambda layout, *_: swept.append(layout) or 0)
    earlier = StackIdentity("vllm", "0.9.0", {**STACK.facts, "vllm.record": "b" * 64})
    layout = _ended_before_final(tmp_path / "session")
    _killed(layout, ANOTHER_POD)
    _write(layout.root_recipe, Recipe(earlier.digest).to_document())
    record_stack(layout, PinnedImage(ActiveImage(earlier.ref, earlier.digest), earlier))

    assert cli.main([*command, str(layout.root)]) == cli.EXIT_FAILED

    err = " ".join(capsys.readouterr().err.split())
    assert f"rooted on the image {earlier.digest} and this machine runs {STACK.ref}@{STACK.digest}" in err
    assert "the stack facts that changed: vllm.record" in err
    assert agent_cli == [] and swept == []


def _codex_specialists(monkeypatch: pytest.MonkeyPatch, model: str) -> None:
    """Credential only the OpenAI side, so every agent of the session runs Codex on ``model``; its SDK counts as
    installed."""

    for name in (*ANTHROPIC_CREDENTIAL_ENV_ORDER, "CLAUDE_CODE_USE_BEDROCK"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://gateway.invalid/v1")
    monkeypatch.setenv("CODEX_MODEL", model)
    monkeypatch.setattr(codex_session, "load_codex_sdk", SimpleNamespace)


@pytest.mark.usefixtures("ready_environment")
def test_a_model_without_a_price_runs_the_session_on_its_tokens_and_says_so(
    agent_cli: list[RunSettings],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    _codex_specialists(monkeypatch, "no-such-model")

    assert cli.main(["run", *WORKLOAD_ARGS]) == 0

    assert len(agent_cli) == 1
    for warned in ("judge runs on no-such-model", "the specialists run on no-such-model"):
        assert f"{warned}, which the price sheet does not list" in caplog.text


@pytest.mark.usefixtures("ready_environment")
def test_a_codex_session_s_dollar_cap_does_not_price_the_claude_model(
    agent_cli: list[RunSettings], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    _codex_specialists(monkeypatch, DEFAULT_CODEX_MODEL)
    monkeypatch.setenv("CLAUDE_MODEL", "no-such-model")

    assert cli.main(["run", *WORKLOAD_ARGS, "--max-llm-usd", "5"]) == 0

    assert len(agent_cli) == 1


@pytest.mark.usefixtures("ready_environment")
def test_a_dollar_cap_over_a_model_without_a_price_exits_two_before_creating_anything(
    agent_cli: list[RunSettings],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    _codex_specialists(monkeypatch, "no-such-model")
    monkeypatch.setenv("CLAUDE_MODEL", DEFAULT_CLAUDE_MODEL)

    with pytest.raises(SystemExit) as exc:
        cli.main(["run", *WORKLOAD_ARGS, "--max-llm-usd", "5"])

    assert exc.value.code == cli.EXIT_USAGE
    captured = capsys.readouterr()
    assert (
        "--max-llm-usd cannot count the dollars of the judge's model no-such-model or the specialists' model"
        " no-such-model, which the price sheet does not list" in captured.err
    )
    assert captured.out == ""
    assert agent_cli == []
    assert not any(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("backend", "sdk_installed", "said"),
    [
        ("gemini", True, "HYPERLOOM_AGENT_BACKEND='gemini' not in"),
        ("deepseek", False, "HYPERLOOM_AGENT_BACKEND=deepseek requires the DeepSeek Harness SDK"),
    ],
    ids=["no-such-backend", "the-harness-without-its-sdk"],
)
@pytest.mark.usefixtures("ready_environment")
def test_an_agent_backend_the_specialists_cannot_run_exits_two_before_creating_anything(
    backend: str,
    sdk_installed: bool,
    said: str,
    agent_cli: list[RunSettings],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    monkeypatch.setenv(AGENT_BACKEND_ENV, backend)
    monkeypatch.setattr(llm_config, "deepseek_harness_sdk_installed", lambda: sdk_installed)

    with pytest.raises(SystemExit) as exc:
        cli.main(["run", *WORKLOAD_ARGS])

    assert exc.value.code == cli.EXIT_USAGE
    assert said in capsys.readouterr().err
    assert agent_cli == [] and not any(tmp_path.iterdir())


@pytest.mark.usefixtures("ready_environment")
def test_a_session_whose_operator_names_the_deepseek_harness_runs_its_specialists_on_it(
    agent_cli: list[RunSettings], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commands: list[object] = []
    sessions = local_peers.model_backed_sessions
    monkeypatch.setattr(
        local_peers, "model_backed_sessions", lambda command: commands.append(command) or sessions(command)
    )
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    monkeypatch.setenv(AGENT_BACKEND_ENV, "deepseek")
    monkeypatch.setattr(llm_config, "deepseek_harness_sdk_installed", lambda: True)
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://gateway.invalid/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    monkeypatch.delenv("DSH_MODEL", raising=False)

    # The dollar cap is counted at the harness model's rates, which the price sheet lists.
    assert cli.main(["run", *WORKLOAD_ARGS, "--max-llm-usd", "5"]) == 0

    assert len(agent_cli) == 1
    [command] = commands
    assert (command.backend, command.executable, command.model) == ("deepseek", sys.executable, "deepseek-v4-flash")


@pytest.mark.usefixtures("ready_environment")
def test_a_deepseek_harness_without_a_gateway_fails_like_the_other_start_up_refusals(
    agent_cli: list[RunSettings],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    monkeypatch.setenv(AGENT_BACKEND_ENV, "deepseek")
    monkeypatch.setattr(llm_config, "deepseek_harness_sdk_installed", lambda: True)
    for name in ("OPENAI_BASE_URL", "OPENAI_API_KEY", "ANTHROPIC_BASE_URL", "LLM_GATEWAY_KEY"):
        monkeypatch.delenv(name, raising=False)

    assert cli.main(["run", *WORKLOAD_ARGS]) == cli.EXIT_FAILED

    assert (
        "cannot run a session, the DeepSeek Harness the specialists run cannot reach a model" in capsys.readouterr().err
    )
    assert agent_cli == [] and not any(tmp_path.iterdir())


def test_every_single_question_of_a_deepseek_harness_session_goes_to_the_harness_s_gateway(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The judge, the patch resolver, the fix critic and the playbook author run on the harness's model at its
    gateway, whatever Claude configuration stands beside it."""

    monkeypatch.setenv(AGENT_BACKEND_ENV, "deepseek")
    monkeypatch.setattr(llm_config, "deepseek_harness_sdk_installed", lambda: True)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://gateway.invalid/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "gateway-key")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://claude.invalid")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "claude-key")
    monkeypatch.setenv("CLAUDE_MODEL", DEFAULT_CLAUDE_MODEL)
    monkeypatch.delenv("DSH_MODEL", raising=False)
    asked: dict[str, tuple[object, ...]] = {}

    async def transport(*, request, env=None, component="", operation="") -> SimpleNamespace:
        asked[operation] = (request.model, env, request.max_tokens, request.timeout_s)
        return SimpleNamespace(text="reply", stop_reason="end_turn", usage={})

    monkeypatch.setattr(llm_module, "aanthropic_completion", transport)
    services = cli.session_services(None)
    [critic] = services.critic.args

    for completion in (services.judge_completion, services.resolver_completion, critic, services.author_completion):
        asyncio.run(completion("the system", "the user"))

    gateway = {"ANTHROPIC_BASE_URL": "https://gateway.invalid", "ANTHROPIC_API_KEY": "gateway-key"}
    assert set(asked) == {"judge", "patch_resolve", "fix_critic", "rsi_authoring"}
    assert {(model, tuple(sorted(env.items()))) for model, env, _cap, _wait in asked.values()} == {
        (DEFAULT_DEEPSEEK_HARNESS_MODEL, tuple(sorted(gateway.items())))
    }
    assert asked["fix_critic"][2:] == (CRITIC_MAX_TOKENS, CRITIC_TIMEOUT_SECONDS)
    assert (services.author_model, services.resolver_model) == (DEFAULT_DEEPSEEK_HARNESS_MODEL,) * 2


def test_every_single_question_of_a_codex_session_goes_to_codex_s_chat_completions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The judge, the patch resolver, the fix critic and the playbook author run on Codex's model over the gateway's
    chat completions, whatever Claude configuration stands beside it."""

    _codex_specialists(monkeypatch, "gpt-6-astra")
    monkeypatch.setenv(AGENT_BACKEND_ENV, "codex")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://claude.invalid")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "claude-key")
    monkeypatch.setenv("CLAUDE_MODEL", DEFAULT_CLAUDE_MODEL)
    asked: dict[str, tuple[object, ...]] = {}

    @contextlib.asynccontextmanager
    async def client(*, timeout):
        yield SimpleNamespace(read=timeout.read)

    async def chat(client, *, component, operation, model, messages, max_completion_tokens, **_):
        asked[operation] = (model, max_completion_tokens, client.read)
        return SimpleNamespace(text="reply", finish_reason="stop", usage=None)

    async def anthropic(**_):
        raise AssertionError("a codex session asked the Anthropic side")

    monkeypatch.setattr(llm_module, "get_async_openai_client", client)
    monkeypatch.setattr(llm_module, "achat_completion", chat)
    monkeypatch.setattr(llm_module, "aanthropic_completion", anthropic)
    services = cli.session_services(None)
    [critic] = services.critic.args

    for completion in (services.judge_completion, services.resolver_completion, critic, services.author_completion):
        asyncio.run(completion("the system", "the user"))

    assert set(asked) == {"judge", "patch_resolve", "fix_critic", "rsi_authoring"}
    assert {model for model, _cap, _wait in asked.values()} == {"gpt-6-astra"}
    assert asked["fix_critic"][1:] == (CRITIC_MAX_TOKENS, CRITIC_TIMEOUT_SECONDS)
    assert (services.author_model, services.resolver_model) == ("gpt-6-astra",) * 2


@pytest.mark.usefixtures("ready_environment")
def test_a_specialist_prompt_runs_the_session_on_its_direction(
    agent_cli: list[RunSettings], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setenv("USER_DATA_PATH", str(workspace))
    prompt = _prompt_file(tmp_path, "direction.md", "Fuse the MoE gate into the router kernel.")

    assert cli.main(["run", *WORKLOAD_ARGS, "--specialist-prompt", prompt]) == 0

    assert [settings.user_directions for settings in agent_cli] == [("Fuse the MoE gate into the router kernel.",)]


@pytest.mark.usefixtures("ready_environment")
def test_a_dollar_cap_over_priced_models_runs_the_session(
    agent_cli: list[RunSettings], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    _codex_specialists(monkeypatch, DEFAULT_CODEX_MODEL)

    assert cli.main(["run", *WORKLOAD_ARGS, "--max-llm-usd", "5"]) == 0

    assert [run.max_llm_usd for run in agent_cli] == [5.0]


@pytest.mark.usefixtures("ready_environment", "agent_cli")
def test_a_framework_whose_source_cannot_be_laid_out_fails_loudly_before_creating_anything(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    framework_at = WORKLOAD_ARGS.index("--framework") + 1
    argv = ["run", *WORKLOAD_ARGS[:framework_at], "tensorrt-llm", *WORKLOAD_ARGS[framework_at + 1 :]]

    assert cli.main(argv) == cli.EXIT_FAILED

    captured = capsys.readouterr()
    assert "tensorrt-llm has no package layout" in captured.err
    assert captured.out == ""
    assert not any(tmp_path.iterdir())


@pytest.mark.parametrize("unset", ["KB_STORE_URL", "KB_STORE_TOKEN"])
@pytest.mark.usefixtures("ready_environment", "agent_cli")
def test_a_half_configured_recipe_kb_fails_loudly_before_creating_anything(
    unset: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    monkeypatch.setenv("KB_STORE_URL", "http://127.0.0.1:9/kb-store")
    monkeypatch.setenv("KB_STORE_TOKEN", "dummy-token")
    monkeypatch.delenv(unset)

    assert cli.main(["run", *WORKLOAD_ARGS]) == cli.EXIT_FAILED

    captured = capsys.readouterr()
    assert "Recipe KB" in captured.err and unset in captured.err
    assert captured.out == ""
    assert not any(tmp_path.iterdir())


@pytest.mark.usefixtures("ready_environment", "agent_cli")
def test_without_the_kb_store_the_recipe_kb_is_the_local_one_under_the_local_knowledge_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace, named = tmp_path / "workspace", tmp_path / "named"
    workspace.mkdir()
    monkeypatch.setenv("USER_DATA_PATH", str(workspace))
    monkeypatch.delenv("KNOWLEDGE_LOCAL_ROOT")
    default = cli.ready_session(None, lambda workload: None).services.recipe_kb
    monkeypatch.setenv("KNOWLEDGE_LOCAL_ROOT", str(named))
    chosen = cli.ready_session(None, lambda workload: None).services.recipe_kb
    monkeypatch.setenv("KB_STORE_URL", "http://127.0.0.1:9/kb-store")
    monkeypatch.setenv("KB_STORE_TOKEN", "dummy-token")
    configured = cli.ready_session(None, lambda workload: None).services.recipe_kb

    assert default is not None and isinstance(default.store, LocalKBStore)
    assert chosen is not None and isinstance(chosen.store, LocalKBStore)
    assert (default.store.root, chosen.store.root) == (workspace / "knowledge" / "multibranch", named / "multibranch")
    assert configured is not None and isinstance(configured.store, KBStoreClient)
    assert default.store.root.is_dir() and chosen.store.root.is_dir(), "made when missing, then probed"


@pytest.mark.parametrize(
    "command",
    [
        ["run", *WORKLOAD_ARGS, "--degraded-kb"],
        ["run", *WORKLOAD_ARGS, "--measurement", "hosted", "--degraded-kb"],
        ["run", "--resume", "{session}", "--degraded-kb"],
        ["final-only", "{session}", "--degraded-kb"],
        ["conc-sweep", "{session}"],
    ],
    ids=["run", "run --measurement hosted", "run --resume", "final-only", "conc-sweep without the flag"],
)
@pytest.mark.parametrize("environment", ["a half-configured KB Store", "a local knowledge root that cannot be made"])
@pytest.mark.usefixtures("ready_environment", "agent_cli")
def test_degraded_kb_and_a_conc_sweep_run_with_no_recipe_kb_whatever_the_environment_names(
    command: list[str],
    environment: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    request: pytest.FixtureRequest,
) -> None:
    session = _ended_before_final(tmp_path / "MB-20300102T030405Z-0123abcd").root if "{session}" in command else None
    if "hosted" in command:
        request.getfixturevalue("handed")
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    if environment == "a half-configured KB Store":
        monkeypatch.setenv("KB_STORE_URL", "http://127.0.0.1:9/kb-store")
    else:
        (tmp_path / "blocker").write_text("")
        monkeypatch.setenv("KNOWLEDGE_LOCAL_ROOT", str(tmp_path / "blocker" / "knowledge"))
    chosen: list[object] = []

    async def sweep_closed(*_: object) -> dict[str, str]:
        return {"status": "succeeded"}

    monkeypatch.setattr(cli, "session_services", chosen.append)
    monkeypatch.setattr(cli, "load_peers", lambda workload: None)
    monkeypatch.setattr(cli, "require_specialist_reach", lambda branches: None)
    monkeypatch.setattr(cli, "sweep_closed", sweep_closed)
    caplog.set_level(logging.INFO, logger=cli.__name__)

    assert cli.main([arg.format(session=session) for arg in command]) == 0

    assert chosen == [None]
    assert ("Recipe KB: disabled (--degraded-kb)" in caplog.text) == ("--degraded-kb" in command)


@pytest.mark.usefixtures("ready_environment", "agent_cli")
@pytest.mark.parametrize("blocked", ["a file in the path", "a read-only parent"])
def test_a_local_recipe_kb_that_cannot_be_made_fails_naming_the_variable_and_the_cause_before_anything_is_created(
    blocked: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    workspace, blocker = tmp_path / "workspace", tmp_path / "blocker"
    workspace.mkdir()
    if blocked == "a file in the path":
        blocker.write_text("")
        cause = "not a directory"
    else:
        if os.geteuid() == 0:
            pytest.skip("root writes through a read-only mode")
        blocker.mkdir()
        blocker.chmod(0o555)
        cause = "Permission denied"
    monkeypatch.setenv("USER_DATA_PATH", str(workspace))
    monkeypatch.setenv("KNOWLEDGE_LOCAL_ROOT", str(blocker / "knowledge"))

    try:
        assert cli.main(["run", *WORKLOAD_ARGS]) == cli.EXIT_FAILED
    finally:
        if blocker.is_dir():
            blocker.chmod(0o755)

    captured = capsys.readouterr()
    assert f"KNOWLEDGE_LOCAL_ROOT {blocker / 'knowledge' / 'multibranch'} cannot be made" in captured.err
    assert cause in captured.err and "Recipe KB" in captured.err
    assert not any(workspace.iterdir())


@pytest.mark.usefixtures("ready_environment")
def test_an_unset_rsi_archive_is_the_workspaces_own_which_the_session_reads_and_archives_in(
    agent_cli: list[RunSettings], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    archive = tmp_path / "rsi-archive"

    for _ in range(2):  # the second command starts in the workspace where the first made the archive
        monkeypatch.delenv(ARCHIVE_ENV)
        with caplog.at_level(logging.INFO):
            assert cli.main(["run", *WORKLOAD_ARGS]) == 0
        named = TreeArchive.from_env()
        assert named is not None and named.root == archive / "trees", "where every reader and CLOSE take it from"

    assert len(agent_cli) == 2 and archive.is_dir()
    assert caplog.text.count(f"the RSI archive is {archive}, this workspace's own") == 2


#: The commands that run over a session that exists, each given its directory.
LEGS = [["final-only"], ["run", "--resume"], ["conc-sweep"]]
LEG_IDS = ["final-only", "run --resume", "conc-sweep"]


@pytest.mark.parametrize("command", LEGS, ids=LEG_IDS)
@pytest.mark.usefixtures("ready_environment", "agent_cli")
def test_a_leg_over_a_session_takes_the_archive_the_session_recorded_where_none_is_named(
    command: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    recorded, workspace = tmp_path / "first-workspace" / "rsi-archive", tmp_path / "workspace"
    recorded.mkdir(parents=True)
    monkeypatch.setenv("USER_DATA_PATH", str(workspace))
    monkeypatch.delenv(ARCHIVE_ENV)
    layout = _ended_before_final(tmp_path / "elsewhere" / "session")
    _manifest(layout, rsi_archive=str(recorded))
    monkeypatch.setattr(cli, "conc_sweep", lambda *_, **__: 0)

    with caplog.at_level(logging.INFO):
        assert cli.main([*command, str(layout.root)]) == 0

    assert os.environ[ARCHIVE_ENV] == str(recorded), "where the session archived, not the leg's own workspace"
    assert not (workspace / "rsi-archive").exists()
    assert f"the RSI archive is {recorded}, which the session recorded" in caplog.text


@pytest.mark.parametrize("command", LEGS, ids=LEG_IDS)
@pytest.mark.usefixtures("ready_environment", "agent_cli")
def test_a_leg_over_a_session_that_recorded_no_archive_is_refused_where_none_is_named(
    command: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    workspace = tmp_path / "workspace"
    monkeypatch.setenv("USER_DATA_PATH", str(workspace))
    monkeypatch.delenv(ARCHIVE_ENV)
    layout = _ended_before_final(tmp_path / "elsewhere" / "session")
    document = json.loads(layout.manifest.read_text(encoding="utf-8"))
    del document["rsi_archive"]  # the manifest of a build that recorded none
    _write(layout.manifest, document)
    before = _tree(layout.root)

    assert cli.main([*command, str(layout.root)]) == cli.EXIT_FAILED

    captured = capsys.readouterr()
    assert f"{ARCHIVE_ENV} is not set" in captured.err and captured.out == ""
    assert ARCHIVE_ENV not in os.environ and not (workspace / "rsi-archive").exists(), "the workspace's is not taken"
    assert _tree(layout.root) == before, "the session directory is as it was"


@pytest.mark.parametrize(
    ("named", "warned"),
    [("other-archive", True), ("first-archive", False), ("other-archive/../first-archive", False)],
    ids=["another", "same", "same by another path"],
)
@pytest.mark.usefixtures("ready_environment", "agent_cli")
def test_a_leg_takes_the_archive_it_is_given_and_is_warned_when_the_session_recorded_another(
    named: str, warned: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    recorded, given = tmp_path / "first-archive", tmp_path / named
    recorded.mkdir()
    (tmp_path / "other-archive").mkdir()
    monkeypatch.setenv(ARCHIVE_ENV, str(given))
    layout = _ended_before_final(tmp_path / "session")
    _manifest(layout, rsi_archive=str(recorded))

    with caplog.at_level(logging.WARNING):
        assert cli.main(["final-only", str(layout.root)]) == 0

    assert os.environ[ARCHIVE_ENV] == str(given)
    assert (f"names the RSI archive {given}, not {recorded}, which the session recorded" in caplog.text) is warned


@pytest.mark.parametrize("command", LEGS, ids=LEG_IDS)
@pytest.mark.usefixtures("ready_environment", "agent_cli")
def test_a_leg_over_a_session_whose_recorded_archive_is_gone_is_refused_and_makes_none_in_its_place(
    command: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    gone, workspace = tmp_path / "gone-archive", tmp_path / "workspace"
    monkeypatch.setenv("USER_DATA_PATH", str(workspace))
    monkeypatch.delenv(ARCHIVE_ENV)
    layout = _ended_before_final(tmp_path / "session")
    _manifest(layout, rsi_archive=str(gone))
    before = _tree(layout.root)

    assert cli.main([*command, str(layout.root)]) == cli.EXIT_FAILED

    captured = capsys.readouterr()
    assert f"{ARCHIVE_ENV} {gone}: ENOENT" in captured.err and captured.out == ""
    assert not gone.exists() and not (workspace / "rsi-archive").exists()
    assert _tree(layout.root) == before, "the session directory is as it was"


@pytest.mark.usefixtures("ready_environment", "agent_cli")
def test_an_archive_and_a_runner_cache_the_dotenv_names_are_taken_and_not_the_workspaces_own(
    operator_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive, cache, workspace = tmp_path / "shared-archive", tmp_path / "shared-cache", tmp_path / "workspace"
    archive.mkdir()
    monkeypatch.setenv("USER_DATA_PATH", str(workspace))
    monkeypatch.delenv(ARCHIVE_ENV)
    monkeypatch.delenv("HYPERLOOM_RUNNER_CACHE")
    _private_file(operator_env / ".env", f"{ARCHIVE_ENV}={archive}\nHYPERLOOM_RUNNER_CACHE={cache}\n")

    assert cli.main(["run", *WORKLOAD_ARGS]) == 0

    assert (os.environ[ARCHIVE_ENV], os.environ["HYPERLOOM_RUNNER_CACHE"]) == (str(archive), str(cache))
    assert cache.is_dir(), "a named runner cache is made when missing"
    assert not (workspace / "rsi-archive").exists() and not (workspace / "runner-cache").exists()


@pytest.mark.usefixtures("ready_environment")
def test_an_unset_runner_cache_is_the_workspaces_own_which_the_runners_are_told(
    agent_cli: list[RunSettings], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "workspace"  # not there yet, and neither directory named: a new workspace's first command
    monkeypatch.setenv("USER_DATA_PATH", str(workspace))
    monkeypatch.delenv("HYPERLOOM_RUNNER_CACHE")
    monkeypatch.delenv(ARCHIVE_ENV)

    assert cli.main(["run", *WORKLOAD_ARGS]) == 0

    cache = workspace / "runner-cache"
    assert len(agent_cli) == 1 and cache.is_dir() and (workspace / "rsi-archive").is_dir()
    assert runner_cache_dir(os.environ) == cache_root(os.environ).resolve() == cache.resolve()


@pytest.mark.usefixtures("ready_environment", "agent_cli")
def test_a_runner_cache_that_cannot_be_made_fails_naming_the_variable_and_the_cause_before_anything_is_created(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    workspace, blocker = tmp_path / "workspace", tmp_path / "blocker"
    blocker.write_text("")
    monkeypatch.setenv("USER_DATA_PATH", str(workspace))
    monkeypatch.setenv("HYPERLOOM_RUNNER_CACHE", str(blocker / "runner-cache"))

    assert cli.main(["run", *WORKLOAD_ARGS]) == cli.EXIT_FAILED

    captured = capsys.readouterr()
    assert f"HYPERLOOM_RUNNER_CACHE {blocker / 'runner-cache'} cannot be made" in captured.err
    assert "not a directory" in captured.err.lower() and captured.out == ""
    assert not workspace.exists()


@pytest.mark.usefixtures("ready_environment", "agent_cli")
def test_a_runner_cache_this_account_cannot_write_is_refused_before_the_session_directory_is_created(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    if os.geteuid() == 0:
        pytest.skip("root writes through a read-only mode")
    named, workspace = tmp_path / "named-cache", tmp_path / "workspace"
    named.mkdir()
    named.chmod(0o555)
    monkeypatch.setenv("USER_DATA_PATH", str(workspace))
    monkeypatch.setenv("HYPERLOOM_RUNNER_CACHE", str(named))

    try:
        assert cli.main(["run", *WORKLOAD_ARGS]) == cli.EXIT_FAILED
    finally:
        named.chmod(0o755)

    captured = capsys.readouterr()
    assert f"HYPERLOOM_RUNNER_CACHE {named}: EACCES" in captured.err and "0555)" in captured.err
    assert captured.out == "" and not workspace.exists()


@pytest.mark.usefixtures("ready_environment")
def test_a_runner_cache_named_below_the_home_directory_is_made_and_checked_where_the_session_reads_it(
    agent_cli: list[RunSettings], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path / "workspace"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HYPERLOOM_RUNNER_CACHE", "~/cache")  # as a .env line gives it: no shell expanded it
    monkeypatch.chdir(tmp_path)

    assert cli.main(["run", *WORKLOAD_ARGS]) == 0

    cache = tmp_path / "home" / "cache"
    assert len(agent_cli) == 1 and cache.is_dir() and not (tmp_path / "~").exists()
    assert runner_cache_dir(os.environ) == cache_root(os.environ) == cache


@pytest.mark.usefixtures("ready_environment", "agent_cli")
def test_a_named_rsi_archive_is_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    archive = tmp_path / "archive"
    archive.mkdir()
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path / "workspace"))
    monkeypatch.setenv(ARCHIVE_ENV, str(archive))

    cli.main(["run", *WORKLOAD_ARGS])

    assert os.environ[ARCHIVE_ENV] == str(archive)


@pytest.mark.usefixtures("ready_environment", "agent_cli")
def test_an_rsi_archive_that_is_not_a_writable_directory_fails_loudly_before_creating_anything(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    monkeypatch.setenv(ARCHIVE_ENV, str(tmp_path.parent / "no-such-archive"))

    assert cli.main(["run", *WORKLOAD_ARGS]) == cli.EXIT_FAILED

    captured = capsys.readouterr()
    assert ARCHIVE_ENV in captured.err and "no-such-archive" in captured.err
    assert not any(tmp_path.iterdir())


def test_importing_the_command_and_the_session_loads_no_stateful_round_module() -> None:
    probe = subprocess.run([sys.executable, "-c", IMPORT_PROBE], capture_output=True, text=True, check=True)
    assert probe.stdout.strip() == "[]"


def _ended_before_final(root: Path, *, baseline: bool = True) -> SessionLayout:
    """A session directory as a run that ended before FINAL leaves it: the manifest of :func:`_settings`, the root
    recipe PRELUDE committed and, unless ``baseline`` is off, the baseline the rule gate wrote on the blackboard and the
    decision PRELUDE recorded it with, and the report CLOSE wrote with no final choice in it."""

    layout = SessionLayout(root)
    layout.reports.mkdir(parents=True)
    layout.prelude.mkdir(parents=True)
    _manifest(layout)
    _write(layout.root_recipe, Recipe(IMAGE[1]).to_document())
    if baseline:
        gate = LocalBlackboard(layout.blackboard, Writer(Role.GATE, "gate"))
        asyncio.run(gate.write_baseline(BaselineRecord("r0", {TOTAL_TOKEN_THROUGHPUT: 1.0}, {}, {}, ("t1",))))
        established = Decision(
            DecisionKind.PRELUDE, BASELINE_ESTABLISHED, INTEGRATION_BRANCH, {"longest_test_seconds": 60}
        )
        DecisionLog(layout.decisions, Clock(now=lambda: 0.0)).record(established)
    _report(layout)
    return layout


def _killed_in_prelude(root: Path) -> SessionLayout:
    """A session directory as a run killed with its machine in PRELUDE leaves it: the root committed, its baseline
    test in flight and so no baseline written, and no report."""

    layout = _ended_before_final(root, baseline=False)
    layout.report.unlink()
    return layout


def _manifest(layout: SessionLayout, **fields: object) -> None:
    """The manifest a run of :func:`_settings` wrote, with ``fields`` written over it: to damage one of them, or to
    record what a run that named an RSI archive would."""

    settings = _settings()
    document = encode(
        SessionManifest(
            code_version=code_version(),
            rule_pack=dict(rule_pack_identity()),
            session_id=layout.session_id,
            started_at=0.0,
            deadline=3600.0,
            settings=settings,
            metric=settings.workload.metric,
            policy_versions={"frontier": "default"},
        )
    )
    _write(layout.manifest, {**document, **fields})


#: What the refusal of a session another tree wrote says, whichever command admits it.
ANOTHER_TREE = "A session is resumed only by the tree that wrote it: finish it under that tree, or start a new session."


def _written_at_another_commit(layout: SessionLayout) -> None:
    """The manifest of ``layout`` as this release wrote it at a commit that is not this tree's."""

    _manifest(layout, code_version={"package": code_version().package, "git_sha": "beef"})


def _write(path: Path, document: dict[str, object]) -> None:
    path.write_text(json.dumps(document), encoding="utf-8")


def _report(layout: SessionLayout, **fields: object) -> None:
    _write(layout.report, {"stop_reason": "time_exhausted", "final": None, **fields})


def _tree(root: Path) -> list[Path]:
    return sorted(root.rglob("*"))


def _killed(layout: SessionLayout, scope: str) -> None:
    """The session killed with the machine it ran on: no report, and this live process recorded under ``scope``."""

    layout.report.unlink()
    record = ProcessRecord(os.getpid(), os.getpgid(0), time.time(), SCHEDULER_BRANCH, ("mb",), scope)
    layout.pids.write_text(f"{json.dumps(asdict(record))}\n", encoding="utf-8")


@pytest.mark.parametrize(
    ("damage", "error"),
    [
        (lambda layout: layout.manifest.unlink(), "is no multi-branch session that ran"),
        (_written_at_another_commit, ANOTHER_TREE),
        (lambda layout: layout.root_recipe.unlink(), "committed no root"),
        (lambda layout: _report(layout, final={"chosen": {"commit": "c9"}}), "already chose c9"),
        (lambda layout: _report(layout, stop_reason="prelude_baseline_failed"), "PRELUDE failed"),
    ],
    ids=["no manifest", "another commit", "no root", "final ran", "prelude failed"],
)
@pytest.mark.usefixtures("ready_environment")
def test_a_session_final_cannot_run_over_exits_two_and_changes_nothing(
    damage: Callable[[SessionLayout], None],
    error: str,
    agent_cli: list[RunSettings],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    layout = _ended_before_final(tmp_path / "MB-20300102T030405Z-0123abcd")
    damage(layout)
    before = _tree(layout.root)

    with pytest.raises(SystemExit) as exc:
        cli.main(["final-only", str(layout.root)])

    assert exc.value.code == cli.EXIT_USAGE
    captured = capsys.readouterr()
    assert error in captured.err and captured.out == ""
    assert agent_cli == [] and _tree(layout.root) == before


@pytest.mark.usefixtures("ready_environment", "agent_cli")
def test_final_only_finishes_a_session_that_was_killed_before_it_could_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    layout = _ended_before_final(tmp_path / "MB-20300102T030405Z-0123abcd")
    _killed(layout, ANOTHER_POD)
    finished: list[PersistedRun] = []

    def final_only(persisted: PersistedRun, ready: cli.ReadySession, **_: object) -> int:
        finished.append(persisted)
        return 1

    monkeypatch.setattr(cli, "final_only", final_only)

    assert cli.main(["final-only", str(layout.root)]) == 1

    [persisted] = finished
    assert (persisted.ended, persisted.settings) == (SessionStopReason.KILLED, _settings())


@pytest.mark.usefixtures("ready_environment")
def test_final_only_over_a_path_that_is_no_directory_exits_two(
    agent_cli: list[RunSettings], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "no-such-session"

    with pytest.raises(SystemExit) as exc:
        cli.main(["final-only", str(missing)])

    assert exc.value.code == cli.EXIT_USAGE
    assert f"{missing} is not a directory" in capsys.readouterr().err
    assert agent_cli == [] and not missing.exists()


def test_a_final_only_holds_the_session_against_a_second_run_and_releases_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    layout = _ended_before_final(tmp_path / "MB-20300102T030405Z-0123abcd")
    persisted = persisted_run(layout.root)

    async def while_it_runs(run: PersistedRun, ready: cli.ReadySession, leg: object, deadline_unix: object) -> int:
        assert layout.final_only_lock.read_text(encoding="utf-8") == f"{os.getpid()}\n"
        before = _tree(layout.root)
        assert cli.final_only(run, ready) == cli.EXIT_BUSY
        assert cli.resume(run, ready, ResumeDeadline(3600.0), None) == cli.EXIT_BUSY
        assert cli.conc_sweep(layout, run.settings, ready) == cli.EXIT_BUSY
        assert _tree(layout.root) == before
        return 0

    monkeypatch.setattr(cli, "_run_leg", while_it_runs)

    assert cli.final_only(persisted, cli.ReadySession(None, None)) == 0  # type: ignore[arg-type]

    captured = capsys.readouterr()
    assert captured.err.count(str(layout.final_only_lock)) == 3
    assert captured.out.count("HYPERLOOM_LAUNCH ") == 1, "a refused run announces nothing"
    assert not layout.final_only_lock.exists()


def test_a_leg_takes_over_the_lock_the_leg_before_it_left_and_holds_the_session_under_its_own_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    layout = _ended_before_final(tmp_path / "MB-20300102T030405Z-0123abcd")
    layout.final_only_lock.write_text("4242\njob-1041\n", encoding="utf-8")
    monkeypatch.setenv("HYPERLOOM_LEG", "job-1042")
    monkeypatch.setenv("HYPERLOOM_LEG_BEFORE", "job-1041")
    persisted = persisted_run(layout.root)  # not refused: the lock is the one the leg before this left

    async def while_it_runs(run: PersistedRun, ready: cli.ReadySession, leg: object, deadline_unix: object) -> int:
        assert layout.final_only_lock.read_text(encoding="utf-8") == f"{os.getpid()}\njob-1042\n"
        return 0

    monkeypatch.setattr(cli, "_run_leg", while_it_runs)

    assert cli.resume(persisted, cli.ReadySession(None, None), ResumeDeadline(3600.0), None) == 0  # type: ignore[arg-type]

    assert not layout.final_only_lock.exists(), "a leg that ends by itself leaves no lock"
    aside = layout.root / "MB-final-only.lock.left-by-job-1041"
    assert aside.read_text(encoding="utf-8") == "4242\njob-1041\n", "the lock it took over is kept, by its leg's name"


def test_a_session_s_first_leg_holds_its_lock_while_it_runs_and_a_session_not_run_in_legs_holds_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    seen: list[str | None] = []

    class Ran:
        """A session that only notes what the session's lock says while it runs."""

        def __init__(self, settings: object, peer_factory: object, host: SessionHost, services: object) -> None:
            self._lock = host.layout.final_only_lock

        async def run(self, cap: object) -> SessionOutcome:
            seen.append(self._lock.read_text(encoding="utf-8") if self._lock.exists() else None)
            return SessionOutcome(SessionStopReason.SIGNAL, None, None, "")

    def announce(layout: SessionLayout, workload: object) -> None:
        return None

    monkeypatch.setattr(cli, "Session", Ran)
    settings = replace(_settings(), stop_after_map=True)  # it starts no specialist, so it has none to reach
    handlers = list(logging.getLogger().handlers)
    try:
        assert asyncio.run(cli._run_session(settings, None, None, announce)) == 1  # type: ignore[arg-type]
        monkeypatch.setenv("HYPERLOOM_LEG", "job-1041")
        assert asyncio.run(cli._run_session(settings, None, None, announce)) == 1  # type: ignore[arg-type]
    finally:
        logging.getLogger().handlers[:] = handlers

    assert seen == [None, f"{os.getpid()}\njob-1041\n"]
    assert not list(tmp_path.rglob("MB-final-only.lock*")), "a leg that ends by itself leaves no lock"


@pytest.mark.parametrize("command", [["final-only"], ["run", "--resume"]], ids=["final-only", "run --resume"])
@pytest.mark.usefixtures("ready_environment")
def test_a_session_that_still_runs_is_busy_not_a_usage_error_and_changes_nothing(
    command: list[str], agent_cli: list[RunSettings], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    layout = _ended_before_final(tmp_path / "MB-20300102T030405Z-0123abcd")
    _killed(layout, local_owner_scope())
    before = _tree(layout.root)

    assert cli.main([*command, str(layout.root)]) == cli.EXIT_BUSY

    captured = capsys.readouterr()
    assert f"is still running as [{os.getpid()}]" in captured.err and "usage:" not in captured.err
    assert captured.out == ""
    assert agent_cli == [] and _tree(layout.root) == before


@pytest.mark.parametrize(
    "command", [["final-only"], ["run", "--resume"], ["conc-sweep"]], ids=["final-only", "run --resume", "conc-sweep"]
)
@pytest.mark.usefixtures("ready_environment")
def test_a_session_another_run_holds_is_busy_before_the_command_sets_its_cards(
    command: list[str], setting_cards: CardsSet, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    layout = _ended_before_final(tmp_path / "MB-20300102T030405Z-0123abcd")
    layout.final_only_lock.write_text("4242\n", encoding="utf-8")
    before = _tree(layout.root)

    assert cli.main([*command, str(layout.root), "--apply-gpu-power-settings"]) == cli.EXIT_BUSY

    assert setting_cards == [], "a busy session answers 3 having changed nothing, its cards included"
    assert f"{layout.final_only_lock} is held, by the pid it names" in capsys.readouterr().err
    assert _tree(layout.root) == before


@pytest.mark.parametrize(
    "command", [["final-only"], ["run", "--resume"], ["conc-sweep"]], ids=["final-only", "run --resume", "conc-sweep"]
)
@pytest.mark.usefixtures("ready_environment")
def test_a_session_this_account_cannot_search_is_a_usage_error_not_a_traceback(
    command: list[str], setting_cards: CardsSet, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The account cannot stat a path in the session's directory or open its manifest, as for a 0700 directory of
    another account's; tests may run as root, which no mode keeps out, so the denials are stood in for."""
    layout = _ended_before_final(tmp_path / "MB-20300102T030405Z-0123abcd")
    stat = os.stat

    def denied_inside(path: str | os.PathLike[str] | int, **kwargs: bool) -> os.stat_result:
        if not isinstance(path, int) and Path(path).parent == layout.root:
            raise PermissionError(13, "Permission denied", os.fspath(path))
        return stat(path, **kwargs)

    def unreadable(path: Path) -> NoReturn:
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(os, "stat", denied_inside)
    monkeypatch.setattr(resumption, "read_manifest", unreadable)

    with pytest.raises(SystemExit) as exc:
        cli.main([*command, str(layout.root), "--apply-gpu-power-settings"])

    assert exc.value.code == cli.EXIT_USAGE
    assert setting_cards == []


def _launch_line(out: str) -> dict[str, str]:
    """The keys of the one ``HYPERLOOM_LAUNCH`` line in ``out``, as a shell reads them."""

    [line] = [line for line in out.splitlines() if line.startswith("HYPERLOOM_LAUNCH ")]
    return dict(token.split("=", 1) for token in shlex.split(line)[1:])


def _launch_info(layout: SessionLayout) -> dict[str, str]:
    """What a run of this process over the session of :func:`_settings` in ``layout`` tells its launcher."""

    return {
        "event": "launch",
        "pid": str(os.getpid()),
        "session_dir": str(layout.root),
        "session_id": layout.root.name,
        "run_log": str(layout.scheduler_log),
        "manifest": str(layout.root / "MB-manifest.json"),
        "gpu_type": "mi300x",
        "framework": "vllm",
        "model": "/models/Llama-3-8B",
    }


@pytest.mark.usefixtures("ready_environment", "agent_binaries")
def test_a_new_session_tells_its_launcher_which_process_serves_which_directory_before_anything_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    info_file = tmp_path / "launcher" / "state" / "launch.json"
    announced: list[str] = []

    def no_peers(*args: object, **kwargs: object) -> object:
        announced.append(capsys.readouterr().out)
        raise PeersUnavailable("no peer was built")

    monkeypatch.setattr(cli, "ready_session", lambda workload, load, **_: cli.ReadySession(None, None))
    monkeypatch.setattr(cli, "require_specialist_reach", lambda branches: None)
    monkeypatch.setattr(cli, "Session", no_peers)
    handlers = list(logging.getLogger().handlers)

    try:
        assert cli.main(["run", *WORKLOAD_ARGS, "--launch-info-file", str(info_file)]) == cli.EXIT_FAILED
    finally:
        for handler in set(logging.getLogger().handlers) - set(handlers):
            logging.getLogger().removeHandler(handler)

    [out] = announced
    [session_dir] = (tmp_path / "Llama-3-8B").iterdir()
    assert out.splitlines()[0] == str(session_dir)
    assert _launch_line(out) == _launch_info(SessionLayout(session_dir))
    written = json.loads(info_file.read_text(encoding="utf-8"))
    assert {key: str(value) for key, value in written.items()} == _launch_line(out)


@pytest.mark.parametrize(
    "command", [["final-only"], ["run", "--resume"], ["conc-sweep"]], ids=["final-only", "run --resume", "conc-sweep"]
)
@pytest.mark.usefixtures("ready_environment", "agent_binaries")
def test_a_run_over_a_session_tells_its_launcher_once_it_holds_the_session(
    command: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    layout = _ended_before_final(tmp_path / "MB-20300102T030405Z-0123abcd")
    info_file = tmp_path / "launch.json"
    held: list[bool] = []

    async def run_leg(*_: object) -> int:
        held.append(layout.final_only_lock.exists())
        return 0

    async def sweep_closed(*_: object) -> dict[str, str]:
        held.append(layout.final_only_lock.exists())
        return {"status": "succeeded"}

    monkeypatch.setattr(cli, "ready_session", lambda workload, load, **_: cli.ReadySession(None, None))
    monkeypatch.setattr(cli, "require_specialist_reach", lambda branches: None)
    monkeypatch.setattr(cli, "_run_leg", run_leg)
    monkeypatch.setattr(cli, "sweep_closed", sweep_closed)

    assert cli.main([*command, str(layout.root), "--launch-info-file", str(info_file)]) == 0

    out = capsys.readouterr().out
    assert held == [True]
    assert _launch_line(out) == _launch_info(layout)
    assert json.loads(info_file.read_text(encoding="utf-8"))["pid"] == os.getpid()


@pytest.mark.usefixtures("ready_environment", "agent_binaries")
def test_run_resume_takes_up_a_stop_after_map_session_a_leg_handed_over_and_asks_no_specialist_reach(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its map is not made yet, so the next leg makes it. Such a session starts no specialist, so its first leg asked
    for no reach of theirs, and the leg that takes it up asks for none either."""

    layout = _ended_before_final(tmp_path / "MB-20300102T030405Z-0123abcd")
    _manifest(layout, settings=encode(replace(_settings(), stop_after_map=True)))
    _report(layout, stop_reason=SessionStopReason.LEG_TIME_EXHAUSTED.value)
    taken_up: list[SessionStopReason] = []

    async def run_leg(persisted: PersistedRun, *_: object) -> int:
        taken_up.append(persisted.ended)
        return 0

    def no_reach(branches: Path) -> None:
        raise cli.EnvironmentIncomplete("the specialists' account cannot reach the session")

    monkeypatch.setattr(cli, "ready_session", lambda workload, load, **_: cli.ReadySession(None, None))
    monkeypatch.setattr(cli, "require_specialist_reach", no_reach)
    monkeypatch.setattr(cli, "_run_leg", run_leg)

    assert cli.main(["run", "--resume", str(layout.root)]) == 0

    assert taken_up == [SessionStopReason.LEG_TIME_EXHAUSTED]


@pytest.mark.usefixtures("ready_environment")
def test_a_conc_sweep_of_a_directory_no_multibranch_session_ran_in_is_refused_as_usage(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A directory with no session manifest: the sweep says so in one line."""

    with pytest.raises(SystemExit) as refused:
        cli.main(["conc-sweep", str(tmp_path)])

    assert refused.value.code == cli.EXIT_USAGE
    assert f"error: {tmp_path} is no multi-branch session that ran" in capsys.readouterr().err


@pytest.mark.usefixtures("ready_environment", "agent_binaries")
def test_a_conc_sweep_calls_no_llm_so_it_runs_without_llm_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    layout = _ended_before_final(tmp_path / "MB-20300102T030405Z-0123abcd")
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    monkeypatch.setattr(model_catalog, "_probe_llm_catalog", lambda **_: None)
    swept: list[Path] = []

    async def sweep_closed(swept_layout: SessionLayout, *_: object) -> dict[str, str]:
        swept.append(swept_layout.root)
        return {"status": "succeeded"}

    monkeypatch.setattr(cli, "ready_session", lambda workload, load, **_: cli.ReadySession(None, None))
    monkeypatch.setattr(cli, "sweep_closed", sweep_closed)

    assert cli.main(["conc-sweep", str(layout.root)]) == 0

    assert swept == [layout.root]


@pytest.mark.usefixtures("ready_environment")
def test_final_only_finishes_the_session_on_the_settings_its_manifest_holds(
    agent_cli: list[RunSettings], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setenv("USER_DATA_PATH", str(workspace))
    layout = _ended_before_final(tmp_path / "MB-20300102T030405Z-0123abcd")

    assert cli.main(["final-only", str(layout.root)]) == 0

    assert agent_cli == [_settings()]
    assert not any(workspace.iterdir())


@pytest.mark.parametrize(
    ("damage", "error"),
    [
        (lambda layout: layout.manifest.unlink(), "is no multi-branch session that ran"),
        (_written_at_another_commit, ANOTHER_TREE),
        (lambda layout: _report(layout, final={"chosen": {"commit": "c9"}}), "already chose c9"),
        (lambda layout: _report(layout, stop_reason="prelude_baseline_failed"), "PRELUDE failed"),
        (lambda layout: _manifest(layout, settings=encode(replace(_settings(), stop_after_map=True))), "its map"),
        (lambda layout: layout.runner_source.mkdir(), "a grant's sandboxes"),
        (lambda layout: layout.decisions.unlink(), "recorded no baseline to resume from"),
    ],
    ids=[
        "no manifest",
        "another commit",
        "final ran",
        "prelude failed",
        "stop after map",
        "measured in a grant",
        "no baseline decision",
    ],
)
@pytest.mark.usefixtures("ready_environment")
def test_a_session_resume_cannot_continue_exits_two_and_changes_nothing(
    damage: Callable[[SessionLayout], None],
    error: str,
    agent_cli: list[RunSettings],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    layout = _ended_before_final(tmp_path / "session")
    damage(layout)
    before = _tree(layout.root)

    with pytest.raises(SystemExit) as exc:
        cli.main(["run", "--resume", str(layout.root)])

    assert exc.value.code == cli.EXIT_USAGE
    captured = capsys.readouterr()
    assert error in captured.err and captured.out == ""
    assert agent_cli == [] and _tree(layout.root) == before


@pytest.mark.usefixtures("ready_environment")
def test_a_resume_of_a_path_that_is_no_directory_exits_two(
    agent_cli: list[RunSettings], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "no-such-session"

    with pytest.raises(SystemExit) as exc:
        cli.main(["run", "--resume", str(missing)])

    assert exc.value.code == cli.EXIT_USAGE
    assert f"{missing} is not a directory" in capsys.readouterr().err
    assert agent_cli == [] and not missing.exists()


@pytest.mark.usefixtures("ready_environment")
def test_a_hand_off_time_that_is_no_time_is_a_usage_error_before_anything_runs(
    agent_cli: list[RunSettings], monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    monkeypatch.setenv("HYPERLOOM_LEG_UNTIL", "in an hour")

    with pytest.raises(SystemExit) as exc:
        cli.main(["run", *WORKLOAD_ARGS])

    assert exc.value.code == cli.EXIT_USAGE and agent_cli == []
    assert "HYPERLOOM_LEG_UNTIL='in an hour' is no time" in capsys.readouterr().err


def test_no_conc_sweep_follows_a_session_its_leg_handed_over() -> None:
    asked = replace(_settings(), conc_sweep=True)

    def after(reason: SessionStopReason) -> bool:
        return cli._sweeps_after(asked, SessionOutcome(reason, None, None, ""))

    assert after(SessionStopReason.TIME_EXHAUSTED)
    assert not after(SessionStopReason.LEG_TIME_EXHAUSTED) and not after(SessionStopReason.SIGNAL)
    unasked = replace(asked, conc_sweep=False)
    assert not cli._sweeps_after(unasked, SessionOutcome(SessionStopReason.TIME_EXHAUSTED, None, None, ""))


@pytest.mark.usefixtures("ready_environment")
def test_a_resume_refused_once_the_session_is_built_exits_one_with_its_reason(
    agent_cli: list[RunSettings], monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    layout = _ended_before_final(tmp_path / "session")
    why = "the session's baseline was measured in another image; finish it with final-only, or start a new session"

    def refused(*_leg: object) -> int:
        raise ResumeRefused(why)

    monkeypatch.setattr(cli, "resume", refused)

    assert cli.main(["run", "--resume", str(layout.root)]) == cli.EXIT_FAILED

    captured = capsys.readouterr()
    assert f"cannot run a session, {why}" in captured.err and captured.out == ""
    assert agent_cli == []


@pytest.mark.usefixtures("ready_environment")
def test_a_resume_takes_no_other_run_option(
    agent_cli: list[RunSettings], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    layout = _ended_before_final(tmp_path / "session")

    with pytest.raises(SystemExit) as exc:
        cli.main(["run", "--resume", str(layout.root), "--tp", "2", "--max-hours", "3"])

    assert exc.value.code == cli.EXIT_USAGE
    beside_resume = "--extend-hours, -v, --launch-info-file, --degraded-kb and --apply-gpu-power-settings"
    assert f"no other option but {beside_resume}; given: tp, max_hours" in capsys.readouterr().err
    beside = ["--tp", "2", "--launch-info-file", str(tmp_path / "launch.json"), "-v", "--extend-hours", "1"]
    with pytest.raises(SystemExit):
        cli.main(["run", "--resume", str(layout.root), *beside])
    assert "; given: tp\n" in capsys.readouterr().err
    assert agent_cli == []


@pytest.mark.usefixtures("ready_environment")
def test_a_resume_refuses_a_latency_budget_beside_the_one_its_session_recorded(
    agent_cli: list[RunSettings], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    layout = _ended_before_final(tmp_path / "session")

    with pytest.raises(SystemExit) as exc:
        cli.main(["run", "--resume", str(layout.root), "--max-latency-ms", "900"])

    assert exc.value.code == cli.EXIT_USAGE
    assert "; given: max_latency_ms" in capsys.readouterr().err
    assert agent_cli == []


@pytest.mark.parametrize(
    ("argv", "error"),
    [
        (["--resume", "{session}", "--extend-hours", "0"], "expected a positive number of hours, got 0"),
        (["--resume", "{session}", "--extend-hours", "-1"], "expected a positive number of hours, got -1"),
        (["--resume", "{session}", "--extend-hours", "nan"], "expected a positive number of hours, got nan"),
        ([*WORKLOAD_ARGS, "--extend-hours", "1"], "it is given beside --resume only"),
    ],
    ids=["zero", "negative", "not finite", "without --resume"],
)
@pytest.mark.usefixtures("ready_environment")
def test_extend_hours_is_a_positive_number_of_hours_given_beside_resume(
    argv: list[str], error: str, agent_cli: list[RunSettings], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    layout = _ended_before_final(tmp_path / "session")
    before = _tree(layout.root)

    with pytest.raises(SystemExit) as exc:
        cli.main(["run", *(arg.format(session=layout.root) for arg in argv)])

    assert exc.value.code == cli.EXIT_USAGE
    assert error in capsys.readouterr().err
    assert agent_cli == [] and _tree(layout.root) == before


@pytest.mark.usefixtures("ready_environment")
def test_extend_hours_is_refused_for_a_session_with_no_time_limit(
    agent_cli: list[RunSettings], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    layout = _ended_before_final(tmp_path / "session")
    _manifest(layout, settings=encode(replace(_settings(), max_hours=0.0)))
    before = _tree(layout.root)

    with pytest.raises(SystemExit) as exc:
        cli.main(["run", "--resume", str(layout.root), "--extend-hours", "1"])

    assert exc.value.code == cli.EXIT_USAGE
    assert "has no time limit (--max-hours 0), so --extend-hours has nothing to extend" in capsys.readouterr().err
    assert agent_cli == [] and _tree(layout.root) == before


@pytest.mark.parametrize(
    ("deadline", "extend", "warning"),
    [
        (3600.0, ["--extend-hours", "1.5"], None),
        (30.0, [], "has no EXPLORE and goes straight to FINAL: give --extend-hours"),
        (0.0, [], "ends at once as time_exhausted, with no EXPLORE and no FINAL: give --extend-hours"),
    ],
    ids=["extended", "left less than FINAL's reserve", "deadline passed"],
)
@pytest.mark.usefixtures("ready_environment")
def test_a_resume_says_the_deadline_it_runs_up_to_and_warns_when_that_leaves_explore_no_time(
    deadline: float,
    extend: list[str],
    warning: str | None,
    agent_cli: list[RunSettings],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    layout = _ended_before_final(tmp_path / "session")
    _manifest(layout, deadline=deadline)

    before = time.time()
    with caplog.at_level(logging.INFO, logger=resumption.__name__):
        assert cli.main(["run", "--resume", str(layout.root), *extend]) == 0

    extended = 5400.0 if extend else 0.0
    [until] = RESUMED_TO
    assert deadline + extended + before <= until <= deadline + extended + time.time()
    assert EXTENDED_SECONDS == [extended]
    [summary, *warnings] = [record for record in caplog.records if record.name == resumption.__name__]
    assert f"and {extended / 3600:.2f} h by --extend-hours, which leaves it {(deadline + extended) / 3600:.2f} h" in (
        summary.getMessage()
    )
    assert [record.levelname for record in warnings] == ["WARNING"] * (warning is not None)
    assert (warning or "") in "".join(record.getMessage() for record in warnings)


def test_run_without_resume_still_requires_the_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))

    with pytest.raises(SystemExit) as exc:
        cli.main(["run"])

    assert exc.value.code == cli.EXIT_USAGE
    assert "the following arguments are required: --model" in capsys.readouterr().err
    assert not any(tmp_path.iterdir())


def _installed(monkeypatch: pytest.MonkeyPatch, *frameworks: str) -> None:
    """This machine holds the packages of ``frameworks`` alone."""

    def locate(layout: ComponentLayoutSpec) -> PackageBase:
        if layout.import_name not in frameworks:
            raise UnsupportedComponentError(f"package {layout.import_name} is not installed in this image")
        return PackageBase(layout.import_name, Path("/site-packages") / layout.import_name, None, None)

    monkeypatch.setattr(compile_module, "locate_installed_package", locate)


@pytest.mark.usefixtures("ready_environment")
def test_a_run_given_only_the_model_takes_the_defaults_and_what_the_machine_checkpoint_and_recipe_tell(
    agent_cli: list[RunSettings], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The framework is the one whose package this machine holds, the precision the checkpoint's, the GPU type this
    machine's cards', and the TP and EP those of the base launch the recipe sources resolve on its eight cards."""
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    monkeypatch.delenv("MAX_MODEL_LEN", raising=False)
    _installed(monkeypatch, "vllm")
    (Path(os.environ["HL_MODEL_BASE"]) / "Llama-3-8B" / "config.json").write_text('{"torch_dtype": "bfloat16"}')
    asked: list[SessionLaunch] = []

    def recipe(launch: SessionLaunch) -> BaseLaunch:
        asked.append(launch)
        return base_record(query=replace(base_record().query, tp=None), topology=Topology(tp=8, ep=8))

    monkeypatch.setattr(run_defaults, "resolve_server_base", recipe)

    with caplog.at_level(logging.INFO):
        assert cli.main(["run", "--model", "/models/Llama-3-8B"]) == 0

    [launch] = asked
    assert (launch.framework, launch.tp, launch.ep, launch.gpus) == ("vllm", None, None, 8)
    [settings] = agent_cli
    workload = settings.workload
    assert (workload.kind, workload.framework, workload.tp, workload.ep, workload.conc) == (
        WorkloadKind.INFERENCEX,
        "vllm",
        8,
        8,
        DEFAULT_CONC,
    )
    assert (workload.inferencex.isl, workload.inferencex.osl) == (DEFAULT_ISL, DEFAULT_OSL)
    assert (workload.precision, workload.gpu_type) == ("bf16", "mi355x")
    assert (
        "workload: workload=inferencex (default), framework=vllm (detected), tp=8 (detected), ep=8 (detected),"
        f" conc={DEFAULT_CONC} (default), isl={DEFAULT_ISL} (default), osl={DEFAULT_OSL} (default),"
        " precision=bf16 (detected), gpu-type=mi355x (detected)"
    ) in caplog.text


@pytest.mark.parametrize(("installed", "found"), [((), "none"), (("sglang", "vllm"), "sglang, vllm")])
@pytest.mark.usefixtures("ready_environment")
def test_a_framework_this_machine_does_not_tell_must_be_given_before_anything_is_created(
    installed: tuple[str, ...],
    found: str,
    agent_cli: list[RunSettings],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    _installed(monkeypatch, *installed)

    with pytest.raises(SystemExit) as exc:
        cli.main(["run", *_without(WORKLOAD_ARGS, "--framework")])

    assert exc.value.code == cli.EXIT_USAGE
    assert (
        f"the framework cannot be told from the packages this machine holds ({found}); pass --framework"
        in capsys.readouterr().err
    )
    assert agent_cli == [] and not any(tmp_path.iterdir())


@pytest.mark.parametrize("config", [None, {"architectures": ["LlamaForCausalLM"]}], ids=["unreadable", "names-none"])
@pytest.mark.usefixtures("ready_environment")
def test_a_precision_the_checkpoint_does_not_tell_must_be_given_before_anything_is_created(
    config: dict[str, object] | None,
    agent_cli: list[RunSettings],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    if config is not None:
        (Path(os.environ["HL_MODEL_BASE"]) / "Llama-3-8B" / "config.json").write_text(json.dumps(config))

    with pytest.raises(SystemExit) as exc:
        cli.main(["run", *_without(WORKLOAD_ARGS, "--precision")])

    assert exc.value.code == cli.EXIT_USAGE
    assert (
        "the checkpoint of /models/Llama-3-8B names no precision this machine can read (no config.json, or none in"
        " it); pass --precision" in capsys.readouterr().err
    )
    assert agent_cli == [] and not any(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("config", "given", "precision", "warned"),
    [
        ({"quantization_config": {"quant_method": "fp8"}}, [], "fp8", False),
        ({"dtype": "float16"}, [], "fp16", False),
        ({"quantization_config": {"quant_method": "fp8"}}, ["--precision", "fp4"], "fp4", True),
    ],
    ids=["quantized", "dtype", "given"],
)
def test_a_run_takes_its_precision_from_the_checkpoint_unless_it_is_given(
    config: dict[str, object],
    given: list[str],
    precision: str,
    warned: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The checkpoint is read where the session serves it from: an id found under ``HL_MODEL_BASE`` here."""
    (tmp_path / "Llama-3-8B").mkdir()
    (tmp_path / "Llama-3-8B" / "config.json").write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setenv("HL_MODEL_BASE", str(tmp_path))
    argv = ["run", "--model", "/models/Llama-3-8B", "--framework", "vllm", "--tp", "1", "--gpu-type", "mi355x", *given]

    settings = cli_options.settings_from(cli_options.build_parser().parse_args(argv))

    assert settings.workload.precision == precision
    assert ("--precision fp4 is kept, though the checkpoint's config names fp8" in caplog.text) is warned


def test_an_agentx_workload_is_the_default_when_the_operator_switches_agentx_on_and_needs_its_conc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(AGENTX_ENV, "1")
    parse = cli_options.build_parser().parse_args
    model = ["run", *_without(_without(AGENTX_ARGS, "--workload"), "--conc")]

    with pytest.raises(ValueError, match="--conc is required for an agentx workload"):
        cli_options.settings_from(parse(model))
    workload = cli_options.settings_from(parse([*model, "--conc", "8"])).workload

    assert (workload.kind, workload.conc, workload.inferencex) == (WorkloadKind.AGENTX, 8, None)


def test_a_scriptable_workload_takes_the_one_concurrency_its_script_runs_at() -> None:
    workload = _settings(workload=_without(SCRIPTABLE_ARGS, "--conc")).workload

    assert (workload.kind, workload.conc) == (WorkloadKind.SCRIPTABLE, 1)


def test_a_base_launch_record_gives_the_framework_workload_and_topology_the_run_does_not_name(tmp_path: Path) -> None:
    """Whatever packages this machine holds: the record names the framework."""
    record = str(write_record(tmp_path / "base_launch.json"))
    parse = cli_options.build_parser().parse_args
    run = ["run", *_without(_without(_without(RECORD_ARGS, "--framework"), "--workload"), "--tp")]
    run += ["--reference-script", record]

    workload = cli_options.settings_from(parse(run)).workload

    assert (workload.framework, workload.kind, workload.tp, workload.ep) == ("vllm", WorkloadKind.AGENTX, 2, 1)
    with pytest.raises(ValueError, match="the query asks for tp 4, the launch runs 2"):
        cli_options.settings_from(parse([*run, "--tp", "4"]))
    for option, given, recorded in (("--framework", "sglang", "vllm"), ("--workload", "inferencex", "agentx")):
        with pytest.raises(
            ValueError,
            match=f"{option} {given} is not the {recorded} the base launch record --reference-script names was resolved",
        ):
            cli_options.settings_from(parse([*run, option, given]))


@pytest.mark.usefixtures("ready_environment")
def test_a_gpu_type_this_machine_cannot_tell_must_be_given_before_anything_is_created(
    agent_cli: list[RunSettings], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))

    def no_cards() -> NoReturn:
        raise ValueError("amd-smi describes no card")

    monkeypatch.setattr(gpu_card, "read_cards", no_cards)

    with pytest.raises(SystemExit) as exc:
        cli.main(["run", *_without(WORKLOAD_ARGS, "--gpu-type")])

    assert exc.value.code == cli.EXIT_USAGE
    err = capsys.readouterr().err
    assert "this machine's GPU type cannot be read" in err and "pass --gpu-type" in err
    assert agent_cli == [] and not any(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("gfx", "label"), [("gfx950", "mi355x"), ("gfx1201", None)], ids=["known-target", "unknown-target"]
)
def test_a_card_named_by_its_family_alone_is_told_by_its_gfx_target(
    gfx: str, label: str | None, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    card = gpu_card.GpuCard("AMD Radeon Graphics", "75a3", gfx, 256, 294912, None, None)
    monkeypatch.setattr(run_defaults, "machine_cards", lambda: (0,))
    monkeypatch.setattr(gpu_card, "read_cards", lambda: [card])

    if label is None:
        with pytest.raises(ValueError, match="cannot be told from its card, AMD Radeon Graphics .*pass --gpu-type"):
            run_defaults.ThisMachine().gpu_type()
    else:
        assert run_defaults.ThisMachine().gpu_type() == label
        assert f"carries no model name; its GPU type is taken as '{label}'" in caplog.text


def test_a_card_named_by_its_board_is_told_without_a_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    card = gpu_card.GpuCard("AMD Instinct MI355X", "75a3", "gfx950", 256, 294912, None, None)
    monkeypatch.setattr(run_defaults, "machine_cards", lambda: (0,))
    monkeypatch.setattr(gpu_card, "read_cards", lambda: [card])

    assert run_defaults.ThisMachine().gpu_type() == "mi355x"
    assert "carries no model name" not in caplog.text


@pytest.mark.usefixtures("ready_environment")
def test_a_hosted_measurement_reads_no_gpu_type_off_this_machine(
    handed: Started, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["run", *_without(WORKLOAD_ARGS, "--gpu-type"), "--measurement", "hosted"])

    assert exc.value.code == cli.EXIT_USAGE
    assert (
        "--gpu-type is required where the session does not measure on this machine's cards" in capsys.readouterr().err
    )
    assert not handed.sessions


@pytest.mark.usefixtures("ready_environment")
def test_a_resume_continues_the_session_on_the_settings_its_manifest_holds(
    agent_cli: list[RunSettings], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setenv("USER_DATA_PATH", str(workspace))
    layout = _ended_before_final(tmp_path / "session")
    _killed(layout, ANOTHER_POD)
    recorded = _settings()

    def no_defaults(*_: object) -> NoReturn:
        raise AssertionError("a resume takes every workload value from its manifest")

    monkeypatch.setattr(cli_options, "fill_run_defaults", no_defaults)

    before = time.time()
    assert cli.main(["run", "--resume", str(layout.root), "-v"]) == 0

    assert agent_cli == [recorded]
    assert not any(workspace.iterdir())
    [deadline] = RESUMED_TO
    assert 3600.0 + before <= deadline <= 3600.0 + time.time(), "the first deadline, moved by the time it was down"


@pytest.mark.parametrize("command", [["run", "--resume"], ["final-only"]], ids=["run --resume", "final-only"])
@pytest.mark.usefixtures("ready_environment")
def test_a_leg_over_a_session_held_to_launch_configuration_runs_held_to_it(
    command: list[str], agent_cli: list[RunSettings], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path / "workspace"))
    layout = _ended_before_final(tmp_path / "session")
    held = replace(_settings(), source_changes=False)
    _manifest(layout, settings=encode(held))

    assert cli.main([*command, str(layout.root)]) == 0

    assert agent_cli == [held], "the manifest's setting, which no option of the leg names"


@pytest.mark.usefixtures("ready_environment")
def test_a_resume_whose_specialists_account_cannot_reach_the_session_is_refused_before_it_runs(
    agent_cli: list[RunSettings], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    layout = _ended_before_final(tmp_path / "session")
    _killed(layout, ANOTHER_POD)
    layout.branches.mkdir()  # as every session makes it
    account = RunAs("hl-specialist", os.getuid(), os.getgid(), (), "/")
    monkeypatch.setattr(specialist_reach, "resolve_launch_isolation", lambda: agent_isolation.AccountIsolation(account))
    monkeypatch.setattr(specialist_reach, "run_as_account", lambda *_: ProbeResult(3, f"search\t{tmp_path}\n"))

    assert cli.main(["run", "--resume", str(layout.root)]) == cli.EXIT_FAILED

    assert agent_cli == [] and RESUMED_TO == [], "not resumed"
    assert f"cannot search {tmp_path}" in capsys.readouterr().err


def test_a_restart_leg_warns_its_conc_sweep_at_the_grants_tests_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    persisted = persisted_run(_ended_before_final(tmp_path / "session").root)
    ends: list[float | None] = []

    async def run_leg(run: PersistedRun, ready: object, leg: object, deadline_unix: float | None) -> int:
        ends.append(deadline_unix)
        return 0

    monkeypatch.setattr(cli, "_run_leg", run_leg)
    grant = GrantEnd(at=10_000.0)

    cli.final_only(persisted, None, restart=True, grant=grant)  # type: ignore[arg-type]
    cli.resume(persisted, None, ResumeDeadline(3600.0), grant)  # type: ignore[arg-type]
    cli.resume(persisted, None, ResumeDeadline(3600.0), None)  # type: ignore[arg-type]

    assert ends == [grant.tests_end_by, grant.tests_end_by, None]


def test_a_hosted_restart_finishes_a_session_before_final_and_sweeps_one_final_chose_in(tmp_path: Path) -> None:
    layout = _ended_before_final(tmp_path / "session")
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    _write(state_dir / "session.json", {"session_dir": str(layout.root)})

    earlier = take_over_earlier_session(state_dir)
    assert earlier.sweep is None and earlier.finish is not None

    _report(layout, final={"chosen": {"commit": "c9"}})
    earlier = take_over_earlier_session(state_dir)
    assert earlier.sweep is not None and earlier.sweep.root == layout.root and earlier.finish is None

    write_skipped(layout, _settings().workload, NO_OPTIMIZATION)
    with pytest.raises(ValueError, match="already chose c9"):
        take_over_earlier_session(state_dir)


def _hosted_ended_before_final(root: Path) -> PersistedRun:
    """A session measured in a grant's sandboxes, killed with the container it ran in, as a restart of the run in
    another container reads it back: its last decision at 0 and its deadline at 3600."""

    layout = _ended_before_final(root)
    layout.runner_source.mkdir()
    _killed(layout, ANOTHER_POD)
    state_dir = root.parent / "state"
    state_dir.mkdir()
    (state_dir / "session.json").write_text(json.dumps({"session_dir": str(root)}), encoding="utf-8")
    persisted = take_over_earlier_session(state_dir).finish
    assert persisted is not None
    return persisted


@pytest.mark.parametrize(
    ("baseline_decision", "now", "error"),
    [
        (False, 0.0, "recorded no baseline to resume from"),
        (True, 3600.0, "used its budget, which ended 0 s ago"),
    ],
    ids=["no baseline decision", "budget used"],
)
def test_a_hosted_restart_refuses_a_resume_it_should_finish_instead(
    baseline_decision: bool, now: float, error: str, tmp_path: Path
) -> None:
    persisted = _hosted_ended_before_final(tmp_path / "session")
    if not baseline_decision:
        persisted.layout.decisions.write_text("", encoding="utf-8")
    before = _tree(persisted.layout.root)

    with pytest.raises(ResumeRefused, match=error):
        hosted_resume_deadline(persisted, now)

    assert _tree(persisted.layout.root) == before


#: A grant of four GPUs that has a day left.
GRANT = {"max_sandboxes": 4, "max_gpus": 4, "gpu_hours": 100, "max_runtime_sec": 86400}
#: A template list with a ``dev`` template of :data:`WORKLOAD_ARGS`' TP, which a session that lends dev sandboxes needs.
TEMPLATES_WITH_DEV = {"measurement": {"2": "ar-01ja-measurement"}, "dev": {"2": "ar-01ja-dev"}}
#: The campaign spec of :data:`WORKLOAD_ARGS` as a multibranch run, as a host injects it.
SPEC: dict[str, object] = {
    "schema": "hyperloom.campaign-spec/v1",
    "flow": "multibranch",
    "model": {"path": "/models/Llama-3-8B"},
    "framework": {"name": "vllm", "image": IMAGE[0]},
    "hardware": {"gpu_type": "mi300x", "tp": 2},
    "workload": {"conc": 16, "isl": 1024, "osl": 512, "precision": "fp8"},
    "objective": {"target_gain_pct": 10},
    "budget": {"max_hours": 2, "max_gpu_hours": 12, "max_llm_usd": 40},
    "placement": {"profile": "hosted-gpu", "max_parallel_tests": 1},
    "multibranch": {"workload": "inferencex", "max_branches": 3},
}
#: The ``run`` options the same session is spelled with on the command line.
SPEC_RUN_ARGS = (
    "--max-hours", "2", "--max-gpu-hours", "12", "--max-llm-usd", "40", "--max-branches", "3",
    "--max-parallel-tests", "1",
)  # fmt: skip


@dataclass
class Host:
    """A host's inputs to ``hosted run``: its state directory, the workspace sessions are created in, and the delay of
    every grant stop armed."""

    state_dir: Path
    workspace: Path
    spec_file: Path
    stops: list[float]

    def exit_document(self) -> dict[str, object]:
        return json.loads((self.state_dir / "exit.json").read_text(encoding="utf-8"))

    def started(self, seconds_ago: float) -> None:
        stamp = datetime.now(timezone.utc) - timedelta(seconds=seconds_ago)
        os.environ["HYPERLOOM_RUN_CREATED_AT"] = stamp.isoformat()

    def spec(self, **sections: object) -> None:
        self.spec_file.write_text(json.dumps({**SPEC, **sections}), encoding="utf-8")


#: The hosting layer a host names: its bubblewrap is ``bin/bwrap`` there.
LAYER = "/opt/layer"
LAYER_BWRAP = f"{LAYER}/bin/bwrap"
DENIED = "bwrap: setting up uid map: Permission denied"


@dataclass
class Bubblewrap:
    """A stand-in for bubblewrap's probe: every binary passes unless ``problems`` says otherwise (``transient`` for a
    probe that gave no answer in time); ``asked`` records each binary probed."""

    problems: tuple[str, ...] = ()
    transient: bool = False
    asked: list[str | None] | None = None

    def __call__(self, path: str | None, *_: object) -> BwrapProbe:
        self.asked = [*(self.asked or []), path]
        return BwrapProbe(path, (0, 13, 1), self.problems, transient=self.transient)


@pytest.fixture(autouse=True)
def bubblewrap(monkeypatch: pytest.MonkeyPatch) -> Bubblewrap:
    """A process no hosted run has marked, whose bubblewrap is the stand-in: no test here launches a real sandbox."""

    stand_in = Bubblewrap()
    monkeypatch.setattr(agent_isolation, "_STATE", agent_isolation._Process())
    monkeypatch.setattr(bwrap_module, "_PROBES", {})
    monkeypatch.setattr(bwrap_module, "_probe", stand_in)
    return stand_in


@pytest.fixture
def host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Host:
    """The inputs a host injects into a run created ten minutes ago, the grant stop recorded rather than armed."""

    state_dir, workspace = tmp_path / "state", tmp_path / "workspace"
    state_dir.mkdir()
    workspace.mkdir()
    given = Host(state_dir, workspace, tmp_path / "spec.json", [])
    given.spec()
    for name, value in {
        "HYPERLOOM_INPUT_FILE": str(given.spec_file),
        "HYPERLOOM_RUN_ID": "run-1",
        "HYPERLOOM_STATE_DIR": str(state_dir),
        "HYPERLOOM_GRANT_LIMITS": json.dumps(GRANT),
        "E2B_API_URL": "http://service.invalid",
        "E2B_SANDBOX_URL": "http://sandboxes.invalid",
        "HYPERLOOM_SANDBOX_KEY_MEASUREMENT": "m-key-000000000000",
        "HYPERLOOM_SANDBOX_TEMPLATES": json.dumps({"measurement": {"2": "ar-01ja-measurement"}}),
        "HYPERLOOM_SOURCE_REPO": "AMD-AGI/Hyperloom",
        "HYPERLOOM_SOURCE_SHA": "c" * 40,
        "USER_DATA_PATH": str(workspace),
        "HYPERLOOM_RUNNER_CACHE": str(tmp_path / "runner-cache"),
        "HYPERLOOM_HOST_LAYER": LAYER,
    }.items():
        monkeypatch.setenv(name, value)
    for name in ("HYPERLOOM_MCP_PORT", "HYPERLOOM_MCP_TOKEN", "HYPERLOOM_EVENTS_DIR"):
        monkeypatch.delenv(name, raising=False)
    given.started(seconds_ago=600)
    monkeypatch.setattr(cli, "arm_grant_stop", given.stops.append)
    return given


def _session_ending(stop_reason: str | None, returncode: int) -> Callable[..., int]:
    """A session that creates its directory in the workspace, reports it, and ends with ``returncode`` after a CLOSE
    that reported ``stop_reason``, or without a CLOSE when it is ``None``."""

    def run_session(
        settings: RunSettings, peer_factory: object, services: object, announce: Callable, *_: object
    ) -> int:
        layout = create_session(Path(os.environ["USER_DATA_PATH"]), settings.workload.model_basename, Clock())
        announce(layout, settings.workload)
        if stop_reason is not None:
            _report(layout, stop_reason=stop_reason)
            return returncode
        raise CacheBuildError(f"{'c' * 40} is not a commit of the source")

    return run_session


@pytest.mark.usefixtures("ready_environment")
def test_a_hosted_spec_runs_the_session_the_same_options_of_run_would(
    host: Host, agent_cli: list[RunSettings], isolated_launches: LaunchesAsked, monkeypatch: pytest.MonkeyPatch
) -> None:
    on_the_command_line = _settings(*SPEC_RUN_ARGS)
    monkeypatch.setattr(local_peers, "machine_cards", _no_local_cards)

    assert cli.main(["hosted", "run"]) == 0

    assert agent_cli == [on_the_command_line]
    assert isolated_launches == [False], "its start checks the launches on this host of a run measured elsewhere"
    assert "HYPERLOOM_SANDBOX_KEY_MEASUREMENT" not in os.environ, "no child process inherits a host credential"


@pytest.mark.usefixtures("ready_environment")
def test_a_hosted_spec_names_its_gpu_type_in_any_case(
    host: Host, agent_cli: list[RunSettings], monkeypatch: pytest.MonkeyPatch
) -> None:
    host.spec(hardware={"gpu_type": "MI355X", "tp": 2})
    on_the_command_line = _settings(*SPEC_RUN_ARGS, "--gpu-type", "mi355x")
    monkeypatch.setattr(local_peers, "machine_cards", _no_local_cards)

    assert cli.main(["hosted", "run"]) == 0

    assert agent_cli == [on_the_command_line]


@pytest.mark.usefixtures("ready_environment")
def test_a_hosted_inferencex_spec_runs_its_session_at_the_hardware_ep_it_names(
    host: Host, agent_cli: list[RunSettings], monkeypatch: pytest.MonkeyPatch
) -> None:
    host.spec(hardware={"gpu_type": "mi300x", "tp": 2, "ep": 2})
    on_the_command_line = _settings(*SPEC_RUN_ARGS, "--ep", "2")
    monkeypatch.setattr(local_peers, "machine_cards", _no_local_cards)

    assert cli.main(["hosted", "run"]) == 0

    assert agent_cli == [on_the_command_line]
    assert on_the_command_line.workload.ep == 2


@pytest.mark.usefixtures("ready_environment")
def test_a_restarted_hosted_run_checks_its_agents_isolation_before_it_finishes_the_earlier_session(
    host: Host, agent_cli: list[RunSettings], bubblewrap: Bubblewrap, tmp_path: Path
) -> None:
    layout = _ended_before_final(tmp_path / "MB-earlier-session")
    (host.state_dir / "session.json").write_text(json.dumps({"session_dir": str(layout.root)}), encoding="utf-8")
    bubblewrap.problems = (DENIED,)

    assert cli.main(["hosted", "run"]) == cli.EXIT_FAILED

    assert str(host.exit_document()["error"]).startswith("agents cannot be isolated on this host: ")
    assert agent_cli == [], "the earlier session is left as it was"


@pytest.mark.parametrize(
    ("name", "value", "named"),
    [
        ("HYPERLOOM_RUNNER_CACHE", None, "HYPERLOOM_RUNNER_CACHE is not set to an absolute path"),
        ("HYPERLOOM_RUNNER_CACHE", "", "HYPERLOOM_RUNNER_CACHE is not set to an absolute path"),
        ("HYPERLOOM_RUNNER_CACHE", "runner-cache", "HYPERLOOM_RUNNER_CACHE is not set to an absolute path"),
        (ARCHIVE_ENV, None, f"{ARCHIVE_ENV} is not set"),
    ],
)
@pytest.mark.usefixtures("ready_environment")
def test_a_hosted_run_without_its_shared_storage_ends_for_good_naming_the_variable(
    name: str, value: str | None, named: str, host: Host, agent_cli: list[RunSettings], monkeypatch: pytest.MonkeyPatch
) -> None:
    if value is None:
        monkeypatch.delenv(name)
    else:
        monkeypatch.setenv(name, value)

    assert cli.main(["hosted", "run"]) == cli.EXIT_FAILED

    document = host.exit_document()
    assert (document["final"], document["returncode"]) == (True, cli.EXIT_FAILED)
    assert named in str(document["error"])
    assert agent_cli == [] and not any(host.workspace.iterdir())


@pytest.mark.usefixtures("ready_environment")
def test_a_hosted_spec_lends_dev_sandboxes_and_runs_agents_with_the_grants_dev_key(
    host: Host, agent_cli: list[RunSettings], monkeypatch: pytest.MonkeyPatch
) -> None:
    host.spec(multibranch={**SPEC["multibranch"], "dev_leases": 2, "autonomous_agents": ["/agents/a", "/agents/b"]})
    monkeypatch.setenv("HYPERLOOM_SANDBOX_KEY_DEV", "dev-key-0123456789")
    monkeypatch.setenv("HYPERLOOM_SANDBOX_TEMPLATES", json.dumps(TEMPLATES_WITH_DEV))
    agents = ("--autonomous-agent", "/agents/a", "--autonomous-agent", "/agents/b")
    on_the_command_line = _settings(*SPEC_RUN_ARGS, "--dev-leases", "2", *agents)
    monkeypatch.setattr(local_peers, "machine_cards", _no_local_cards)

    assert cli.main(["hosted", "run"]) == 0

    assert agent_cli == [on_the_command_line]


@pytest.mark.parametrize(
    ("changed", "named"),
    [
        (
            {"HYPERLOOM_SANDBOX_TEMPLATES": json.dumps({"measurement": {"2": "ar-01ja-measurement"}})},
            "need a dev template of the session's 2 cards in HYPERLOOM_SANDBOX_TEMPLATES; its dev templates serve []",
        ),
        (
            {"HYPERLOOM_GRANT_LIMITS": json.dumps({**GRANT, "max_gpus": 3})},
            "the grant's 3 GPUs leave no 2-card dev sandbox beside one 2-card test (max_gpus must be at least 4)",
        ),
        (
            {"HYPERLOOM_GRANT_LIMITS": json.dumps({**GRANT, "max_sandboxes": 1})},
            "the grant's 1 sandbox leaves none for a dev sandbox beside one test (max_sandboxes must be at least 2)",
        ),
    ],
    ids=["no-dev-template", "too-few-gpus", "too-few-sandboxes"],
)
@pytest.mark.usefixtures("ready_environment")
def test_a_hosted_spec_that_lends_dev_sandboxes_the_grant_cannot_make_ends_for_good_naming_why(
    changed: dict[str, str], named: str, host: Host, agent_cli: list[RunSettings], monkeypatch: pytest.MonkeyPatch
) -> None:
    host.spec(multibranch={**SPEC["multibranch"], "dev_leases": 1})
    monkeypatch.setenv("HYPERLOOM_SANDBOX_KEY_DEV", "dev-key-0123456789")
    monkeypatch.setenv("HYPERLOOM_SANDBOX_TEMPLATES", json.dumps(TEMPLATES_WITH_DEV))
    for name, value in changed.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(local_peers, "machine_cards", _no_local_cards)

    assert cli.main(["hosted", "run"]) == cli.EXIT_USAGE

    document = host.exit_document()
    assert (document["final"], document["returncode"]) == (True, cli.EXIT_USAGE)
    assert named in str(document["error"]) and "dev-key" not in str(document["error"])
    assert agent_cli == [] and not any(host.workspace.iterdir())


@pytest.mark.usefixtures("ready_environment")
def test_a_hosted_spec_that_lends_nothing_starts_with_a_dev_key_and_no_dev_template(
    host: Host, agent_cli: list[RunSettings], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dev key the host gives a session that lends no dev sandbox and runs no agent is never used, so a template list
    without a ``dev`` template, or a grant too small for one, does not keep the session from starting."""
    monkeypatch.setenv("HYPERLOOM_SANDBOX_KEY_DEV", "dev-key-0123456789")
    monkeypatch.setenv("HYPERLOOM_GRANT_LIMITS", json.dumps({**GRANT, "max_gpus": 3, "max_sandboxes": 1}))
    monkeypatch.setattr(local_peers, "machine_cards", _no_local_cards)

    assert cli.main(["hosted", "run"]) == 0

    [settings] = agent_cli
    assert (settings.dev_leases, settings.agents) == (0, ())


@pytest.mark.usefixtures("ready_environment")
def test_a_hosted_spec_resolves_its_base_from_inferencex_at_the_commit_it_names(
    host: Host, agent_cli: list[RunSettings], monkeypatch: pytest.MonkeyPatch
) -> None:
    host.spec(multibranch={**SPEC["multibranch"], "inferencex_commit": "8A76A78E41"})
    on_the_command_line = _settings(*SPEC_RUN_ARGS, "--inferencex-commit", "8a76a78e41")
    monkeypatch.setattr(local_peers, "machine_cards", _no_local_cards)

    assert cli.main(["hosted", "run"]) == 0

    assert agent_cli == [on_the_command_line]
    assert on_the_command_line.inferencex_commit == "8a76a78e41"


@pytest.mark.usefixtures("ready_environment")
def test_a_hosted_spec_freezes_the_reference_script_it_names_with_its_environment_as_the_base(
    host: Host, agent_cli: list[RunSettings], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = tmp_path / "launch.sh"
    script.write_text(
        "export AITER_BF16_FP8_MOE_BOUND=0\nvllm serve /models/Llama-3-8B --tensor-parallel-size 2 --enforce-eager\n",
        encoding="utf-8",
    )
    host.spec(multibranch={**SPEC["multibranch"], "reference_script": str(script)})
    on_the_command_line = _settings(*SPEC_RUN_ARGS, "--reference-script", str(script))
    monkeypatch.setattr(local_peers, "machine_cards", _no_local_cards)
    monkeypatch.setattr(sources, "_inferencex", _no_recipe_source)

    assert cli.main(["hosted", "run"]) == 0

    [settings] = agent_cli
    assert settings == on_the_command_line
    frozen = freeze_session_base(tmp_path / "toolbox", settings.workload, settings.reference_script)
    assert frozen.launch.env["AITER_BF16_FP8_MOE_BOUND"] == "0" and "--enforce-eager" in frozen.launch.args


@pytest.mark.usefixtures("ready_environment")
def test_a_hosted_spec_with_a_launch_section_ends_for_good_pointing_at_the_reference_script(
    host: Host, agent_cli: list[RunSettings]
) -> None:
    host.spec(launch={"extra_env": {"AITER_BF16_FP8_MOE_BOUND": "0"}})

    assert cli.main(["hosted", "run"]) == cli.EXIT_USAGE

    document = host.exit_document()
    assert "does not read launch.extra_env: give the base launch as multibranch.reference_script" in str(
        document["error"]
    )
    assert agent_cli == [] and not any(host.workspace.iterdir())


def _no_recipe_source(*_: object) -> NoReturn:
    raise AssertionError("a recipe source was read beside the reference script")


@pytest.mark.parametrize(
    ("agents", "named"),
    [(["/agents/a"], "need HYPERLOOM_SANDBOX_KEY_DEV"), ("/agents/a", "must be a list of agent sources")],
    ids=["no-dev-key", "not-a-list"],
)
@pytest.mark.usefixtures("ready_environment")
def test_a_hosted_spec_whose_agents_cannot_run_ends_for_good_naming_why(
    agents: object, named: str, host: Host, agent_cli: list[RunSettings]
) -> None:
    host.spec(multibranch={**SPEC["multibranch"], "autonomous_agents": agents})

    assert cli.main(["hosted", "run"]) == cli.EXIT_USAGE

    document = host.exit_document()
    assert named in str(document["error"]) and agent_cli == []


def test_the_hosted_runner_cache_is_the_directory_the_variable_names() -> None:
    assert hosted_runner_cache({"HYPERLOOM_RUNNER_CACHE": " /data/hl/runner-cache "}) == Path("/data/hl/runner-cache")


def test_only_a_hosted_session_is_warned_that_its_rsi_archive_is_not_setgid(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    archive = tmp_path / "archive"
    archive.mkdir()
    archive.chmod(0o755)
    env = {ARCHIVE_ENV: str(archive)}

    with caplog.at_level(logging.WARNING):
        require_writable_storage(env, {})
    assert "not setgid" not in caplog.text, "a local session's archive is one account's"

    with caplog.at_level(logging.WARNING):
        require_writable_storage(env, {"HYPERLOOM_RUNNER_CACHE": tmp_path})
    assert f"{ARCHIVE_ENV} {archive} is not setgid" in caplog.text


def _no_local_cards() -> tuple[int, ...]:
    raise AssertionError("a hosted run measures on the grant's cards, not this container's")


@pytest.mark.parametrize(("max_sandboxes", "tests"), [(8, 4), (3, 3)])
@pytest.mark.usefixtures("ready_environment")
def test_a_hosted_session_runs_as_many_tests_at_once_as_the_grant_has_cards_and_sandboxes_for(
    max_sandboxes: int, tests: int, host: Host, agent_cli: list[RunSettings], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(local_peers, "machine_cards", _no_local_cards)
    monkeypatch.setenv("HYPERLOOM_GRANT_LIMITS", json.dumps({**GRANT, "max_gpus": 8, "max_sandboxes": max_sandboxes}))
    host.spec(placement={"profile": "hosted-gpu"})

    assert cli.main(["hosted", "run"]) == 0

    [settings] = agent_cli
    assert settings.caps.max_parallel_tests == tests, "TP=2 on 8 GPUs, at most one test per sandbox"


@pytest.mark.usefixtures("ready_environment")
def test_a_grant_that_states_only_its_runtime_ends_a_run_measured_in_sandboxes_for_good_naming_the_totals(
    host: Host, agent_cli: list[RunSettings], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HYPERLOOM_GRANT_LIMITS", json.dumps({"max_runtime_sec": 86400}))

    assert cli.main(["hosted", "run"]) == cli.EXIT_USAGE

    document = host.exit_document()
    assert (document["final"], document["returncode"]) == (True, cli.EXIT_USAGE)
    assert "states only max_runtime_sec" in str(document["error"])
    assert agent_cli == [] and not any(host.workspace.iterdir())


@pytest.mark.usefixtures("ready_environment")
def test_a_hosted_session_ends_a_close_grace_and_a_margin_before_the_grant_and_is_stopped_a_grace_before_it(
    host: Host, agent_cli: list[RunSettings]
) -> None:
    host.started(seconds_ago=GRANT["max_runtime_sec"] - 3600)

    assert cli.main(["hosted", "run"]) == 0

    [settings] = agent_cli
    grace = CLOSE_GRACE_CAP_SECONDS
    assert settings.max_hours == pytest.approx((3600 - grace - GRANT_MARGIN_SECONDS) / 3600, abs=0.01)
    assert host.stops == [pytest.approx(3600 - grace, abs=30)]


class _LaterBy(datetime):
    """``datetime`` whose ``now`` runs ``ahead`` seconds past the real one, which a test moves forward."""

    ahead = 0.0

    @classmethod
    def now(cls, tz: object = None) -> datetime:  # type: ignore[override]
        return datetime.now(tz) + timedelta(seconds=cls.ahead)  # type: ignore[arg-type]


@pytest.mark.usefixtures("ready_environment")
def test_the_grant_stop_counts_what_preparing_the_start_took(
    host: Host, agent_cli: list[RunSettings], monkeypatch: pytest.MonkeyPatch
) -> None:
    host.started(seconds_ago=GRANT["max_runtime_sec"] - 3600)
    prepare = cli.hosted_ready_session

    def slow_to_prepare(*args: object, **kwargs: object) -> object:
        _LaterBy.ahead = 900.0
        return prepare(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(_LaterBy, "ahead", 0.0)
    monkeypatch.setattr(cli, "datetime", _LaterBy)
    monkeypatch.setattr(cli, "hosted_ready_session", slow_to_prepare)

    assert cli.main(["hosted", "run"]) == 0

    assert host.stops == [pytest.approx(3600 - 900 - CLOSE_GRACE_CAP_SECONDS, abs=30)]


@pytest.mark.usefixtures("ready_environment")
def test_a_hosted_session_ends_explore_a_final_reserve_before_the_grant_s_stop(
    host: Host, agent_cli: list[RunSettings]
) -> None:
    created = datetime.fromisoformat(os.environ["HYPERLOOM_RUN_CREATED_AT"]).timestamp()

    assert cli.main(["hosted", "run"]) == 0

    stop = created + GRANT["max_runtime_sec"] - CLOSE_GRACE_CAP_SECONDS
    [cap] = EXPLORE_CAPS
    assert cap is not None
    for longest in (0.0, 1500.0):
        work = FinalWork(4 * longest, 3 * longest, longest, 1)
        assert cap(work) == pytest.approx(stop - GRANT_MARGIN_SECONDS - final_reserve_seconds(work), abs=1.0)


@pytest.mark.usefixtures("ready_environment")
def test_a_hosted_spec_gives_its_tests_the_boot_budget_it_names_as_run_would(
    host: Host, agent_cli: list[RunSettings], monkeypatch: pytest.MonkeyPatch
) -> None:
    host.spec(multibranch={**SPEC["multibranch"], "boot_budget_sec": 5400})
    on_the_command_line = _settings(*SPEC_RUN_ARGS, "--boot-budget-sec", "5400")
    monkeypatch.setattr(local_peers, "machine_cards", _no_local_cards)

    assert cli.main(["hosted", "run"]) == 0

    assert agent_cli == [on_the_command_line]
    assert on_the_command_line.workload.boot_budget_sec == 5400


@pytest.mark.usefixtures("ready_environment")
def test_a_session_run_with_no_grant_has_no_explore_cap(
    agent_cli: list[RunSettings], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))

    assert cli.main(["run", *WORKLOAD_ARGS]) == 0

    assert agent_cli == [_settings()] and EXPLORE_CAPS == [None]


@pytest.mark.parametrize(
    ("sections", "field"),
    [
        ({"multibranch": {}}, "multibranch.workload"),
        ({"multibranch": {"max_branches": 3}}, "multibranch.workload"),
        ({"workload": {"isl": 1024, "osl": 512, "precision": "fp8"}}, "workload.conc"),
        ({"workload": {"conc": 16, "isl": 1024, "osl": 512}}, "workload.precision"),
        ({"workload": {"conc": 16, "precision": "fp8"}}, "workload.isl, workload.osl"),
        ({"multibranch": {"workload": "agentx"}}, "--isl is not taken by an agentx workload"),
        ({"multibranch": {"workload": "inferencex", "inferencex_commit": "main"}}, "'main' is not a commit"),
        ({"multibranch": {"workload": "inferencex", "inferencex_commit": 1234567}}, "must be a string"),
        ({"multibranch": {"workload": "inferencex", "agentx_duration_sec": 600}}, "multibranch.agentx_duration_sec"),
        ({"multibranch": {"workload": "inferencex", "boot_budget_sec": "5400"}}, "multibranch.boot_budget_sec"),
        ({"multibranch": {"workload": "inferencex", "boot_budget_sec": 21601}}, "--boot-budget-sec must be"),
        ({"multibranch": {"workload": "inferencex", "gpu_power_cap_w": "1400"}}, "multibranch.gpu_power_cap_w"),
        ({"multibranch": {"workload": "inferencex", "gpu_power_cap_w": 0}}, "--gpu-power-cap-w must be"),
        ({"multibranch": {"workload": "inferencex", "gpu_perf_level": "turbo"}}, "--gpu-perf-level: invalid choice"),
        ({"multibranch": {"workload": "inferencex", "max_power_w": "2800"}}, "multibranch.max_power_w"),
        ({"multibranch": {"workload": "inferencex", "max_per_gpu_power_w": 0}}, "--max-per-gpu-power-w must be"),
        (
            {"multibranch": {"workload": "scriptable", "max_power_w": 2800}},
            "--max-power-w is not taken by a scriptable workload",
        ),
    ],
)
@pytest.mark.usefixtures("ready_environment")
def test_a_spec_a_session_cannot_run_on_ends_the_run_for_good_naming_the_field_and_builds_nothing(
    sections: dict[str, object], field: str, host: Host, agent_cli: list[RunSettings]
) -> None:
    host.spec(**sections)

    assert cli.main(["hosted", "run"]) == cli.EXIT_USAGE

    document = host.exit_document()
    assert (document["final"], document["returncode"]) == (True, cli.EXIT_USAGE)
    assert field in str(document["error"])
    assert agent_cli == [] and host.stops == []
    assert not any(host.workspace.iterdir())


@pytest.mark.usefixtures("ready_environment", "agent_cli")
def test_a_hosted_session_that_ran_close_ends_the_run_for_good_with_its_stop_reason(
    host: Host, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "run_session", _session_ending("time_exhausted", 0))

    assert cli.main(["hosted", "run"]) == 0

    assert host.exit_document() == {"final": True, "returncode": 0, "stop_reason": "time_exhausted"}
    session = json.loads((host.state_dir / "session.json").read_text(encoding="utf-8"))["session_dir"]
    assert Path(session).parent.parent == host.workspace
    assert _launch_line(capsys.readouterr().out)["session_dir"] == session


@pytest.mark.usefixtures("ready_environment", "agent_cli")
def test_a_runner_cache_that_cannot_be_built_ends_the_run_for_good(host: Host, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "run_session", _session_ending(None, 0))

    assert cli.main(["hosted", "run"]) == cli.EXIT_FAILED

    document = host.exit_document()
    assert (document["final"], document["returncode"]) == (True, cli.EXIT_FAILED)
    assert "is not a commit of the source" in str(document["error"])


@pytest.mark.usefixtures("ready_environment", "agent_cli")
def test_a_leg_that_cannot_open_a_file_of_the_run_ends_it_for_good_naming_the_file(
    host: Host, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An earlier leg of another account of the group, on a build before the session's records were the group's.
    roster = tmp_path / "MB-roster.json"

    def refused(*args: object) -> int:
        raise PermissionError(errno.EACCES, "Permission denied", str(roster))

    monkeypatch.setattr(cli, "run_session", refused)

    assert cli.main(["hosted", "run"]) == cli.EXIT_FAILED

    document = host.exit_document()
    assert (document["final"], document["returncode"]) == (True, cli.EXIT_FAILED)
    assert document["error"] == f"[Errno 13] Permission denied: '{roster}'"


@pytest.mark.usefixtures("ready_environment", "agent_binaries", "isolated_launches")
def test_a_hosted_session_whose_specialists_account_cannot_reach_it_ends_the_run_before_it_runs(
    host: Host, monkeypatch: pytest.MonkeyPatch
) -> None:
    account = RunAs("hl-specialist", os.getuid(), os.getgid(), (), "/")
    monkeypatch.setattr(specialist_reach, "resolve_launch_isolation", lambda: agent_isolation.AccountIsolation(account))
    monkeypatch.setattr(specialist_reach, "run_as_account", lambda *_: ProbeResult(3, f"search\t{host.workspace}\n"))
    monkeypatch.setattr(local_peers, "machine_cards", _no_local_cards)
    monkeypatch.setattr(cli, "Session", _never_built)
    handlers = list(logging.getLogger().handlers)

    try:
        assert cli.main(["hosted", "run"]) == cli.EXIT_FAILED
    finally:  # the session's own log, which the session adds as it is created
        for handler in set(logging.getLogger().handlers) - set(handlers):
            logging.getLogger().removeHandler(handler)
            handler.close()

    document = host.exit_document()
    assert (document["final"], document["returncode"]) == (True, cli.EXIT_FAILED)
    assert f"cannot search {host.workspace}" in str(document["error"])


def _never_built(*_: object) -> NoReturn:
    raise AssertionError("the session was built")


@pytest.mark.usefixtures("ready_environment", "agent_cli")
def test_a_hosted_session_whose_base_launch_is_refused_ends_the_run_for_good_naming_why(
    host: Host, monkeypatch: pytest.MonkeyPatch
) -> None:
    def base_refused(
        settings: RunSettings, peer_factory: object, services: object, announce: Callable, *_: object
    ) -> int:
        announce(create_session(host.workspace, settings.workload.model_basename, Clock()), settings.workload)
        raise PeersUnavailable("the base launch could not be resolved: InferenceX has no commit 8a76a78e41")

    monkeypatch.setattr(cli, "run_session", base_refused)

    assert cli.main(["hosted", "run"]) == cli.EXIT_FAILED

    document = host.exit_document()
    assert (document["final"], document["returncode"]) == (True, cli.EXIT_FAILED)
    assert "InferenceX has no commit 8a76a78e41" in str(document["error"])


def test_a_restart_that_cannot_read_the_earlier_session_ends_the_run_for_good_naming_the_file(
    host: Host, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # The earlier session's report, written owner-only by another account of the group, read before anything starts.
    report = tmp_path / "MB-report.json"

    def unreadable(state_dir: Path) -> object:
        raise PermissionError(errno.EACCES, "Permission denied", str(report))

    monkeypatch.setattr(cli, "take_over_earlier_session", unreadable)

    assert cli.main(["hosted", "run"]) == cli.EXIT_FAILED

    document = host.exit_document()
    assert (document["final"], document["returncode"]) == (True, cli.EXIT_FAILED)
    assert document["error"] == f"[Errno 13] Permission denied: '{report}'"
    logged = [record.exc_info[1] for record in caplog.records if record.exc_info]
    assert [type(exc) for exc in logged] == [PermissionError], "the traceback names where the file was met"


@pytest.mark.usefixtures("ready_environment")
def test_a_missing_package_of_the_hosted_extra_ends_the_run_for_good_naming_it(
    host: Host, agent_cli: list[RunSettings], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delitem(sys.modules, "hyperloom.toolbox.hosted_toolbox", raising=False)
    monkeypatch.delitem(sys.modules, "hyperloom.sandbox.e2b", raising=False)
    monkeypatch.setitem(sys.modules, "e2b", None)

    assert cli.main(["hosted", "run"]) == cli.EXIT_FAILED

    document = host.exit_document()
    assert (document["final"], document["returncode"]) == (True, cli.EXIT_FAILED)
    assert "e2b" in str(document["error"])
    assert agent_cli == [] and not any(host.workspace.iterdir())


@pytest.mark.parametrize(
    "crash", [RuntimeError("the scheduler crashed"), ModuleNotFoundError("No module named 'e2b'", name="e2b")]
)
@pytest.mark.usefixtures("ready_environment", "agent_cli")
def test_a_hosted_session_that_crashes_leaves_the_host_to_start_the_run_again(
    crash: Exception, host: Host, monkeypatch: pytest.MonkeyPatch
) -> None:
    def crashes(*args: object) -> int:
        raise crash

    monkeypatch.setattr(cli, "run_session", crashes)

    with pytest.raises(type(crash)):
        cli.main(["hosted", "run"])

    assert not (host.state_dir / "exit.json").exists()


@pytest.mark.usefixtures("ready_environment")
def test_a_restart_finishes_the_session_an_earlier_start_began_and_ends_the_run_for_good(
    host: Host, agent_cli: list[RunSettings], tmp_path: Path
) -> None:
    layout = _ended_before_final(tmp_path / "MB-20300102T030405Z-0123abcd")
    (host.state_dir / "session.json").write_text(json.dumps({"session_dir": str(layout.root)}), encoding="utf-8")
    host.spec(multibranch={})

    assert cli.main(["hosted", "run"]) == 0

    assert agent_cli == [_settings()], "the session is finished on the settings its manifest holds, not the spec's"
    assert FINISHED_AS_RESTART == [True], "finished as a restart, which ends a FINAL that chose as finished"
    assert host.exit_document() == {"final": True, "returncode": 0, "stop_reason": "time_exhausted"}
    assert len(host.stops) == 1


@pytest.mark.usefixtures("ready_environment", "agent_binaries")
@pytest.mark.parametrize(
    ("chose", "returncode", "stop_reason"),
    [(True, 0, "finished_after_restart"), (False, 1, "killed")],
    ids=["final-chose", "final-chose-nothing"],
)
def test_a_restart_that_finishes_a_preempted_session_ends_the_run_as_its_final_went(
    host: Host, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, chose: bool, returncode: int, stop_reason: str
) -> None:
    """The earlier start was preempted and wrote no report; the restart finishes the session and ``exit.json`` says
    what the finish ended with: its exit code and the stop reason it reported."""
    layout = _ended_before_final(tmp_path / "MB-preempted-session")
    _killed(layout, ANOTHER_POD)
    (host.state_dir / "session.json").write_text(json.dumps({"session_dir": str(layout.root)}), encoding="utf-8")
    finishes: list[tuple[SessionStopReason, bool]] = []

    def finish(
        persisted: PersistedRun,
        ready: cli.ReadySession,
        *,
        restart: bool = False,
        grant: GrantEnd | None = None,
    ) -> int:
        finishes.append((persisted.ended, restart))
        ended = SessionStopReason.FINISHED_AFTER_RESTART if restart and chose else persisted.ended
        _report(persisted.layout, stop_reason=ended.value, final={"chosen": {"commit": "c9"}} if chose else None)
        return 0 if ended in COMPLETED_REASONS else 1

    monkeypatch.setattr(cli, "final_only", finish)

    assert cli.main(["hosted", "run"]) == returncode

    assert finishes == [(SessionStopReason.KILLED, True)]
    assert host.exit_document() == {"final": True, "returncode": returncode, "stop_reason": stop_reason}


@dataclass
class Restart:
    """What a restart did, in order: each session it closed with ``final-only`` and each one it started."""

    calls: list[tuple[str, object]]


@pytest.fixture
def restart(agent_binaries: None, host: Host, monkeypatch: pytest.MonkeyPatch) -> Restart:
    """``final-only`` and ``run_session`` noted in the order they run: the close of a session writes the report a
    CLOSE that was not stopped writes, the start of one creates its directory and names it, as the real ones do."""

    done = Restart([])

    def final_only(persisted: PersistedRun, ready: cli.ReadySession, **_: object) -> int:
        done.calls.append(("final-only", persisted.layout.root))
        _report(persisted.layout, stop_reason=persisted.ended.value, error=lifecycle.NO_BASELINE)
        return 1

    def run_session(
        settings: RunSettings, peer_factory: object, services: object, announce: Callable, *_: object
    ) -> int:
        done.calls.append(("run", settings))
        layout = create_session(host.workspace, settings.workload.model_basename, Clock())
        announce(layout, settings.workload)
        _report(layout, stop_reason="time_exhausted")
        return 0

    monkeypatch.setattr(cli, "final_only", final_only)
    monkeypatch.setattr(cli, "run_session", run_session)
    return done


@pytest.mark.usefixtures("ready_environment")
def test_a_restart_before_the_baseline_was_recorded_closes_that_session_and_starts_the_specs_again(
    host: Host, restart: Restart, tmp_path: Path
) -> None:
    layout = _killed_in_prelude(tmp_path / "MB-earlier-session")
    (host.state_dir / "session.json").write_text(json.dumps({"session_dir": str(layout.root)}), encoding="utf-8")

    assert cli.main(["hosted", "run"]) == 0

    assert [kind for kind, _ in restart.calls] == ["final-only", "run"], "the run goes on; it does not end in a FINAL"
    assert restart.calls[0][1] == layout.root
    started = restart.calls[1][1]
    assert isinstance(started, RunSettings) and started.workload == _settings(*SPEC_RUN_ARGS).workload
    session = Path(json.loads((host.state_dir / "session.json").read_text(encoding="utf-8"))["session_dir"])
    assert session != layout.root and session.parent.parent == host.workspace
    assert host.exit_document() == {"final": True, "returncode": 0, "stop_reason": "time_exhausted"}


@pytest.mark.usefixtures("ready_environment")
def test_a_hosted_run_shares_with_the_group_each_session_it_closes_or_starts_before_it_works_in_it(
    host: Host, restart: Restart, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Below shared storage the run's children write for the group (``share_with_the_group``): the next leg may be
    # another account of it.
    def shared(root: Path) -> None:
        restart.calls.append(("share", root))

    monkeypatch.setattr(cli, "share_with_the_group", shared)
    monkeypatch.setattr(hosted_run_module, "share_with_the_group", shared)
    layout = _killed_in_prelude(tmp_path / "MB-earlier-session")
    (host.state_dir / "session.json").write_text(json.dumps({"session_dir": str(layout.root)}), encoding="utf-8")

    assert cli.main(["hosted", "run"]) == 0

    started = Path(json.loads((host.state_dir / "session.json").read_text(encoding="utf-8"))["session_dir"])
    assert [(kind, root) for kind, root in restart.calls if kind != "run"] == [
        ("share", layout.root),
        ("final-only", layout.root),
        ("share", started),
    ]


@pytest.mark.usefixtures("ready_environment")
def test_a_restart_that_finishes_a_session_shares_it_with_the_group_first(
    host: Host, agent_cli: list[RunSettings], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shared: list[Path] = []
    monkeypatch.setattr(cli, "share_with_the_group", shared.append)
    monkeypatch.setattr(hosted_run_module, "share_with_the_group", shared.append)
    layout = _ended_before_final(tmp_path / "MB-20300102T030405Z-0123abcd")
    (host.state_dir / "session.json").write_text(json.dumps({"session_dir": str(layout.root)}), encoding="utf-8")
    host.spec(multibranch={})

    assert cli.main(["hosted", "run"]) == 0

    assert shared == [layout.root]


@pytest.mark.usefixtures("ready_environment")
def test_a_restart_before_the_root_was_committed_starts_the_specs_session_again_at_once(
    host: Host, restart: Restart, tmp_path: Path
) -> None:
    layout = _killed_in_prelude(tmp_path / "MB-earlier-session")
    layout.root_recipe.unlink()
    layout.manifest.unlink()
    (host.state_dir / "session.json").write_text(json.dumps({"session_dir": str(layout.root)}), encoding="utf-8")

    assert cli.main(["hosted", "run"]) == 0

    assert [kind for kind, _ in restart.calls] == ["run"], "a session that rooted nothing left nothing to close"
    assert host.exit_document() == {"final": True, "returncode": 0, "stop_reason": "time_exhausted"}


@pytest.mark.usefixtures("ready_environment")
def test_a_stop_while_a_restart_closes_the_session_before_its_baseline_starts_no_other(
    host: Host, restart: Restart, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    layout = _killed_in_prelude(tmp_path / "MB-earlier-session")
    (host.state_dir / "session.json").write_text(json.dumps({"session_dir": str(layout.root)}), encoding="utf-8")

    def stopped(persisted: PersistedRun, ready: cli.ReadySession) -> int:
        restart.calls.append(("final-only", persisted.layout.root))
        _report(persisted.layout, stop_reason=SessionStopReason.SIGNAL.value)
        return 1

    monkeypatch.setattr(cli, "final_only", stopped)

    assert cli.main(["hosted", "run"]) == 1

    assert [kind for kind, _ in restart.calls] == ["final-only"]
    assert host.exit_document() == {"final": True, "returncode": 1, "stop_reason": "signal"}


@pytest.mark.usefixtures("ready_environment")
@pytest.mark.parametrize("baseline", [False, True], ids=["before-the-baseline", "after-the-baseline"])
def test_a_restart_takes_over_the_final_only_lock_a_start_killed_while_closing_left(
    host: Host, restart: Restart, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, baseline: bool
) -> None:
    root = tmp_path / "MB-earlier-session"
    layout = _ended_before_final(root) if baseline else _killed_in_prelude(root)
    layout.final_only_lock.write_text("4242\n", encoding="utf-8")
    (host.state_dir / "session.json").write_text(json.dumps({"session_dir": str(layout.root)}), encoding="utf-8")
    held: list[bool] = []

    def final_only(persisted: PersistedRun, ready: cli.ReadySession, **_: object) -> int:
        held.append(persisted.layout.final_only_lock.exists())
        restart.calls.append(("final-only", persisted.layout.root))
        _report(persisted.layout, stop_reason=persisted.ended.value)
        return 1

    monkeypatch.setattr(cli, "final_only", final_only)

    cli.main(["hosted", "run"])

    assert held == [False], "the pid in the lock is a process of the start that died; it holds nothing"
    assert [kind for kind, _ in restart.calls] == (["final-only"] if baseline else ["final-only", "run"])


@pytest.mark.usefixtures("ready_environment")
def test_a_restart_over_a_session_another_commit_wrote_ends_the_run_with_the_reason(
    host: Host, restart: Restart, tmp_path: Path
) -> None:
    layout = _ended_before_final(tmp_path / "MB-earlier-session")
    _written_at_another_commit(layout)
    (host.state_dir / "session.json").write_text(json.dumps({"session_dir": str(layout.root)}), encoding="utf-8")

    assert cli.main(["hosted", "run"]) == cli.EXIT_USAGE

    assert restart.calls == []
    document = host.exit_document()
    assert document["final"] is True and ANOTHER_TREE in str(document["error"])


@pytest.mark.usefixtures("ready_environment", "agent_binaries")
@pytest.mark.parametrize(
    ("command", "ran"),
    [(["final-only"], ["final-only"]), (["run", "--resume"], ["resume"]), (["hosted", "run"], ["final-only"])],
    ids=["final-only", "run --resume", "hosted restart"],
)
def test_a_session_this_tree_wrote_is_admitted(
    command: list[str], ran: list[str], host: Host, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    layout = _ended_before_final(tmp_path / "MB-earlier-session")
    (host.state_dir / "session.json").write_text(json.dumps({"session_dir": str(layout.root)}), encoding="utf-8")
    legs: list[str] = []
    monkeypatch.setattr(cli, "final_only", lambda *_, **__: legs.append("final-only") or 0)
    monkeypatch.setattr(cli, "resume", lambda *_, **__: legs.append("resume") or 0)

    assert cli.main(command if command[0] == "hosted" else [*command, str(layout.root)]) == 0

    assert legs == ran


#: The ``final-only`` a restart closes a session with, before a test puts a stand-in in its place.
CLOSING = cli.final_only


@pytest.mark.usefixtures("ready_environment")
@pytest.mark.parametrize("damage", ["another-accounts", "not-json"])
def test_a_restart_that_cannot_read_the_session_before_its_baseline_leaves_it_and_starts_a_new_one(
    host: Host,
    restart: Restart,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    damage: str,
) -> None:
    layout = _killed_in_prelude(tmp_path / "session")
    state = base_launch_path(layout.toolbox)
    state.parent.mkdir(parents=True, exist_ok=True)
    state.write_text("{" if damage == "not-json" else "{}", encoding="utf-8")
    if (
        damage == "another-accounts"
    ):  # the owner-only base_launch.json another account of the group left, as the OS refuses it
        reads = Path.read_text

        def refused(path: Path, *args: object, **kwargs: object) -> str:
            if path == state:
                raise PermissionError(errno.EACCES, "Permission denied", str(path))
            return reads(path, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", refused)
    (host.state_dir / "session.json").write_text(json.dumps({"session_dir": str(layout.root)}), encoding="utf-8")
    left = {path: path.read_bytes() for path in layout.root.rglob("*") if path.is_file() and path != state}

    async def closing(persisted: PersistedRun, ready: object, leg: object, deadline_unix: float | None) -> int:
        frozen_base(persisted.layout.toolbox)  # what building the close's peers reads first
        raise AssertionError("the session could be read")

    starts = cli.run_session

    def run_session(*args: object) -> int:
        assert not (host.state_dir / "exit.json").exists(), "the run is not over when the new session starts"
        return starts(*args)

    monkeypatch.setattr(cli, "final_only", CLOSING)
    monkeypatch.setattr(cli, "_run_leg", closing)
    monkeypatch.setattr(cli, "run_session", run_session)

    with caplog.at_level(logging.WARNING):
        assert cli.main(["hosted", "run"]) == 0

    assert [kind for kind, _ in restart.calls] == ["run"], "the run goes on with a new session"
    session = Path(json.loads((host.state_dir / "session.json").read_text(encoding="utf-8"))["session_dir"])
    assert session != layout.root and session.parent.parent == host.workspace
    assert host.exit_document() == {"final": True, "returncode": 0, "stop_reason": "time_exhausted"}
    after = {path: path.read_bytes() for path in layout.root.rglob("*") if path.is_file() and path != state}
    assert after == left and not layout.report.exists(), "the session that could not be read is left as it was"
    [warning] = [record.getMessage() for record in caplog.records if "cannot read" in record.getMessage()]
    assert str(layout.root) in warning
    assert (
        (f"{state}" in warning and "Permission denied" in warning)
        if damage == "another-accounts"
        else ("JSONDecodeError" in warning)
    )


@pytest.mark.usefixtures("ready_environment")
def test_a_restart_refused_a_file_outside_the_session_it_closes_ends_the_run(
    host: Host, restart: Restart, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    layout = _killed_in_prelude(tmp_path / "session")
    (host.state_dir / "session.json").write_text(json.dumps({"session_dir": str(layout.root)}), encoding="utf-8")
    outside = tmp_path / "workspace-cache" / "index.json"

    async def closing(persisted: PersistedRun, ready: object, leg: object, deadline_unix: float | None) -> int:
        raise PermissionError(errno.EACCES, "Permission denied", str(outside))

    monkeypatch.setattr(cli, "final_only", CLOSING)
    monkeypatch.setattr(cli, "_run_leg", closing)

    assert cli.main(["hosted", "run"]) == cli.EXIT_FAILED

    assert restart.calls == [], "no new session starts over a file that is not the earlier session's"
    document = host.exit_document()
    assert document["final"] is True and document["returncode"] == cli.EXIT_FAILED
    assert str(outside) in document["error"]


@pytest.mark.usefixtures("ready_environment")
@pytest.mark.parametrize("ended", [SessionStopReason.SIGNAL, SessionStopReason.PRELUDE_FAILED])
def test_a_restart_over_a_session_that_closed_before_its_baseline_ends_the_run_with_its_report(
    host: Host, restart: Restart, tmp_path: Path, ended: SessionStopReason
) -> None:
    layout = _killed_in_prelude(tmp_path / "MB-earlier-session")
    _report(layout, stop_reason=ended.value, error="what CLOSE said")
    written = layout.report.read_bytes()
    (host.state_dir / "session.json").write_text(json.dumps({"session_dir": str(layout.root)}), encoding="utf-8")

    assert cli.main(["hosted", "run"]) == cli.EXIT_FAILED

    assert restart.calls == [], "the session ended the run when it closed; only its exit.json was not written"
    assert layout.report.read_bytes() == written
    assert host.exit_document() == {"final": True, "returncode": cli.EXIT_FAILED, "stop_reason": ended.value}


@pytest.mark.usefixtures("ready_environment")
def test_a_restart_over_a_session_a_restart_closed_before_it_started_again_starts_again(
    host: Host, restart: Restart, tmp_path: Path
) -> None:
    layout = _killed_in_prelude(tmp_path / "MB-earlier-session")
    _report(layout, stop_reason=SessionStopReason.KILLED.value, error=lifecycle.NO_BASELINE)
    (host.state_dir / "session.json").write_text(json.dumps({"session_dir": str(layout.root)}), encoding="utf-8")

    assert cli.main(["hosted", "run"]) == 0

    assert [kind for kind, _ in restart.calls] == ["final-only", "run"]


def test_a_final_only_takes_its_log_off_when_it_ends(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    layout = _ended_before_final(tmp_path / "MB-earlier-session")
    layout.logs.mkdir(parents=True, exist_ok=True)

    class Finishing:
        def __init__(self, *args: object) -> None:
            pass

        async def finish(self, ended: SessionStopReason, *, restart: bool) -> SessionOutcome:
            assert not restart, "final-only is no restart"
            logging.getLogger("hyperloom.test").warning("while it closes")
            return SessionOutcome(ended, None, None, "no candidate")

    monkeypatch.setattr(cli, "Session", Finishing)
    handlers = list(logging.getLogger().handlers)

    assert cli.final_only(persisted_run(layout.root), cli.ReadySession(None, None)) == 1  # type: ignore[arg-type]
    logging.getLogger("hyperloom.test").warning("after it closed")

    assert logging.getLogger().handlers == handlers
    written = layout.scheduler_log.read_text(encoding="utf-8")
    assert "while it closes" in written and "after it closed" not in written


@pytest.mark.usefixtures("ready_environment")
def test_a_restart_over_a_session_that_already_chose_ends_the_run_for_good(
    host: Host, agent_cli: list[RunSettings], tmp_path: Path
) -> None:
    layout = _ended_before_final(tmp_path / "MB-20300102T030405Z-0123abcd")
    _manifest(layout, settings=encode(_settings("--no-enable-conc-sweep")))
    _report(layout, final={"chosen": {"commit": "c9"}})
    (host.state_dir / "session.json").write_text(json.dumps({"session_dir": str(layout.root)}), encoding="utf-8")

    assert cli.main(["hosted", "run"]) == cli.EXIT_USAGE

    document = host.exit_document()
    assert (document["final"], document["returncode"]) == (True, cli.EXIT_USAGE)
    assert "already chose c9" in str(document["error"])
    assert agent_cli == []


# -- hosted run measured on this container's cards -------------------------------------------------------------------
#: The sections of :data:`SPEC` that measure it on the application container's own cards, the image the pins name.
LOCAL = {
    "framework": {"name": "vllm", "image": f"registry.example/vllm@{IMAGE[1]}"},
    "placement": {"profile": "hosted-gpu", "measurement": "local", "max_parallel_tests": 1},
}
#: What only a run measured in the grant's sandboxes is given: the sandbox service, its keys and templates, the source.
SANDBOX_INPUTS = (
    "E2B_API_URL",
    "E2B_SANDBOX_URL",
    "HYPERLOOM_SANDBOX_KEY_MEASUREMENT",
    "HYPERLOOM_SANDBOX_TEMPLATES",
    "HYPERLOOM_SOURCE_REPO",
    "HYPERLOOM_SOURCE_SHA",
)


def _grant_untouched(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail the test if anything of a measurement in the grant's sandboxes is built: its peers, the runner cache
    pinned from the run's source, or the grant's count of tests."""

    def built(*args: object, **kwargs: object) -> None:
        raise AssertionError("a run measured on this container's cards builds nothing of the grant's")

    for name in ("load_hosted_peers", "PinnedToolboxInputs", "grant_tests_that_fit"):
        monkeypatch.setattr(cli, name, built)


@pytest.mark.usefixtures("ready_environment")
def test_a_spec_measured_locally_runs_on_this_containers_cards_with_no_grant_sandbox_or_source(
    host: Host, agent_cli: list[RunSettings], isolated_launches: LaunchesAsked, monkeypatch: pytest.MonkeyPatch
) -> None:
    _grant_untouched(monkeypatch)
    for name in ("HYPERLOOM_GRANT_LIMITS", *SANDBOX_INPUTS):
        monkeypatch.delenv(name)
    host.spec(**LOCAL, multibranch={**SPEC["multibranch"], "dev_leases": 2, "autonomous_agents": ["/agents/a"]})
    on_the_command_line = _settings(*SPEC_RUN_ARGS, "--dev-leases", "2", "--autonomous-agent", "/agents/a")

    assert cli.main(["hosted", "run"]) == 0

    assert agent_cli == [on_the_command_line], "dev sandboxes and agents run here: no dev key is needed"
    assert host.stops == [], "without a grant the spec's hours alone bound the session"
    assert isolated_launches == [True], "its start checks the sandboxes and tests it runs on this host"


@pytest.mark.usefixtures("ready_environment")
def test_a_spec_measured_locally_starts_with_no_account_once_the_layers_bubblewrap_confines_every_launch_here(
    host: Host, agent_cli: list[RunSettings], bubblewrap: Bubblewrap, monkeypatch: pytest.MonkeyPatch
) -> None:
    _grant_untouched(monkeypatch)
    monkeypatch.setattr(hosted_run_module, "launch_isolation", launch_isolation)
    host.spec(**LOCAL)

    assert cli.main(["hosted", "run"]) == 0

    assert len(agent_cli) == 1, "the specialists, sandboxes and tests it launches here all run under bubblewrap"
    assert set(bubblewrap.asked or ()) == {LAYER_BWRAP}, "only the hosting layer's bubblewrap is probed"
    assert launch_isolation(local=True) == LaunchIsolation(
        agent_isolation.BWRAP, agent_isolation.BWRAP, agent_isolation.BWRAP, True, ()
    )


@pytest.mark.parametrize(("left", "hours"), [(3600, None), (86400, 2.0)], ids=["grant-first", "spec-first"])
@pytest.mark.usefixtures("ready_environment")
def test_a_spec_measured_locally_ends_by_the_earlier_of_its_hours_and_a_grants_runtime(
    left: int, hours: float | None, host: Host, agent_cli: list[RunSettings], monkeypatch: pytest.MonkeyPatch
) -> None:
    _grant_untouched(monkeypatch)
    monkeypatch.setenv("HYPERLOOM_GRANT_LIMITS", json.dumps({"max_runtime_sec": GRANT["max_runtime_sec"]}))
    host.started(seconds_ago=GRANT["max_runtime_sec"] - left)
    host.spec(**LOCAL)

    assert cli.main(["hosted", "run"]) == 0

    [settings] = agent_cli
    grace = CLOSE_GRACE_CAP_SECONDS
    expected = (left - grace - GRANT_MARGIN_SECONDS) / 3600 if hours is None else hours
    assert settings.max_hours == pytest.approx(expected, abs=0.01)
    assert host.stops == [pytest.approx(left - grace, abs=30)]


@pytest.mark.usefixtures("ready_environment")
def test_a_spec_measured_locally_runs_as_many_tests_at_once_as_this_containers_cards_hold(
    host: Host, agent_cli: list[RunSettings], monkeypatch: pytest.MonkeyPatch
) -> None:
    _grant_untouched(monkeypatch)
    host.spec(**{**LOCAL, "placement": {"profile": "hosted-gpu", "measurement": "local"}})

    assert cli.main(["hosted", "run"]) == 0

    [settings] = agent_cli
    assert settings.caps.max_parallel_tests == 4, "TP=2 on the eight cards this container shows"


@pytest.mark.usefixtures("ready_environment")
def test_a_spec_measured_locally_whose_tp_this_container_cannot_hold_ends_the_run_for_good(
    host: Host, agent_cli: list[RunSettings], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "0")
    host.spec(**LOCAL)

    assert cli.main(["hosted", "run"]) == cli.EXIT_USAGE

    document = host.exit_document()
    assert (document["final"], document["returncode"]) == (True, cli.EXIT_USAGE)
    assert agent_cli == [] and not any(host.workspace.iterdir())


@pytest.mark.parametrize(
    ("image", "unset", "returncode", "named"),
    [
        ("registry.example/vllm:v1", None, cli.EXIT_USAGE, f"this container runs, {IMAGE[0]} at {IMAGE[1]}"),
        (f"registry.example/vllm@sha256:{'3' * 64}", None, cli.EXIT_USAGE, "must name it by that digest"),
        (f"registry.example/vllm@{IMAGE[1]}", IMAGE_VARS[1], cli.EXIT_FAILED, f"{IMAGE_VARS[1]} not set"),
    ],
    ids=["by-tag", "another-digest", "no-pin"],
)
@pytest.mark.usefixtures("ready_environment")
def test_a_spec_measured_locally_on_an_image_this_container_does_not_run_ends_the_run_for_good(
    image: str,
    unset: str | None,
    returncode: int,
    named: str,
    host: Host,
    agent_cli: list[RunSettings],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if unset is not None:
        monkeypatch.delenv(unset)
    host.spec(**{**LOCAL, "framework": {"name": "vllm", "image": image}})

    assert cli.main(["hosted", "run"]) == returncode

    document = host.exit_document()
    assert (document["final"], document["returncode"]) == (True, returncode)
    assert named in str(document["error"])
    assert agent_cli == [] and not any(host.workspace.iterdir())


@pytest.mark.parametrize("sections", [{}, LOCAL], ids=["hosted", "local"])
@pytest.mark.usefixtures("ready_environment")
def test_a_hosted_run_whose_agents_cannot_be_isolated_ends_for_good_before_anything_starts(
    sections: dict[str, object], host: Host, agent_cli: list[RunSettings], bubblewrap: Bubblewrap
) -> None:
    bubblewrap.problems = (DENIED,)
    host.spec(**sections)

    assert cli.main(["hosted", "run"]) == cli.EXIT_FAILED

    document = host.exit_document()
    assert (document["final"], document["returncode"]) == (True, cli.EXIT_FAILED)
    assert str(document["error"]).startswith("agents cannot be isolated on this host: ")
    assert f"bubblewrap ({LAYER_BWRAP}, 0.13.1): {DENIED}" in str(document["error"])
    assert set(bubblewrap.asked or ()) == {LAYER_BWRAP}, "only the hosting layer's bubblewrap is probed"
    assert agent_cli == [] and not any(host.workspace.iterdir())


@pytest.mark.usefixtures("ready_environment")
def test_a_hosted_run_whose_host_names_no_layer_ends_for_good_and_probes_no_bubblewrap(
    host: Host, agent_cli: list[RunSettings], bubblewrap: Bubblewrap, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HYPERLOOM_HOST_LAYER")
    host.spec(**LOCAL)

    assert cli.main(["hosted", "run"]) == cli.EXIT_FAILED

    assert agent_isolation.NO_LAYER_BWRAP in str(host.exit_document()["error"])
    assert bubblewrap.asked is None and agent_cli == []


@pytest.mark.usefixtures("ready_environment")
def test_a_hosted_run_whose_bubblewrap_gave_no_answer_in_time_leaves_the_host_to_start_it_again(
    host: Host, agent_cli: list[RunSettings], bubblewrap: Bubblewrap
) -> None:
    bubblewrap.problems, bubblewrap.transient = (f"bubblewrap at {LAYER_BWRAP}: no answer in 10 s",), True
    host.spec(**LOCAL)

    with pytest.raises(TimeoutError, match="no answer in 10 s"):
        cli.main(["hosted", "run"])

    assert not (host.state_dir / "exit.json").exists()
    assert agent_cli == [] and not any(host.workspace.iterdir())


@pytest.mark.usefixtures("ready_environment")
def test_a_restart_of_a_spec_measured_locally_finishes_the_session_on_this_containers_cards(
    host: Host, agent_cli: list[RunSettings], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _grant_untouched(monkeypatch)
    loaded: list[tuple[Workload, float | None]] = []
    real = cli.load_peers

    def load(workload: Workload, *, tests_end_by: float | None) -> PeerFactory:
        loaded.append((workload, tests_end_by))
        return real(workload, tests_end_by=tests_end_by)

    monkeypatch.setattr(hosted_peers, "load_peers", load)
    layout = _ended_before_final(tmp_path / "MB-20260101T000000Z-0123abcd")
    (host.state_dir / "session.json").write_text(json.dumps({"session_dir": str(layout.root)}), encoding="utf-8")
    host.spec(**LOCAL)
    created = datetime.fromisoformat(os.environ["HYPERLOOM_RUN_CREATED_AT"]).timestamp()

    assert cli.main(["hosted", "run"]) == 0

    stop = created + GRANT["max_runtime_sec"] - CLOSE_GRACE_CAP_SECONDS
    assert agent_cli == [_settings()] and loaded == [(_settings().workload, pytest.approx(stop, abs=1.0))], (
        "FINAL's tests on this container's cards end by the grant's stop, as in the grant's sandboxes"
    )
    assert host.exit_document() == {"final": True, "returncode": 0, "stop_reason": "time_exhausted"}


# -- run --pin-server-args --------------------------------------------------------------------------------------------


def test_a_run_without_pin_server_args_pins_nothing() -> None:
    assert _settings().pin_server_args == ()


def test_pin_server_args_are_the_names_of_the_flags_to_hold() -> None:
    settings = _settings("--pin-server-args", "max-model-len,--enable_prefix_caching")

    assert settings.pin_server_args == ("max-model-len", "enable-prefix-caching")


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("m", "one-letter"),
        ("max-model-len,max-model-len", "more than once"),
        ("max-model-len=4096", "not a flag name"),
    ],
)
def test_pin_server_args_that_name_no_whole_long_flag_exit_with_a_usage_error(
    value: str, message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["run", *WORKLOAD_ARGS, "--pin-server-args", value])

    assert exc.value.code == 2
    assert message in capsys.readouterr().err


def test_pin_server_args_are_refused_for_a_scriptable_workload() -> None:
    with pytest.raises(
        ValueError, match="--pin-server-args holds a server's flags; a scriptable workload launches none"
    ):
        _settings("--pin-server-args", "max-num-seqs", workload=SCRIPTABLE_ARGS)


@pytest.mark.parametrize("measurement", ["local", "hosted"])
def test_pin_server_args_are_held_wherever_the_session_measures(measurement: str) -> None:
    settings = _settings("--pin-server-args", "max-num-seqs", "--measurement", measurement)

    assert settings.pin_server_args == ("max-num-seqs",)


def test_pin_server_args_are_not_given_beside_resume(tmp_path: Path) -> None:
    args = cli_options.build_parser().parse_args(
        ["run", "--resume", str(tmp_path), "--pin-server-args", "max-num-seqs"]
    )

    with pytest.raises(ValueError, match="given: pin_server_args"):
        cli_options.refuse_options_beside_resume(args)


def test_a_resumed_session_keeps_the_pins_its_manifest_recorded(tmp_path: Path) -> None:
    settings = _settings("--pin-server-args", "max-num-seqs")
    manifest = SessionManifest(
        code_version=code_version(),
        rule_pack=dict(rule_pack_identity()),
        session_id="MB-x",
        started_at=0.0,
        deadline=3600.0,
        settings=settings,
        metric=settings.workload.metric,
        policy_versions={},
    )
    manifest.write(tmp_path / "MB-manifest.json")

    assert read_manifest(tmp_path / "MB-manifest.json").settings.pin_server_args == ("max-num-seqs",)


# -- run --measurement hosted -----------------------------------------------------------------------------------------
#: A grant handed to a session started by hand: the sandbox group, the measurement key, the limits and the source.
HANDED = {
    "E2B_API_URL": "http://service.invalid",
    "E2B_SANDBOX_URL": "http://sandboxes.invalid",
    "HYPERLOOM_SANDBOX_KEY_MEASUREMENT": "m-key-000000000000",
    "HYPERLOOM_SANDBOX_TEMPLATES": json.dumps({"measurement": {"2": "ar-01ja-measurement"}}),
    "HYPERLOOM_GRANT_LIMITS": json.dumps({**GRANT, "max_gpus": 8, "max_sandboxes": 3}),
    "HYPERLOOM_SOURCE_REPO": "AMD-AGI/Hyperloom",
    "HYPERLOOM_SOURCE_SHA": "c" * 40,
}
#: What only a Claw host injects, which a session started by hand does not have.
CLAW_ONLY = (
    "HYPERLOOM_INPUT_FILE",
    "HYPERLOOM_RUN_ID",
    "HYPERLOOM_STATE_DIR",
    "HYPERLOOM_MCP_PORT",
    "HYPERLOOM_MCP_TOKEN",
)


@dataclass
class Started:
    """The settings and peers of every session the command started, and the delay of every grant stop armed."""

    sessions: list[tuple[RunSettings, PeerFactory]]
    stops: list[float]


@pytest.fixture
def handed(agent_binaries: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Started:
    """A grant handed over ten minutes after it was created, no Claw input set, sessions recorded rather than run."""

    for name, value in HANDED.items():
        monkeypatch.setenv(name, value)
    for name in CLAW_ONLY:
        monkeypatch.delenv(name, raising=False)
    stamp = datetime.now(timezone.utc) - timedelta(seconds=600)
    monkeypatch.setenv("HYPERLOOM_RUN_CREATED_AT", stamp.isoformat())
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path / "workspace"))
    monkeypatch.setenv("HYPERLOOM_RUNNER_CACHE", str(tmp_path / "runner-cache"))
    started = Started([], [])

    def run_session(settings: RunSettings, peer_factory: PeerFactory, services: object, *_: object) -> int:
        started.sessions.append((settings, peer_factory))
        return 0

    monkeypatch.setattr(cli, "run_session", run_session)
    monkeypatch.setattr(cli, "arm_grant_stop", started.stops.append)
    monkeypatch.setattr(local_peers, "machine_cards", _no_local_cards)
    return started


def test_run_measures_on_local_cards_unless_told_hosted() -> None:
    parser = cli_options.build_parser()

    assert parser.parse_args(["run", *WORKLOAD_ARGS]).measurement == "local"
    assert parser.parse_args(["run", *WORKLOAD_ARGS, "--measurement", "hosted"]).measurement == "hosted"
    with pytest.raises(SystemExit):
        parser.parse_args(["run", *WORKLOAD_ARGS, "--measurement", "cloud"])


@pytest.mark.usefixtures("ready_environment")
def test_a_hosted_run_measures_in_the_sandboxes_of_the_grant_handed_to_it(handed: Started) -> None:
    assert cli.main(["run", *WORKLOAD_ARGS, "--measurement", "hosted"]) == 0

    [(settings, peer_factory)] = handed.sessions
    backend = peer_factory.args[0].backend
    assert type(backend).__name__ == "HostedSandboxes" and not backend.on_this_machine
    host = backend.inputs.host
    assert (host.e2b_api_url, host.run_id, host.input_file, host.state_dir) == (
        "http://service.invalid",
        None,
        None,
        None,
    )
    assert host.sandbox_keys.measurement.reveal() == HANDED["HYPERLOOM_SANDBOX_KEY_MEASUREMENT"]
    assert settings.caps.max_parallel_tests == 3, "TP=2 on 8 GPUs and 3 sandboxes"
    on_three_tests = cli_options.settings_from(
        cli_options.build_parser().parse_args(["run", *WORKLOAD_ARGS]), lambda tp: 3
    )
    assert settings == replace(on_three_tests, max_hours=settings.max_hours), "the flags give the workload"
    assert "HYPERLOOM_SANDBOX_KEY_MEASUREMENT" not in os.environ, "no child process inherits a grant key"


@pytest.mark.usefixtures("ready_environment", "handed")
def test_a_hosted_session_without_the_kb_store_has_no_recipe_kb(monkeypatch: pytest.MonkeyPatch) -> None:
    host = take_host_info(os.environ, require=cli.HANDED_GRANT, require_run=False)
    monkeypatch.setattr(cli, "load_hosted_peers", lambda workload, inputs: None)

    assert cli.hosted_ready_session(host, None).services.recipe_kb is None


@pytest.mark.usefixtures("ready_environment")
def test_a_hosted_run_names_every_shared_directory_it_cannot_write_in_one_message_before_a_session_starts(
    handed: Started, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    blocker = tmp_path / "a-file"
    blocker.write_text("")
    monkeypatch.setenv("HYPERLOOM_RUNNER_CACHE", str(blocker / "runner-cache"))
    monkeypatch.setenv(ARCHIVE_ENV, str(tmp_path / "no-such-archive"))

    assert cli.main(["run", *WORKLOAD_ARGS, "--measurement", "hosted"]) == cli.EXIT_FAILED

    [line] = [line for line in capsys.readouterr().err.splitlines() if "cannot write the shared storage" in line]
    assert f"HYPERLOOM_RUNNER_CACHE {blocker / 'runner-cache'}: ENOTDIR" in line
    assert f"{ARCHIVE_ENV} {tmp_path / 'no-such-archive'}: ENOENT" in line
    assert not handed.sessions


@pytest.mark.usefixtures("ready_environment")
def test_a_hosted_run_handed_a_grant_takes_no_workspace_archive_and_is_refused_where_none_is_named(
    handed: Started, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv(ARCHIVE_ENV)

    assert cli.main(["run", *WORKLOAD_ARGS, "--measurement", "hosted"]) == cli.EXIT_FAILED

    assert f"{ARCHIVE_ENV} is not set" in capsys.readouterr().err
    assert ARCHIVE_ENV not in os.environ and not (tmp_path / "workspace" / "rsi-archive").exists()
    assert not handed.sessions and not handed.stops


@pytest.mark.usefixtures("ready_environment")
@pytest.mark.parametrize("shared", [True, False], ids=["below-shared-storage", "elsewhere"])
def test_a_hosted_run_makes_the_shared_directories_it_writes_2775_when_they_are_missing(
    handed: Started, shared: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent = tmp_path / "shared"
    parent.mkdir()
    parent.chmod(0o2775 if shared else 0o755)  # set up to be shared, or a plain directory
    made = {"HYPERLOOM_RUNNER_CACHE": parent / "runner-cache"}
    for name, directory in made.items():
        monkeypatch.setenv(name, str(directory))

    assert cli.main(["run", *WORKLOAD_ARGS, "--measurement", "hosted"]) == 0

    assert handed.sessions
    for name, directory in made.items():
        mode = stat.S_IMODE(directory.stat().st_mode)
        assert mode == (0o2775 if shared else 0o2775 & ~current_umask() & 0o777), (name, oct(mode))


@pytest.mark.usefixtures("ready_environment")
def test_a_hosted_run_warns_of_a_shared_directory_that_is_not_setgid_and_starts(
    handed: Started, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    cache = tmp_path / "runner-cache"
    cache.mkdir()
    cache.chmod(0o775)
    monkeypatch.setenv("HYPERLOOM_RUNNER_CACHE", str(cache))

    with caplog.at_level(logging.WARNING):
        assert cli.main(["run", *WORKLOAD_ARGS, "--measurement", "hosted"]) == 0

    assert handed.sessions
    assert f"HYPERLOOM_RUNNER_CACHE {cache} is not setgid" in caplog.text


@pytest.mark.usefixtures("ready_environment")
def test_a_hosted_run_ends_before_the_grant_and_is_stopped_a_grace_before_it(
    handed: Started, monkeypatch: pytest.MonkeyPatch
) -> None:
    stamp = datetime.now(timezone.utc) - timedelta(seconds=GRANT["max_runtime_sec"] - 3600)
    monkeypatch.setenv("HYPERLOOM_RUN_CREATED_AT", stamp.isoformat())

    assert cli.main(["run", *WORKLOAD_ARGS, "--measurement", "hosted", "--max-hours", "0"]) == 0

    [(settings, _)] = handed.sessions
    grace = CLOSE_GRACE_CAP_SECONDS
    assert settings.max_hours == pytest.approx((3600 - grace - GRANT_MARGIN_SECONDS) / 3600, abs=0.01)
    assert handed.stops == [pytest.approx(3600 - grace, abs=30)]


@pytest.mark.parametrize(
    "variable",
    [
        "HYPERLOOM_SANDBOX_KEY_MEASUREMENT",
        "HYPERLOOM_SANDBOX_TEMPLATES",
        "HYPERLOOM_GRANT_LIMITS",
        "HYPERLOOM_RUN_CREATED_AT",
        "E2B_API_URL",
        "HYPERLOOM_SOURCE_SHA",
    ],
)
@pytest.mark.usefixtures("ready_environment")
def test_a_grant_missing_a_variable_is_a_usage_error_naming_it_and_no_secret(
    variable: str, handed: Started, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv(variable)

    with pytest.raises(SystemExit) as exc:
        cli.main(["run", *WORKLOAD_ARGS, "--measurement", "hosted"])

    assert exc.value.code == cli.EXIT_USAGE
    err = capsys.readouterr().err
    assert variable in err and HANDED["HYPERLOOM_SANDBOX_KEY_MEASUREMENT"] not in err
    assert handed.sessions == [] and handed.stops == []


BRANCHES_IN_DEV_SANDBOXES = [["--dev-leases", "1"], ["--autonomous-agent", "/agents/a"]]


@pytest.mark.parametrize("extra", BRANCHES_IN_DEV_SANDBOXES, ids=["dev-leases", "agent"])
@pytest.mark.usefixtures("ready_environment")
def test_a_hosted_run_lends_dev_sandboxes_and_runs_agents_in_the_grants_dev_sandboxes(
    extra: list[str], handed: Started, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HYPERLOOM_SANDBOX_KEY_DEV", "dev-key")
    monkeypatch.setenv("HYPERLOOM_SANDBOX_TEMPLATES", json.dumps(TEMPLATES_WITH_DEV))

    assert cli.main(["run", *WORKLOAD_ARGS, "--measurement", "hosted", *extra]) == 0

    [(settings, peer_factory)] = handed.sessions
    assert (settings.dev_leases, settings.agents) in {(1, ()), (0, ("/agents/a",))}
    assert peer_factory.args[0].backend.inputs.host.sandbox_keys.dev.reveal() == "dev-key"
    assert "HYPERLOOM_SANDBOX_KEY_DEV" not in os.environ, "no child process inherits a grant key"


@pytest.mark.parametrize("extra", BRANCHES_IN_DEV_SANDBOXES, ids=["dev-leases", "agent"])
@pytest.mark.parametrize(
    ("given", "missing"),
    [({"HYPERLOOM_SANDBOX_KEY_DEV": None}, "HYPERLOOM_SANDBOX_KEY_DEV"), ({"USER_DATA_PATH": None}, "USER_DATA_PATH")],
    ids=["no-dev-key", "no-user-data"],
)
@pytest.mark.usefixtures("ready_environment")
def test_a_hosted_run_without_what_a_dev_sandbox_needs_is_a_usage_error_naming_it(
    extra: list[str],
    given: dict[str, str | None],
    missing: str,
    handed: Started,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("HYPERLOOM_SANDBOX_KEY_DEV", "dev-key")
    for name in given:
        monkeypatch.delenv(name)

    with pytest.raises(SystemExit) as exc:
        cli.main(["run", *WORKLOAD_ARGS, "--measurement", "hosted", *extra])

    assert exc.value.code == cli.EXIT_USAGE
    err = capsys.readouterr().err
    assert f"need {missing}" in err and "dev-key" not in err
    assert handed.sessions == []


@pytest.mark.parametrize("extra", BRANCHES_IN_DEV_SANDBOXES, ids=["dev-leases", "agent"])
@pytest.mark.parametrize(
    ("changed", "named"),
    [
        ({"HYPERLOOM_SANDBOX_TEMPLATES": json.dumps({**TEMPLATES_WITH_DEV, "dev": {"1": "d1"}})}, "serve [1]"),
        ({"HYPERLOOM_SANDBOX_TEMPLATES": json.dumps({**TEMPLATES_WITH_DEV, "dev": "d"})}, "'dev' templates must map"),
        ({"HYPERLOOM_GRANT_LIMITS": json.dumps({**GRANT, "max_gpus": 3})}, "max_gpus must be at least 4"),
        ({"HYPERLOOM_GRANT_LIMITS": json.dumps({**GRANT, "max_sandboxes": 1})}, "max_sandboxes must be at least 2"),
    ],
    ids=["no-dev-template-of-tp", "malformed-dev-templates", "too-few-gpus", "too-few-sandboxes"],
)
@pytest.mark.usefixtures("ready_environment")
def test_a_hosted_run_that_lends_dev_sandboxes_the_grant_cannot_make_is_a_usage_error_naming_why(
    extra: list[str],
    changed: dict[str, str],
    named: str,
    handed: Started,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("HYPERLOOM_SANDBOX_KEY_DEV", "dev-key")
    monkeypatch.setenv("HYPERLOOM_SANDBOX_TEMPLATES", json.dumps(TEMPLATES_WITH_DEV))
    for name, value in changed.items():
        monkeypatch.setenv(name, value)

    with pytest.raises(SystemExit) as exc:
        cli.main(["run", *WORKLOAD_ARGS, "--measurement", "hosted", *extra])

    assert exc.value.code == cli.EXIT_USAGE
    err = capsys.readouterr().err
    assert named in err and "dev-key" not in err
    assert handed.sessions == []


@pytest.mark.usefixtures("ready_environment")
def test_a_hosted_run_that_lends_nothing_starts_with_a_dev_key_and_no_dev_template(
    handed: Started, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HYPERLOOM_SANDBOX_KEY_DEV", "dev-key")
    monkeypatch.setenv("HYPERLOOM_GRANT_LIMITS", json.dumps({**GRANT, "max_gpus": 3, "max_sandboxes": 1}))

    assert cli.main(["run", *WORKLOAD_ARGS, "--measurement", "hosted"]) == 0

    [(settings, _)] = handed.sessions
    assert (settings.dev_leases, settings.agents) == (0, ())


@pytest.mark.usefixtures("ready_environment")
def test_a_local_run_ignores_a_grant_in_the_environment_and_measures_on_this_machines_cards(
    handed: Started, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(local_peers, "machine_cards", lambda: (0, 1))

    assert cli.main(["run", *WORKLOAD_ARGS]) == 0

    [(settings, peer_factory)] = handed.sessions
    assert peer_factory.args[0].backend == local_peers.LocalCards((0, 1))
    assert settings == _settings() and handed.stops == []
    assert os.environ["HYPERLOOM_SANDBOX_KEY_MEASUREMENT"] == HANDED["HYPERLOOM_SANDBOX_KEY_MEASUREMENT"]


def _sweep_spec(session_dir: Path, tp: int = 2) -> CampaignSpec:
    sweep = {"session_dir": str(session_dir), "concs": [8, 2], "parallel": 4}
    hardware = {**MINIMAL["hardware"], "tp": tp}
    placement = {**MINIMAL["placement"], "measurement": "local"}
    doc = {**MINIMAL, "flow": "conc_sweep", "conc_sweep": sweep, "hardware": hardware, "placement": placement}
    return parse_campaign(doc)


def _sweep_host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """A host whose run keeps its user data in ``tmp_path``, where the swept sessions are."""
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    (tmp_path / "state").mkdir(exist_ok=True)
    return SimpleNamespace(grant_limits=None, state_dir=tmp_path / "state")


def test_a_sweep_spec_sweeps_the_closed_session_it_names_on_its_points_and_tests_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    layout = _ended_before_final(tmp_path / "session")
    host = _sweep_host(tmp_path, monkeypatch)
    swept: list[tuple[Path, RunSettings, float | None]] = []
    ready = SimpleNamespace(peer_factory="peers", services="services")
    sources: list[object] = []
    monkeypatch.setattr(
        cli, "hosted_ready_session", lambda host, workload, *, local, recipe_kb: sources.append(recipe_kb) or ready
    )
    monkeypatch.setattr(cli, "machine_parallel_tests", lambda tp: 2)
    monkeypatch.setattr(
        cli,
        "conc_sweep",
        lambda swept_layout, settings, ready, deadline_unix: (
            swept.append((swept_layout.root, settings, deadline_unix)) or 0
        ),
    )

    start = cli._hosted_sweep(host, _sweep_spec(layout.root))  # type: ignore[arg-type]

    assert start.run() == 0
    assert hosted_run_module.recorded_session(host.state_dir) == layout.root
    assert sources == [cli._swept_recipe_kb], "a sweep reads no Recipe KB"
    [(root, settings, deadline)] = swept
    assert root == layout.root and deadline is None
    assert (settings.conc_sweep_concs, settings.conc_sweep_parallel) == ((2, 8), 4)
    assert settings.caps.max_parallel_tests == 2, "what fits on this run's cards, not what the session ran with"
    expected = replace(_settings(), conc_sweep_concs=(2, 8), conc_sweep_parallel=4)
    assert settings == replace(expected, caps=replace(expected.caps, max_parallel_tests=2))


def test_a_sweep_spec_naming_no_closed_multibranch_session_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = _sweep_host(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="holds no closed multi-branch session"):
        cli._hosted_sweep(host, _sweep_spec(tmp_path / "nothing"))  # type: ignore[arg-type]


def test_a_sweep_spec_whose_tp_is_not_the_sessions_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    layout = _ended_before_final(tmp_path / "session")
    host = _sweep_host(tmp_path, monkeypatch)

    with pytest.raises(ValueError, match="hardware.tp 8 is not the swept session's 2"):
        cli._hosted_sweep(host, _sweep_spec(layout.root, tp=8))  # type: ignore[arg-type]


def test_a_hosted_sweep_ends_with_its_status_as_the_stop_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = _sweep_host(tmp_path, monkeypatch)
    start = cli.HostedStart(lambda: 0, lambda: "conc_sweep_skipped:no_optimization")
    monkeypatch.setattr(cli, "take_host_info", lambda env, require: host)
    monkeypatch.setattr(cli, "_hosted_start", lambda _host: start)
    monkeypatch.setattr(cli, "_stop_before_grant_ends", lambda _host: None)

    assert cli.hosted_run() == 0

    document = json.loads((host.state_dir / hosted_entry.EXIT_FILE).read_text())
    assert document == {"final": True, "returncode": 0, "stop_reason": "conc_sweep_skipped:no_optimization"}


def test_a_frozen_base_that_no_longer_loads_ends_the_run_for_good(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hyperloom.scheduling.final import FrozenBaseUnusable

    host = _sweep_host(tmp_path, monkeypatch)

    def run() -> int:
        raise FrozenBaseUnusable("the session's frozen base cannot be read: it no longer matches its digest")

    monkeypatch.setattr(cli, "take_host_info", lambda env, require: host)
    monkeypatch.setattr(cli, "_hosted_start", lambda _host: cli.HostedStart(run))
    monkeypatch.setattr(cli, "_stop_before_grant_ends", lambda _host: None)

    assert cli.hosted_run() == cli.EXIT_USAGE

    document = json.loads((host.state_dir / hosted_entry.EXIT_FILE).read_text())
    assert (document["final"], document["returncode"]) == (True, cli.EXIT_USAGE)
    assert "no longer matches" in document["error"]


# -- the GPU settings a session declares its cards run at ----------------------------------------------------------

DECLARED_ARGS = (
    "--gpu-power-cap-w", "1400", "--gpu-perf-level", "AUTO", "--gpu-sclk-max-mhz", "2400",
    "--compute-partition-mode", "spx", "--node-power-management", "Disabled", "--node-power-limit-w", "8000",
    "--allow-shared-npm-node",
)  # fmt: skip
DECLARED = DeclaredHardware(
    DeclaredPowerSettings(1400.0, "auto", 2400, "disabled", 8000.0), partition_mode="SPX", allow_shared_npm_node=True
)
#: The same declaration as a campaign spec's ``multibranch`` section and as the manifest's workload spell it.
DECLARED_IN_A_SPEC = {
    "gpu_power_cap_w": 1400,
    "gpu_perf_level": "auto",
    "gpu_sclk_max_mhz": 2400,
    "compute_partition_mode": "SPX",
    "node_power_management": "disabled",
    "node_power_limit_w": 8000,
    "allow_shared_npm_node": True,
}
DECLARED_IN_THE_MANIFEST = {
    "power_cap_w": 1400.0,
    "partition_mode": "SPX",
    "perf_level": "auto",
    "sclk_max_mhz": 2400,
    "npm": "disabled",
    "node_power_limit_w": 8000.0,
    "allow_shared_npm_node": True,
}


@pytest.mark.parametrize(
    "workload", [WORKLOAD_ARGS, AGENTX_ARGS, SCRIPTABLE_ARGS], ids=["inferencex", "agentx", "scriptable"]
)
def test_a_run_declares_the_gpu_settings_its_options_name_and_none_by_default(workload: list[str]) -> None:
    assert _settings(workload=workload).workload.declared == DeclaredHardware()
    assert _settings(*DECLARED_ARGS, workload=workload).workload.declared == DECLARED


@pytest.mark.parametrize(
    ("option", "value", "rule"),
    [
        ("--gpu-power-cap-w", "0", "a positive number of watts"),
        ("--gpu-power-cap-w", "nan", "a positive number of watts"),
        ("--node-power-limit-w", "inf", "a positive number of watts"),
        ("--gpu-sclk-max-mhz", "0", "a positive whole number of MHz"),
    ],
)
def test_a_declared_power_or_clock_limit_no_card_runs_at_is_refused(option: str, value: str, rule: str) -> None:
    with pytest.raises(ValueError, match=f"{option} must be {rule}"):
        _settings(option, value)


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("--gpu-power-cap-w", "many"),
        ("--gpu-sclk-max-mhz", "2400.5"),
        ("--gpu-perf-level", "turbo"),
        ("--node-power-management", "on"),
        ("--compute-partition-mode", "CPX/NPS4"),
    ],
)
def test_a_declared_setting_no_card_can_be_at_is_a_usage_error_naming_its_option(
    option: str, value: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        _settings(option, value)

    assert exc.value.code == cli.EXIT_USAGE
    assert f"argument {option}: invalid" in capsys.readouterr().err


def test_the_manifest_keeps_what_the_session_declares_and_one_written_before_it_declares_nothing(
    tmp_path: Path,
) -> None:
    settings = _settings(*DECLARED_ARGS)
    document = encode(
        SessionManifest(code_version(), dict(rule_pack_identity()), "MB-x", 0.0, 3600.0, settings, "", {})
    )
    _write(tmp_path / "MB-manifest.json", document)

    assert document["settings"]["workload"]["declared"] == DECLARED_IN_THE_MANIFEST
    assert read_manifest(tmp_path / "MB-manifest.json").settings.workload == settings.workload
    undeclared = encode(replace(settings.workload, declared=DeclaredHardware()))["declared"]
    assert undeclared == {"power_cap_w": None, "partition_mode": None}
    del document["settings"]["workload"]["declared"]
    _write(tmp_path / "MB-manifest.json", document)
    assert read_manifest(tmp_path / "MB-manifest.json").settings.workload.declared == DeclaredHardware()


def test_a_manifest_whose_declaration_holds_what_no_session_declares_is_refused(tmp_path: Path) -> None:
    settings = _settings(*DECLARED_ARGS)
    document = encode(
        SessionManifest(code_version(), dict(rule_pack_identity()), "MB-x", 0.0, 3600.0, settings, "", {})
    )
    document["settings"]["workload"]["declared"]["fan_rpm"] = 3000
    _write(tmp_path / "MB-manifest.json", document)

    with pytest.raises(ValueError, match="declared hardware: unknown key 'fan_rpm'"):
        read_manifest(tmp_path / "MB-manifest.json")


def test_a_resume_takes_no_declared_gpu_setting_since_its_manifest_holds_them(tmp_path: Path) -> None:
    beside = ["--gpu-power-cap-w", "1400", "--allow-shared-npm-node"]
    args = cli_options.build_parser().parse_args(["run", "--resume", str(tmp_path), *beside])

    with pytest.raises(ValueError, match="given: gpu_power_cap_w, allow_shared_npm_node"):
        cli_options.refuse_options_beside_resume(args)


@pytest.mark.usefixtures("ready_environment")
def test_a_hosted_spec_declares_the_gpu_settings_it_names_as_run_would(
    host: Host, agent_cli: list[RunSettings], monkeypatch: pytest.MonkeyPatch
) -> None:
    host.spec(multibranch={**SPEC["multibranch"], **DECLARED_IN_A_SPEC})
    on_the_command_line = _settings(*SPEC_RUN_ARGS, *DECLARED_ARGS)
    monkeypatch.setattr(local_peers, "machine_cards", _no_local_cards)

    assert cli.main(["hosted", "run"]) == 0

    assert agent_cli == [on_the_command_line]
    assert on_the_command_line.workload.declared == DECLARED


@pytest.mark.usefixtures("ready_environment")
def test_a_run_on_cards_that_are_not_at_the_settings_it_declares_starts_no_session_and_names_each_card(
    agent_cli: list[RunSettings],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """This machine's eight cards are capped at 1400 W each, as its ``amd-smi`` says (``test_hardware``)."""
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    monkeypatch.setattr(runner_hardware, "check_settings", check_settings)
    monkeypatch.setattr(subprocess, "run", answering(node_amd_smi(range(8))))

    assert cli.main(["run", *WORKLOAD_ARGS, "--gpu-power-cap-w", "1000"]) == cli.EXIT_FAILED

    refusal = capsys.readouterr().err
    assert f"{cli_options.PROG}: cannot run a session, this machine's GPUs are not at the settings" in refusal
    assert [f"GPU {card} power cap is 1400.0 W, declared 1000 W" in refusal for card in range(8)] == [True] * 8
    assert agent_cli == [] and not any(tmp_path.iterdir())
    assert cli.main(["run", *WORKLOAD_ARGS, "--gpu-power-cap-w", "1400"]) == 0
    assert [run.workload.declared.power.power_cap_w for run in agent_cli] == [1400.0]


# -- the declared power cap and performance level a command may set itself -----------------------------------------

#: What a command did about its cards, in order: ``("applied", settings, sessions)`` with the power settings it was to
#: set and how many sessions it had run by then, and ``("restored", sessions)`` once what it set was put back.
CardsSet = list[tuple[object, ...]]


@pytest.fixture
def setting_cards(monkeypatch: pytest.MonkeyPatch, agent_cli: list[RunSettings]) -> Iterator[CardsSet]:
    """A stand-in for what sets this machine's cards, its restore held by a guard of the test's own; yields what the
    command did of it (:data:`CardsSet`)."""

    done: CardsSet = []
    guard = gpu_power_apply._RestoreGuard()
    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGHUP)}

    def apply_for_session(declared: DeclaredPowerSettings, *, owner: str) -> None:
        done.append(("applied", declared, len(agent_cli)))
        guard.arm(lambda: done.append(("restored", len(agent_cli))) or [])

    monkeypatch.setattr(gpu_power_apply, "_GUARD", guard)
    monkeypatch.setattr(gpu_power_apply, "apply_for_session", apply_for_session)
    yield done
    for sig, handler in handlers.items():
        signal.signal(sig, handler)


@pytest.mark.usefixtures("ready_environment")
def test_a_run_given_the_permission_sets_what_it_declares_before_its_session_and_puts_it_back_after(
    setting_cards: CardsSet, agent_cli: list[RunSettings], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))

    assert cli.main(["run", *WORKLOAD_ARGS, *DECLARED_ARGS, "--apply-gpu-power-settings"]) == 0

    assert setting_cards == [("applied", DECLARED.power, 0), ("restored", 1)]
    assert agent_cli == [_settings(*DECLARED_ARGS)], "the permission is the command's: no setting of the session"


@pytest.mark.usefixtures("ready_environment")
def test_a_run_whose_cards_do_not_read_as_it_set_them_starts_no_session_and_puts_them_back(
    setting_cards: CardsSet,
    agent_cli: list[RunSettings],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """This machine's eight cards read 1400 W each whatever was set, as a set that exits 0 and does not take leaves
    them."""
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    monkeypatch.setattr(runner_hardware, "check_settings", check_settings)
    monkeypatch.setattr(subprocess, "run", answering(node_amd_smi(range(8))))
    asked = ["--gpu-power-cap-w", "1000", "--apply-gpu-power-settings"]

    assert cli.main(["run", *WORKLOAD_ARGS, *asked]) == cli.EXIT_FAILED

    assert setting_cards == [("applied", DeclaredPowerSettings(power_cap_w=1000.0), 0), ("restored", 0)]
    refusal = capsys.readouterr().err
    assert "sets only as --apply-gpu-power-settings permits: GPU 0 power cap is 1400.0 W, declared 1000 W" in refusal
    assert agent_cli == [] and not any(tmp_path.iterdir())


@pytest.mark.usefixtures("ready_environment")
def test_a_run_that_may_not_set_its_cards_starts_no_session_and_says_why(
    agent_cli: list[RunSettings], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def refused(declared: DeclaredPowerSettings, *, owner: str) -> NoReturn:
        raise GpuPowerSettingsError("--apply-gpu-power-settings needs root, as amd-smi set does")

    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    monkeypatch.setattr(gpu_power_apply, "apply_for_session", refused)

    assert cli.main(["run", *WORKLOAD_ARGS, "--gpu-perf-level", "high", "--apply-gpu-power-settings"]) == 1

    said = "cannot run a session, the GPU power settings the session declares cannot be applied: "
    assert f"{cli_options.PROG}: {said}--apply-gpu-power-settings needs root" in capsys.readouterr().err
    assert agent_cli == [] and not any(tmp_path.iterdir())


@pytest.mark.usefixtures("ready_environment")
def test_a_run_without_the_permission_sets_nothing_and_warns_of_cards_a_killed_command_left_set(
    setting_cards: CardsSet,
    agent_cli: list[RunSettings],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    monkeypatch.setattr(gpu_power_apply, "orphaned_power_settings_warning", lambda: "GPU 4 at cap 900 W from pid 7")

    with caplog.at_level(logging.WARNING, logger=gpu_power_apply.__name__):
        assert cli.main(["run", *WORKLOAD_ARGS, *DECLARED_ARGS]) == 0

    assert setting_cards == [] and agent_cli == [_settings(*DECLARED_ARGS)]
    assert caplog.messages == ["GPU 4 at cap 900 W from pid 7"]


@pytest.mark.usefixtures("ready_environment")
def test_the_permission_is_a_usage_error_for_a_run_measured_in_hosted_sandboxes(
    handed: Started, capsys: pytest.CaptureFixture[str]
) -> None:
    asked = ["--measurement", "hosted", "--gpu-power-cap-w", "1400", "--apply-gpu-power-settings"]

    with pytest.raises(SystemExit) as exc:
        cli.main(["run", *WORKLOAD_ARGS, *asked])

    assert exc.value.code == cli.EXIT_USAGE
    assert "--apply-gpu-power-settings is not taken with --measurement hosted" in capsys.readouterr().err
    assert handed.sessions == []


@pytest.mark.parametrize("leg", [["final-only"], ["run", "--resume"]], ids=["final-only", "resume"])
@pytest.mark.usefixtures("ready_environment")
def test_a_command_over_a_session_sets_what_its_manifest_declares_only_when_it_is_given_the_permission_again(
    leg: list[str], setting_cards: CardsSet, agent_cli: list[RunSettings], tmp_path: Path
) -> None:
    layout = _ended_before_final(tmp_path / "session")
    document = json.loads(layout.manifest.read_text(encoding="utf-8"))
    document["settings"]["workload"]["declared"] = DECLARED_IN_THE_MANIFEST
    _write(layout.manifest, document)

    assert cli.main([*leg, str(layout.root)]) == 0
    assert setting_cards == [], "what the first command set it put back, and no session keeps the permission"
    assert cli.main([*leg, str(layout.root), "--apply-gpu-power-settings"]) == 0

    assert setting_cards == [("applied", DECLARED.power, 1), ("restored", 2)]
    assert [run.workload.declared for run in agent_cli] == [DECLARED, DECLARED]


def test_a_conc_sweep_takes_the_permission_and_an_enablement_does_not(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    parser = cli_options.build_parser()
    sweep = ["conc-sweep", str(tmp_path)]

    assert parser.parse_args(sweep).apply_gpu_power_settings is False
    assert parser.parse_args([*sweep, "--apply-gpu-power-settings"]).apply_gpu_power_settings is True
    with pytest.raises(SystemExit):
        parser.parse_args(["enablement", *WORKLOAD_ARGS, "--gpu-power-cap-w", "1400", "--apply-gpu-power-settings"])
    assert "unrecognized arguments: --apply-gpu-power-settings" in capsys.readouterr().err


# -- the power budget a session holds its tests to -----------------------------------------------------------------

BUDGET_ARGS = ("--max-power-w", "2800", "--max-per-gpu-power-w", "750.5")
BUDGET = PowerBudget(2800.0, 750.5)


@pytest.mark.parametrize("workload", [WORKLOAD_ARGS, AGENTX_ARGS], ids=["inferencex", "agentx"])
def test_a_run_holds_its_tests_to_the_power_budget_its_options_name_and_to_none_by_default(workload: list[str]) -> None:
    assert _settings(workload=workload).workload.power_budget == PowerBudget()
    assert _settings(*BUDGET_ARGS, workload=workload).workload.power_budget == BUDGET
    assert _settings(*BUDGET_ARGS[:2], workload=workload).workload.power_budget == PowerBudget(total_w=2800.0)
    assert _settings(*BUDGET_ARGS[2:], workload=workload).workload.power_budget == PowerBudget(per_gpu_w=750.5)


def test_a_per_gpu_ceiling_is_held_to_whatever_the_total_one_is() -> None:
    """Four cards at 800 W each may draw 3200 W, more than the 2800 W the test may: both ceilings hold, and the lower
    one binds."""
    budget = _settings("--max-power-w", "2800", "--max-per-gpu-power-w", "800", "--tp", "4").workload.power_budget

    assert budget == PowerBudget(2800.0, 800.0)


@pytest.mark.parametrize("option", ["--max-power-w", "--max-per-gpu-power-w"])
@pytest.mark.parametrize("value", ["0", "-5", "nan", "inf"])
def test_a_power_ceiling_no_test_can_be_held_to_is_refused(option: str, value: str) -> None:
    with pytest.raises(ValueError, match=f"{option} must be a positive number of watts"):
        _settings(option, value)


@pytest.mark.parametrize(
    ("option", "values", "complaint"),
    [
        ("--max-power-w", ("many",), "argument --max-power-w: invalid float value"),
        ("--max-per-gpu-power-w", ("0", "700"), "unrecognized arguments: 700"),
    ],
    ids=["no-number", "a-card-and-its-ceiling"],
)
def test_a_power_ceiling_that_is_not_one_number_of_watts_is_a_usage_error(
    option: str, values: tuple[str, ...], complaint: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--max-per-gpu-power-w`` takes one number of watts and no ``GPU_ID``: a session's tests hold no fixed card."""
    with pytest.raises(SystemExit) as exc:
        _settings(option, *values)

    assert exc.value.code == cli.EXIT_USAGE
    assert complaint in capsys.readouterr().err


@pytest.mark.parametrize("budget", [BUDGET_ARGS, BUDGET_ARGS[:2], BUDGET_ARGS[2:]], ids=["both", "total", "per-gpu"])
def test_a_scriptable_workload_takes_no_power_budget(budget: tuple[str, ...]) -> None:
    refusal = "is not taken by a scriptable workload, whose power is recorded over its whole script"
    with pytest.raises(ValueError) as refused:
        _settings(*budget, workload=SCRIPTABLE_ARGS)

    assert [f"{option} {refusal}" in str(refused.value) for option in budget[::2]] == [True] * (len(budget) // 2)
    with pytest.raises(ValueError, match="a scriptable workload takes no power budget"):
        replace(_settings(workload=SCRIPTABLE_ARGS).workload, power_budget=BUDGET)


def test_the_manifest_keeps_the_power_budget_and_one_written_before_it_holds_the_tests_to_none(tmp_path: Path) -> None:
    settings = _settings(*BUDGET_ARGS)
    document = encode(
        SessionManifest(code_version(), dict(rule_pack_identity()), "MB-x", 0.0, 3600.0, settings, "", {})
    )
    _write(tmp_path / "MB-manifest.json", document)

    assert document["settings"]["workload"]["power_budget"] == {"total_w": 2800.0, "per_gpu_w": 750.5}
    assert read_manifest(tmp_path / "MB-manifest.json").settings.workload == settings.workload
    assert encode(_settings().workload)["power_budget"] == {"total_w": None, "per_gpu_w": None}
    del document["settings"]["workload"]["power_budget"]
    _write(tmp_path / "MB-manifest.json", document)
    assert read_manifest(tmp_path / "MB-manifest.json").settings.workload.power_budget == PowerBudget()


def test_a_manifest_whose_power_budget_no_test_can_be_held_to_is_refused(tmp_path: Path) -> None:
    settings = _settings(*BUDGET_ARGS)
    document = encode(
        SessionManifest(code_version(), dict(rule_pack_identity()), "MB-x", 0.0, 3600.0, settings, "", {})
    )
    document["settings"]["workload"]["power_budget"]["per_gpu_w"] = -750.5
    _write(tmp_path / "MB-manifest.json", document)

    with pytest.raises(ValueError, match="a per-GPU power budget is a positive number of watts"):
        read_manifest(tmp_path / "MB-manifest.json")


def test_a_resume_takes_no_power_budget_since_its_manifest_holds_it(tmp_path: Path) -> None:
    args = cli_options.build_parser().parse_args(["run", "--resume", str(tmp_path), *BUDGET_ARGS])

    with pytest.raises(ValueError, match="given: max_power_w, max_per_gpu_power_w"):
        cli_options.refuse_options_beside_resume(args)


@pytest.mark.usefixtures("ready_environment")
def test_a_hosted_spec_holds_its_tests_to_the_power_budget_it_names_as_run_would(
    host: Host, agent_cli: list[RunSettings], monkeypatch: pytest.MonkeyPatch
) -> None:
    host.spec(multibranch={**SPEC["multibranch"], "max_power_w": 2800, "max_per_gpu_power_w": 750.5})
    on_the_command_line = _settings(*SPEC_RUN_ARGS, *BUDGET_ARGS)
    monkeypatch.setattr(local_peers, "machine_cards", _no_local_cards)

    assert cli.main(["hosted", "run"]) == 0

    assert agent_cli == [on_the_command_line]
    assert on_the_command_line.workload.power_budget == BUDGET


@pytest.mark.usefixtures("ready_environment")
def test_a_run_under_a_power_budget_starts_no_session_where_gpu_power_cannot_be_sampled(
    agent_cli: list[RunSettings],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    monkeypatch.setenv(GPU_POWER_SAMPLING_ENV, "0")

    assert cli.main(["run", *WORKLOAD_ARGS, "--max-power-w", "2800"]) == cli.EXIT_FAILED

    refusal = capsys.readouterr().err
    assert f"{cli_options.PROG}: cannot run a session, the session sets a power budget" in refusal
    assert f"cannot sample GPU power, so no test could be shown to keep it: {GPU_POWER_SAMPLING_ENV}=0" in refusal
    assert agent_cli == [] and not any(tmp_path.iterdir())
    monkeypatch.setattr(peers_module, "gpu_power_sampling_unavailable", lambda: "")
    assert cli.main(["run", *WORKLOAD_ARGS, "--max-power-w", "2800"]) == 0
    assert [run.workload.power_budget for run in agent_cli] == [PowerBudget(total_w=2800.0)]
