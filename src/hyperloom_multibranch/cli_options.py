# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The argparse parser of ``hyperloom-multibranch`` and the run settings the options of ``run`` make."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

from hyperloom.common.model_paths import resolve_serving_model_path
from hyperloom.frameworks.framework_paths import (
    OPERATOR_SCRIPTS_DIR_ENV,
    benchmark_script_in,
    framework_root_env_names,
)
from hyperloom.frameworks.framework_registry import is_scriptable, is_supported, model_name_env
from hyperloom.frameworks.framework_registry import names as framework_names
from hyperloom.common.workspace import ENV_USER_DATA_PATH, workspace_root
from hyperloom.common.perf_metric import DATASET_PATH_ENV, add_latency_budget_argument
from hyperloom.common.url_userinfo import CREDENTIALED_URL_RE
from hyperloom_common.credential_names import is_credential_env_name
from hyperloom_common.fs_utils import lies_within
from hyperloom.common.workload_defaults import DEFAULT_CONC, DEFAULT_EP, DEFAULT_ISL, DEFAULT_OSL
from hyperloom.common.concurrencies import parse_concurrencies
from hyperloom.launch.context_length import resolve_run_max_model_len
from hyperloom_multibranch.blackboard.knowledge.reference_leads import INFERENCEX_REFERENCE
from hyperloom_multibranch.contracts.toolbox import WorkloadKind
from hyperloom_multibranch.enablement.settings import EnablementSettings
from hyperloom_multibranch.rulegate.agentx import AgentXObjective
from hyperloom_multibranch.run_defaults import (
    SCRIPTABLE_CONC,
    THIS_MACHINE,
    ThisMachine,
    fill_run_defaults,
    settle_topology,
    workload_line,
)
from hyperloom_multibranch.scheduling import review
from hyperloom_multibranch.scheduling.budget import MB_DEFAULT_MAX_HOURS
from hyperloom_multibranch.scheduling.local_peers import machine_parallel_tests
from hyperloom_multibranch.scheduling.reference import ReferenceSource, reference_source
from hyperloom_multibranch.scheduling.roster import RosterCaps
from hyperloom_multibranch.scheduling.settings import (
    AGENT_PORT,
    DEFAULT_AGENTX_OBJECTIVE,
    DEFAULT_CONC_SWEEP_PARALLEL,
    DOSSIER_MINUTES,
    MAX_BOOT_BUDGET_SEC,
    SHARE_MINUTES,
    InferenceXShape,
    KernelOptimizer,
    OperatorScript,
    PlaybookMode,
    RunSettings,
    ScriptableShape,
    Workload,
    session_early_stop,
)
from hyperloom_multibranch.specialist.component_agent import AgentRefused, dossier_lacks, read_launch
from inference_suite import UserFileError, parse_inferencex_commit, parse_user_file
from inference_suite.contracts import BaseLaunchError, ConfigError, ScriptableWorkload

log = logging.getLogger(__name__)

PROG = "hyperloom-multibranch"
MAX_PORT = 65535
DEFAULT_MAX_BRANCHES = 4
DEFAULT_JUDGE_INTERVAL_SECONDS = 600.0
ENCODING = "utf-8"
FILE_METAVAR = "FILE"
DIR_METAVAR = "DIR"
#: The options ``run`` requires unless it is given ``--resume``, by their argparse names; the others of the workload
#: have defaults (:mod:`~hyperloom_multibranch.run_defaults`).
RUN_REQUIRED = ("model",)
#: The options an inferencex workload takes and an agentx or scriptable one refuses.
SEQUENCE_LENGTHS = ("isl", "osl")
#: The argparse action of an option the user may give more than once, each giving one more value.
REPEATABLE = "append"
#: The argparse action of a switch, an option that takes no value and is on when given.
SWITCH = "store_true"
#: Where ``run`` measures: this machine's cards, or the sandboxes of a grant handed to it.
LOCAL_MEASUREMENT, HOSTED_MEASUREMENT = "local", "hosted"
#: The command that runs FINAL and CLOSE alone over a session directory.
FINAL_ONLY_COMMAND = "final-only"
#: The command that runs the concurrency sweep of a closed session.
CONC_SWEEP_COMMAND = "conc-sweep"
#: The command a host runs a session under, with the campaign spec it injects.
HOSTED_COMMAND = "hosted"
#: The command that tries a combo's baseline and repairs it until it serves.
ENABLEMENT_COMMAND = "enablement"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=PROG, description="Run a multi-branch optimization session.")
    commands = parser.add_subparsers(dest="command", required=True)
    _add_run_options(commands.add_parser("run", help="Run one session: PRELUDE, EXPLORE, FINAL and CLOSE."))
    _add_enablement_options(
        commands.add_parser(
            ENABLEMENT_COMMAND,
            help=(
                "Try a combo's baseline on this machine's cards and, when its server does not serve or its answers"
                " fail the accuracy floor, repair it one round at a time; leaves a base launch record for run's"
                " --reference-script in DIR/handover. Exits 0 when the combo is enabled, 1 when it is not, 2 for a"
                " usage error and 3 when another run holds DIR."
            ),
        )
    )
    review.add_parser(commands)
    final_only = commands.add_parser(
        FINAL_ONLY_COMMAND,
        help=(
            "Emergency recovery: run FINAL and CLOSE over a session directory that ended before FINAL, a session"
            " killed with its machine included. It rewrites that session's report, breakdown and"
            " manifest, and exits as that session did, so a session that did not run its course still fails."
            " Refused if the session is still running, already chose in FINAL, or was written by another tree than"
            " this one."
        ),
    )
    final_only.add_argument("session_dir", type=Path, help="The session directory of the run to finish.")
    _add_leg_options(final_only)
    conc_sweep = commands.add_parser(
        CONC_SWEEP_COMMAND,
        help=(
            "Sweep a closed session's root, and the commit FINAL chose when it gained over the root, over the"
            " concurrencies of the base's InferenceX recipe, measured on this machine; the points already measured are"
            " kept."
        ),
    )
    conc_sweep.add_argument("session_dir", type=Path, help="The session directory of a closed run.")
    _add_conc_sweep_options(conc_sweep, concs=None, parallel=None)
    _add_leg_options(conc_sweep)
    hosted = commands.add_parser(HOSTED_COMMAND, help="Run under a host that injects the campaign spec and its inputs.")
    hosted_commands = hosted.add_subparsers(dest="hosted_command", required=True)
    hosted_commands.add_parser(
        "run",
        help="Run the injected spec's session, or resume or finish an earlier start's; exit.json says when it is over.",
    )
    return parser


def _add_run_options(run: argparse.ArgumentParser) -> None:
    resume = (
        "Continue the session in SESSION_DIR, which ended before FINAL, on its own settings; no other option but"
        " --extend-hours, -v, --launch-info-file and --degraded-kb."
    )
    run.add_argument("--resume", type=Path, metavar="SESSION_DIR", help=resume)
    run.add_argument(
        "--extend-hours",
        type=_positive_hours,
        metavar="N",
        help="Beside --resume: move the session's deadline N hours later, on top of the time it was down.",
    )
    _add_workload_options(run)
    _add_budget_options(run)
    _add_specialist_input_options(run)
    _add_concurrency_options(run)
    _add_playbook_option(run)
    _add_leg_options(run)


def _add_enablement_options(enablement: argparse.ArgumentParser) -> None:
    """The workload and base launch as ``run`` takes them, how long the repair may take and where it is left."""

    _add_workload_options(enablement)
    _add_max_hours_option(enablement, "the baseline and every round included")
    enablement.add_argument(
        "--out",
        type=Path,
        metavar="DIR",
        help=(
            "Where the run is left: DIR/handover holds verdict.json and, for an enabled combo, base_launch.json and"
            " patches/; the rest of DIR is the run's working files. Default a new directory under the workspace's"
            " directory of the model."
        ),
    )
    _add_launcher_options(enablement)


#: The options of this process, not of its session: each run over a session takes its own, beside ``--resume`` too.
LEG_OPTIONS = ("verbose", "launch_info_file", "degraded_kb")


def _add_leg_options(parser: argparse.ArgumentParser) -> None:
    _add_launcher_options(parser)
    parser.add_argument(
        "--degraded-kb",
        action=SWITCH,
        help=(
            "Run with no Recipe KB, as hyperloom optimize's --degraded-kb: PRELUDE reads no warm-start leads and CLOSE"
            " writes nothing back (final-only runs CLOSE only; conc-sweep reads no Recipe KB with or without it)."
            " KB_STORE_URL, KB_STORE_TOKEN and KNOWLEDGE_LOCAL_ROOT are not read."
        ),
    )


def _add_launcher_options(parser: argparse.ArgumentParser) -> None:
    """What the launcher of a command that measures gives it: how much it logs and where its launch line is kept."""

    parser.add_argument("-v", "--verbose", action=SWITCH, help="Log at debug level.")
    parser.add_argument(
        "--launch-info-file",
        type=Path,
        metavar="PATH",
        help="Write the keys of the HYPERLOOM_LAUNCH stdout line to PATH as JSON, creating its parent directory.",
    )


def _add_scriptable_options(run: argparse.ArgumentParser) -> None:
    """The options only a scriptable workload takes."""

    run.add_argument(
        "--xdit-model-name",
        dest="xdit_model_name",
        default=None,
        help=(
            "The name xDiT's model registry knows --model by, its Hugging Face id (e.g. black-forest-labs/FLUX.2-dev),"
            " as for hyperloom optimize; required for a scriptable workload of --framework xdit, refused for any"
            " other."
        ),
    )
    run.add_argument(
        "--framework-path",
        type=Path,
        default=None,
        metavar=DIR_METAVAR,
        help=(
            "The checkout a scriptable workload of --framework custom runs, as for hyperloom optimize; required for"
            " it, refused for any other. Only a session measured on this machine's cards takes it."
        ),
    )
    run.add_argument(
        "--benchmark-scripts-dir",
        type=Path,
        default=None,
        metavar=DIR_METAVAR,
        help=(
            "The directory of the operator's script a scriptable workload of --framework custom runs as its base:"
            " custom_<gpu-type>.sh, else its only .sh; required for --framework custom, refused for any other."
        ),
    )
    run.add_argument(
        "--extra-env",
        action=REPEATABLE,
        default=None,
        metavar="NAME=VALUE",
        help=(
            "A variable every test of --framework custom gives the operator's script, as for hyperloom optimize;"
            " repeatable. Refused for any other framework, and for a name the round, the measurement or the"
            " options above set, or one that reads as an acceptance threshold."
        ),
    )
    add_latency_budget_argument(run, filter(is_scriptable, framework_names()))


def _add_agentx_options(run: argparse.ArgumentParser) -> None:
    """The options only an agentx workload takes."""

    run.add_argument(
        "--agentx-duration-sec",
        type=int,
        default=None,
        help="Trace window of an agentx workload's tests, written as the benchmark's DURATION; refused for inferencex.",
    )
    run.add_argument(
        "--agentx-objective",
        choices=[objective.value for objective in AgentXObjective],
        default=None,
        help=f"Axis an agentx workload is graded on, default {DEFAULT_AGENTX_OBJECTIVE.value}: a "
        f"{DEFAULT_AGENTX_OBJECTIVE.bar_pct:g}%% gain on it is "
        "kept while P90 interactivity and the other axis (total token throughput, or P50 interactivity) hold within "
        "the noise band. total_token_throughput suits a high --conc only: at a low one the trace's tool and think "
        "time paces the lanes, so a server gain barely moves it. Refused for inferencex.",
    )


def _add_topology_options(run: argparse.ArgumentParser) -> None:
    run.add_argument(
        "--tp",
        type=int,
        help=(
            "Tensor-parallel size; must fit the machine's cards. Default the one the session's base launch resolves"
            " to on this machine's cards: --reference-script's, else the recipe's. Required with --measurement hosted."
        ),
    )
    run.add_argument(
        "--ep",
        type=int,
        default=None,
        help=(
            "Expert-parallel size the server runs at; default the base launch's when --tp is not given or"
            f" --reference-script is, else {DEFAULT_EP}."
        ),
    )


def _add_workload_shape_options(run: argparse.ArgumentParser) -> None:
    """The workload's options besides the model, each with the default it takes when not given
    (:mod:`~hyperloom_multibranch.run_defaults`)."""

    record = "the base launch record --reference-script names"
    run.add_argument(
        "--framework",
        help=(
            f"Inference framework, e.g. vllm or sglang; default the one {record} was resolved for, else the one whose"
            " package this machine holds. Required with --measurement hosted."
        ),
    )
    run.add_argument(
        "--gpu-type",
        type=str.lower,
        help=(
            "The label results are filed under, e.g. mi355x, in any case; default the label of this machine's cards."
            " Required with --measurement hosted."
        ),
    )
    run.add_argument(
        "--workload",
        choices=[kind.value for kind in WorkloadKind],
        help=f"Workload kind; default the one {record} was resolved for, else inferencex, or agentx when"
        " HYPERLOOM_AGENTX is on.",
    )
    _add_topology_options(run)
    run.add_argument(
        "--conc",
        type=int,
        help=(
            f"Concurrency of the primary operating point; default {DEFAULT_CONC} for inferencex and"
            f" {SCRIPTABLE_CONC}, the only one it takes, for scriptable; required for agentx."
        ),
    )
    for name, default in zip(SEQUENCE_LENGTHS, (DEFAULT_ISL, DEFAULT_OSL)):
        run.add_argument(
            f"--{name}", type=int, default=None, help=f"Default {default} for inferencex; refused otherwise."
        )
    _add_agentx_options(run)
    _add_scriptable_options(run)
    run.add_argument(
        "--precision",
        help=(
            "Model precision, as hyperloom optimize spells it; default the one the checkpoint's config.json names,"
            " required when it cannot be read or names none. A given one the checkpoint contradicts is kept, with a"
            " warning."
        ),
    )


def _add_workload_options(run: argparse.ArgumentParser) -> None:
    """The fixed workload, spelled as ``hyperloom optimize`` spells it, and the kernel optimizer its recipes are scoped
    to."""

    run.add_argument("--model", help="Model path, or an id found under HL_MODEL_BASE or in the Hugging Face cache.")
    _add_workload_shape_options(run)
    run.add_argument(
        "--boot-budget-sec",
        type=int,
        default=None,
        help=(
            "How long, at least, the server of a test may take to be ready, in seconds, at most"
            f" {MAX_BOOT_BUDGET_SEC} (6 h); the round raises the server's own start timeout above it."
            " It only lengthens: a test runs for its trace window, if any, plus 1800 s plus"
            " this budget when that is longer than its default timeout, and a boot may take this budget when that is"
            " longer than half of the timeout. Not given, a boot may take half of a test's timeout, which is 3600 s"
            " for inferencex and the trace window plus 3600 s for agentx."
        ),
    )
    run.add_argument(
        "--kernel-optimizer",
        choices=[optimizer.value for optimizer in KernelOptimizer],
        default=KernelOptimizer.FORGE.value,
        help="Kernel optimizer the session's recipes are scoped to.",
    )
    run.add_argument(
        "--reference-script",
        dest="reference_script",
        type=Path,
        default=None,
        metavar=FILE_METAVAR,
        help=(
            "The session's base launch, as for hyperloom optimize: a shell launch script, or a base launch record"
            " (hyperloom-base-launch/1) frozen by another session, which is frozen without reading any recipe source"
            " (examples/multibranch-agent-launch). It wins over every recipe source; omitted, the base comes from"
            " InferenceX, then the framework's cookbook, then the default table. Every component agent is"
            " served the frozen base. Not the --reference directories the specialists read."
        ),
    )
    run.add_argument(
        "--inferencex-commit",
        dest="inferencex_commit",
        default="",
        metavar="SHA",
        help=(
            "Resolve the session's base launch from InferenceX at this commit (a full sha, or a prefix of 7 or more hex"
            " digits) instead of the head of its main, and record the full sha in the frozen base; the cookbooks are"
            " still read at main. A commit InferenceX does not have, or one that lacks code the resolver runs, stops"
            " the session before PRELUDE; a resumed session keeps its frozen base."
        ),
    )


def _add_max_hours_option(parser: argparse.ArgumentParser, covers: str) -> None:
    parser.add_argument(
        "--max-hours", type=float, default=MB_DEFAULT_MAX_HOURS, help=f"Wall-clock budget, {covers}; 0 = none."
    )


def _add_budget_options(run: argparse.ArgumentParser) -> None:
    """What the session may spend: wall-clock time, GPU hours, LLM dollars and live branches."""

    _add_max_hours_option(run, "PRELUDE included")
    run.add_argument(
        "--max-gpu-hours",
        type=float,
        default=0.0,
        help=(
            "GPU hours the session may use, tests' GPU time plus card time any lease holds;"
            " EXPLORE ends when FINAL's share is all that is left; 0 = none."
        ),
    )
    run.add_argument(
        "--max-llm-usd",
        type=float,
        default=0.0,
        help=(
            "Dollars the session's recorded LLM calls may cost; EXPLORE ends there; 0 = none."
            " Refused when the price sheet lists no rate for the judge's or the specialists' model."
        ),
    )
    run.add_argument(
        "--max-branches", type=int, default=DEFAULT_MAX_BRANCHES, help="Specialist branches not stopped, at most."
    )


def _add_concurrency_options(run: argparse.ArgumentParser) -> None:
    """How much runs at once and how often the judge looks: tests, a branch's K, dev sandboxes and judge calls."""

    run.add_argument(
        "--max-parallel-tests",
        type=int,
        default=None,
        help="Tests running at once; default as many as the machine's cards, or the grant, run at TP.",
    )
    run.add_argument(
        "--max-k-per-branch",
        type=int,
        default=None,
        help="Highest specialist K, which a specialist's branch opens at; default --max-parallel-tests.",
    )
    run.add_argument(
        "--dev-leases",
        type=int,
        default=0,
        metavar="N",
        help="Dev sandboxes lent to the specialists at once, from the cards tests are measured on; 0 = none.",
    )
    run.add_argument(
        "--enable-conc-sweep",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "After CLOSE, sweep the root, and the commit FINAL chose when it gained over the root, over the base's"
            " InferenceX recipe concurrencies."
        ),
    )
    _add_conc_sweep_options(run, concs=(), parallel=DEFAULT_CONC_SWEEP_PARALLEL)
    run.add_argument(
        "--measurement",
        choices=(LOCAL_MEASUREMENT, HOSTED_MEASUREMENT),
        default=LOCAL_MEASUREMENT,
        help=(
            "Where tests run: this machine's cards, or the sandboxes of the grant the environment hands over"
            " (E2B_API_URL, E2B_SANDBOX_URL, HYPERLOOM_SANDBOX_KEY_MEASUREMENT, HYPERLOOM_SANDBOX_TEMPLATES,"
            " HYPERLOOM_GRANT_LIMITS, HYPERLOOM_RUN_CREATED_AT, HYPERLOOM_SOURCE_REPO, HYPERLOOM_SOURCE_SHA)."
        ),
    )
    run.add_argument(
        "--judge-interval-sec", type=float, default=DEFAULT_JUDGE_INTERVAL_SECONDS, help="Seconds between judge calls."
    )


def _add_playbook_option(run: argparse.ArgumentParser) -> None:
    """Which scheduling playbook the session plays after PRELUDE."""

    run.add_argument(
        "--playbook",
        choices=[mode.value for mode in PlaybookMode],
        default=PlaybookMode.AUTO.value,
        help=(
            "The scheduling playbook the session plays from the RSI archive: the champion, or, in a "
            "challenger session, the oldest playbook on trial; auto (the default) makes half the sessions, drawn by "
            "their id, challenger sessions."
        ),
    )


def _add_specialist_input_options(run: argparse.ArgumentParser) -> None:
    """What the user gives the specialists to work from: their own directions, the third-party agents some branches
    run, and the material they read."""

    run.add_argument(
        "--specialist-prompt",
        dest="specialist_prompts",
        action=REPEATABLE,
        type=Path,
        default=None,
        metavar=FILE_METAVAR,
        help="A direction for one specialist; repeatable, each opens one branch where EXPLORE starts, "
        "within --max-branches.",
    )
    _add_agent_options(run)
    run.add_argument(
        "--reference",
        dest="references",
        action=REPEATABLE,
        default=None,
        metavar="NAME=DIR",
        help="A directory of reference material the specialists read; repeatable. It is copied to MB-reference/NAME"
        " before PRELUDE, and the commit its checkout is on is recorded in the manifest. The specialists are briefed on"
        " leads from InferenceX's reference launches for the workload only when an InferenceX checkout is given as"
        f" --reference {INFERENCEX_REFERENCE}=DIR; under any other name it is plain reference.",
    )


def _add_agent_options(run: argparse.ArgumentParser) -> None:
    """The third-party agents some branches run, and what the component agents among them are given."""

    run.add_argument(
        "--autonomous-agent",
        dest="agents",
        action=REPEATABLE,
        default=None,
        metavar="SOURCE",
        help=(
            "A third-party agent to run end to end on one branch, a git URL (URL@ref for a ref) or a local path;"
            " repeatable, each opens one branch where EXPLORE starts, within --max-branches."
        ),
    )
    run.add_argument(
        "--agent-directions",
        dest="agent_directions",
        type=Path,
        default=None,
        metavar=FILE_METAVAR,
        help=(
            'A directions map, a JSON list of directions or {"directions": [...]} as a component agent\'s'
            " component.plan reads it; split into disjoint shares, one per component agent (an --autonomous-agent an"
            " installed adapter recognises), before EXPLORE opens their branches. Default: for two or more of them,"
            " the map of a dossier pass a mapping branch runs in EXPLORE (--agent-dossier-minutes), else one the"
            " adapter generates from the root's profile; each share then opens as a branch of its own."
        ),
    )
    _add_agent_minutes_options(run)
    _add_agent_start_options(run)
    _add_agent_review_options(run)


def _add_agent_minutes_options(run: argparse.ArgumentParser) -> None:
    """How long the dossier pass may take to make the agent map, and how long its shares must have left to open."""

    run.add_argument(
        "--agent-dossier-minutes",
        dest="agent_dossier_minutes",
        type=float,
        default=DOSSIER_MINUTES,
        metavar="MINUTES",
        help=(
            "Without --agent-directions, how long the dossier pass that maps two or more component agents' directions"
            " may run on its mapping branch before their share branches open, out of EXPLORE's time, while the other"
            " branches work; it ends once its map is set. A component agent starts no"
            f" iteration with under 63 minutes left, so less runs none; 0 skips it (default {DOSSIER_MINUTES:g})."
        ),
    )
    run.add_argument(
        "--agent-share-minutes",
        dest="agent_share_minutes",
        type=float,
        default=SHARE_MINUTES,
        metavar="MINUTES",
        help=(
            "The least time to their cutoff the share branches of a split map must still have, after the dossier pass"
            " and the review, to open: one iteration of a component agent. Below it none opens, and the session says"
            " why. It is also the least an agent branch whose lease finds no free cards must still have to run to"
            f" keep waiting for them; 0 always opens them and waits while any time is left (default {SHARE_MINUTES:g})."
        ),
    )


def _add_agent_start_options(run: argparse.ArgumentParser) -> None:
    """How a component agent is started: its pack, the launch its recipe adds to, and its servers' ports."""

    run.add_argument(
        "--agent-pack",
        dest="agent_pack",
        default=None,
        metavar="NAME",
        help="The pack a component agent runs, the name of one pack directory in its checkout; default: the adapter's.",
    )
    run.add_argument(
        "--agent-launch",
        dest="agent_launch",
        type=Path,
        default=None,
        metavar=FILE_METAVAR,
        help=(
            "For a component agent: the launch an AgentX recipe's adds to (server_flags, server_env,"
            " model_name; examples/multibranch-agent-launch), served instead of the session's frozen base,"
            " which the component agents are served without it. A base launch record is given as --reference-script."
        ),
    )
    run.add_argument(
        "--agent-port",
        dest="agent_port",
        type=int,
        default=None,
        metavar="PORT",
        help=(
            "The first port of the blocks the --autonomous-agent servers take, one block per agent and one for the"
            f" dossier pass; sessions that share a machine each need their own (default {AGENT_PORT})."
        ),
    )


def _add_agent_review_options(run: argparse.ArgumentParser) -> None:
    """The stages of a person's review of the agent map: stop once it is made, run on a reviewed one, or skip the
    review."""

    run.add_argument(
        "--stop-after-map",
        dest="stop_after_map",
        action=SWITCH,
        help=(
            "End the session before EXPLORE once the component agents' directions are mapped, those of a single one"
            " too: PRELUDE, the dossier pass (--agent-dossier-minutes; with 0, a map generated from the root's"
            " profile), then CLOSE. The map and its dossier are kept in the session's MB-agent-map/ for review."
        ),
    )
    run.add_argument(
        "--agent-dossier",
        dest="agent_dossier",
        type=Path,
        default=None,
        metavar="DIR",
        help=(
            "The dossier the reviewed --agent-directions map was made with, a directory with the component agent's"
            " dossier index: every component agent's branch gets it in its checkout, as it would a dossier pass's"
            " (a --stop-after-map session keeps it under MB-agent-map/dossier/)."
        ),
    )
    run.add_argument(
        "--no-review-gate",
        dest="review_gate",
        action="store_false",
        help=(
            "Open the component agents' branches without a person's review: by default they wait once their map"
            " is made, holding no cards, until `hyperloom review --session DIR approve` (or reject); the"
            " other branches go on, and a --agent-directions map is reviewed before EXPLORE. With this flag nothing"
            " waits, and the component agents are started with their own review gate off. For unattended runs, and for"
            " the second stage of a reviewed run."
        ),
    )


def _positive(args: argparse.Namespace, names: tuple[str, ...]) -> list[str]:
    return [f"--{name.replace('_', '-')} must be positive" for name in names if getattr(args, name) <= 0]


def _shape_errors(args: argparse.Namespace) -> list[str]:
    given = [name for name in SEQUENCE_LENGTHS if getattr(args, name) is not None]
    if WorkloadKind(args.workload) is WorkloadKind.AGENTX:
        return [f"--{name} is not taken by an agentx workload, whose trace fixes its requests" for name in given]
    if WorkloadKind(args.workload) is WorkloadKind.SCRIPTABLE:
        return [f"--{name} is not taken by a scriptable workload, whose script fixes what it makes" for name in given]
    return _positive(args, SEQUENCE_LENGTHS)


def _agentx_only_errors(args: argparse.Namespace) -> list[str]:
    given = [name for name in ("agentx_duration_sec", "agentx_objective") if getattr(args, name) is not None]
    if WorkloadKind(args.workload) is WorkloadKind.INFERENCEX:
        return [f"--{name.replace('_', '-')} is not taken by an inferencex workload" for name in given]
    if WorkloadKind(args.workload) is WorkloadKind.SCRIPTABLE:
        return [f"--{name.replace('_', '-')} is not taken by a scriptable workload" for name in given]
    return _positive(args, tuple(name for name in given if name != "agentx_objective"))


def _ships_script(framework: str) -> bool:
    """Whether a scriptable workload runs *framework*: it ships the script one runs."""
    return is_supported(framework) and model_name_env(framework) is not None


#: The options that name the operator's own script, which a scriptable workload of ``custom`` runs, by argparse name.
OPERATOR_OPTIONS = ("framework_path", "benchmark_scripts_dir", "extra_env")


def _scriptable_errors(args: argparse.Namespace) -> list[str]:
    """What a scriptable workload's options say wrong, or any other's that only a scriptable one takes: its script
    makes one image at a time and launches no server, so it takes no launch file."""

    operator_given = [f"--{name.replace('_', '-')}" for name in OPERATOR_OPTIONS if getattr(args, name) is not None]
    if WorkloadKind(args.workload) is not WorkloadKind.SCRIPTABLE:
        runs_script = f"--framework {args.framework} runs a script: give --workload scriptable"
        checks = (
            (not is_scriptable(args.framework), runs_script),
            (not args.xdit_model_name, "--xdit-model-name is taken by a scriptable workload only"),
            (args.max_latency_ms is None, "--max-latency-ms is taken by a scriptable workload only"),
            *((False, f"{option} is taken by a scriptable workload only") for option in operator_given),
        )
    else:
        checks = (
            *_script_errors(args, operator_given),
            (args.conc == SCRIPTABLE_CONC, f"--conc must be {SCRIPTABLE_CONC} for a scriptable workload"),
            (not args.reference_script, "--reference-script is a server launch; a scriptable workload launches none"),
        )
    return [message for holds, message in checks if not holds]


def _script_errors(args: argparse.Namespace, operator_given: list[str]) -> tuple[tuple[bool, str], ...]:
    """Whether a scriptable workload names its script as its framework takes it: the script a framework ships by the
    model's registry name, the operator's own (``custom``, which ships none) by its checkout and directory."""

    framework = args.framework
    ships = _ships_script(framework)
    if ships or not is_scriptable(framework):
        return (
            (ships, f"--framework {framework} ships no script a scriptable workload runs; xdit does"),
            (bool(args.xdit_model_name), "--xdit-model-name is required for a scriptable workload"),
            *((False, f"{option} is taken by --framework custom only") for option in operator_given),
        )
    return (
        (not args.xdit_model_name, f"--xdit-model-name is not taken by --framework {framework}, which ships no script"),
        (args.framework_path is not None, f"--framework-path is required for --framework {framework}"),
        (args.benchmark_scripts_dir is not None, f"--benchmark-scripts-dir is required for --framework {framework}"),
    )


def _scriptable_shape(args: argparse.Namespace, machine: ThisMachine | None) -> ScriptableShape | None:
    """What a scriptable workload's script is asked for, ``None`` for any other workload; raises ValueError for the
    operator's own script (:func:`_operator_script`) where the session does not measure on this machine's cards
    (``machine`` ``None``), which alone read the operator's files."""

    if WorkloadKind(args.workload) is not WorkloadKind.SCRIPTABLE:
        return None
    operator = _operator_script(args)
    if operator is not None and machine is None:
        raise ValueError(
            f"--framework {args.framework} runs the operator's script and checkout, which only a session measured on"
            " this machine's cards reads"
        )
    return ScriptableShape(
        model_name=args.xdit_model_name or "", latency_budget_ms=args.max_latency_ms or 0.0, operator=operator
    )


def _operator_script(args: argparse.Namespace) -> OperatorScript | None:
    """The operator's script a scriptable workload of ``custom`` runs, ``None`` for any other workload; raises
    ValueError when a directory is none, the scripts directory, the session's workspace or the Python environment
    lies in the checkout (a test reads the scripts directory, and writes its copy of the checkout below the workspace,
    where the checkout itself is unreadable and the copy holds no environment), the scripts directory holds no script
    for the GPU type, or a pin is refused (:func:`_extra_env`)."""

    if args.framework_path is None:
        return None
    framework_path = _directory("--framework-path", args.framework_path)
    scripts_dir = _directory("--benchmark-scripts-dir", args.benchmark_scripts_dir)
    if scripts_dir.is_relative_to(framework_path):
        raise ValueError(
            f"--benchmark-scripts-dir {scripts_dir} lies in the --framework-path checkout {framework_path}: keep the"
            " benchmark scripts outside the framework checkout"
        )
    if (workspace := workspace_root().resolve()).is_relative_to(framework_path):
        raise ValueError(
            f"the sessions' workspace {workspace} ({ENV_USER_DATA_PATH}) lies in the --framework-path checkout"
            f" {framework_path}: keep the session directory outside the framework checkout"
        )
    if python := _python_in(framework_path):
        raise ValueError(
            f"the Python environment {python} lies in the --framework-path checkout {framework_path}: a test runs a"
            " copy of the checkout, which holds no environment; keep the environment outside the framework checkout"
        )
    if benchmark_script_in(scripts_dir, args.framework, args.gpu_type) is None:
        raise ValueError(
            f"--benchmark-scripts-dir {scripts_dir} holds no {args.framework}_{args.gpu_type}.sh and not exactly one .sh"
        )
    return OperatorScript(str(framework_path), str(scripts_dir), _extra_env(args.extra_env or [], args.framework))


def _python_in(checkout: Path) -> str | None:
    """The Python this session runs in or its script finds first on ``PATH`` when it lies in ``checkout``, by either
    of its names: a virtual environment in the checkout activated by ``PATH``."""

    found = (sys.prefix, shutil.which("python3"), shutil.which("python"))
    return next((python for python in found if python and lies_within(python, checkout)), None)


def _directory(option: str, path: Path) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_dir():
        raise ValueError(f"{option} {path} is no directory")
    return resolved


def _extra_env(items: list[str], framework: str) -> tuple[tuple[str, str], ...]:
    """The ``NAME=VALUE`` pins, in order, each value as given: a link's name may matter to the script (a hub snapshot's
    file), so a path is resolved only to decide where it lies. Raises ValueError for one that is no such pair, or that
    names what its script may not be given
    (:class:`~inference_suite.contracts.ScriptableWorkload`: a name the round sets, or one that reads as an acceptance
    threshold), what the measurement fixes, what the options name, or a credential."""

    from hyperloom.measure.surface import measurement_envs

    pins: dict[str, str] = {}
    for item in items:
        name, separator, value = item.partition("=")
        if not separator or name in pins:
            raise ValueError(f"--extra-env {item!r} is not NAME=VALUE with a NAME of its own")
        pins[name] = value
    try:
        ScriptableWorkload(params=pins)
    except ConfigError as exc:
        raise ValueError(f"--extra-env: {exc}") from exc
    owned = {*framework_root_env_names(framework), OPERATOR_SCRIPTS_DIR_ENV}
    if refused := [*measurement_envs(pins), *sorted(owned & set(pins))]:
        raise ValueError(f"--extra-env sets {', '.join(refused)}, which the measurement or the options own")
    if credentials := [name for name in pins if is_credential_env_name(name)]:
        raise ValueError(f"--extra-env sets {', '.join(credentials)}, a credential, which the session would record")
    return tuple(pins.items())


def _workload_shape(args: argparse.Namespace) -> InferenceXShape | None:
    if WorkloadKind(args.workload) is not WorkloadKind.INFERENCEX:
        return None
    dataset = os.environ.get(DATASET_PATH_ENV, "").strip()
    served = resolve_serving_model_path(args.model)
    max_model_len, _ = resolve_run_max_model_len(served, args.isl, args.osl, lengths_from_data=bool(dataset))
    return InferenceXShape(args.isl, args.osl, dataset, max_model_len)


def _workload_model(args: argparse.Namespace) -> str:
    """``--model``, an agentx workload's model directory by its resolved path: the benchmark the session writes for it
    pins the directory so."""

    directory = Path(args.model).expanduser()
    if WorkloadKind(args.workload) is WorkloadKind.AGENTX and directory.is_dir():
        return str(directory.resolve())
    return args.model


#: Schemes whose URL user is a login name rather than a credential; any other scheme's user, or a password, is one.
SSH_SCHEMES = frozenset({"ssh", "git+ssh", "svn+ssh"})


def _agents(sources: list[str], free: int) -> tuple[str, ...]:
    """The agent sources; refused when one carries credentials, which come from the sandbox's environment only, or
    when there are more than the ``free`` branches the user's directions leave."""

    if len(sources) > free:
        raise ValueError(f"--autonomous-agent is given {len(sources)} times, more than the {free} branches left")
    for source in sources:
        credentialed = CREDENTIALED_URL_RE.match(source)
        if credentialed is None:
            continue
        scheme = credentialed["scheme"].removesuffix("://")
        if ":" in credentialed["userinfo"] or scheme.lower() not in SSH_SCHEMES:
            raise ValueError(f"--autonomous-agent {scheme}://... carries credentials; give them in the environment")
    return tuple(sources)


def _agent_directions(path: Path | None, agents: list[str]) -> str:
    """The absolute path of the directions map the component agents split, ``""`` without one; refused with no agent
    to split it for, or when it holds no directions as a component agent's ``component.plan`` reads them."""

    if path is None:
        return ""
    if not agents:
        raise ValueError("--agent-directions needs an --autonomous-agent to split it for")
    try:
        document = json.loads(path.read_text(encoding=ENCODING))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"--agent-directions {path} cannot be read: {exc}") from exc
    directions = document.get("directions") if isinstance(document, dict) else document
    if not isinstance(directions, list) or not directions:
        raise ValueError(f"--agent-directions {path} holds no directions")
    return str(path.absolute())


def _agent_pack(name: str | None, agents: list[str]) -> str:
    """The pack the component agents run, ``""`` for the adapter's default; refused with no agent to run it, or when
    it is not the name of one pack directory."""

    if name is None:
        return ""
    if not agents:
        raise ValueError("--agent-pack needs an --autonomous-agent to run it")
    if not name or name in (".", "..") or "/" in name or "\\" in name:
        raise ValueError(f"--agent-pack {name!r} is not the name of one pack directory")
    return name


def _agent_launch(path: Path | None, agents: list[str], reference_script: Path | None) -> str:
    """The absolute path of the launch file the component agents are served, ``""`` without one; refused with no agent
    to serve, beside a ``reference_script``, whose frozen base they are served, when it is a base launch record, which
    is given as ``reference_script``, or with every reason the adapter could not use it."""

    if path is None:
        return ""
    if not agents:
        raise ValueError("--agent-launch needs an --autonomous-agent to serve it")
    if reference_script is not None:
        raise ValueError("--agent-launch is not taken with --reference-script: the agents are served the frozen base")
    try:
        launch = read_launch(path)
    except AgentRefused as exc:
        raise ValueError(f"--agent-launch: {exc}") from exc
    if launch.record:
        raise ValueError(
            f"--agent-launch {path} is a base launch record; give it as --reference-script, which freezes it as the"
            " session's base and serves it to the agents"
        )
    return str(path.absolute())


def _reference_script(path: Path | None, framework: str) -> str:
    """The absolute path of the operator's launch file the session freezes as its base, ``""`` without one; refused
    when it cannot serve as a ``framework`` base: unreadable, no launch of ``framework``, a flag set from a shell
    variable, or a record that fails its schema or digest. Its topology is checked when the session freezes it."""

    if path is None:
        return ""
    try:
        parse_user_file(str(path), path.read_bytes(), framework=framework)
    except (OSError, UserFileError, BaseLaunchError) as exc:
        raise ValueError(f"--reference-script {path} cannot serve as the base launch: {exc}") from exc
    return str(path.absolute())


def _stop_after_map(stop: bool, agents: list[str], directions: Path | None) -> bool:
    """Whether the session stops after its map; refused with no agent to map for, or a map already given."""

    if stop and not agents:
        raise ValueError("--stop-after-map needs an --autonomous-agent whose directions it maps")
    if stop and directions is not None:
        raise ValueError("--stop-after-map maps directions, and --agent-directions already gives them")
    return stop


def _agent_dossier(path: Path | None, directions: Path | None) -> str:
    """The absolute path of the dossier every agent branch is given, ``""`` without one; refused without the reviewed
    map it was made with, or when it is no dossier: a directory with the component agent's dossier index."""

    if path is None:
        return ""
    if directions is None:
        raise ValueError("--agent-dossier is given with the --agent-directions map it was made with")
    if lacks := dossier_lacks(path):
        raise ValueError(f"--agent-dossier {path} is no dossier: it has no {lacks}")
    return str(path.absolute())


def _agent_port(port: int | None, agents: list[str]) -> int:
    """The first port of the agents' port blocks; refused with no agent to serve on it, or when it is no port."""

    if port is None:
        return AGENT_PORT
    if not agents:
        raise ValueError("--agent-port needs an --autonomous-agent to serve on it")
    if not 1 <= port <= MAX_PORT:
        raise ValueError(f"--agent-port {port} is not a port")
    return port


def _user_directions(files: list[Path], max_branches: int) -> tuple[str, ...]:
    if len(files) > max_branches:
        raise ValueError(f"--specialist-prompt is given {len(files)} times, more than --max-branches {max_branches}")
    directions = []
    for path in files:
        try:
            text = path.read_text(encoding=ENCODING).strip()
        except (OSError, UnicodeDecodeError) as exc:
            raise ValueError(f"--specialist-prompt {path} cannot be read: {exc}") from exc
        if not text:
            raise ValueError(f"--specialist-prompt {path} is empty")
        directions.append(text)
    return tuple(directions)


def _references(specs: list[str]) -> tuple[ReferenceSource, ...]:
    sources = tuple(reference_source(spec) for spec in specs)
    names = {source.name for source in sources}
    if len(names) != len(sources):
        raise ValueError("--reference is given one NAME twice; each names one directory under MB-reference")
    return sources


class AskedWorkload(NamedTuple):
    """The workload a command line names, and where its session's base launch comes from: the absolute path of
    ``--reference-script`` (``""`` for none) and the full sha of ``--inferencex-commit`` (``""`` for none)."""

    workload: Workload
    reference_script: str
    inferencex_commit: str


def _asked_workload(
    args: argparse.Namespace, machine: ThisMachine | None, own_errors: Callable[[argparse.Namespace], list[str]]
) -> AskedWorkload:
    """The workload the options of ``args`` name, those not given filled with their defaults and logged with where
    each came from (:func:`~hyperloom_multibranch.run_defaults.fill_run_defaults`); raises ValueError naming the
    invalid options, those ``own_errors`` finds among the command's other options included."""

    missing = [f"--{name.replace('_', '-')}" for name in RUN_REQUIRED if getattr(args, name) is None]
    if missing:
        raise ValueError(f"the following arguments are required: {', '.join(missing)}")
    sources = fill_run_defaults(args, machine)
    sizes = tuple(name for name in ("tp", "ep", "conc") if getattr(args, name) is not None)
    errors = _shape_errors(args) + _agentx_only_errors(args) + _scriptable_errors(args) + _positive(args, sizes)
    errors += own_errors(args)
    if errors:
        raise ValueError("; ".join(errors))
    reference_script = _reference_script(args.reference_script, args.framework)
    settle_topology(args, sources, machine)
    log.info("%s", workload_line(args, sources))
    workload = Workload(
        _workload_model(args),
        args.framework,
        args.tp,
        args.conc,
        args.precision,
        args.gpu_type,
        KernelOptimizer(args.kernel_optimizer),
        _workload_shape(args),
        args.ep,
        args.agentx_duration_sec,
        AgentXObjective(args.agentx_objective or DEFAULT_AGENTX_OBJECTIVE),
        args.boot_budget_sec,
        _scriptable_shape(args, machine),
    )
    commit = parse_inferencex_commit(args.inferencex_commit) if args.inferencex_commit else ""
    return AskedWorkload(workload, reference_script, commit)


def enablement_settings(args: argparse.Namespace) -> EnablementSettings:
    """The settings of ``enablement``, its workload as :func:`settings_from` makes ``run``'s; raises ValueError naming
    the invalid options, a workload that launches no server and a TP this machine's cards do not fit among them."""

    asked = _asked_workload(args, THIS_MACHINE, _enablement_errors)
    _tests_fitting(args, machine_parallel_tests)
    return EnablementSettings(asked.workload, args.max_hours, args.out, asked.reference_script, asked.inferencex_commit)


def _enablement_errors(args: argparse.Namespace) -> list[str]:
    serves = WorkloadKind(args.workload) is not WorkloadKind.SCRIPTABLE
    refused = [] if serves else ["a scriptable workload launches no server, so there is no launch to enable"]
    return [*refused, *_max_hours_errors(args.max_hours), *_boot_budget_errors(args.boot_budget_sec)]


def _run_errors(args: argparse.Namespace) -> list[str]:
    """What is wrong with the options only ``run`` takes: those a scriptable workload, which launches no server,
    refuses, and the session's limits."""

    checks = (
        (not args.conc_sweep_concs, "--conc-sweep-concs are a server's; a scriptable workload serves none"),
        (not args.agents, "--autonomous-agent is served the session's server; a scriptable workload launches none"),
    )
    scriptable = WorkloadKind(args.workload) is WorkloadKind.SCRIPTABLE
    return [*(message for holds, message in checks if scriptable and not holds), *_limit_errors(args)]


def settings_from(
    args: argparse.Namespace,
    tests_that_fit: Callable[[int], int] = machine_parallel_tests,
    machine: ThisMachine | None = THIS_MACHINE,
) -> RunSettings:
    """The run's settings, the workload options not given filled with their defaults and logged with where each came
    from (:func:`~hyperloom_multibranch.run_defaults.fill_run_defaults`); raises ValueError naming the invalid options.
    :class:`RosterCaps` checks the caps.

    ``tests_that_fit`` says how many tests of a TP run at once where the session measures, raising ValueError when one
    does not fit: this machine's cards for ``run``, the grant for ``hosted run``. ``machine`` tells what defaults only
    this machine's cards tell, ``None`` where the session does not measure on them."""

    if args.extend_hours is not None:
        raise ValueError("--extend-hours extends the session --resume continues; it is given beside --resume only")
    workload, reference_script, inferencex_commit = _asked_workload(args, machine, _run_errors)
    parallel = _parallel_tests(args, tests_that_fit)
    caps = RosterCaps(args.max_branches, parallel if args.max_k_per_branch is None else args.max_k_per_branch, parallel)
    prompts, agents = args.specialist_prompts or [], args.agents or []
    return RunSettings(
        workload,
        args.max_hours,
        args.max_gpu_hours,
        args.max_llm_usd,
        caps,
        args.judge_interval_sec,
        user_directions=_user_directions(prompts, caps.max_branches),
        agents=_agents(agents, caps.max_branches - len(prompts)),
        references=_references(args.references or []),
        reference_script=reference_script,
        dev_leases=args.dev_leases,
        playbook=PlaybookMode(args.playbook),
        agent_directions=_agent_directions(args.agent_directions, agents),
        agent_pack=_agent_pack(args.agent_pack, agents),
        agent_launch=_agent_launch(args.agent_launch, agents, args.reference_script),
        agent_dossier_minutes=args.agent_dossier_minutes,
        agent_share_minutes=args.agent_share_minutes,
        agent_port=_agent_port(args.agent_port, agents),
        stop_after_map=_stop_after_map(args.stop_after_map, agents, args.agent_directions),
        agent_dossier=_agent_dossier(args.agent_dossier, args.agent_directions),
        review_gate=args.review_gate,
        inferencex_commit=inferencex_commit,
        agentx_early_stop=session_early_stop(os.environ),
        conc_sweep=args.enable_conc_sweep,
        conc_sweep_concs=args.conc_sweep_concs,
        conc_sweep_parallel=args.conc_sweep_parallel,
    )


def _add_conc_sweep_options(
    parser: argparse.ArgumentParser, *, concs: tuple[int, ...] | None, parallel: int | None
) -> None:
    """The sweep's points and how many of its tests run at once, defaulting to ``concs`` and ``parallel``; ``None``
    keeps what the session ran with."""
    parser.add_argument(
        "--conc-sweep-concs",
        type=parse_concurrencies,
        default=concs,
        metavar="C1,C2,...",
        help="The conc sweep's concurrencies, in place of those the base's InferenceX recipe publishes; needed for a"
        " base no recipe gave. The session's CONC is always among them.",
    )
    parser.add_argument(
        "--conc-sweep-parallel",
        type=_positive_int,
        default=parallel,
        metavar="N",
        help=f"The conc sweep's tests running at once, within --max-parallel-tests; {DEFAULT_CONC_SWEEP_PARALLEL} runs"
        " the baseline and the optimized point of a concurrency side by side, 1 runs one test at a time.",
    )


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value}")
    return number


def _positive_hours(value: str) -> float:
    hours = float(value)
    if not (hours > 0 and math.isfinite(hours)):
        raise argparse.ArgumentTypeError(f"expected a positive number of hours, got {value}")
    return hours


def _limit_errors(args: argparse.Namespace) -> list[str]:
    """What is wrong with the session's limits: its hours, GPU hours, LLM dollars, judge interval, agent minutes, dev
    sandboxes and boot budget."""

    hours, gpu_hours, usd = args.max_hours, args.max_gpu_hours, args.max_llm_usd
    judge, dossier, share = args.judge_interval_sec, args.agent_dossier_minutes, args.agent_share_minutes
    return [
        *_max_hours_errors(hours),
        *_limit_error("--max-gpu-hours", gpu_hours, gpu_hours >= 0, _HOURS_RULE),
        *_limit_error("--max-llm-usd", usd, usd >= 0, "0 (no limit) or a positive number of dollars"),
        *_limit_error("--judge-interval-sec", judge, judge > 0, "a positive number of seconds"),
        *_limit_error("--agent-dossier-minutes", dossier, dossier >= 0, "0 (runs no dossier pass) or positive"),
        *_limit_error("--agent-share-minutes", share, share >= 0, "0 (always opens the shares) or positive"),
        *_limit_error("--dev-leases", args.dev_leases, args.dev_leases >= 0, "0 (none) or a positive number"),
        *_boot_budget_errors(args.boot_budget_sec),
    ]


_HOURS_RULE = "0 (no limit) or a positive number of hours"


def _max_hours_errors(hours: float) -> list[str]:
    return _limit_error("--max-hours", hours, hours >= 0, _HOURS_RULE)


def _boot_budget_errors(budget: int | None) -> list[str]:
    if budget is None or 0 < budget <= MAX_BOOT_BUDGET_SEC:
        return []
    return [f"--boot-budget-sec must be a positive number of seconds, at most {MAX_BOOT_BUDGET_SEC} (6 h)"]


def _limit_error(option: str, value: float, in_range: bool, rule: str) -> list[str]:
    """``option`` must be ``rule`` unless ``value`` is finite and ``in_range``: a NaN is in no range, and an infinite
    limit is no limit, so neither may pass as one."""

    return [] if in_range and math.isfinite(value) else [f"{option} must be {rule}"]


def _parallel_tests(args: argparse.Namespace, tests_that_fit: Callable[[int], int]) -> int:
    """How many tests run at once: ``--max-parallel-tests``, at most the tests of the TP that fit where the session
    measures (``tests_that_fit``); raises ValueError when the TP does not fit, or more are asked for."""

    fitting = _tests_fitting(args, tests_that_fit)
    parallel = fitting if args.max_parallel_tests is None else args.max_parallel_tests
    if parallel > fitting:
        raise ValueError(f"--max-parallel-tests must be at most {fitting}, the tests that run at once at TP")
    return parallel


def _tests_fitting(args: argparse.Namespace, tests_that_fit: Callable[[int], int]) -> int:
    """How many tests of ``--tp`` run at once where the command measures; raises ValueError when one does not fit."""

    try:
        return tests_that_fit(args.tp)
    except ValueError as exc:
        raise ValueError(f"--tp does not fit where the session measures: {exc}") from exc


def refuse_options_beside_resume(args: argparse.Namespace) -> None:
    """Raise ValueError naming the options of ``run`` given beside ``--resume``, whose session's manifest sets them;
    ``--extend-hours`` and the launcher's options are the ones that may be."""

    defaults = argparse.ArgumentParser()
    _add_run_options(defaults)
    unset = vars(defaults.parse_args([]))
    beside = ("resume", "extend_hours", *LEG_OPTIONS)
    if given := [name for name, value in unset.items() if name not in beside and getattr(args, name) != value]:
        raise ValueError(
            "--resume takes the session's own settings and no other option but --extend-hours, -v,"
            f" --launch-info-file and --degraded-kb; given: {', '.join(given)}"
        )


__all__ = [
    "ENABLEMENT_COMMAND",
    "ENCODING",
    "FINAL_ONLY_COMMAND",
    "HOSTED_COMMAND",
    "HOSTED_MEASUREMENT",
    "PROG",
    "SEQUENCE_LENGTHS",
    "build_parser",
    "enablement_settings",
    "refuse_options_beside_resume",
    "settings_from",
]
