# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``hyperloom optimize``'s command line: every flag of Hyperloom 1.x, each in one of four classes.

- **mapped**: the flag goes into the engine's config or the session (``Settings``);
- **recorded**: kept in the session's manifest and changing nothing else yet;
- **accepted**: a switch that turns off something 2.0 does not run, taken and noted in one line;
- **refused**: 2.0 cannot do what the flag asks, so the command stops with one line that says why, and exit code 2.

A flag 1.x never had is the parser's error, exit code 2, as in 1.x. Refusing by name, and not ignoring, means a
1.x script never runs a campaign that differs from the one it asked for without a word.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from hyperloom.frontdoor import Refused, agentx, forge
from hyperloom.host_setup import hostfile
from hyperloom.power import budget as power_budget
from hyperloom.power import gpu_partition
from hyperloom.power.gpu_power_settings import PERF_LEVELS
from hyperloom_common.amd_smi import NPM_STATES

DEFAULT_FRAMEWORK = "sglang"
FRAMEWORKS = ("sglang", "vllm")
DEFAULT_CONC = 64
DEFAULT_ISL = 1024
DEFAULT_OSL = 1024
DEFAULT_MAX_HOURS = 2.0
#: The word ``--start-from`` takes for the tree as installed.
INSTALLED = "installed"

ENV_MODEL = "MODEL_PATH"
ENV_FRAMEWORK = "FRAMEWORK"
ENV_GPU_TYPE = "GPU_TYPE"
ENV_BACKEND = "INFERENCE_OPTIMIZER_AGENT_BACKEND"
#: Whether a campaign that finished is swept over concurrencies when its command line says nothing of it.
#: Hyperloom 1.x sweeps by default; a sweep costs a server and a round for each concurrency and arm, after the
#: campaign's own hours, so 2.0 sweeps when it is asked to.
SWEEP_BY_DEFAULT = False
#: How many rounds of its plan a campaign works unless ``--max-rounds`` says otherwise. A campaign plans a list
#: of directions and works them; a round ends when every one is closed. 0 stands for no limit.
DEFAULT_MAX_ROUNDS = 1
#: The agent's model, when no ``--claude-model`` names one: the variable Hyperloom 1.x read.
ENV_CLAUDE_MODEL = "CLAUDE_MODEL"

_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
#: An environment variable whose name says it holds a secret: the manifest keeps its value's SHA-256, never the value.
_SECRET = re.compile(r"(?:^|_)(?:TOKEN|KEY|SECRET|PASSWORD|PASSWD|CREDENTIALS?)(?:$|_)", re.IGNORECASE)

# flag -> the manifest's key for it.
RECORDED: dict[str, str] = {
    "--gpu-type": "gpu_type",
    "--precision": "precision",
    "--ep": "ep",
    "--gpus-per-node": "gpus_per_node",
    "--framework-version": "framework_version",
    "--inferencex-commit": "inferencex_commit",
    "--docker-image": "docker_image",
}

#: Switches that turn off a part of 1.x's own loop. 2.0 runs none of those parts, so there is nothing to turn off.
ACCEPTED: tuple[str, ...] = (
    "--no-framework-agent",
    "--no-framework-local-explore",
    "--no-research-scout",
    "--no-static-recon",
    "--no-recipe-sediment",
    "--no-warm-replay",
    "--degraded-kb",
    "--degraded-pr",
)

#: Why ``--no-agentx-accuracy`` is refused for a campaign that is not AgentX, as 1.x refuses it.
NO_ACCURACY_TO_TURN_OFF = (
    "--no-agentx-accuracy is for an AgentX campaign: it turns off the accuracy check that follows one, "
    "which no other workload has"
)

_NO_AGENTX_CEILING = (
    "--target-roofline is refused with {how}: the roofline's ceiling is for one decode shape, and an AgentX "
    "replay names no sequence lengths"
)
_LOOP = "it tunes Hyperloom 1.x's own loop, which 2.0 does not run"
_NO_STREAMS = (
    "2.0 places no work on a card's partitions: it serves a model on the devices it is given "
    "(--compute-partition-mode still declares the mode the card is in)"
)
_NO_LATENCY_BUDGET = "a latency budget is for a scriptable framework, as in Hyperloom 1.x, and 2.0 serves a model"
_NO_APPLY = (
    "2.0 sets nothing on a card: set the power cap and the performance level with amd-smi before the run, "
    "and declare them with --gpu-power-cap-w and --gpu-perf-level"
)

# (why, ((flag, number of values), ...)). A flag is refused only when the command line gives it.
REFUSED: tuple[tuple[str, tuple[tuple[str, int], ...]], ...] = (
    (
        "a campaign does not quantize; quantize the model first (hyperloom quantize), then pass it as --model",
        (("--quantize", 1), ("--quantize-scheme", 1)),
    ),
    (
        "2.0's targets are a throughput (--target-tput), a gain over the baseline (--target-gain) and a share of the "
        "roofline's ceiling (--target-roofline)",
        (("--target-baseline-dir", 1),),
    ),
    (_NO_STREAMS, (("--streams-per-partition", 1),)),
    (_NO_LATENCY_BUDGET, (("--max-latency-ms", 1),)),
    (_NO_APPLY, (("--apply-gpu-power-settings", 0),)),
    (
        "2.0 runs a served text model on its own client and the Claude backend only",
        (
            ("--benchmark-scripts-dir", 1),
            ("--xdit-model-name", 1),
            ("--allow-mm-text-fallback", 0),
            ("--no-allow-mm-text-fallback", 0),
            ("--codex-model", 1),
        ),
    ),
    (
        _LOOP,
        (
            ("--skip-variants", 1),
            ("--closing-grace-sec", 1),
            ("--profile-osl", 1),
            ("--force-resume", 0),
            ("--model-class", 1),
            ("--max-ticks", 1),
            ("--tick-interval-sec", 1),
            ("--enablement", 1),
            ("--orch-prompt", 1),
            ("--custom-specialist-prompt-file", 1),
            ("--custom-specialist-description", 1),
            ("--warm-replay-min-confidence", 1),
            ("--research-lane-capacity", 1),
            ("--gpu-specialist-capacity", 1),
            ("--specialist-model", 1),
            ("--specialist-mcp-config", 1),
            ("--research-scout", 0),
            ("--research-scout-interval", 1),
            ("--static-recon", 0),
            ("--recipe-sediment", 0),
            ("--reset-state", 0),
            ("--plateau-explore-keep-gain", 1),
            ("--plateau-explore-empty-streak", 1),
            ("--plateau-explore-lookback", 1),
            ("--phase-budget-prelude-pct", 1),
            ("--phase-budget-framework-pct", 1),
            ("--phase-budget-kernel-pct", 1),
            ("--phase-budget-close-pct", 1),
        ),
    ),
)

#: The settings that say which campaign a session is: a resume that gives one of them differently is refused.
CAMPAIGN_FIELDS: tuple[str, ...] = (
    "model",
    "framework",
    "framework_path",
    "tp",
    "conc",
    "isl",
    "osl",
    "max_hours",
    "target_tput",
    "target_gain",
    "target_roofline",
    "reference_script",
    "server_args",
    "extra_env",
    "max_model_len",
    "no_kernel",
    "no_source_changes",
    "max_power_w",
    "max_per_gpu_power_w",
    "claude_model",
    "benchmark_config",
)


@dataclass(frozen=True)
class Settings:
    """What the command line asked for. ``None`` means the flag was not given."""

    model: str | None = None
    framework: str | None = None
    framework_path: str | None = None
    tp: int | None = None
    conc: int | None = None
    isl: int | None = None
    osl: int | None = None
    max_hours: float | None = None
    target_tput: float | None = None
    #: A target as a gain over the campaign's own baseline, in percent.
    target_gain: float | None = None
    #: A target as a share of the roofline's ceiling, in percent.
    target_roofline: float | None = None
    #: Whether the session works out its roofline ceiling (``None``: not said, and it does).
    roofline: bool | None = None
    reference_script: str | None = None
    server_args: str | None = None
    extra_env: dict[str, str] | None = None
    max_model_len: int | None = None
    no_kernel: bool | None = None
    #: Keep only server arguments and environment variables.
    no_source_changes: bool | None = None
    claude_model: str | None = None
    session_dir: str | None = None
    resume_from: str | None = None
    #: Where a new campaign begins: a session (what it kept), or ``INSTALLED``; ``None``: the tree as it stands.
    start_from: str | None = None
    #: Whether a finished campaign is swept over concurrencies (``None``: not said), and over which.
    conc_sweep: bool | None = None
    conc_sweep_concs: tuple[int, ...] | None = None
    #: An AgentX campaign's accuracy check, when it has finished, is turned off.
    no_agentx_accuracy: bool = False
    #: Hours a resume adds to the campaign's time.
    extend_hours: float | None = None
    #: How many rounds of its plan the campaign works (0: no limit); a resume may give another number.
    max_rounds: int | None = None
    #: What the command line declares of the machine: the card's compute-partition mode, the cards' power cap,
    #: performance level and clock limit, the node's power management and its limit. Each is checked at a
    #: start and at a resume, and nothing is set (``hyperloom.frontdoor.machine``).
    compute_partition_mode: str | None = None
    gpu_power_cap_w: float | None = None
    gpu_perf_level: str | None = None
    gpu_sclk_max_mhz: int | None = None
    node_power_management: str | None = None
    node_power_limit_w: float | None = None
    #: Measure on a node whose power management is on though the session's mask leaves some of its cards out.
    allow_shared_npm_node: bool = False
    #: The power budgets a kept change must hold: the server's cards together, in watts, and a card each (by
    #: its amd-smi index). They say which campaign a session is (``hyperloom.power.budget``).
    max_power_w: float | None = None
    max_per_gpu_power_w: dict[str, float] | None = None
    launch_info_file: str | None = None
    benchmark_config: str | None = None
    verbose: int = 0
    #: The recorded flags the command line gave, under the manifest's keys.
    recorded: dict[str, Any] = field(default_factory=dict)
    #: The accepted switches the command line gave.
    noted: tuple[str, ...] = ()

    def campaign(self) -> dict[str, Any]:
        """The settings that say which campaign this is, as the manifest keeps them: only those given, and a
        secret's value as its SHA-256."""
        out: dict[str, Any] = {}
        for name in CAMPAIGN_FIELDS:
            value = getattr(self, name)
            if value is None:
                continue
            out[name] = {k: masked(k, v) for k, v in value.items()} if name == "extra_env" else value
        return out


def is_secret(name: str) -> bool:
    """Whether a variable of this name holds a credential, or says where one is sent: a word of a secret in the
    name, one of Hyperloom's own credentials, or a gateway's headers or address (a header may repeat the key).
    Such a value is kept out of every record, and out of the environment of what is measured."""
    return bool(_SECRET.search(name)) or hostfile.is_credential(name)


def masked(name: str, value: str) -> Any:
    """``value`` as the manifest keeps it: itself, or ``{"sha256": ...}`` when ``name`` says it is a secret."""
    if is_secret(name):
        return {"sha256": hashlib.sha256(value.encode()).hexdigest()}
    return value


def _dest(flag: str) -> str:
    return "x_" + flag.lstrip("-").replace("-", "_")


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text!r} is not 1 or more")
    return value


def _whole(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number") from None
    if value < 0:
        raise argparse.ArgumentTypeError(f"{text!r} is not 0 or more")
    return value


def _watts(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a positive number of watts, got {text!r}") from None
    if not value > 0 or value == float("inf"):
        raise argparse.ArgumentTypeError(f"expected a positive number of watts, got {text!r}")
    return value


class _PerGpuPower(argparse.Action):
    """Collect ``--max-per-gpu-power-w GPU_ID W`` pairs into ``{GPU id: watts}``, as Hyperloom 1.x does: an id
    that is no whole number of 0 or more, a card given twice and a limit that is no positive number of watts
    are the parser's errors."""

    def __call__(self, parser, namespace, values, option_string=None):
        limits = dict(getattr(namespace, self.dest, None) or {})
        raw_id, raw_w = values
        try:
            card = int(str(raw_id).strip())
        except ValueError:
            parser.error(f"{option_string}: expected an integer GPU id, got {raw_id!r}")
        if card < 0:
            parser.error(f"{option_string}: expected a non-negative GPU id, got {raw_id!r}")
        if str(card) in limits:
            parser.error(f"{option_string}: GPU {card} is given more than once")
        try:
            limits[str(card)] = _watts(raw_w)
        except argparse.ArgumentTypeError as error:
            parser.error(f"{option_string}: {error}")
        setattr(namespace, self.dest, limits)


def _megahertz(text: str) -> int:
    """A positive whole number of MHz, the only clock limit ``amd-smi set -L`` takes."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a whole number of MHz, got {text!r}") from None
    if value <= 0:
        raise argparse.ArgumentTypeError(f"expected a positive number of MHz, got {text!r}")
    return value


def _partition_mode(text: str) -> str:
    """A compute-partition mode by its name, in capitals."""
    try:
        return gpu_partition.parse_mode(text)
    except gpu_partition.PartitionError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def _concs(text: str) -> tuple[int, ...]:
    """``C1,C2,...``: the concurrencies of a sweep, each a whole number of 1 or more."""
    try:
        values = tuple(int(word) for word in text.split(",") if word.strip())
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not whole numbers separated by commas") from None
    if not values or min(values) < 1:
        raise argparse.ArgumentTypeError(f"{text!r} is not concurrencies of 1 or more")
    return values


def _share(text: str) -> float:
    """A share in percent: above 0, at most 100."""
    value = _positive_float(text)
    if value > 100:
        raise argparse.ArgumentTypeError(f"{text!r} is not a share between 0 and 100 percent")
    return value


def _positive_float(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if not value > 0 or value == float("inf"):
        raise argparse.ArgumentTypeError(f"{text!r} is not a number above 0")
    return value


def build_parser() -> argparse.ArgumentParser:
    """The parser of ``hyperloom optimize``. A refused or accepted flag is known to it, so that it takes the flag's
    values with it; ``parse`` then answers for the flag."""
    parser = argparse.ArgumentParser(
        prog="hyperloom optimize",
        description="Run an optimization campaign on the engine, from the command line Hyperloom 1.x took.",
        epilog="A flag of Hyperloom 1.x that is not listed is refused by name, with the reason.",
    )
    add = parser.add_argument
    add("--model", "-m", default=None, help=f"The model's path (or ${ENV_MODEL}). Required for a new run.")
    add("--framework", type=str.lower, default=None, help=f"sglang or vllm (default: ${ENV_FRAMEWORK}, else sglang)")
    add("--framework-path", default=None, help="The served framework's source tree (default: the installed package)")
    add("--tp", type=_positive_int, default=None, help="Tensor-parallel size (default: the launch's, else 1)")
    add("--conc", type=_positive_int, default=None, help=f"Concurrency (default {DEFAULT_CONC})")
    add("--isl", type=_positive_int, default=None, help=f"Input sequence length (default {DEFAULT_ISL})")
    add("--osl", type=_positive_int, default=None, help=f"Output sequence length (default {DEFAULT_OSL})")
    add("--max-hours", type=_positive_float, default=None, help=f"The campaign's time (default {DEFAULT_MAX_HOURS})")
    add(
        "--target-tput",
        type=_positive_float,
        default=None,
        help="Stop when the campaign's best output throughput reaches this, the server's total",
    )
    add(
        "--target-gain", type=_positive_float, default=None, metavar="PCT",
        help="Stop when the campaign's best figure reaches its own baseline raised by this, in percent",
    )  # fmt: skip
    add(
        "--target-roofline", type=_share, default=None, metavar="PCT",
        help="Stop when the campaign's best output throughput reaches this share of the roofline's ceiling, in percent",
    )  # fmt: skip
    add(
        "--enable-roofline", dest="roofline", action=argparse.BooleanOptionalAction, default=None,
        help="Work out the session's roofline ceiling at its start (it is, unless --no-enable-roofline)",
    )  # fmt: skip
    add("--reference-script", default=None, help="The launch to start from: a frozen base_launch.json")
    add("--server-args", default=None, help="Server flags, added after the launch's")
    add("--extra-env", action="append", default=None, metavar="NAME=VALUE", help="Server environment; repeatable")
    add("--max-model-len", type=_positive_int, default=None, help="vLLM's context length, when the launch names none")
    add("--no-kernel", action="store_true", default=None, help="Leave kernels alone")
    add(
        "--no-source-changes", action="store_true", default=None,
        help="Keep only server arguments and environment variables: a change to the framework's code, a tuned "
        "artifact or another tree is not kept, and no kernel work runs",
    )  # fmt: skip
    add("--claude-model", default=None, help="The agent's model")
    add("--session-dir", default=None, metavar="DIR", help="Use DIR as the session directory")
    add("--resume-from", default=None, metavar="DIR", help="Carry on the session in DIR")
    add(
        "--start-from", default=None, metavar="DIR",
        help="Begin a new campaign on what the session in DIR kept, its tree and its launch; or, with the word "
        f"`{INSTALLED}`, on the tree as it was installed, whatever an earlier campaign left of it",
    )  # fmt: skip
    add("--extend-hours", type=_positive_float, default=None, help="With --resume-from: give the campaign more hours")
    add(
        "--max-rounds", type=_whole, default=None, metavar="N",
        help="How many rounds of its plan the campaign works. It plans a list of directions, and a round ends "
        f"when every one is closed (default {DEFAULT_MAX_ROUNDS}: the campaign then ends, also with hours left). "
        "0: it plans again, round after round, until its hours are spent. A resume may give another number",
    )  # fmt: skip
    add("--launch-info-file", default=None, help="Also write the launch line's keys as JSON to this file")
    add(
        "--enable-conc-sweep", dest="conc_sweep", action=argparse.BooleanOptionalAction, default=None,
        help="When the campaign has finished, sweep the launch it began with and the one it kept over concurrencies",
    )  # fmt: skip
    add(
        "--conc-sweep-concs", type=_concs, default=None, metavar="C1,C2,...",
        help="The sweep's concurrencies, in place of the ones the base launch's recipe publishes; asks for the sweep",
    )  # fmt: skip
    add("--benchmark-config", default=None, metavar="YAML", help="An AgentX workload, in place of the workload flags")
    add(
        "--no-agentx-accuracy", action="store_true", default=False,
        help="An AgentX campaign: do not score the launch it kept against the one it began with when it has finished",
    )  # fmt: skip
    add("--verbose", "-v", action="count", default=0, help="Say more")
    machine = parser.add_argument_group(
        "the machine's settings: each is checked at the start and at a resume, and recorded; none is set"
    )
    machine.add_argument(
        "--compute-partition-mode", type=_partition_mode, default=None, metavar="MODE",
        help="The compute-partition mode the card is already in: SPX (the whole card), DPX (2), QPX (4) or CPX "
        "(8). The run refuses to start when the card is in another mode; the mode read is recorded with or "
        "without the flag",
    )  # fmt: skip
    machine.add_argument(
        "--gpu-power-cap-w", type=_watts, default=None, metavar="W",
        help="The power cap the cards run at, in watts: set it with `amd-smi set --power-cap` before the run, "
        "which refuses to start when a card it uses is at another cap",
    )  # fmt: skip
    machine.add_argument(
        "--gpu-perf-level", type=str.lower, choices=PERF_LEVELS, default=None, metavar="LEVEL",
        help=f"The performance level the cards run at, one of {', '.join(PERF_LEVELS)}; checked like the cap",
    )  # fmt: skip
    machine.add_argument(
        "--gpu-sclk-max-mhz", type=_megahertz, default=None, metavar="MHZ",
        help="The limit of the cards' graphics clock, in MHz, as `amd-smi metric --clock` reports it; set it "
        "with `amd-smi set -L sclk max MHZ` before the run. A ceiling: under load a card may run below it",
    )  # fmt: skip
    machine.add_argument(
        "--node-power-management", type=str.lower, choices=NPM_STATES, default=None, metavar="STATE",
        help="Whether the node's power management is enabled or disabled, as `amd-smi node -p` reports it. It is "
        "set on the node's management controller, never by a run",
    )  # fmt: skip
    machine.add_argument(
        "--node-power-limit-w", type=_watts, default=None, metavar="W",
        help="The power limit firmware enforces for the node under its power management, in watts, as "
        "`amd-smi node -p` reports it; it can be below the limit the controller was asked for",
    )  # fmt: skip
    machine.add_argument(
        "--allow-shared-npm-node", action="store_true", default=False,
        help="Measure on a node whose power management is enabled though the visible-device mask leaves some "
        "of its cards out. Without it such a run is refused: firmware shares one power budget across the "
        "cards. Not kept by the session: give it again at a resume",
    )  # fmt: skip
    limits = parser.add_argument_group(
        "limits a kept change must hold: they say which changes may be kept, and belong to the campaign"
    )
    limits.add_argument(
        "--max-power-w", type=_watts, default=None, metavar="W",
        help="Keep no change whose serving GPUs together draw more than W watts, summed over their mean power "
        "across the measured round. A change whose round reported no power is not kept either, and the run "
        "refuses to start where GPU power cannot be measured",
    )  # fmt: skip
    limits.add_argument(
        "--max-per-gpu-power-w", nargs=2, action=_PerGpuPower, default=None, metavar=("GPU_ID", "W"),
        help="Keep no change in which GPU_ID (its amd-smi index) draws more than W watts, as its mean power "
        "over the measured round. Repeat it for each card; a serving card with none is bound only by "
        "--max-power-w. Refused when a listed card is not one the session can use, or when the limits add "
        "up to more than --max-power-w",
    )  # fmt: skip
    recorded = parser.add_argument_group("recorded in the session, with no effect yet")
    recorded.add_argument("--gpu-type", type=str.lower, default=None, help=f"The GPU's label (or ${ENV_GPU_TYPE})")
    recorded.add_argument("--precision", default=None)
    recorded.add_argument("--ep", type=int, default=None)
    recorded.add_argument("--gpus-per-node", type=int, default=None)
    recorded.add_argument("--framework-version", default=None)
    recorded.add_argument("--inferencex-commit", default=None)
    recorded.add_argument("--docker-image", default=None, help="The serving image's identity, for an AgentX session")
    accepted = parser.add_argument_group("accepted: each turns off a part of Hyperloom 1.x that 2.0 does not run")
    for flag in ACCEPTED:
        accepted.add_argument(flag, dest=_dest(flag), action="store_true", default=argparse.SUPPRESS)
    for _, group in REFUSED:
        for flag, values in group:
            kwargs: dict[str, Any] = (
                {"action": "store_true"} if values == 0 else {"nargs": values if values > 1 else None}
            )
            parser.add_argument(flag, dest=_dest(flag), default=argparse.SUPPRESS, help=argparse.SUPPRESS, **kwargs)
    return parser


def _extra_env(pairs: Sequence[str] | None) -> dict[str, str] | None:
    if pairs is None:
        return None
    out: dict[str, str] = {}
    bad = []
    for pair in pairs:
        name, eq, value = pair.partition("=")
        if not eq or not _ENV_NAME.fullmatch(name):
            bad.append(f"--extra-env takes NAME=VALUE, got {pair!r}")
        out[name] = value
    if bad:
        raise Refused(*bad)
    return out


def refusals(namespace: argparse.Namespace, environ: Mapping[str, str]) -> list[str]:
    """One line for each thing the command line (or the environment) asks that 2.0 cannot do."""
    lines = [
        f"{flag} is refused: {why}" for why, group in REFUSED for flag, _ in group if hasattr(namespace, _dest(flag))
    ]
    backend = environ.get(ENV_BACKEND, "").strip().lower()
    if backend and backend != "claude":
        lines.append(f"${ENV_BACKEND}={backend} is refused: 2.0's agents run on the Claude backend only")
    return lines


def parse(argv: Sequence[str], environ: Mapping[str, str] | None = None) -> Settings:
    """The settings of ``argv``. Raises ``Refused`` for what 2.0 cannot do; the parser itself exits 2 for a flag
    1.x never had."""
    environ = os.environ if environ is None else environ
    namespace = build_parser().parse_args(list(argv))
    lines = refusals(namespace, environ)
    if namespace.conc_sweep is False and namespace.conc_sweep_concs:
        lines.append(
            "--no-enable-conc-sweep and --conc-sweep-concs: the one turns the sweep off, the other asks for it"
        )
    targets = [
        flag
        for flag, value in (("--target-tput", namespace.target_tput), ("--target-gain", namespace.target_gain), ("--target-roofline", namespace.target_roofline))
        if value is not None
    ]  # fmt: skip
    if len(targets) > 1:
        count = {2: "two", 3: "three"}[len(targets)]
        lines.append(f"{', '.join(targets[:-1])} and {targets[-1]} are {count} targets: give one")
    if namespace.roofline is False and namespace.target_roofline is not None:
        lines.append(
            "--no-enable-roofline and --target-roofline: the one leaves the ceiling out, the other is a share of it"
        )
    if namespace.extend_hours is not None and not namespace.resume_from:
        lines.append("--extend-hours gives a resumed campaign more time: give it with --resume-from")
    if namespace.start_from and namespace.resume_from:
        lines.append("--start-from says where a new campaign begins: a session that is resumed has its start")
    if namespace.start_from not in (None, INSTALLED) and namespace.reference_script:
        lines.append(
            "--start-from DIR and --reference-script: the campaign's launch is the one the session in DIR kept"
        )
    if namespace.session_dir and namespace.resume_from:
        lines.append("--session-dir cannot be combined with --resume-from, which names the directory it resumes")
    asked = power_budget.Budget(total_w=namespace.max_power_w, per_gpu_w=namespace.max_per_gpu_power_w or {})
    if power_budget.over_the_total(asked):
        lines.append(power_budget.over_the_total(asked))
    framework = namespace.framework
    if framework is not None and framework not in FRAMEWORKS:
        lines.append(f"--framework {framework} is refused: 2.0 serves {' and '.join(FRAMEWORKS)} only")
    if lines:
        raise Refused(*lines)
    recorded = {key: getattr(namespace, key) for key in RECORDED.values()}
    return Settings(
        model=namespace.model,
        framework=framework,
        framework_path=namespace.framework_path,
        tp=namespace.tp,
        conc=namespace.conc,
        isl=namespace.isl,
        osl=namespace.osl,
        max_hours=namespace.max_hours,
        target_tput=namespace.target_tput,
        target_gain=namespace.target_gain,
        target_roofline=namespace.target_roofline,
        roofline=namespace.roofline,
        reference_script=namespace.reference_script,
        server_args=namespace.server_args,
        extra_env=_extra_env(namespace.extra_env),
        max_model_len=namespace.max_model_len,
        no_kernel=namespace.no_kernel,
        no_source_changes=namespace.no_source_changes,
        claude_model=namespace.claude_model,
        session_dir=namespace.session_dir,
        resume_from=namespace.resume_from,
        start_from=namespace.start_from,
        conc_sweep=namespace.conc_sweep,
        conc_sweep_concs=namespace.conc_sweep_concs,
        no_agentx_accuracy=bool(namespace.no_agentx_accuracy),
        extend_hours=namespace.extend_hours,
        max_rounds=namespace.max_rounds,
        compute_partition_mode=namespace.compute_partition_mode or None,
        gpu_power_cap_w=namespace.gpu_power_cap_w,
        gpu_perf_level=namespace.gpu_perf_level,
        gpu_sclk_max_mhz=namespace.gpu_sclk_max_mhz,
        node_power_management=namespace.node_power_management,
        node_power_limit_w=namespace.node_power_limit_w,
        allow_shared_npm_node=bool(namespace.allow_shared_npm_node),
        max_power_w=namespace.max_power_w,
        max_per_gpu_power_w=namespace.max_per_gpu_power_w,
        launch_info_file=namespace.launch_info_file,
        benchmark_config=namespace.benchmark_config,
        verbose=namespace.verbose,
        recorded={key: value for key, value in recorded.items() if value is not None},
        noted=tuple(flag for flag in ACCEPTED if hasattr(namespace, _dest(flag))),
    )


@dataclass(frozen=True)
class Campaign:
    """The settings of a new campaign, with every default applied but the tensor-parallel size, which the launch may
    name (``hyperloom.frontdoor.launch``)."""

    model: str
    framework: str
    framework_path: str | None
    tp: int | None
    conc: int
    isl: int
    osl: int
    max_hours: float
    target_tput: float | None
    reference_script: str | None
    server_args: str
    extra_env: dict[str, str]
    max_model_len: int | None
    no_kernel: bool
    claude_model: str | None
    gpu_type: str
    #: ``fixed``, a synthetic load at ``conc``, ``isl`` and ``osl``; or ``agentx``, a replay of agent traces.
    workload: str = agentx.FIXED
    #: The name recipes are asked for the model by, when a benchmark config gives one apart from its path.
    model_id: str = ""
    #: AgentX: the trace window in seconds, and the corpus when the benchmark config names one.
    duration_sec: int = 0
    dataset: str = ""
    benchmark_config: str | None = None
    #: A target as a gain over the campaign's own baseline, in percent: the engine turns it into a number once it
    #: has measured that baseline.
    target_gain: float | None = None
    #: A target as a share of the roofline's ceiling, in percent; and whether the session works its ceiling out.
    target_roofline: float | None = None
    roofline: bool = True
    #: Whether the campaign's kernel work may hand stages to KernelForge, and the minutes one forge gets.
    kernel_forge: bool = False
    forge_minutes: int = 0
    #: The campaign keeps to settings: server arguments and environment variables, and no kernel work.
    no_source_changes: bool = False
    #: The power budgets a kept change must hold (``hyperloom.power.budget``): the server's cards together,
    #: and a card each by its amd-smi index. ``None`` and no cards: no budget.
    max_power_w: float | None = None
    max_per_gpu_power_w: dict[str, float] | None = None

    @property
    def model_name(self) -> str:
        """The model's name: the last part of its path."""
        return self.model.rstrip("/").rsplit("/", 1)[-1]

    def document(self, tp: int) -> dict[str, Any]:
        """The campaign as the manifest keeps it, at the tensor-parallel size it runs at: a secret's value as its
        SHA-256."""
        out = asdict(self)
        out["tp"] = tp
        out["extra_env"] = {name: masked(name, value) for name, value in self.extra_env.items()}
        return out


def campaign(settings: Settings, environ: Mapping[str, str] | None = None) -> Campaign:
    """``settings`` as a new campaign: the environment and the defaults fill what the command line left out."""
    environ = os.environ if environ is None else environ
    made = _campaign(settings, environ)
    if settings.no_source_changes:
        made = dataclasses.replace(made, no_source_changes=True)
    if settings.max_power_w is not None or settings.max_per_gpu_power_w:
        made = dataclasses.replace(
            made, max_power_w=settings.max_power_w, max_per_gpu_power_w=settings.max_per_gpu_power_w or None
        )
    if not forge.asked(environ):
        return made
    if made.no_source_changes:
        raise Refused(
            f"--no-source-changes is given and ${forge.ENV_ORDER} asks for KernelForge: "
            "a campaign that keeps to settings has no kernel work to hand over"
        )
    if made.no_kernel:
        raise Refused(
            f"--no-kernel is given and ${forge.ENV_ORDER} asks for KernelForge: "
            "a campaign that leaves kernels alone has no kernel work to hand over"
        )
    return dataclasses.replace(made, kernel_forge=True, forge_minutes=forge.minutes(environ))


def _campaign(settings: Settings, environ: Mapping[str, str]) -> Campaign:
    if settings.benchmark_config:
        return _agentx_campaign(settings, environ)
    if agentx.asked(environ):
        return _agentx_from_flags(settings, environ)
    if settings.no_agentx_accuracy:
        raise Refused(NO_ACCURACY_TO_TURN_OFF)
    model = settings.model or environ.get(ENV_MODEL, "").strip()
    if not model:
        raise Refused(f"a new run needs the model: give --model, or set ${ENV_MODEL}")
    framework = settings.framework or environ.get(ENV_FRAMEWORK, "").strip().lower() or DEFAULT_FRAMEWORK
    if framework not in FRAMEWORKS:
        raise Refused(f"${ENV_FRAMEWORK}={framework} is refused: 2.0 serves {' and '.join(FRAMEWORKS)} only")
    return Campaign(
        model=str(model),
        framework=framework,
        framework_path=settings.framework_path,
        tp=settings.tp,
        conc=settings.conc or DEFAULT_CONC,
        isl=settings.isl or DEFAULT_ISL,
        osl=settings.osl or DEFAULT_OSL,
        max_hours=settings.max_hours or DEFAULT_MAX_HOURS,
        target_tput=settings.target_tput,
        reference_script=settings.reference_script,
        server_args=(settings.server_args or "").strip(),
        extra_env=dict(settings.extra_env or {}),
        max_model_len=settings.max_model_len,
        no_kernel=bool(settings.no_kernel),
        claude_model=settings.claude_model or environ.get(ENV_CLAUDE_MODEL, "").strip() or None,
        gpu_type=str(settings.recorded.get("gpu_type") or environ.get(ENV_GPU_TYPE, "")).strip().lower(),
        target_gain=settings.target_gain,
        target_roofline=settings.target_roofline,
        roofline=settings.roofline is not False,
    )


def _agentx_campaign(settings: Settings, environ: Mapping[str, str]) -> Campaign:
    """The campaign of an AgentX workload: the benchmark config gives the framework, the model, the sizes and the
    concurrency, and the command line may say the same or nothing."""
    held = agentx.bound(agentx.read(str(settings.benchmark_config)))
    given = {
        name: getattr(settings, name) for name in ("framework", "tp", "conc", "model", "isl", "osl", "max_model_len")
    }
    lines = agentx.conflicts(held, given, settings.extra_env or {})
    for flag, key in (("--precision", "precision"), ("--ep", "ep"), ("--docker-image", "docker_image")):
        value = settings.recorded.get(key)
        if value is not None and key in held and str(value).lower() != str(held[key]).lower():
            lines.append(f"{flag} {value} differs from the benchmark config's ({held[key]})")
    if settings.target_tput is not None:
        lines.append(
            "--target-tput is refused with --benchmark-config: an AgentX campaign is graded on interactivity, "
            "and a throughput is no target for it"
        )
    if settings.target_roofline is not None:
        lines.append(_NO_AGENTX_CEILING.format(how="--benchmark-config"))
    if lines:
        raise Refused(*lines)
    return Campaign(
        model=held["model"],
        framework=held["framework"],
        framework_path=settings.framework_path,
        tp=held["tp"],
        conc=held["conc"],
        isl=0,
        osl=0,
        max_hours=settings.max_hours or DEFAULT_MAX_HOURS,
        target_tput=settings.target_tput,
        reference_script=settings.reference_script,
        server_args=(settings.server_args or "").strip(),
        extra_env=dict(settings.extra_env or {}),
        max_model_len=None,
        no_kernel=bool(settings.no_kernel),
        claude_model=settings.claude_model or environ.get(ENV_CLAUDE_MODEL, "").strip() or None,
        gpu_type=str(settings.recorded.get("gpu_type") or environ.get(ENV_GPU_TYPE, "")).strip().lower(),
        workload=agentx.AGENTX,
        model_id=held["model_id"],
        duration_sec=int(held.get("duration_sec") or agentx.DEFAULT_DURATION_SEC),
        dataset=str(held.get("dataset") or ""),
        benchmark_config=str(settings.benchmark_config),
        # A gain is of the figure the campaign is graded on, so an AgentX campaign may have one.
        target_gain=settings.target_gain,
    )


def _agentx_from_flags(settings: Settings, environ: Mapping[str, str]) -> Campaign:
    """The campaign of an AgentX workload the ordinary flags give, as Hyperloom 1.x takes it with
    ``HYPERLOOM_AGENTX=1``: the model, the framework, the sizes and the concurrency are the command line's, the
    replay's corpus is the base launch's, and the session keeps the workload as a file of its own."""
    how = f"${agentx.ENV_SWITCH}=1"
    model = settings.model or environ.get(ENV_MODEL, "").strip()
    lines = []
    if not model:
        lines.append(f"a new run needs the model: give --model, or set ${ENV_MODEL}")
    framework = settings.framework or environ.get(ENV_FRAMEWORK, "").strip().lower() or DEFAULT_FRAMEWORK
    if framework not in agentx.FRAMEWORKS:
        lines.append(f"{how} with the framework {framework}: 2.0 serves AgentX on {' and '.join(agentx.FRAMEWORKS)}")
    held = {
        "framework": framework,
        "tp": settings.tp,
        "conc": settings.conc,
        "model": str(model),
        "model_id": str(model),
    }
    given = {
        name: getattr(settings, name) for name in ("framework", "tp", "conc", "model", "isl", "osl", "max_model_len")
    }
    lines += agentx.conflicts(held, given, settings.extra_env or {}, how)
    if settings.target_tput is not None:
        lines.append(
            f"--target-tput is refused with {how}: an AgentX campaign is graded on interactivity, "
            "and a throughput is no target for it"
        )
    if settings.target_roofline is not None:
        lines.append(_NO_AGENTX_CEILING.format(how=how))
    if lines:
        raise Refused(*lines)
    return Campaign(
        model=str(model),
        framework=framework,
        framework_path=settings.framework_path,
        tp=settings.tp,
        conc=settings.conc or DEFAULT_CONC,
        isl=0,
        osl=0,
        max_hours=settings.max_hours or DEFAULT_MAX_HOURS,
        target_tput=None,
        reference_script=settings.reference_script,
        server_args=(settings.server_args or "").strip(),
        extra_env=dict(settings.extra_env or {}),
        max_model_len=None,
        no_kernel=bool(settings.no_kernel),
        claude_model=settings.claude_model or environ.get(ENV_CLAUDE_MODEL, "").strip() or None,
        gpu_type=str(settings.recorded.get("gpu_type") or environ.get(ENV_GPU_TYPE, "")).strip().lower(),
        workload=agentx.AGENTX,
        model_id=str(model),
        duration_sec=agentx.DEFAULT_DURATION_SEC,
        dataset="",
        target_gain=settings.target_gain,
    )


def differences(given: Settings, first: Mapping[str, Any]) -> list[str]:
    """For a resume: one line for each campaign setting the command line gives that differs from what the session
    runs (``first``, the manifest's ``campaign``: ``Campaign.document``)."""
    lines = []
    now = given.campaign()
    if "server_args" in now:
        now["server_args"] = now["server_args"].strip()
    for name in CAMPAIGN_FIELDS:
        if name in now and now[name] != first.get(name):
            flag = "--" + name.replace("_", "-")
            lines.append(
                f"{flag} differs from the session's ({first.get(name)!r}); a resume carries on the same campaign"
            )
    return lines


__all__ = [
    "ACCEPTED",
    "CAMPAIGN_FIELDS",
    "Campaign",
    "RECORDED",
    "REFUSED",
    "Settings",
    "build_parser",
    "campaign",
    "differences",
    "masked",
    "parse",
    "refusals",
]
