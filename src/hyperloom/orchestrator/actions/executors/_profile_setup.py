# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Profile setup shared by fixed-sequence and native AgentX runs: what each framework's profiled server is launched with.

Fixed-sequence capture planning and shell arguments stay on the synthetic path.
An AgentX point's ``profiler.torch_profiler`` becomes its inference_suite round's capture window
(:func:`agentx_profile`) and the layer the profiled server adds to its own launch (:func:`profiled_server`).
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
from dataclasses import replace
from types import MappingProxyType
from typing import Any, Callable, Mapping, NamedTuple

from packaging.version import InvalidVersion, Version

from hyperloom_common.env import is_truthy
from hyperloom.common.provenance import framework_distribution_version
from hyperloom.common.workload_defaults import DEFAULT_CONC, DEFAULT_OSL
from inference_suite.argv import argv_flag_occurrences, canonical_flag_name
from inference_suite.contracts import BaseLaunch, ConfigError, LaunchDelta, ProfileConfig, ServerConfig
from inference_suite.frameworks import Framework

log = logging.getLogger(__name__)

#: How vLLM's ``--profiler-config`` fields spell true.
_TRUE = "True"

# Profile-phase capture defaults. Trace size scales with captured decode steps;
# an oversized capture serializes too slowly and kills the engine. 128 steps is
# serialization-safe on a large TP=8 MoE. Tunable via
# HYPERLOOM_PROFILE_MAX_STEPS_CAP.
_DEFAULT_PROFILE_MAX_STEPS = 128
# Default profile OSL ceiling when --profile-osl / PROFILE_OSL is unset: the
# profile reuses min(served OSL, this) so its trace stays light.
_PROFILE_DEFAULT_OSL = 1024
# Speculative-decoding flags: SGLang ``--speculative-*``, vLLM ``--speculative-config`` (JSON or dotted keys),
# and the count each one bounds accepted tokens per step by, as (pattern, added to the count), in order of
# preference: the first pattern present decides. SGLang's draft depth beats its draft-token count, because a
# tree launch (``--speculative-eagle-topk`` > 1) verifies many more tokens than one step can accept.
_SPECULATIVE_FLAG = re.compile(r"--speculative[-_.]|--num[-_]speculative[-_]tokens")
_SPECULATIVE_BOUNDS = (
    (re.compile(r"--speculative[-_]num[-_]steps[=\s]+(\d+)"), 1),
    (re.compile(r"num[-_]speculative[-_]tokens[\"']?\s*[:=\s]\s*(\d+)"), 1),
    (re.compile(r"--speculative[-_]num[-_]draft[-_]tokens[=\s]+(\d+)"), 0),
)
_SPECULATIVE_FALLBACK_TOKENS_PER_STEP = 8
# vLLM ``--profiler-config`` keys that bound the capture window, and the delay an operator-set window defaults to.
_DELAY_ITERATIONS = "delay_iterations"
_MAX_ITERATIONS = "max_iterations"
_DEFAULT_PROFILE_DELAY_ITERS = 8
#: The ``PROFILE_EXTRA_BODY`` keys that bound SGLang's capture window, in engine forward steps: its delay and length.
SGLANG_START_STEP, SGLANG_NUM_STEPS = "start_step", "num_steps"
_VLLM_DELAY_FLAG = re.compile(r"(--profiler-config\.delay_iterations[=\s]+)\d+")

#: What a fixed-sequence ATOM profile launches its server with: step and layer annotations, and the shapes and stacks
#: that come only with ``ATOM_PROFILER_MORE``. Not ``--mark-trace``: its capture traces would label graph replays, but
#: on gfx942 it faults the first warmup forward of a dense FP8 model (Qwen3-14B-FP8, TP2), so no profile is taken.
_ATOM_ANNOTATION_ENV = "ATOM_ENABLE_DETAILED_ANNOTATION"
ATOM_PROFILE_ENVS: Mapping[str, str] = MappingProxyType({_ATOM_ANNOTATION_ENV: "1", "ATOM_PROFILER_MORE": "1"})


_PROFILER_FLAG_RE = re.compile(r"--profiler-config\.(\w+)[=\s]+(\S+)")


def _profiler_flag_value(server_args: str, name: str) -> str | None:
    """The value vLLM would resolve for ``--profiler-config.<name>``, or None.

    Returns the LAST occurrence, because repeated flags are how this layer overrides
    earlier ones and vLLM's argparse resolves them last-wins. Accepts both
    ``--flag value`` and ``--flag=value``. Regex rather than tokenization: this runs
    after JSON-valued flags have been compacted, and one unbalanced quote must not
    take the whole guard down with it.
    """
    value: str | None = None
    for match in _PROFILER_FLAG_RE.finditer(server_args or ""):
        if match.group(1) == name:
            value = match.group(2)
    return value


def _profiler_bound_holds(name: str, value: str | None, *, cap: int) -> bool:
    """Whether the value already present keeps this flag's guarantee.

    Name-only matching is not enough for the two flags that decide whether the
    capture is bounded at all: vLLM reads ``max_iterations`` of 0 (or absent) as "no
    limit", and a frontend profiler left on tracks no iterations and captures the
    entire ``start_profile``..``stop_profile`` range. A guard that accepted those
    would report success while the run stayed unbounded, which is worse than not
    guarding -- the warning would send the next investigation the wrong way. The
    summary table is the same kind of flag: only an explicit false keeps vLLM from
    building it after the trace is written.

    Every other flag only decides what the trace contains or where it lands, so its
    presence is the whole contract.
    """
    if value is None:
        return False
    if name == _MAX_ITERATIONS:
        try:
            iterations = int(value)
        except ValueError:
            return False
        return 0 < iterations <= cap
    if name == "ignore_frontend":
        return is_truthy(value)
    if name == "torch_profiler_dump_cuda_time_total":
        return not is_truthy(value)
    return True


def _profile_steps_cap(policy_env: Mapping[str, Any]) -> int:
    raw = str(policy_env.get("HYPERLOOM_PROFILE_MAX_STEPS_CAP") or "").strip()
    try:
        cap = int(raw or _DEFAULT_PROFILE_MAX_STEPS)
    except ValueError:
        cap = _DEFAULT_PROFILE_MAX_STEPS
    return cap if cap > 0 else _DEFAULT_PROFILE_MAX_STEPS


def _explicit_capture_window(policy_env: Mapping[str, Any]) -> int:
    """The operator's ``HYPERLOOM_PROFILE_MAX_ITERS``, or 0 when the window is computed."""
    override = str(policy_env.get("HYPERLOOM_PROFILE_MAX_ITERS") or "").strip()
    return int(override) if override.isdigit() else 0


def _profile_capture_window(
    policy_env: Mapping[str, Any], *, cap: int, delay_iters: int = 0, steady_floor: int | None = None
) -> tuple[int, int]:
    """Resolve the synthetic workload's capture steps and delay."""
    max_iters = _explicit_capture_window(policy_env)
    if max_iters <= 0:
        return delay_iters, cap
    try:
        delay_iters = max(0, int(policy_env.get("HYPERLOOM_PROFILE_DELAY_ITERS") or _DEFAULT_PROFILE_DELAY_ITERS))
    except ValueError:
        delay_iters = _DEFAULT_PROFILE_DELAY_ITERS
    if steady_floor is not None and max_iters < steady_floor:
        log.warning("HYPERLOOM_PROFILE_MAX_ITERS=%d is below the steady-state floor of %d", max_iters, steady_floor)
    elif max_iters > cap:
        log.warning("HYPERLOOM_PROFILE_MAX_ITERS=%d exceeds the serialization-safe cap of %d", max_iters, cap)
    return delay_iters, max_iters


class ProfileInstrumentation(NamedTuple):
    """What one profile setup wrote, so later steps can restore it."""

    num_prompts: int
    vllm_flags: list[tuple[str, str]]
    vllm_cap: int


def prepare_profile(bench: dict[str, Any], envs: dict[str, Any]) -> ProfileInstrumentation:
    """Prepare the fixed-sequence capture workload and the profiled server's flags."""
    plan = _capture_plan(envs)
    envs["OSL"] = plan.osl
    return _apply_framework_profile(bench, envs, plan)


def apply_atom_profile(envs: dict[str, Any]) -> None:
    """Write what a fixed-sequence ATOM profile launches its server with."""
    envs.update(ATOM_PROFILE_ENVS)


class CapturePlan(NamedTuple):
    """Fixed-sequence engine window and the workload that can reach it."""

    delay_iters: int
    max_iters: int
    osl: int
    num_prompts: int


def _capture_plan(envs: dict[str, Any]) -> CapturePlan:
    """Return delay steps, captured steps, profile output length, and prompt count."""
    try:
        ratio = float(envs.get("RANDOM_RANGE_RATIO", 1.0))
    except (TypeError, ValueError):
        ratio = 1.0
    osl_val = int(envs.get("OSL") or DEFAULT_OSL)
    conc_val = int(envs.get("CONC") or DEFAULT_CONC)
    safe_conc = max(conc_val, 1)
    cap = _profile_steps_cap(os.environ)
    profile_osl_raw = os.environ.get("PROFILE_OSL", "").strip()
    profile_osl_explicit = profile_osl_raw.isdigit() and int(profile_osl_raw) > 0
    if profile_osl_explicit:
        osl_val = int(profile_osl_raw)
    else:
        osl_val = min(osl_val, _PROFILE_DEFAULT_OSL)
    osl_val = _fit_profile_osl(osl_val, cap=cap, ratio=ratio, safe_conc=safe_conc, explicit=profile_osl_explicit)
    safe_osl = max(osl_val, 1)
    steady_floor = math.ceil(safe_osl * (1.0 + ratio) / (2.0 * safe_conc))
    delay_iters, max_iters = _profile_capture_window(
        os.environ,
        cap=cap,
        delay_iters=max(0, int(osl_val * (ratio + 1) * 3 - cap / 2)),
        steady_floor=steady_floor,
    )
    return CapturePlan(
        delay_iters, max_iters, osl_val, _prompts_for_steps(delay_iters + max_iters, safe_conc, safe_osl)
    )


def _prompts_for_steps(steps: int, conc: int, osl: int) -> int:
    """Prompts whose one-token-per-step decode outlasts ``steps``, with the same margin again behind the window."""
    steps_to_prompts = max(1, (steps * conc + osl - 1) // osl)
    return max(conc, steps_to_prompts * 2)


def speculative_tokens_per_step(server_args: str) -> int:
    """The most tokens one decode forward step can emit under ``server_args``: 1 without speculative decoding.

    SGLang accepts at most ``--speculative-num-steps`` + 1 tokens per step, whatever the tree width; vLLM
    accepts at most ``num_speculative_tokens`` + 1. Only without either does ``--speculative-num-draft-tokens``
    bound it (DSpark, whose verify window is gamma + 1). A launch that enables speculation without stating a
    count gets a deliberately high fallback, because overestimating only moves the window earlier while
    underestimating loses it.
    """
    if not _SPECULATIVE_FLAG.search(server_args):
        return 1
    for pattern, extra in _SPECULATIVE_BOUNDS:
        values = pattern.findall(server_args)
        if values:
            return max(1, int(values[-1]) + extra)
    return _SPECULATIVE_FALLBACK_TOKENS_PER_STEP


def fit_capture_to_speculative(envs: dict[str, Any], framework_env: str) -> None:
    """Move a computed capture window to where a speculative-decoding server still reaches it.

    The window is counted in engine forward steps and was sized as if each step emits one token. With
    speculative decoding a step emits up to :func:`speculative_tokens_per_step` tokens, so the run ends in a
    fraction of those steps and a start step sized for one token per step is never reached: SGLang answers
    ``/start_profile`` and writes no trace. The delay is divided by that upper bound, and the prompt count is
    raised so the run still outlasts the window even when every draft token is accepted. Runs after every
    server-args merge, because the speculative flags usually arrive with the reference recipe or the candidate.
    An operator-set window (``HYPERLOOM_PROFILE_MAX_ITERS``) is left as written.
    """
    server_args = str(envs.get(framework_env, ""))
    tokens = speculative_tokens_per_step(server_args)
    if tokens == 1 or _explicit_capture_window(os.environ) > 0:
        return
    body = _profile_extra_body(envs)
    vllm_delay = _profiler_flag_value(server_args, _DELAY_ITERATIONS)
    if isinstance(body.get(SGLANG_START_STEP), int):
        delay, steps = body[SGLANG_START_STEP], int(body.get(SGLANG_NUM_STEPS) or 0)
        body[SGLANG_START_STEP] = delay // tokens
        envs["PROFILE_EXTRA_BODY"] = json.dumps(body)
    elif vllm_delay is not None and vllm_delay.isdigit():
        delay, steps = int(vllm_delay), int(_profiler_flag_value(server_args, _MAX_ITERATIONS) or 0)
        envs[framework_env] = _VLLM_DELAY_FLAG.sub(rf"\g<1>{delay // tokens}", server_args)
    else:
        return
    conc, osl = max(int(envs.get("CONC") or DEFAULT_CONC), 1), max(int(envs.get("OSL") or DEFAULT_OSL), 1)
    needed = _prompts_for_steps((delay // tokens + steps) * tokens, conc, osl)
    envs["NUM_PROMPTS"] = max(int(envs.get("NUM_PROMPTS") or 0), needed)
    log.info(
        "speculative decoding emits up to %d tokens per step: profile start step %d -> %d",
        tokens,
        delay,
        delay // tokens,
    )


def _fit_profile_osl(osl: int, *, cap: int, ratio: float, safe_conc: int, explicit: bool) -> int:
    """Keep an explicit profile length, or shorten the automatic one until it fits."""
    steady_floor = math.ceil(max(osl, 1) * (1.0 + ratio) / (2.0 * safe_conc))
    if steady_floor <= cap:
        return osl
    if explicit:
        log.warning(
            "PROFILE_OSL=%d needs %d captured steps to reach steady "
            "state, above the profile cap of %d; the trace may lack a "
            "steady-state window. Lower "
            "--profile-osl or raise HYPERLOOM_PROFILE_MAX_STEPS_CAP.",
            osl,
            steady_floor,
            cap,
        )
        return osl
    fitted_osl = max(1, int(cap * 2 * safe_conc / (1.0 + ratio)))
    log.warning(
        "profile OSL %d would need %d captured steps to reach "
        "steady state (> cap %d); lowering profile OSL to %d so the "
        "capture stays serializable. Baseline/optimize unaffected.",
        osl,
        steady_floor,
        cap,
        fitted_osl,
    )
    return fitted_osl


def profile_writes_graph_captures(framework: str) -> bool:
    """Whether a profile of ``framework``'s server writes graph-capture traces beside its trace: SGLang's does
    (``--enable-profile-cuda-graph``); vLLM writes none, and ATOM's would need ``--mark-trace``, which no profile passes."""
    return "sglang" in framework.lower()


def _apply_framework_profile(bench: dict[str, Any], envs: dict[str, Any], plan: CapturePlan) -> ProfileInstrumentation:
    framework = str(bench.get("framework") or "").lower()
    if "atom" in framework:
        return ProfileInstrumentation(int(envs.get("CONC") or DEFAULT_CONC), [], 0)
    if "vllm" in framework:
        flags = _apply_vllm_profile(envs, delay_iters=plan.delay_iters, max_iters=plan.max_iters)
        return ProfileInstrumentation(plan.num_prompts, flags, plan.max_iters)
    _apply_sglang_profile(envs, capture_window=(plan.delay_iters, plan.max_iters))
    return ProfileInstrumentation(plan.num_prompts, [], 0)


#: The ``--profiler-config`` fields every vLLM profile passes beside its trace dir and window: shapes (off by default;
#: stacks are on by default), no frontend, and no summary table built after the trace is written.
VLLM_PROFILER_FIELDS: Mapping[str, str] = MappingProxyType(
    {
        "torch_profiler_record_shapes": _TRUE,
        "ignore_frontend": _TRUE,
        "torch_profiler_dump_cuda_time_total": "False",
    }
)
#: The detailed step annotation (each step's query and key token sums), which vLLM's profiler config has from 0.26: its
#: config refuses a field it does not have, so an older server is profiled with the plain step annotation instead.
_VLLM_ANNOTATION_FIELD, _VLLM_ANNOTATION_SINCE = "detailed_trace_annotation", (0, 26)


def vllm_annotation_fields(environ: Mapping[str, str] = os.environ) -> dict[str, str]:
    """The profiler fields of an annotated vLLM profile: :data:`VLLM_PROFILER_FIELDS` and the detailed step annotation,
    unless the vLLM preflight resolved to serve is older than 0.26 (an unread version is taken as a current one)."""
    try:
        release = Version(framework_distribution_version(environ, "vllm")).release
    except InvalidVersion:
        release = _VLLM_ANNOTATION_SINCE
    annotated = tuple(release[:2]) >= _VLLM_ANNOTATION_SINCE
    return {**VLLM_PROFILER_FIELDS, **({_VLLM_ANNOTATION_FIELD: _TRUE} if annotated else {})}


def _apply_vllm_profile(
    envs: dict[str, Any],
    *,
    delay_iters: int,
    max_iters: int,
) -> list[tuple[str, str]]:
    existing = str(envs.get("EXTRA_VLLM_ARGS", ""))
    flags = [
        (_DELAY_ITERATIONS, f"--profiler-config.delay_iterations {delay_iters}"),
        (_MAX_ITERATIONS, f"--profiler-config.max_iterations {max_iters}"),
    ]
    # The argv probe only sees EXTRA_VLLM_ARGS, and vLLM rejects the bounds
    # without ``profiler=torch``. A dir here would override the round's trace
    # directory by last-wins.
    if _profiler_flag_value(existing, "profiler") is None:
        flags.append(("profiler", "--profiler-config.profiler torch"))
    flags.extend((name, f"--profiler-config.{name} {value}") for name, value in vllm_annotation_fields().items())
    # Repeated flags last-win, so the computed cap replaces a YAML pin.
    # ``ignore_frontend`` is already in the shipped YAML; vLLM warns on the duplicate.
    profiler_args = " ".join(
        flag for sentinel, flag in flags if sentinel != "ignore_frontend" or "ignore_frontend" not in existing
    )
    if _DELAY_ITERATIONS not in existing:
        envs["EXTRA_VLLM_ARGS"] = f"{existing} {profiler_args}".strip()
    return flags


def _apply_sglang_profile(envs: dict[str, Any], *, capture_window: tuple[int, int]) -> None:
    delay_iters, max_iters = capture_window
    extra_body = _profile_extra_body(envs)
    extra_body[SGLANG_START_STEP] = delay_iters
    extra_body[SGLANG_NUM_STEPS] = max_iters
    extra_body.setdefault("detailed_annotations", True)
    envs["PROFILE_EXTRA_BODY"] = json.dumps(extra_body)


def _profile_extra_body(envs: dict[str, Any]) -> dict[str, Any]:
    try:
        raw = json.loads(str(envs.get("PROFILE_EXTRA_BODY", "{}")))
    except (ValueError, TypeError):
        return {}
    return raw if isinstance(raw, dict) else {}


#: The keys an AgentX ``profiler.torch_profiler`` may set, and the defaults for two.
#: ``interval_seconds`` spaces the captures after the first, and the round opens one.
_AGENTX_PROFILE_KEYS = frozenset(
    {"enabled", "num_steps", "num_profiles", "start_seconds", "interval_seconds", "detailed_annotations"}
    | {"capture_timeout_seconds"}
)
_AGENTX_CAPTURE_STEPS = 20
_AGENTX_CAPTURE_SEC = 300.0
#: ATOM's profiler takes no step bound, so its window is the whole capture, and the replay slows while it records.
#: 30 s keeps that well inside the 5% of a 900 s replay the AgentX client lets go uncovered; a point that sets
#: ``capture_timeout_seconds`` gets the window it names.
_ATOM_AGENTX_CAPTURE_SEC = 30.0
_SGLANG_GRAPH_PROFILE_FLAG = "--enable-profile-cuda-graph"
_SGLANG_EAGER_FLAG = "--disable-cuda-graph"


def torch_profiler(bench: Mapping[str, Any]) -> Mapping[str, Any]:
    return (bench.get("profiler") or {}).get("torch_profiler") or {}


def refuse_agentx_keys(keys: object, known: frozenset[str], where: str) -> None:
    unknown = sorted(set(keys) - known) if isinstance(keys, Mapping) else []
    if unknown:
        raise ConfigError(f"the AgentX point sets {where} {', '.join(unknown)}, which no inference_suite round carries")


def agentx_profile(bench: Mapping[str, Any], framework: Framework) -> ProfileConfig:
    """The capture window an AgentX point asks for, opened ``start_seconds`` into the replay's measured phase."""
    settings = torch_profiler(bench)
    if not settings.get("enabled"):
        return ProfileConfig(enabled=False)
    refuse_agentx_keys(settings, _AGENTX_PROFILE_KEYS, "profiler.torch_profiler")
    if settings.get("num_profiles", 1) != 1:
        raise ConfigError(f"the AgentX point asks for {settings['num_profiles']} captures; a round opens one")
    spelling = _AGENTX_PROFILES[framework]
    annotated = spelling.annotates_on_start and settings.get("detailed_annotations") is True
    return ProfileConfig(
        enabled=True,
        start_body={"detailed_annotations": True} if annotated else None,
        delay_iters=0,
        max_iters=settings.get("num_steps", _AGENTX_CAPTURE_STEPS),
        agentx_open_after_sec=settings.get("start_seconds", 0.0),
        agentx_duration_sec=settings.get("capture_timeout_seconds", spelling.default_capture_sec),
    )


def _graph_disabled(user: LaunchDelta, base: BaseLaunch) -> bool:
    golden_args = base.golden_al.args if base.golden_al is not None else ()
    ran = {name for name, _ in argv_flag_occurrences((*base.args, *golden_args, *user.args_add))}
    removed = {canonical_flag_name(flag) for flag in user.args_remove}
    return canonical_flag_name(_SGLANG_EAGER_FLAG) in ran - removed


def _sglang_annotation(user: LaunchDelta, base: BaseLaunch) -> LaunchDelta:
    graph = () if _graph_disabled(user, base) else (_SGLANG_GRAPH_PROFILE_FLAG,)
    return LaunchDelta(args_add=graph)


def _vllm_profiler_config(fields: Mapping[str, str]) -> LaunchDelta:
    return LaunchDelta(
        args_add=tuple(token for name, value in fields.items() for token in (f"--profiler-config.{name}", value))
    )


def _vllm_annotation(user: LaunchDelta, base: BaseLaunch) -> LaunchDelta:
    return _vllm_profiler_config(vllm_annotation_fields())


def _atom_annotation(user: LaunchDelta, base: BaseLaunch) -> LaunchDelta:
    # Only the light knobs: --mark-trace writes a capture trace for every captured batch size at boot (two hours on
    # DeepSeek-V4.1-Flash), and ATOM_PROFILER_MORE's stacks and memory stall a replay that runs on through the window.
    # ATOM before v0.1.7 ignores ATOM_PROFILER_RECORD_SHAPES and records no shapes.
    return LaunchDelta(env_set={_ATOM_ANNOTATION_ENV: "1", "ATOM_PROFILER_RECORD_SHAPES": "1"})


class _AgentxProfileSpelling(NamedTuple):
    """How one framework's server is profiled in an AgentX round."""

    #: What its server adds to its own layer ``user`` on ``base`` when the point asks for annotations.
    annotation: Callable[[LaunchDelta, BaseLaunch], LaunchDelta]
    #: What it adds when the point asks for none.
    plain: LaunchDelta = LaunchDelta()
    #: Whether it takes the annotations in the ``/start_profile`` body as well as from its launch.
    annotates_on_start: bool = False
    #: The window it records when the point sets no ``capture_timeout_seconds``.
    default_capture_sec: float = _AGENTX_CAPTURE_SEC


_AGENTX_PROFILES: Mapping[Framework, _AgentxProfileSpelling] = MappingProxyType(
    {
        Framework.SGLANG: _AgentxProfileSpelling(_sglang_annotation, annotates_on_start=True),
        Framework.VLLM: _AgentxProfileSpelling(_vllm_annotation, plain=_vllm_profiler_config(VLLM_PROFILER_FIELDS)),
        Framework.ATOM: _AgentxProfileSpelling(_atom_annotation, default_capture_sec=_ATOM_AGENTX_CAPTURE_SEC),
    }
)


def _agentx_profile_layer(
    bench: Mapping[str, Any], framework: Framework, user: LaunchDelta, base: BaseLaunch
) -> LaunchDelta:
    """What an AgentX profile adds to the server's own layer ``user`` for the annotations it asks for."""
    settings = torch_profiler(bench)
    if not settings.get("enabled"):
        return LaunchDelta()
    spelling = _AGENTX_PROFILES[framework]
    return spelling.annotation(user, base) if settings.get("detailed_annotations") is True else spelling.plain


def profiled_server(server: ServerConfig, bench: Mapping[str, Any], base: BaseLaunch) -> ServerConfig:
    user = server.user
    layer = _agentx_profile_layer(bench, Framework(base.framework), user, base)
    return replace(
        server,
        user=replace(user, args_add=(*user.args_add, *layer.args_add), env_set={**user.env_set, **layer.env_set}),
    )
