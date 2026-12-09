# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Server-argument composition helpers."""

from __future__ import annotations

import json
import logging
import os
import re
import shlex
from dataclasses import dataclass
from typing import Any

from hyperloom_common.coerce import optional_positive_int
from inference_suite import argv as _argv
from inference_suite.contracts import RunnerOwned
from hyperloom.common.failure_signature import SERVE_FLAG
from hyperloom.inference_optimizer.framework_registry import server_args_env_name


log = logging.getLogger(__name__)

_UNSAFE_SERVER_ARG_CHARS_RE = re.compile(r"[;&|`$<>\r\n]")
#: What the 2nd..nth value of a not-yet-whitelisted multi-value flag may look
#: like: a batch size, a length, a ratio. Deliberately not a general token.
_NUMERIC_VALUE_RE = re.compile(r"^\d+(?:[.,]\d+)*$")


def validate_server_args_shell_safe(server_args: str | None) -> str:
    """Reject server-arg strings that would be shell control syntax."""
    args = str(server_args or "").strip()
    if not args:
        return ""
    if _UNSAFE_SERVER_ARG_CHARS_RE.search(args):
        raise ValueError("extra_server_args contains shell control characters")
    try:
        tokens = shlex.split(args)
    except ValueError as exc:
        raise ValueError(f"extra_server_args is not shell-tokenizable: {exc}") from exc
    state = "positional"
    for token in tokens:
        if token.startswith("-"):
            if "=" in token:
                state = "positional"
            elif token in _MULTI_VALUE_FLAGS:
                state = "many"
            else:
                state = "any"
            continue
        if state == "many" and _NUMERIC_VALUE_RE.match(token):
            continue
        if state == "any":
            state = "numeric"
            continue
        if state == "numeric" and _NUMERIC_VALUE_RE.match(token):
            continue
        raise ValueError("extra_server_args must be argv-like flags, not bare positional arguments")
    return args


def server_arg_groups(server_args: str | None) -> dict[str, list[str]]:
    """Each flag ``server_args`` names, by canonical name, as its tokens: the flag and the values after it; a later
    copy of a flag replaces an earlier one, as the engine's parser lets it."""
    groups: dict[str, list[str]] = {}
    current: list[str] | None = None
    for token in _argv_tokens(server_args):
        if _argv.is_flag(token):
            current = [token]
            groups[_argv.canonical_flag_name(token.partition("=")[0])] = current
        elif current is not None:
            current.append(token)
    return groups


@dataclass(frozen=True)
class ServerArgsDelta:
    """What takes one argv to another: the flags to set, each with its values, and the flags to remove."""

    add: str = ""
    remove: tuple[str, ...] = ()


def server_args_delta(before: str | None, after: str | None) -> ServerArgsDelta:
    """The change from ``before`` to ``after``: every flag ``after`` sets differently or ``before`` lacks, and every flag
    ``before`` names that ``after`` does not."""
    old, new = server_arg_groups(before), server_arg_groups(after)
    add = [" ".join(tokens) for name, tokens in new.items() if old.get(name) != tokens]
    remove = tuple(tokens[0].partition("=")[0] for name, tokens in old.items() if name not in new)
    return ServerArgsDelta(" ".join(add), remove)


def merge_server_args(*parts: str | None) -> str:
    """Merge server arg strings preserving left-to-right override semantics."""
    return " ".join(str(p).strip() for p in parts if str(p or "").strip())


def removals_absent_from_args(server_args: str | None, remove_args: Any) -> list[str]:
    """The removal specs that delete nothing from ``server_args``, one spec per entry, in the order they are written.

    A removal that still matches a composed snapshot is not a delta against it: a consumer that applies it to that
    snapshot deletes an option the snapshot asserts. What is left here removes nothing from ``server_args`` and so
    keeps suppressing, in whatever base a consumer applies it to, only the options that base carries.
    """
    args = normalize_server_args(server_args)
    kept: list[str] = []
    # Per parsed spec rather than per written entry: one entry may name several options ("--a --b"), and an entry is
    # dropped only for the options that collide.
    for flag, value in _argv.parse_removal_specs(remove_args):
        spec = flag if value is None else f"{flag} {value}"
        if spec not in kept and _argv.remove_server_args(args, [spec]) == args:
            kept.append(spec)
    return kept


# Serving-ineligible harness flags: legal to benchmark with, wrong to hand back as a serving recipe. Stripped where a
# recipe is persisted, never on the launch path: the baseline keeps the operator's flags, so a variant must too.
_BENCHMARK_HARNESS_FLAG_DENYLIST: tuple[str, ...] = ("--no-enable-prefix-caching",)


def strip_benchmark_harness_flags(server_args: str | None) -> str:
    """Drop every :data:`_BENCHMARK_HARNESS_FLAG_DENYLIST` entry from ``server_args``."""
    return _argv.remove_server_args(server_args, _BENCHMARK_HARNESS_FLAG_DENYLIST)


class HarnessFlagChangeError(ValueError):
    """A candidate runs a benchmark harness its reference does not."""

    error_class = SERVE_FLAG


def _harness_flags_in_effect(server_args: str | None) -> frozenset[str]:
    """The :data:`_BENCHMARK_HARNESS_FLAG_DENYLIST` entries the server will run with, given ``server_args``.

    ``server_args`` is the carrier exactly as the server reads it: callers dedupe where the launch does, before an env
    layer can replace it. Each entry is the negative of an argparse boolean (``--no-X``), so the last of ``--no-X``
    and ``--X`` decides it, in any spelling the engine accepts for the destination.
    """
    occurrences = [name for name, _value in _argv.flag_occurrences(server_args)]
    in_effect = set()
    for flag in _BENCHMARK_HARNESS_FLAG_DENYLIST:
        negative = _argv.canonical_flag_name(flag)
        decisive = [name for name in occurrences if name in (negative, negative.removeprefix("no-"))]
        if decisive and decisive[-1] == negative:
            in_effect.add(flag)
    return frozenset(in_effect)


def harness_flag_change_reason(reference_args: str | None, candidate_args: str | None) -> str | None:
    """Why ``candidate_args`` is not comparable with ``reference_args`` for harness flags, else ``None``.

    A candidate measured against a reference is only comparable when both run the same harness: a
    :data:`_BENCHMARK_HARNESS_FLAG_DENYLIST` flag in effect for one of them alone changes the measurement without
    being a lever, and stripping it from the persisted recipe hides that the comparison was ever made with it.
    """
    differing = _harness_flags_in_effect(reference_args) ^ _harness_flags_in_effect(candidate_args)
    if not differing:
        return None
    return (
        f"sets benchmark-harness flag(s) {', '.join(sorted(differing))} differently from the reference; "
        "a harness flag is not a lever, so it must match the reference"
    )


def refuse_harness_flag_change(reference_args: str | None, candidate_args: str | None) -> None:
    """Refuse a candidate whose harness flags differ from its reference's.

    Raises:
        HarnessFlagChangeError: When a harness flag is in effect for exactly one of the two launches.
    """
    reason = harness_flag_change_reason(reference_args, candidate_args)
    if reason:
        raise HarnessFlagChangeError(reason)


def without_runner_owned(server_args: str | None, owned: RunnerOwned) -> str:
    """``server_args`` without the flags ``owned`` names, in any spelling, and their values.

    A round's launch spells what its runner sets, and a layer that sets it is refused; a layer replayed from a measured
    launch leaves it to the runner, which sets it again.
    """
    names = owned.flags()
    tokens = _argv.split_args_preserving_json(_argv.reserialize_json_blobs(str(server_args or "").strip())) or []
    spellings = {token.partition("=")[0] for token in tokens if token.startswith("--")}
    return _argv.remove_server_args(
        server_args, sorted(flag for flag in spellings if _argv.canonical_flag_name(flag) in names)
    )


def _argv_tokens(server_args: str | None) -> list[str]:
    args = _argv.reserialize_json_blobs(str(server_args or "").strip())
    tokens = _argv.split_args_preserving_json(args)
    return args.split() if tokens is None else tokens


def base_args_not_restated(base_args: str | None, server_args: str | None) -> str:
    """The flags of ``base_args``, each with its values and in order, that ``server_args`` does not name in any spelling.

    ``server_args`` sits above the base, so a flag it names already wins over the base's copy; a config materialized
    once carries the whole base, and seeding the base under it again would only stack a copy per re-materialization.
    """
    named = {name for name, _ in _argv.argv_flag_occurrences(_argv_tokens(server_args))}
    kept: list[str] = []
    keeping = True
    for token in _argv_tokens(base_args):
        if _argv.is_flag(token):
            keeping = _argv.canonical_flag_name(token.partition("=")[0]) not in named
        if keeping:
            kept.append(token)
    return " ".join(kept)


def normalize_server_args(server_args: str | None) -> str:
    """Compact JSON values and drop one layer of shell wrappers, removing nothing.

    ``EXTRA_*_ARGS`` travel as one unquoted string, so a ``--quantization 'fp8'`` wrapper would reach argv literally.
    """
    args = _argv.reserialize_json_blobs(str(server_args or "").strip())
    if not args:
        return ""
    tokens = _argv.split_args_preserving_json(args)
    return args if tokens is None else " ".join(tokens)


def compose_server_args(
    *,
    inherited_args: str | None = "",
    base_extra_args: str | None = "",
    variant_extra_args: str | None = "",
    remove_args: Any = None,
    args_mode: str = "append",
) -> str:
    """Compose a delta or a complete snapshot with its final removals.

    In append mode the variant is a new assignment, after inherited removals.
    In replace mode both inputs are snapshots, so removals apply to both.
    """
    mode = str(args_mode or "append").strip().lower()
    if mode == "replace":
        raw = merge_server_args(base_extra_args, variant_extra_args)
        pruned_base = _argv.remove_server_args(base_extra_args, remove_args)
        pruned_variant = _argv.remove_server_args(variant_extra_args, remove_args)
        composed = merge_server_args(pruned_base, pruned_variant)
    else:
        combined_base = merge_server_args(inherited_args, base_extra_args)
        raw = merge_server_args(combined_base, variant_extra_args)
        pruned = _argv.remove_server_args(combined_base, remove_args)
        composed = merge_server_args(pruned, variant_extra_args)
    result = normalize_server_args(composed)
    # Compare against the RAW inputs, not against ``composed``.
    _warn_on_damaged_json_values(raw, result)
    return result


def _json_flag_values(args: str) -> dict[str, list[str]]:
    """Map each :data:`SPACE_VALUE_FLAGS` occurrence to its raw value token."""
    found: dict[str, list[str]] = {}
    for flag in SPACE_VALUE_FLAGS:
        start = 0
        while True:
            i = args.find(flag + " ", start)
            if i < 0:
                break
            value = args[i + len(flag) :].strip().split(" ", 1)[0]
            if value[:1] in ("{", "["):
                found.setdefault(flag, []).append(value)
            start = i + len(flag)
    return found


def _warn_on_damaged_json_values(before: str, after: str) -> None:
    """Log loudly when composition turned a parseable JSON flag value unparseable."""
    was = _json_flag_values(before)
    now = _json_flag_values(after)
    for flag, values in now.items():
        healthy_before = any(_parses_as_json(v) for v in was.get(flag, []))
        if healthy_before and not any(_parses_as_json(v) for v in values):
            log.error(
                "server-arg composition CORRUPTED %s: its value parsed as JSON "
                "before composition and does not after. The launched server will "
                "abort at argv parse. Damaged value: %s",
                flag,
                values[0][:200] if values else "<missing>",
            )


def _parses_as_json(value: str) -> bool:
    try:
        json.loads(value)
    except ValueError:
        return False
    return True


# Flags whose values may be JSON or otherwise space-bearing.
SPACE_VALUE_FLAGS = (
    "--json-model-override-args",
    "--override-generation-config",
    "--tool-call-parser",
    # JSON-object-valued flags: after ``compact_json_server_args`` these are a single space-free shell word, but their
    # value still contains inner double quotes (``{"cudagraph_mode":"PIECEWISE"}``).
    "--compilation-config",
    "--speculative-config",
    "--hf-overrides",
    "--kv-transfer-config",
)

_MULTI_VALUE_FLAGS = (
    "--cuda-graph-bs",
    "--cuda-graph-max-bs",
)

# One argparse destination the engines spell three ways, so the last of them is the tensor parallel size they run.
TENSOR_PARALLEL_FLAGS = frozenset({"tensor-parallel-size", "tp", "tp-size"})
# The model being served: vLLM takes ``--model``, SGLang ``--model-path``.
SERVED_MODEL_FLAGS = frozenset({"model", "model-path"})

# vLLM / atom argparse-style single-value options safe to collapse last-wins. vLLM hard-errors on a duplicate /
# conflicting flag (e.g. ``--attention-backend``); collapsing to last-wins keeps the variant override.
_VLLM_SINGLE_VALUE_FLAGS = frozenset(
    {
        "--attention-backend",
        "--gpu-memory-utilization",
        "--max-model-len",
        "--max-num-seqs",
        "--max-num-batched-tokens",
        "--block-size",
        "--kv-cache-dtype",
        "--quantization",
        "--dtype",
        "--swap-space",
        "--tensor-parallel-size",
        "--pipeline-parallel-size",
    }
)


def server_arg_value(args: str | None, flag: str) -> str:
    """Value of the last ``flag`` occurrence (space or ``=`` form), else ``""``.

    Whitespace-split, so a quoted or malformed token elsewhere in ``args`` does not void the lookup the way it voids
    :func:`~inference_suite.argv.tokenize_server_args_preserving_json`.
    """
    toks = str(args or "").replace("=", " ").split()
    value = ""
    for i, tok in enumerate(toks):
        if tok == flag and i + 1 < len(toks):
            value = toks[i + 1]
    return value


def dedup_vllm_server_args(
    server_args: str | None,
    framework: str | None,
) -> str:
    """Collapse repeated vLLM/atom single-value flags to last-wins."""
    args = str(server_args or "").strip()
    if not args:
        return args
    if server_args_env_name(framework) == "EXTRA_SGLANG_ARGS":
        return args
    if any(f in args for f in _MULTI_VALUE_FLAGS):
        return args
    parsed = _argv.tokenize_server_args_preserving_json(args)
    if parsed is None:
        return args
    normalized, tokens = parsed
    # Collect the token span of every recognized single-value flag.
    spans: list[tuple[str, int, int]] = []
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        name = tok.split("=", 1)[0] if tok.startswith("--") else None
        if name in _VLLM_SINGLE_VALUE_FLAGS:
            if "=" in tok:  # ``--flag=value`` is self-contained.
                spans.append((name, i, i))
                i += 1
            elif i + 1 < n and not tokens[i + 1].startswith("-"):  # ``--flag value``
                spans.append((name, i, i + 1))
                i += 2
            else:  # Bare ``--flag`` with no value.
                spans.append((name, i, i))
                i += 1
        else:
            i += 1
    drop: set[int] = set()
    by_name: dict[str, list[tuple[str, int, int]]] = {}
    for span in spans:
        by_name.setdefault(span[0], []).append(span)
    for occurrences in by_name.values():
        # Keep only the last occurrence; drop the token span of the earlier ones.
        for _name, start, end in occurrences[:-1]:
            drop.update(range(start, end + 1))
    if not drop:
        return normalized
    kept = [tok for idx, tok in enumerate(tokens) if idx not in drop]
    return " ".join(kept)


# sglang scheduler watchdog timeout injection: the first request's JIT compile can exceed sglang's default watchdog,
# firing SIGQUIT mid-warmup.
DEFAULT_SGLANG_WATCHDOG_TIMEOUT_SEC = 1800

SGLANG_WATCHDOG_TIMEOUT_ENV = "SGLANG_WATCHDOG_TIMEOUT"

_SGLANG_WATCHDOG_FLAG = "--watchdog-timeout"

# Matches space- or equals-separated form without false-matching a longer flag.
_SGLANG_WATCHDOG_RE = re.compile(r"--watchdog-timeout(?:[=\s]|$)")


def resolve_sglang_watchdog_timeout() -> int:
    """Resolve the sglang scheduler watchdog timeout in seconds."""
    raw = os.environ.get(SGLANG_WATCHDOG_TIMEOUT_ENV, "").strip()
    if not raw:
        return DEFAULT_SGLANG_WATCHDOG_TIMEOUT_SEC
    try:
        val = int(raw)
    except ValueError:
        log.warning(
            "%s=%r is not an integer; using default %ds.",
            SGLANG_WATCHDOG_TIMEOUT_ENV,
            raw,
            DEFAULT_SGLANG_WATCHDOG_TIMEOUT_SEC,
        )
        return DEFAULT_SGLANG_WATCHDOG_TIMEOUT_SEC
    if val <= 0:
        log.warning(
            "%s=%d is not positive; using default %ds.",
            SGLANG_WATCHDOG_TIMEOUT_ENV,
            val,
            DEFAULT_SGLANG_WATCHDOG_TIMEOUT_SEC,
        )
        return DEFAULT_SGLANG_WATCHDOG_TIMEOUT_SEC
    return val


def inject_sglang_watchdog_timeout(
    server_args: str | None,
    framework: str | None,
) -> str:
    """Append ``--watchdog-timeout <N>`` to ``server_args`` for sglang runs."""
    args = str(server_args or "").strip()
    if server_args_env_name(framework) != "EXTRA_SGLANG_ARGS":
        return args
    if _SGLANG_WATCHDOG_RE.search(args):
        return args
    timeout = resolve_sglang_watchdog_timeout()
    return merge_server_args(args, f"{_SGLANG_WATCHDOG_FLAG} {timeout}")


# sglang ``--context-length`` cap injection: sglang sizes ``max_total_tokens`` off the model's
# ``max_position_embeddings``, so a huge native window balloons the aiter workspace_buffer past GPU memory.
DEFAULT_SGLANG_CONTEXT_HEADROOM_TOKENS = 2048

DEFAULT_SGLANG_CONTEXT_FLOOR_TOKENS = 8192

SGLANG_CONTEXT_HEADROOM_ENV = "SGLANG_CONTEXT_HEADROOM_TOKENS"

SGLANG_CONTEXT_FLOOR_ENV = "SGLANG_CONTEXT_FLOOR_TOKENS"

_SGLANG_CONTEXT_LENGTH_FLAG = "--context-length"

# Matches space- or equals-separated form without false-matching a longer flag.
_SGLANG_CONTEXT_LENGTH_RE = re.compile(r"--context-length(?:[=\s]|$)")

#: The flags the launch guards add when a recipe leaves them out (``inject_sglang_context_length`` and
#: ``inject_sglang_watchdog_timeout``), sized for the run they launch; a recipe that keeps them carries that run's
#: settings into every later one.
INJECTED_LAUNCH_FLAGS = (_SGLANG_CONTEXT_LENGTH_FLAG, _SGLANG_WATCHDOG_FLAG)

_SGLANG_ATTN_BACKEND_FLAG = "--attention-backend"

_SGLANG_ATTN_BACKEND_RE = re.compile(r"--attention-backend(?:[=\s]|$)")

_SGLANG_DUAL_CHUNK_BACKEND = "dual_chunk_flash_attn"


def _resolve_nonneg_int_env(name: str, default: int) -> int:
    """Read a non-negative integer env override, else return ``default``."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
    except ValueError:
        log.warning(
            "%s=%r is not an integer; using default %d.",
            name,
            raw,
            default,
        )
        return default
    if val < 0:
        log.warning(
            "%s=%d is negative; using default %d.",
            name,
            val,
            default,
        )
        return default
    return val


def resolve_sglang_context_cap(isl: int, osl: int) -> int:
    """Resolve the sglang ``--context-length`` cap for an ISL+OSL workload."""
    headroom = _resolve_nonneg_int_env(
        SGLANG_CONTEXT_HEADROOM_ENV,
        DEFAULT_SGLANG_CONTEXT_HEADROOM_TOKENS,
    )
    floor = _resolve_nonneg_int_env(
        SGLANG_CONTEXT_FLOOR_ENV,
        DEFAULT_SGLANG_CONTEXT_FLOOR_TOKENS,
    )
    return max(int(isl) + int(osl) + headroom, floor)


def validate_warm_replay_context_length(
    server_args: str | None,
    framework: str | None,
    isl: int,
    osl: int,
    max_model_len: int | str | None = None,
) -> dict[str, Any]:
    """Validate a replayed SGLang context window and return its compatibility evidence."""
    args = str(server_args or "")
    if server_args_env_name(framework) != "EXTRA_SGLANG_ARGS":
        return {"status": "not_sglang"}
    required = max(0, int(isl or 0)) + max(0, int(osl or 0))
    if required <= 0:
        return {"status": "target_shape_unknown"}
    max_len = optional_positive_int(max_model_len)
    if max_len is not None and max_len < required:
        raise ValueError(f"target workload exceeds MAX_MODEL_LEN: isl+osl={required} > max_model_len={max_len}")
    parsed = _argv.tokenize_server_args_preserving_json(args)
    if parsed is None:
        raise ValueError("warm replay server args are not safely tokenizable")
    _normalized, tokens = parsed
    values: list[int] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token == _SGLANG_CONTEXT_LENGTH_FLAG:
            if index + 1 >= len(tokens):
                raise ValueError("--context-length is missing its value")
            raw_value = tokens[index + 1]
            index += 2
        elif token.startswith(f"{_SGLANG_CONTEXT_LENGTH_FLAG}="):
            raw_value = token.split("=", 1)[1]
            index += 1
        else:
            index += 1
            continue
        try:
            value = int(raw_value)
        except ValueError as exc:
            raise ValueError(f"--context-length must be an integer, got {raw_value!r}") from exc
        if value <= 0:
            raise ValueError("--context-length must be positive")
        values.append(value)
    if not values:
        return {
            "status": "context_length_absent",
            "required_context_length": required,
        }
    effective = values[-1]
    if effective >= required:
        return {
            "status": "compatible",
            "effective_context_length": effective,
            "required_context_length": required,
        }
    raise ValueError(
        "warm replay context length is incompatible with target workload: "
        f"context_length={effective} < isl+osl={required}"
    )


@dataclass(frozen=True)
class WorkloadTokenWindow:
    """Tokens a workload needs from the server: ISL, OSL and the run's MAX_MODEL_LEN."""

    isl: int
    osl: int
    max_model_len: int | str | None = None


def inject_sglang_context_length(
    server_args: str | None,
    framework: str | None,
    model_path: str | None,
    window: WorkloadTokenWindow,
) -> str:
    """Append ``--context-length <N>`` to ``server_args`` for sglang runs."""
    args = str(server_args or "").strip()
    if server_args_env_name(framework) != "EXTRA_SGLANG_ARGS":
        return args
    if _SGLANG_CONTEXT_LENGTH_RE.search(args):
        return args
    from hyperloom.inference_optimizer.model_config_utils import _load_model_max_position_embeddings

    max_pos = _load_model_max_position_embeddings(str(model_path or ""))
    if not max_pos:
        return args
    # The run's MAX_MODEL_LEN is the max_length its accuracy evaluation runs in, and a launch serving less answers
    # that evaluation 400 (hyperloom.measure.eval_context refuses it), so it is served whole. AgentX replays a fixed
    # trace corpus, so ISL/OSL are placeholders there and the ISL+OSL+headroom ceiling (8192 at the 1024/1024 defaults)
    # would pin sglang's window two orders of magnitude below what the corpus needs -- every oversized trace then 4xxs.
    # A prompt dataset is the same case.
    from hyperloom.common.perf_metric import request_lengths_from_data

    max_model_len = optional_positive_int(window.max_model_len)
    if max_model_len is not None:
        context_length = min(int(max_pos), max_model_len)
    elif request_lengths_from_data():
        context_length = int(max_pos)
    else:
        context_length = min(int(max_pos), resolve_sglang_context_cap(window.isl, window.osl))
    return merge_server_args(
        args,
        f"{_SGLANG_CONTEXT_LENGTH_FLAG} {context_length}",
    )


def inject_sglang_attention_backend(
    server_args: str | None,
    framework: str | None,
    model_path: str | None,
) -> str:
    """Append an ``--attention-backend`` for dual-chunk sglang models."""
    args = str(server_args or "").strip()
    if server_args_env_name(framework) != "EXTRA_SGLANG_ARGS":
        return args
    if _SGLANG_ATTN_BACKEND_RE.search(args):
        return args
    from hyperloom.inference_optimizer.model_config_utils import _model_has_dual_chunk_attention

    if not _model_has_dual_chunk_attention(str(model_path or "")):
        return args
    backend = os.environ.get("HYPERLOOM_DUAL_CHUNK_BACKEND", "").strip() or _SGLANG_DUAL_CHUNK_BACKEND
    if backend != _SGLANG_DUAL_CHUNK_BACKEND:
        log.info("dual-chunk model: injecting --attention-backend %s from HYPERLOOM_DUAL_CHUNK_BACKEND.", backend)
    return merge_server_args(
        args,
        f"{_SGLANG_ATTN_BACKEND_FLAG} {backend}",
    )


# sglang MoE runner backend: Hyperloom pins none for the baseline or grid
# variants, the fmoe_ck tuner's validation bench aside (``phases/kernel_gemm_tuning.py``
# serves it with ``--moe-runner-backend aiter``). sglang's own
# ``--moe-runner-backend auto`` follows ``SGLANG_USE_AITER`` (aiter when the
# harness pre-shuffles MoE weights for it, triton otherwise) on current
# sglang/ROCm images, verified end-to-end on a real MoE checkpoint.
# ``moe_runner_requires_aiter`` below strips an *inherited*
# ``--moe-runner-backend`` that would crash an aiter-only quant scheme (grid
# variants).
#
# Matches space- or equals-separated form without false-matching a longer flag.
SGLANG_MOE_RUNNER_BACKEND_RE = re.compile(r"--moe-runner-backend(?:[=\s]|$)")

# Same flag with the value that follows it, so a removal takes the pair and not just the name.
# The value is optional so a bare, value-less flag (an operator typo, or a flag left dangling at
# end-of-string) is stripped too.
_SGLANG_MOE_RUNNER_BACKEND_PAIR_RE = re.compile(r"(?:^|\s)--moe-runner-backend(?:(?:[=\s]+)(?!--)\S+)?")


def remove_moe_runner_backend_arg(args: str) -> str:
    """Remove any existing SGLang MoE runner backend flag from an args string."""
    return " ".join(_SGLANG_MOE_RUNNER_BACKEND_PAIR_RE.sub(" ", str(args or "")).split())


# sglang MoE schemes whose ``create_moe_runner`` only builds a runner for the aiter backend (the others fall through
# to a bare ``pass``, so the first forward pass dies on a missing ``runner``).
_AITER_ONLY_ONLINE_QUANT_METHODS = frozenset({"quark_int4fp8_moe"})

_AITER_ONLY_UNLESS_SERIALIZED_QUANT_METHOD = "mxfp4"

_SGLANG_QUANTIZATION_RE = re.compile(r"--quantization[=\s]+(\S+)")


def _online_quant_requires_aiter_moe_runner(server_args: str, model_path: str) -> bool:
    """Whether ``--quantization`` selects an aiter-only MoE scheme."""
    match = _SGLANG_QUANTIZATION_RE.search(server_args or "")
    if not match:
        return False
    quantization = match.group(1).strip().strip("\"'").lower()
    if quantization in _AITER_ONLY_ONLINE_QUANT_METHODS:
        return True
    if quantization != _AITER_ONLY_UNLESS_SERIALIZED_QUANT_METHOD:
        return False
    from hyperloom.inference_optimizer.model_config_utils import _model_declared_quant_method

    # Mirrors sglang: is_checkpoint_mxfp4_serialized = "mxfp4" in quant_method.
    return "mxfp4" not in _model_declared_quant_method(model_path)


def moe_runner_requires_aiter(server_args: str | None, model_path: str | None) -> bool:
    """Whether this model + server args resolve to an aiter-only MoE scheme."""
    from hyperloom.inference_optimizer.model_config_utils import _model_moe_runner_requires_aiter

    path = str(model_path or "")
    return _model_moe_runner_requires_aiter(path) or _online_quant_requires_aiter_moe_runner(
        str(server_args or ""),
        path,
    )


def _flag_pair_at(tokens: list[str], i: int) -> tuple[list[str], int]:
    """Return the flag at ``tokens[i]`` followed by its values, and the index past them."""
    t = tokens[i]
    if "=" in t:
        flag, _, value = t.partition("=")
        return [flag, value] if value else [flag], i + 1
    i += 1
    pair = [t]
    if t in _MULTI_VALUE_FLAGS:
        while i < len(tokens) and not (tokens[i].startswith("--") or _argv.is_flag(tokens[i])):
            pair.append(tokens[i])
            i += 1
    elif i < len(tokens) and not (tokens[i].startswith("--") or _argv.is_flag(tokens[i])):
        pair.append(tokens[i])
        i += 1
    return pair, i


def dedupe_extra_server_args(args_str: str) -> str:
    """Collapse repeated ``--flag value`` pairs into a unique launch string."""
    if not args_str:
        return ""
    parsed = _argv.tokenize_server_args_preserving_json(args_str)
    if parsed is None:
        return args_str
    normalized, tokens = parsed
    pair_by_flag: dict[str, list[str]] = {}
    order: list[str] = []
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t.startswith("--") or _argv.is_flag(t):
            pair, i = _flag_pair_at(tokens, i)
            flag = pair[0]
            if flag not in pair_by_flag:
                order.append(flag)
            pair_by_flag[flag] = pair
        else:
            # Stray positional token; preserve as-is.
            key = f"__positional_{len(order)}__"
            order.append(key)
            pair_by_flag[key] = [t]
            i += 1
    out: list[str] = []
    for k in order:
        out.extend(pair_by_flag[k])
    rendered = " ".join(out)
    return rendered if rendered != normalized else normalized


def merge_cumulative_extra_server_args(
    base_args: str,
    candidate_args: str,
    full_args: str,
) -> str:
    """Build cumulative launch args for a KEEP without double-stacking."""
    base = str(base_args or "").strip()
    candidate = str(candidate_args or "").strip()
    full = str(full_args or "").strip()
    if full and full != candidate:
        merged = full
    elif candidate and base:
        if candidate == base or candidate.startswith(f"{base} ") or base in candidate.split():
            merged = candidate
        else:
            merged = f"{base} {candidate}".strip()
    else:
        merged = candidate or full or base
    return dedupe_extra_server_args(merged)


def _json_with_field_set(blob: str, field: str, value: str) -> str | None:
    """``blob`` with ``field`` set to ``value``, compact; ``None`` when it is not a JSON object."""
    try:
        config = json.loads(_argv.reserialize_json_blobs(blob))
    except json.JSONDecodeError:
        return None
    if not isinstance(config, dict):
        return None
    if config.get(field) == value:
        return blob
    config[field] = value
    return json.dumps(config, separators=(",", ":"))


def _with_dotted_config_merged(args: str, flag: str) -> str:
    """``args`` with vLLM's cudagraph mode forced off, keeping every other configured field.

    vLLM collects every dotted ``--compilation-config.<field>`` into one dict and appends that
    dict to argv LAST, so a dotted arg replaces a JSON-form ``--compilation-config`` outright --
    every field, in either order, with no warning. Appending is therefore only correct when
    there is no JSON form to lose; otherwise the field is merged into the existing object here.
    """
    option, off_value = flag.split()
    config_option, field = option.split(".", 1)
    tokens = _argv.split_args_preserving_json(args)
    if tokens is None:
        # Unsplittable args hold no object we could identify to merge into.
        return f"{args} {flag}".strip()
    if "--enforce-eager" in tokens:
        return args

    def _value_of(idx: int) -> tuple[str, int | None]:
        """The option's value and the index holding it (``None`` for the ``--flag=value`` form)."""
        token = tokens[idx]
        if "=" in token:
            return token.split("=", 1)[1], None
        return (tokens[idx + 1], idx + 1) if idx + 1 < len(tokens) else ("", None)

    dotted_mode_idx: int | None = None
    json_idx: int | None = None
    has_other_dotted = False
    for idx, token in enumerate(tokens):
        name = token.split("=", 1)[0]
        if name == option:
            dotted_mode_idx = idx
        elif name.startswith(f"{config_option}."):
            has_other_dotted = True
        elif name == config_option:
            json_idx = idx

    if dotted_mode_idx is not None:
        value, value_idx = _value_of(dotted_mode_idx)
        if value == off_value:
            return args
        if value_idx is None:
            tokens[dotted_mode_idx] = f"{option}={off_value}"
        else:
            tokens[value_idx] = off_value
        return " ".join(tokens)
    if json_idx is None or has_other_dotted:
        # Dotted fields merge with each other, and the operator's own dotted arg is already
        # costing them any JSON form, so appending loses nothing that was not lost already.
        return f"{args} {flag}".strip()

    value, value_idx = _value_of(json_idx)
    merged = _json_with_field_set(value, field, off_value)
    if merged is None:
        log.warning(
            "%s does not hold a JSON object, so capture is disabled by appending %s; "
            "vLLM resolves the pair by discarding the existing value",
            config_option,
            flag,
        )
        return f"{args} {flag}".strip()
    if merged == value:
        return args
    if value_idx is None:
        tokens[json_idx] = f"{config_option}={merged}"
    else:
        tokens[value_idx] = merged
    return " ".join(tokens)


def with_capture_disabled(args: str, flag: str) -> str:
    """``args`` with ``flag`` applied once (idempotent).

    A dotted option (``--config.field value``) is merged into any existing ``--config`` rather
    than appended, because the server resolves the pair by discarding that one; see
    :func:`_with_dotted_config_merged`. Each plain flag is appended unless already present, by
    whole token so ``--disable-decode-cuda-graph-extra`` is not mistaken for ``--disable-decode-cuda-graph``.
    """
    if "." in flag.split()[0]:
        return _with_dotted_config_merged(args or "", flag)
    present = (args or "").split()
    missing = [token for token in flag.split() if token not in present]
    if not missing:
        return args or ""
    return f"{args} {' '.join(missing)}".strip()
