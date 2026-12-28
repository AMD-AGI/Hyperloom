"""Assessment dataclass + ``judge_attempt``: check what one attempt left against what the agent says it did.

The agent reports how an attempt ended (``blocked.md``, or an eval result or the reason eval did not run). Nothing it
writes about its own model is taken on trust: the manifest's model directory, the validator's report and the eval gap
are read and checked here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .eval import decide as decide_eval
from .outcomes import SUCCESS_TAGS, OutcomeId
from .result_collector import CollectedArtifacts


@dataclass(frozen=True)
class Assessment:
    """Public summary of a (possibly multi-attempt) quantize call."""

    final: OutcomeId | None
    attempts: tuple[OutcomeId | None, ...]
    recovered: bool
    eval_gap: float | None
    notes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict:
        """Serialize the assessment to a JSON-friendly dictionary."""
        return {
            "final": self.final.value if self.final is not None else None,
            "attempts": [a.value if a is not None else None for a in self.attempts],
            "recovered": self.recovered,
            "eval_gap": self.eval_gap,
            "notes": list(self.notes),
        }


#: Gaps within the threshold but no smaller than this are named (``eval_gap_accepted``); smaller ones are a clean
#: success.
_GAP_NARRATIVE_EPSILON = 1e-4
#: How a reason eval did not run names an out-of-memory eval, and a quantized model the serving engine would not load.
_OOM_PATTERNS = ("out of memory", "cuda out of memory", "oom", "torch.outofmemoryerror")
_QUANTIZED_LOAD_PATTERNS = ("vllm", "sglang", "engine.start", "engine startup")
#: What an error of the agent's session itself (the model API or the connection to it) says, whatever the agent did.
_SESSION_FAILURE_PATTERNS = (
    "rate limit",
    "rate_limit",
    "ratelimit",
    "authentication",
    "auth_error",
    "unauthorized",
    "api key",
    "context length",
    "context_length",
    "context window",
    "connectionerror",
    "timeouterror",
    "anyio.endofstream",
    "anthropic.",
    "claude_agent_sdk",
)


def _why_eval_did_not_run(reason: str) -> OutcomeId:
    """What the reason eval did not run says: out of memory, a quantized model the engine would not load (which fails
    the run, whatever the agent called it), or an environment eval could not run in."""
    lowered = reason.lower()
    if any(pattern in lowered for pattern in _OOM_PATTERNS):
        return OutcomeId.eval_oom
    if any(pattern in lowered for pattern in _QUANTIZED_LOAD_PATTERNS):
        return OutcomeId.quantized_load_failed
    return OutcomeId.eval_env_unavailable


def _model_outcome(art: CollectedArtifacts) -> OutcomeId | None:
    """What the model directory the manifest names lacks; ``None`` when it holds weights, config.json and a
    tokenizer."""
    if not art.has_weights:
        return OutcomeId.must_have_weights_missing
    if not art.has_config_json:
        return OutcomeId.must_have_config_missing_or_invalid
    if not art.has_tokenizer:
        return OutcomeId.must_have_tokenizer_missing
    return None


def _validation_outcome(art: CollectedArtifacts) -> OutcomeId | None:
    """What the validator's report says of the model; ``None`` when every check passed. A failed step outranks a
    skipped one, in the order MD5, config.json, tensor names, auxiliary files."""
    if not art.validation_report_present:
        return OutcomeId.validation_report_absent
    steps = art.validation_steps
    for status, outcome in (
        (steps.md5, OutcomeId.must_validate_md5_mismatch),
        (steps.config, OutcomeId.must_validate_config_mismatch),
        (steps.fuzzy, OutcomeId.fuzzy_check_failed),
        (steps.auxiliary, OutcomeId.should_have_aux_missing),
    ):
        if status == "FAIL":
            return outcome
    if "skipped" in (steps.md5, steps.config):
        return OutcomeId.must_validate_skipped
    return None


def _eval_outcome(art: CollectedArtifacts, *, acceptable_eval_gap: float | None) -> OutcomeId | None:
    """What the eval says of the model; ``None`` when its gap is within the threshold and too small to name."""
    if art.eval_skipped_reason is not None:
        return _why_eval_did_not_run(art.eval_skipped_reason)
    decision = decide_eval(art.eval_report_data, workspace=art.workspace, acceptable_eval_gap=acceptable_eval_gap)
    if decision.status == "missing":
        return OutcomeId.eval_env_unavailable
    if decision.status == "exceeded":
        return OutcomeId.eval_gap_exceeded
    if decision.relative_gap and decision.relative_gap > _GAP_NARRATIVE_EPSILON:
        return OutcomeId.eval_gap_accepted
    return None


def judge_attempt(
    art: CollectedArtifacts, *, sdk_error: str = "", acceptable_eval_gap: float | None = None
) -> OutcomeId | None:
    """Judge one attempt on the files it left; ``None`` is a clean success.

    A session that failed on the model API or its connection fails the attempt whatever the agent wrote. An attempt
    that wrote no end of its own is unfinished whatever the run directory holds: the model and reports there may all
    be an earlier attempt's. A session that raised otherwise after the agent wrote its end is judged by what the error
    says, as an eval that did not run.
    """
    if any(pattern in sdk_error.lower() for pattern in _SESSION_FAILURE_PATTERNS):
        return OutcomeId.sdk_runtime_error
    if art.blocked_reason is not None:
        return OutcomeId.blocked
    if not art.ended:
        return OutcomeId.unclassified_failure
    if art.quantized_model_dir is None:
        return OutcomeId.manifest_artifact_invalid_or_missing
    if sdk_error:
        return _why_eval_did_not_run(sdk_error)
    return (
        _model_outcome(art) or _validation_outcome(art) or _eval_outcome(art, acceptable_eval_gap=acceptable_eval_gap)
    )


def build_assessment(
    attempts: list[OutcomeId | None],
    *,
    artifacts: CollectedArtifacts,
    notes: tuple[str, ...] = (),
) -> Assessment:
    """Assemble an ``Assessment`` from a chronological attempts list."""

    if not attempts:
        raise ValueError("attempts must be non-empty")

    final = attempts[-1]
    recovered = len(attempts) > 1 and final in SUCCESS_TAGS

    eval_gap: float | None = None
    if isinstance(artifacts.eval_report_data, dict):
        raw = artifacts.eval_report_data.get("relative_gap")
        try:
            eval_gap = float(raw) if raw is not None else None
        except (TypeError, ValueError):
            eval_gap = None

    return Assessment(
        final=final,
        attempts=tuple(attempts),
        recovered=recovered,
        eval_gap=eval_gap,
        notes=tuple(notes),
    )


__all__ = [
    "Assessment",
    "build_assessment",
    "judge_attempt",
]
