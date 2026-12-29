"""Workspace artifact scan — converts files on disk into a typed snapshot."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import yaml

from hyperloom_common.env import env_bool
from hyperloom_common.jsonio import read_json


STRICT_VALIDATION_ENV = "HYPERLOOM_QUANT_STRICT_VALIDATION"

# MUST-have file globs for the quantized model directory.
_WEIGHT_GLOBS = ("*.safetensors", "*.bin")
_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "vocab.json",
)

_BLOCKED = "blocked.md"
_EVAL_REPORT = "eval_report.json"
_EVAL_SKIPPED = "eval_skipped.txt"
#: The per-attempt markers ``collect_artifacts`` reads: how the attempt ended. Every attempt of one run shares the run
#: directory, so the retry loop archives these before each attempt.
ATTEMPT_MARKER_FILES = (_BLOCKED, _EVAL_REPORT, _EVAL_SKIPPED)


@dataclass(frozen=True)
class ValidationSteps:
    """Per-step status parsed from ``validation_report.md``."""

    auxiliary: str | None = None
    md5: str | None = None
    config: str | None = None
    fuzzy: str | None = None


@dataclass(frozen=True)
class CollectedArtifacts:
    """What one run directory holds: the model the manifest names, the validator's report and how the attempt
    ended."""

    workspace: Path

    # The model directory run_manifest.yaml names, when it resolves inside the workspace.
    quantized_model_dir: Path | None
    has_config_json: bool
    has_weights: bool
    has_tokenizer: bool  # any tokenizer file present

    # Validator
    validation_report_present: bool
    validation_steps: ValidationSteps

    # Eval
    eval_report_present: bool
    eval_report_data: dict | None  # parsed eval_report.json (or None)
    eval_skipped_reason: str | None  # contents of eval_skipped.txt if present

    blocked_reason: str | None  # contents of blocked.md

    @property
    def ended(self) -> bool:
        """Whether the attempt wrote an end: blocked, an eval report, or why eval was skipped.

        The owed-end check and the judge both read this, so a session is continued exactly when its attempt would
        otherwise be judged unfinished.
        """
        return self.blocked_reason is not None or self.eval_report_present or self.eval_skipped_reason is not None


# parsing helpers

# Matches a step line; the validator emits one of ok / FAIL / skipped.
_STEP_LINE_RE = re.compile(
    r"^\*\*Step\s+(?P<num>[1-4])\b[^*]*\*\*\s*:\s*(?P<status>ok|FAIL|skipped)\b",
    re.MULTILINE | re.IGNORECASE,
)


def _parse_validation_report(text: str) -> ValidationSteps:
    """Parse the validator's Markdown report into per-step statuses."""
    by_num: dict[str, str] = {}
    for m in _STEP_LINE_RE.finditer(text):
        # Normalize to lower-case for downstream compares.
        status = m.group("status").lower()
        if status == "fail":
            status = "FAIL"  # keep FAIL upper-case to match the spec text
        by_num[m.group("num")] = status
    return ValidationSteps(
        auxiliary=by_num.get("1"),
        md5=by_num.get("2"),
        config=by_num.get("3"),
        fuzzy=by_num.get("4"),
    )


def _read_text(path: Path) -> str | None:
    """Read a UTF-8 text file, returning ``None`` if it cannot be read."""
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return None


def _resolve_quantized_dir(workspace: Path) -> Path | None:
    """``outputs.quantized_model_dir`` of ``run_manifest.yaml``, resolved; ``None`` when the manifest is absent or
    unreadable, names none, or names one outside the workspace."""

    manifest = workspace / "run_manifest.yaml"
    try:
        data = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return None
    outputs = data.get("outputs") if isinstance(data, dict) else None
    raw_path = outputs.get("quantized_model_dir") if isinstance(outputs, dict) else None
    if not raw_path:
        return None
    try:
        ws = workspace.resolve()
        path = Path(str(raw_path))
        path = path.resolve() if path.is_absolute() else (ws / path).resolve()
    except (OSError, RuntimeError):
        return None
    return path if path.is_relative_to(ws) else None


def _has_any(directory: Path, names: Iterable[str]) -> bool:
    """Return whether any of the named files exists in ``directory``."""
    for name in names:
        if (directory / name).is_file():
            return True
    return False


def _has_glob(directory: Path, patterns: Iterable[str]) -> bool:
    """Return whether any glob pattern matches a regular file in ``directory``."""
    for pat in patterns:
        for match in directory.glob(pat):
            if match.is_file():
                return True
    return False


def strict_validation_enabled() -> bool:
    """Whether a skipped MD5 or config.json check fails the run (:data:`STRICT_VALIDATION_ENV`, on by default)."""
    return env_bool(STRICT_VALIDATION_ENV, True)


# public entry


def collect_artifacts(workspace: Path) -> CollectedArtifacts:
    """Scan a run workspace and summarize the on-disk artifacts."""
    workspace = Path(workspace)

    qdir = _resolve_quantized_dir(workspace)
    there = qdir is not None and qdir.is_dir()

    validation_text = _read_text(workspace / "validation_report.md")

    return CollectedArtifacts(
        workspace=workspace,
        quantized_model_dir=qdir,
        has_config_json=there and (qdir / "config.json").is_file(),
        has_weights=there and _has_glob(qdir, _WEIGHT_GLOBS),
        has_tokenizer=there and _has_any(qdir, _TOKENIZER_FILES),
        validation_report_present=validation_text is not None,
        validation_steps=_parse_validation_report(validation_text) if validation_text else ValidationSteps(),
        eval_report_present=(workspace / _EVAL_REPORT).is_file(),
        eval_report_data=read_json(workspace / _EVAL_REPORT, default=None),
        eval_skipped_reason=_read_text(workspace / _EVAL_SKIPPED),
        blocked_reason=_read_text(workspace / _BLOCKED),
    )


__all__ = [
    "ATTEMPT_MARKER_FILES",
    "CollectedArtifacts",
    "ValidationSteps",
    "STRICT_VALIDATION_ENV",
    "collect_artifacts",
    "strict_validation_enabled",
]
