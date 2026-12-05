# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Deterministic runtime findings read from a measured server log, and the last lines the log times its requests with."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Pattern

from hyperloom.common.failure_signature import CAPABILITY_DISABLED_PATTERNS
from hyperloom.common.launch_log_evidence import LAUNCH_RECORD_FRAMEWORKS, engine_adjusted_settings_from_log
from hyperloom.common.prompt_safety import flatten_for_prompt
from hyperloom.common.server_timing import read_timing_lines
from hyperloom.inference_optimizer.framework_registry import native_component
from hyperloom.orchestrator.kernel.gemm_shape_coverage import parse_aiter_shape_lookups

CORRECTNESS = "correctness"
PERF_PATH = "perf_path"

DETECTED = "detected"
NOT_DETECTED = "not_detected"
UNKNOWN = "unknown"

RUNTIME_FINDINGS_FILE = "runtime_findings.json"
#: Largest throughput drop a verified correctness fix may cost and still KEEP.
CORRECTNESS_FIX_MAX_DROP_PCT = 3.0
KEEP_REASON_CORRECTNESS_FIX = "correctness_fix"
#: Rules whose resolution may justify a correctness-fix KEEP; each names a concrete, checkable cause.
CORRECTNESS_FIX_RULES = frozenset(
    {
        "vllm.unknown_env",
        "feature_disabled",
        "capability_disabled",
        "comm.custom_ar_disabled",
        "comm.multimem_allgather_disabled",
    }
)
_EVIDENCE_MAX_CHARS = 300
_AITER_MISS_MARKER = "not found tuned config"
_TRACEBACK_MARKER = "Traceback (most recent call last):"
#: vLLM process, torch ``[rankN]:`` glog and vLLM logger prefixes; one trailing space only, so frames stay indented.
_LOG_PREFIX_RE = re.compile(
    r"^(\([^)]*pid=\d+\)\s?)?"
    r"(\[rank\d+\]:\s?)?"
    r"([IWEF]\d{4} \d\d:\d\d:\d\d\.\d+ \d+ \S+:\d+\] (\[[^\]]*\] )?)?"
    r"((DEBUG|INFO|WARNING|ERROR|CRITICAL) \d\d-\d\d \d\d:\d\d:\d\d \[[^\]]+\]\s?)?"
)
_EXCEPTION_LINE_RE = re.compile(r"^([A-Za-z_][\w.]*)(?::|$)")
_SHUTDOWN_EXCEPTIONS = frozenset({"SystemExit", "KeyboardInterrupt", "CancelledError"})


@dataclass(frozen=True)
class _LineRule:
    rule_id: str
    category: str
    patterns: tuple[Pattern[str], ...]
    subject: Callable[[re.Match[str]], str]
    frameworks: frozenset[str] | None = None
    #: Report only subjects the measurement declared in its server env.
    declared_only: bool = False


def _first_group_or_match(match: re.Match[str]) -> str:
    return (match.group(1) if match.re.groups else match.group(0)).strip()


def _named(subject: str) -> Callable[[re.Match[str]], str]:
    return lambda _match: subject


_GATED = r"(?:validated|supported|enabled|tested)"
#: Most specific first: a line names its gate before the generic "is disabled" that follows it, and the gate is the
#: subject a fix clears even when another path still logs the same feature as disabled. A bare "is disabled" is
#: ordinary status ("Request logging is disabled"), so it counts only for what the framework calls a fusion or an
#: optimization; SGLang prints no log level to tell the two apart.
_FEATURE_DISABLED_PATTERNS: tuple[Pattern[str], ...] = (
    re.compile(r"\bDisabling ([^.:;,(\n]{1,80})"),
    re.compile(rf" is (?:only {_GATED}|{_GATED} only) (?:for|on|with|when)\b"),
    re.compile(
        r" (?:(?<=\b[Ff]usion )|[Oo]ptimi[sz]ation )"
        r"(?:(?:is )?(?:unsupported|not supported) (?:for|on) (?:this|the current)|(?:is|has been) disabled)\b"
    ),
)
_FEATURE_NAME_MAX_CHARS = 80
#: The capitalised name, inside one sentence, that runs up to a matched phrase.
_FEATURE_NAME_RE = re.compile(rf"(?<!\w)[A-Z][\w()/+ -]{{0,{_FEATURE_NAME_MAX_CHARS - 1}}}$")


def _disabled_feature(match: re.Match[str]) -> str:
    """The feature a matched phrase is about; empty when no capitalised name runs up to the phrase."""
    if match.re.groups:
        return match.group(1).strip()
    name = _FEATURE_NAME_RE.search(match.string, max(0, match.start() - _FEATURE_NAME_MAX_CHARS), match.start())
    return name.group(0) if name is not None else ""


_LINE_RULES: tuple[_LineRule, ...] = (
    _LineRule(
        rule_id="vllm.unknown_env",
        category=CORRECTNESS,
        patterns=(re.compile(r"Unknown vLLM environment variable detected: (\S+)"),),
        subject=_first_group_or_match,
        frameworks=frozenset({"vllm"}),
        declared_only=True,
    ),
    _LineRule(
        rule_id="feature_disabled",
        category=PERF_PATH,
        patterns=_FEATURE_DISABLED_PATTERNS,
        subject=_disabled_feature,
    ),
    _LineRule(
        rule_id="capability_disabled",
        category=PERF_PATH,
        patterns=CAPABILITY_DISABLED_PATTERNS,
        subject=_first_group_or_match,
    ),
    _LineRule(
        rule_id="comm.custom_ar_disabled",
        category=PERF_PATH,
        patterns=(re.compile(r"All-reduce call path: NCCL \(custom AR disabled\)"),),
        subject=_named("custom_all_reduce"),
        frameworks=frozenset({"sglang"}),
    ),
    _LineRule(
        rule_id="comm.multimem_allgather_disabled",
        category=PERF_PATH,
        patterns=(re.compile(r"multimem all-gather disabled"),),
        subject=_named("multimem_all_gather"),
        frameworks=frozenset({"sglang"}),
    ),
)

_ENGINE_ADJUSTED = "engine_adjusted"
AITER_TUNED_MISS = "aiter.tuned_miss"
_RUNTIME_TRACEBACK = "runtime.traceback"

_CATEGORIES: dict[str, str] = {
    **{rule.rule_id: rule.category for rule in _LINE_RULES},
    _ENGINE_ADJUSTED: PERF_PATH,
    AITER_TUNED_MISS: PERF_PATH,
    _RUNTIME_TRACEBACK: CORRECTNESS,
}
#: Correctness-fix rules a patch clears by restoring a path the framework switched off, i.e. by bridging a gate.
RESTORED_PATH_RULES = frozenset(rule for rule in CORRECTNESS_FIX_RULES if _CATEGORIES[rule] == PERF_PATH)


def restores_disabled_path(finding_id: str) -> bool:
    """Whether the ``rule_id:subject`` names a path the framework switched off, which only a bridge restores."""
    return finding_id.partition(":")[0] in RESTORED_PATH_RULES


_RESTORED_PATH_LINE = re.compile(
    r"^- detected \[[^\]\n]*\] (?:" + "|".join(map(re.escape, sorted(RESTORED_PATH_RULES))) + r")[ :]", re.M
)


def lists_disabled_path(rendered: str) -> bool:
    """Whether ``render_runtime_findings`` output detects a switched-off path a bridge could restore."""
    return bool(_RESTORED_PATH_LINE.search(rendered))


def _line_rules(framework: str) -> list[_LineRule]:
    return [rule for rule in _LINE_RULES if rule.frameworks is None or framework in rule.frameworks]


def _applicable_rules(framework: str) -> list[str]:
    rules = [rule.rule_id for rule in _line_rules(framework)]
    if framework in LAUNCH_RECORD_FRAMEWORKS:
        rules.append(_ENGINE_ADJUSTED)
    return [*rules, AITER_TUNED_MISS, _RUNTIME_TRACEBACK]


def _evidence(line: str) -> str:
    return flatten_for_prompt(line.strip())[:_EVIDENCE_MAX_CHARS]


class _Hits:
    """Detections keyed by ``(rule_id, subject)``, first evidence kept."""

    def __init__(self) -> None:
        self._hits: dict[tuple[str, str], dict[str, Any]] = {}

    def add(self, rule_id: str, subject: str, line: str, count: int = 1) -> None:
        subject = flatten_for_prompt(subject.strip())
        key = (rule_id, subject)
        if key in self._hits:
            self._hits[key]["count"] += count
            return
        self._hits[key] = {
            "rule_id": rule_id,
            "category": _CATEGORIES[rule_id],
            "status": DETECTED,
            "subject": subject,
            "count": count,
            "evidence": _evidence(line),
            "reason": "",
        }

    def findings(self, rules: list[str]) -> list[dict[str, Any]]:
        detected = {rule_id for rule_id, _ in self._hits}
        out = [self._hits[key] for key in sorted(self._hits)]
        out.extend(_status_finding(rule_id, NOT_DETECTED, "") for rule_id in rules if rule_id not in detected)
        return out


def _status_finding(rule_id: str, status: str, reason: str) -> dict[str, Any]:
    return {
        "rule_id": rule_id,
        "category": _CATEGORIES[rule_id],
        "status": status,
        "subject": "",
        "count": 0,
        "evidence": "",
        "reason": reason,
    }


def _apply_line_rules(line: str, line_rules: list[_LineRule], declared_env: Collection[str], hits: _Hits) -> None:
    """Record the first subject every line rule names on ``line``."""
    for rule in line_rules:
        subject = _first_subject(rule, line)
        if subject and (not rule.declared_only or subject in declared_env):
            hits.add(rule.rule_id, subject, line)


def _first_subject(rule: _LineRule, line: str) -> str:
    for pattern in rule.patterns:
        for match in pattern.finditer(line):
            subject = rule.subject(match)
            if subject:
                return subject
    return ""


def _track_traceback(line: str, traceback_line: str, hits: _Hits) -> str:
    """Feed ``line`` to the open traceback, recording its exception line; return the traceback still open."""
    if _TRACEBACK_MARKER in line:
        return line
    if not traceback_line:
        return traceback_line
    body = _LOG_PREFIX_RE.sub("", line.rstrip("\n"), count=1)
    if not body or body[0].isspace():
        return traceback_line
    exception = _EXCEPTION_LINE_RE.match(body)
    name = exception.group(1) if exception is not None else ""
    if name.rsplit(".", 1)[-1] not in _SHUTDOWN_EXCEPTIONS:
        hits.add(_RUNTIME_TRACEBACK, name, body)
    return ""


def _scan_lines(path: str, framework: str, declared_env: Collection[str], hits: _Hits) -> None:
    line_rules = _line_rules(framework)
    missed_shapes: set[tuple[int, int, int]] = set()
    first_miss_line = ""
    traceback_line = ""
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            _apply_line_rules(line, line_rules, declared_env, hits)
            if _AITER_MISS_MARKER in line:
                shapes, _ = parse_aiter_shape_lookups(line)
                if shapes and not first_miss_line:
                    first_miss_line = line
                missed_shapes |= shapes
            traceback_line = _track_traceback(line, traceback_line, hits)
    if traceback_line:
        hits.add(_RUNTIME_TRACEBACK, "", traceback_line)
    if missed_shapes:
        hits.add(AITER_TUNED_MISS, "aiter_tuned_config", first_miss_line, count=len(missed_shapes))


def scan_server_log(path: str | None, framework: str, *, declared_env: Collection[str] = ()) -> dict[str, Any]:
    """Scan one measured server log; every applicable rule gets one status, and ``timing_lines``, in the report only
    when there are any, are the last lines the server of a framework built from its checkout timed its requests with.

    ``declared_env`` names the server env the measurement requested; only those can be unknown env findings.
    """
    framework = str(framework or "").strip().lower()
    rules = _applicable_rules(framework)
    report: dict[str, Any] = {
        "schema_version": 1,
        "framework": framework,
        "log_path": path or "",
    }
    if not path:
        report["findings"] = [_status_finding(rule_id, UNKNOWN, "no_server_log") for rule_id in rules]
        return report
    hits = _Hits()
    try:
        _scan_lines(path, framework, declared_env, hits)
        timing_lines = read_timing_lines(Path(path), native_component(framework))
    except OSError as exc:
        reason = f"unreadable: {type(exc).__name__}"
        report["findings"] = [_status_finding(rule_id, UNKNOWN, reason) for rule_id in rules]
        return report
    if timing_lines:
        report["timing_lines"] = list(timing_lines)
    for name, change in engine_adjusted_settings_from_log(path, framework).items():
        hits.add(_ENGINE_ADJUSTED, name, f"{name}: {change['requested']} -> {change['resolved']}")
    report["findings"] = hits.findings(rules)
    return report


def persist_runtime_findings(report: dict[str, Any], *, slot: Path) -> None:
    """Write ``runtime_findings.json`` into the measurement slot."""
    slot.mkdir(parents=True, exist_ok=True)
    path = slot / RUNTIME_FINDINGS_FILE
    path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")


def _findings_path(measurement: Mapping[str, Any]) -> Path | None:
    evidence_path = str(measurement.get("launch_evidence_path") or "")
    return Path(evidence_path).parent / RUNTIME_FINDINGS_FILE if evidence_path else None


def load_runtime_findings(measurement: Mapping[str, Any]) -> dict[str, Any] | None:
    """Load the findings stored beside a measurement's launch evidence; ``None`` when absent."""
    path = _findings_path(measurement)
    if path is None or not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def finding_id(finding: Mapping[str, Any]) -> str:
    """The ``rule_id:subject`` a patch names in ``resolves_finding``."""
    return f"{finding['rule_id']}:{finding['subject']}" if finding["subject"] else str(finding["rule_id"])


def fix_finding_id_refusal(finding_id: str) -> str:
    """Why ``finding_id`` cannot name a correctness fix at all; empty when its form and rule can."""
    rule_id, separator, _ = finding_id.partition(":")
    if not separator:
        return f"resolves_finding {finding_id!r} is not rule_id:subject"
    if rule_id not in CORRECTNESS_FIX_RULES:
        return f"{rule_id} cannot justify a correctness fix"
    return ""


def correctness_fix_refusal(before: dict[str, Any] | None, after: dict[str, Any] | None, finding_id: str) -> str:
    """Why ``finding_id`` is not a listed finding the candidate resolved; empty when it is."""
    malformed = fix_finding_id_refusal(finding_id)
    if malformed:
        return malformed
    rule_id, _, subject = finding_id.partition(":")
    if before is None:
        return "no runtime findings for the current best"
    if not any((f["rule_id"], f["subject"], f["status"]) == (rule_id, subject, DETECTED) for f in before["findings"]):
        return f"{finding_id} is not detected on the current best"
    if after is None:
        return "no runtime findings for the candidate run"
    observed = [f for f in after["findings"] if f["rule_id"] == rule_id]
    if not observed or any(f["status"] == UNKNOWN for f in observed):
        return f"{rule_id} was not observable on the candidate run"
    if any(f["subject"] == subject and f["status"] == DETECTED for f in observed):
        return f"{finding_id} is still detected on the candidate run"
    return ""


def render_runtime_findings(measurement: Mapping[str, Any]) -> str:
    """Render the findings stored beside a measurement's launch evidence."""
    path = _findings_path(measurement)
    if path is None:
        return "(no measurement slot recorded for the current best)"
    report = load_runtime_findings(measurement)
    if report is None:
        return f"(no runtime findings written at {path})"
    findings = report["findings"]
    lines = [f"runtime findings for {report['log_path'] or '(no server log)'} [{report['framework']}]"]
    lines.extend(
        f"- detected [{f['category']}] {finding_id(f)} x{f['count']}: {f['evidence']}"
        for f in findings
        if f["status"] == DETECTED
    )
    clear = [f["rule_id"] for f in findings if f["status"] == NOT_DETECTED]
    if clear:
        lines.append(f"- not_detected: {', '.join(clear)}")
    lines.extend(f"- unknown: {f['rule_id']} ({f['reason']})" for f in findings if f["status"] == UNKNOWN)
    if timing_lines := report.get("timing_lines"):
        lines.append("- timing lines, the last of each kind the log holds, oldest first:")
        lines.extend(f"    {line}" for line in timing_lines)
    return "\n".join(lines)
