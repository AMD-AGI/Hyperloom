# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Research-hint artifacts collected by the research scout (advisory, source-backed priors)."""

from __future__ import annotations

import json
import logging
import re
import time
from datetime import timedelta
from pathlib import Path
from typing import Any

from hyperloom_common import io as _common_io
from hyperloom_common.coerce import to_unix
from hyperloom_common.timeutil import now_iso
from hyperloom.inference_optimizer.session import session_paths

log = logging.getLogger("hyperloom.research_hints")

#: A hint older than this no longer describes the session's current
#: environment (GPU occupancy, neighbour tenancy, install state can all
#: change mid-session) and is dropped rather than kept advisory forever.
HINT_STALE_AFTER = timedelta(hours=6)


def _coerce_hint(raw: Any) -> dict[str, Any] | None:
    """Normalize one incoming hint; return ``None`` when it has no source."""
    if not isinstance(raw, dict):
        return None
    source = str(raw.get("source") or "").strip()
    if not source:
        return None
    what = str(raw.get("what") or "").strip()
    if not what:
        return None
    tags = raw.get("domain_tags") or []
    if isinstance(tags, str):
        tags = [tags]
    domain_tags = [str(t).strip() for t in tags if str(t).strip()]
    return {
        "what": what,
        "expected_impact": str(raw.get("expected_impact") or "").strip(),
        "accuracy_risk": str(raw.get("accuracy_risk") or "").strip(),
        "source": source,
        "domain_tags": domain_tags,
        "status": str(raw.get("status") or "proposed").strip() or "proposed",
        "observed_at": str(raw.get("observed_at") or "").strip() or now_iso(z_suffix=True),
    }


def _is_stale(hint: dict[str, Any]) -> bool:
    """True when a hint was observed longer ago than :data:`HINT_STALE_AFTER`."""
    observed = to_unix(hint.get("observed_at"))
    return observed is not None and time.time() - observed > HINT_STALE_AFTER.total_seconds()


def _hint_key(hint: dict[str, Any]) -> str:
    """Dedup key for append-merge: claim + source (case-insensitive)."""
    return f"{hint['what'].lower()}::{hint['source'].lower()}"


def _recorded_hints(session_dir: Path) -> list[dict[str, Any]]:
    """Every hint on disk, fresh or not (empty on miss/parse error)."""
    path = session_paths.research_hints_json(session_dir)
    try:
        if not path.exists():
            return []
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        log.warning("research_hints: failed to read %s", path)
        return []
    items = data.get("hints") if isinstance(data, dict) else data
    if not isinstance(items, list):
        return []
    return [hint for hint in (_coerce_hint(item) for item in items) if hint is not None]


def load_hints(session_dir: Path) -> list[dict[str, Any]]:
    """Return the hints still fresh enough to advise on, dropping stale ones.

    The stale ones stay on disk as the record of what was once observed; they
    are withheld from readers because a prior's environment can be re-measured
    out from under it mid-session.
    """
    return [hint for hint in _recorded_hints(session_dir) if not _is_stale(hint)]


def _render_md(hints: list[dict[str, Any]]) -> str:
    """Render research hints as a Markdown document."""
    lines = ["# Research Hints", ""]
    if not hints:
        lines += [
            "_No proven priors collected yet (scout produced an empty set " + "or all sources are unreachable)._",
            "",
        ]
        return "\n".join(lines)
    for idx, h in enumerate(hints, start=1):
        tags = ", ".join(h["domain_tags"]) if h["domain_tags"] else "-"
        lines += [
            f"## {idx}. {h['what']}",
            f"- expected_impact: {h['expected_impact'] or '-'}",
            f"- accuracy_risk: {h['accuracy_risk'] or '-'}",
            f"- domain_tags: {tags}",
            f"- status: {h['status']}",
            f"- observed_at: {h['observed_at']}",
            f"- source: {h['source']}",
            "",
        ]
    return "\n".join(lines)


def write_hints_skeleton(session_dir: Path) -> None:
    """Ensure both hint artifacts exist before the scout returns (PRELUDE invariant; preserves prior hints)."""
    md_path = session_paths.research_hints_md(session_dir)
    if md_path.exists():
        return
    _persist(session_dir, _recorded_hints(session_dir))


def _persist(session_dir: Path, hints: list[dict[str, Any]]) -> None:
    """Persist hints to the session's JSON and Markdown artifacts."""
    sd = Path(session_dir)
    sd.mkdir(parents=True, exist_ok=True)
    try:
        _common_io.atomic_write_text(
            session_paths.research_hints_json(sd),
            json.dumps({"hints": hints}, indent=2) + "\n",
        )
        _common_io.atomic_write_text(session_paths.research_hints_md(sd), _render_md(hints))
    except OSError as exc:
        log.warning("research_hints: persist failed (%s): %s", sd, exc)


def append_hints(
    session_dir: Path,
    incoming: list[Any],
) -> tuple[int, int]:
    """Append-merge ``incoming`` scout hints; returns ``(added, dropped)`` (dropped = missing-source rejects; duplicates not re-added)."""
    # Against the whole record, not just the fresh view: deduping against the
    # latter re-adds a hint as new the moment it goes stale.
    existing = _recorded_hints(session_dir)
    seen = {_hint_key(h) for h in existing}
    added = 0
    dropped = 0
    for raw in incoming or []:
        coerced = _coerce_hint(raw)
        if coerced is None:
            dropped += 1
            continue
        key = _hint_key(coerced)
        if key in seen:
            continue
        seen.add(key)
        existing.append(coerced)
        added += 1
    _persist(session_dir, existing)
    return added, dropped


_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "use",
        "using",
        "enable",
        "enabled",
        "via",
        "this",
        "that",
        "from",
        "into",
        "per",
        "set",
        "than",
        "more",
        "less",
        "when",
        "then",
        "case",
        "mode",
        "flag",
        "flags",
        "value",
    }
)


def _tokens(text: str) -> set[str]:
    """Tokenize text into a set of lowercase content words."""
    out: set[str] = set()
    for raw in re.split(r"[^a-z0-9]+", str(text).lower()):
        tok = raw.strip()
        if len(tok) >= 3 and tok not in _STOPWORDS:
            out.add(tok)
    return out


def match_variants_to_priors(
    variants: list[dict[str, Any]],
    hints: list[dict[str, Any]],
) -> dict[str, list[str]]:
    """Map each variant matching a proven prior to its matched hints, most shared content words first (advisory; informs ordering only)."""
    out: dict[str, list[str]] = {}
    hint_tokens: list[tuple[str, set[str]]] = []
    for h in hints:
        if not isinstance(h, dict):
            continue
        what = str(h.get("what") or "").strip()
        toks = _tokens(what)
        for tag in h.get("domain_tags") or []:
            toks |= _tokens(tag)
        hint_tokens.append((what, toks))
    for variant in variants:
        if not isinstance(variant, dict):
            continue
        name = str(variant.get("name") or "").strip()
        if not name:
            continue
        text = " ".join(
            str(variant.get(k) or "")
            for k in ("name", "extra_server_args", "candidate_extra_server_args", "description")
        )
        text += " " + " ".join(str(t) for t in (variant.get("domain_tags") or []))
        vtoks = _tokens(text)
        overlaps = [(len(vtoks & toks), what) for what, toks in hint_tokens]
        matched_hints = [what for shared, what in sorted(overlaps, key=lambda pair: -pair[0]) if shared]
        if matched_hints:
            out[name] = matched_hints
    return out


_PRIORS_MAX_HINTS_PER_ROW = 3


def priors_match_summary(
    variants: list[dict[str, Any]],
    hints: list[dict[str, Any]],
) -> str:
    """Render an advisory block flagging variants that match priors (empty when none; advisory ordering only).

    A single shared word is a match, so a row would otherwise list most live hints.
    """
    matches = match_variants_to_priors(variants, hints)
    if not matches:
        return ""
    lines = [
        "Recently proposed variants that align with proven priors. Treat as a reason to TRY THESE EARLIER — "
        + "advisory ordering only, NOT a score, NOT a gate.",
    ]
    for name in sorted(matches):
        matched = matches[name]
        tags: list[str] = []
        for what in matched[:_PRIORS_MAX_HINTS_PER_ROW]:
            short = what if len(what) <= 60 else what[:57] + "..."
            tags.append(f"hint:{short}")
        if len(matched) > _PRIORS_MAX_HINTS_PER_ROW:
            tags.append(f"+{len(matched) - _PRIORS_MAX_HINTS_PER_ROW} more")
        lines.append(f"- {name}: " + "; ".join(tags))
    return "\n".join(lines)


def summarise_for_prompt(session_dir: Path) -> str:
    """Compact advisory block of proven priors for the orchestration prompt (empty when none; advisory only)."""
    hints = load_hints(session_dir)
    if not hints:
        return ""
    lines = [
        "Proven priors collected by the research scout. Treat as advisory "
        + "hints to try earlier — each carries a source.",
    ]
    for h in hints:
        impact = h["expected_impact"] or "?"
        risk = h["accuracy_risk"] or "?"
        lines.append(f"- {h['what']} (impact={impact}, accuracy_risk={risk}, source={h['source']})")
    return "\n".join(lines)


__all__ = [
    "append_hints",
    "load_hints",
    "match_variants_to_priors",
    "priors_match_summary",
    "summarise_for_prompt",
    "write_hints_skeleton",
]
