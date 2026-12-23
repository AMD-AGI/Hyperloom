# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The KB collector: a campaign's decisions as ``arbor-v1`` Experiences in Hyperloom's Experience KB.

``python3 -m arbor.collect kb --session <dir>`` exports the session (``export.py``, standard library only) to
``<out>/arbor-kb-export.json`` and the files its records link, then collects that document through this package's
own mapping, ``mappings/arbor-v1.yaml``, with ``hyperloom_kb.collect``, from the copy of Hyperloom-KB Arbor carries
(``install.py``). The KB is the one ``HYPERLOOM_KB_URL`` and ``HYPERLOOM_KB_TOKEN`` name; without them the export is
written and nothing is published. ``--dry-run`` projects and validates every record without any KB.

Nothing here raises into a campaign: a callback on ``end`` runs it in its own process, and every failure is a line
in the report and a non-zero exit.
"""

from __future__ import annotations

import json
import logging
import os
import traceback
from pathlib import Path
from typing import Any

from arbor.collect.kb import install
from arbor.collect.kb.export import NO_SOURCES, Sources, export
from arbor.collect.kb.layout import as_dict

log = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
MAPPING = HERE / "mappings" / "arbor-v1.yaml"
DECLARATION = HERE / "declarations" / "arbor-v1.yaml"
DOCUMENT = "arbor-kb-export.json"
RECEIPT = "collect-receipt.json"
SUMMARY = "summary.json"


def run(
    session: Path, out: Path, sources: Sources = NO_SOURCES, dry_run: bool = False, stated: dict | None = None
) -> dict[str, Any]:
    """Export ``session`` under ``out`` and collect it; a summary of both, never an exception from collection.
    ``sources``: where the export looks beyond the session's own folder (export.Sources). ``stated``: ``bench`` /
    ``gpu`` the uploader gives for the records whose sources hold none (export.export)."""

    from arbor.collect.kb.records import stated_values

    stated = stated_values(stated)
    document = export(session, out, sources, stated=stated)
    path = Path(out) / DOCUMENT
    path.write_text(json.dumps(document, indent=1, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    summary: dict[str, Any] = {
        "document": str(path),
        "units": len(document["units"]),
        "session": document["session"],
        "checks": document.get("checks"),
    }
    summary["warnings"] = warnings(document.get("checks") or {})
    summary.update(_identity_said(session, document, stated))
    if document["session"].get("read_error"):
        summary["collect"] = {"status": "skipped", "why": document["session"]["read_error"]}
        return _kept(summary, Path(out))
    summary["collect"] = _collect(path, Path(out) / RECEIPT, dry_run)
    return _kept(summary, Path(out))


def _kept(summary: dict[str, Any], out: Path) -> dict[str, Any]:
    """``summary``, also written to ``<out>/summary.json``: a lifecycle callback's output goes nowhere, so this file
    is where a collection that spooled, failed or left files out says so."""

    (out / SUMMARY).write_text(
        json.dumps(summary, indent=1, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def _identity_said(session: Path, document: dict, stated: dict) -> dict[str, Any]:
    """What the uploader must see about the identity: the values stated and how many records took them (a KB record
    is never replaced: a typo stays), and, for records with no bench, the bench script's name as a hint."""

    units = document.get("units") or []
    said: dict[str, Any] = {}
    if stated:
        said["stated"] = {
            name: {
                "value": value,
                "records": sum(
                    name
                    in str(as_dict(as_dict(u.get("provenance")).get("extra")).get("identity_stated") or "").split(",")
                    for u in units
                ),
            }
            for name, value in stated.items()
        }
    if any(not as_dict(u.get("identity")).get("bench") for u in units):
        from arbor.collect.kb.records import bench_script_hint
        from arbor.collect.kb.session import load

        s = load(Path(session), [])
        hint = bench_script_hint(s) if not isinstance(s, str) else None
        said["bench_missing"] = "records with no bench are not collected; state it with --bench" + (
            f" (the bench script's name suggests `{hint}`: a hint, not a source)" if hint else ""
        )
    return said


def warnings(checks: dict) -> list[str]:
    """What a person must look at: a bar replay that disagrees with Arbor, and files left out for credentials."""

    found = []
    best = checks.get("final_best_metric") or {}
    if best.get("agree") is False:
        found.append(
            f"the replayed bar {best.get('replayed')} disagrees with session.json best_metric "
            f"{best.get('session')}: every record's best_before may be wrong; fix the replay before "
            "trusting them"
        )
    for path, hits in (checks.get("credential_omissions") or {}).items():
        found.append(f"{path} left out, never published: credential-shaped values ({'; '.join(hits[:3])})")
    return found


def _hidden(text: str) -> str:
    """``text`` without the knowledge base's token, and without anything else shaped like a credential. The client
    is given the token, and an error of its can quote the header it could not send."""
    from arbor import checkpoints

    token = (os.environ.get("HYPERLOOM_KB_TOKEN") or "").strip()
    if token:
        text = text.replace(token, checkpoints.REDACTED)
    return checkpoints.redact(text)


def _collect(document: Path, receipt: Path, dry_run: bool) -> dict[str, Any]:
    install.add_to_path()
    try:
        from hyperloom_kb.collect import collect
    except ImportError as exc:
        return {"status": "not_collected", "why": f"hyperloom_kb did not import ({exc}); the export is written"}
    if not dry_run and not os.environ.get("HYPERLOOM_KB_URL"):
        return {"status": "not_collected", "why": "HYPERLOOM_KB_URL is not set; the export is written"}
    try:
        report = collect(MAPPING, document, dry_run=dry_run, receipt=receipt).to_dict()
    except Exception as exc:  # noqa: BLE001 - a collection failure is reported, never raised into a campaign
        # Not exc_info: the error's words can hold the token, so the record and the report go through the hiding.
        log.debug("the collection failed:\n%s", _hidden(traceback.format_exc()))
        return {"status": "error", "why": _hidden(f"{type(exc).__name__}: {exc}")[:500]}
    counts = report.get("counts") or {}
    by_status = counts.get("by_status") or {}
    status = "dry_run" if dry_run else ("spooled" if by_status.get("spooled") else "collected")
    return {"status": status, "receipt": str(receipt), "counts": counts}
