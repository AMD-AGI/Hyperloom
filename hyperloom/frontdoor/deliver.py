# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The deliverables: the files a finished campaign leaves in its session, where Hyperloom 1.x's readers look.

- ``session_breakdown.json`` (``hyperloom.session_breakdown.v6.1``): the session, its task, its outcome and a
  timeline of one event for each iteration;
- ``reports/final.json`` and ``reports/final.md``: the result in short, for a program and for a person;
- ``current_setting.sh``: the launch the campaign ended on, in 1.x's form;
- ``patches/landed.patch``: the source changes it kept.

Everything is projected from what the engine recorded in its session, and nothing is measured again. A figure the
campaign did not measure is ``null``, never 0: the engine's bench gives medians and percentiles of latency, not the
means 1.x published, so those two are null. The throughput is the whole server's, as in 1.x; the engine's own metric
is for each GPU and is kept beside it.

The files are written also when the campaign ended badly, from whatever it left, and ``metadata.warnings`` says what
was missing.
"""

from __future__ import annotations

import json
import shlex
import shutil
import socket
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from hyperloom import __version__
from hyperloom.frontdoor import agentx
from hyperloom.frontdoor import launch as launch_module
from hyperloom.frontdoor.flags import masked
from hyperloom.frontdoor.session import BASE_LAUNCH as BASE_LAUNCH_FILE
from hyperloom.frontdoor.session import BENCH_ENV, ENGINE_CONFIG, ENGINE_DIR, MANIFEST
from hyperloom.power import budget as power_budget
from hyperloom.power import watts
from hyperloom.roofline import ceiling as roofline

SCHEMA_VERSION = "hyperloom.session_breakdown.v6.1"
EXPORTER_VERSION = f"hyperloom-frontdoor-{__version__}"
PRODUCER = "hyperloom-frontdoor"
BREAKDOWN = "session_breakdown.json"
CURRENT_SETTING = "current_setting.sh"
FINAL_JSON = "reports/final.json"
FINAL_MD = "reports/final.md"
LANDED_PATCH = "patches/landed.patch"
#: The figures a bench gives beside the throughput, under either bench's own names.
_MEASURED = (
    "ttft_p50_ms", "ttft_p90_ms", "ttft_p99_ms", "tpot_mean_ms", "tpot_p50_ms", "tpot_p90_ms", "tpot_p99_ms",
    "e2el_p99_ms", "completed_requests", "requested_requests", "duration_seconds",
    "median_ttft_s", "p90_ttft_s", "median_tpot_ms", "p90_tpot_ms", "p90_interactivity", "num_requests_successful",
    "duration_s",
    "e2e_norm_intvty_p50", "e2e_norm_intvty_p90", "total_token_throughput", "decode_speed_p50", "request_error_rate",
    "failed_requests",
)  # fmt: skip
#: The engine's row decisions that are one benched change each.
KEEP, REVERT, INVALID, PROBE, BASELINE = "KEEP", "REVERT", "INVALID", "PROBE", "BASELINE"
_ITERATION_DECISIONS = (KEEP, REVERT, INVALID, PROBE)
#: The engine's outcome -> 1.x's status. Anything else, and no record at all, is ``aborted``.
_STATUS = {"finished": "completed", "refused": "failed", "broken": "failed"}


def _read(path: Path) -> dict[str, Any]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return document if isinstance(document, dict) else {}


def _number(value: object) -> float | None:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _iso(value: object) -> str | None:
    """A time as ``YYYY-MM-DDTHH:MM:SSZ``: from seconds since the epoch, a compact UTC stamp, or an ISO string."""
    seconds = _number(value)
    if seconds is not None and seconds > 0:
        return datetime.fromtimestamp(seconds, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    text = str(value or "").strip()
    try:
        return datetime.strptime(text, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return text or None


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = path.with_name(path.name + ".tmp")
    scratch.write_text(text, encoding="utf-8")
    scratch.replace(path)
    return path


class Records:
    """What a session holds at its end: the front door's own files and the engine's."""

    def __init__(self, session_dir: Path) -> None:
        self.session_dir = session_dir
        self.engine = session_dir / ENGINE_DIR
        self.manifest = _read(session_dir / MANIFEST)
        self.config = _read(session_dir / ENGINE_CONFIG)
        self.exit = _read(self.engine / "exit.json")
        self.session = _read(self.engine / "session.json")
        self.rows = [row for row in self.session.get("lessons") or [] if isinstance(row, dict)]
        self.campaign: dict[str, Any] = dict(self.manifest.get("campaign") or {})
        #: What the session is graded on: the output throughput, or for AgentX the p50 of normalized interactivity.
        self.graded_on = agentx.GRADED_ON if self.campaign.get("workload") == agentx.AGENTX else "output_throughput"
        self.warnings: list[str] = []
        if not self.exit:
            self.warnings.append("the engine left no record of its end (exit.json)")
        if not self.session:
            self.warnings.append("the engine left no session record (session.json)")

    # -- the measurements ---------------------------------------------------------------------------------------

    def bench(self, folder: str) -> dict[str, Any]:
        """What the bench measured in one of the engine session's folders: the front door's own record of the
        suite's round or rounds there (their mean, as the engine books it), else the engine's bench output."""
        ours = [_read(path) for path in sorted((self.engine / folder).glob("host_bench/**/bench.json"))]
        ours = [document for document in ours if document.get("status") == "ok"]
        if ours:
            names = {key for document in ours for key, value in document.items() if isinstance(value, (int, float))}
            mean = {key: sum(d[key] for d in ours if key in d) / sum(1 for d in ours if key in d) for key in names}
            return {**ours[-1], **mean}
        document = _read(self.engine / folder / "bench_output.json")
        return document if document.get("status", "ok") == "ok" else {}

    def reading(self, folder: str, per_gpu: object) -> dict[str, Any]:
        """One measurement, under 1.x's names: the whole server's throughput, with the engine's own figures beside
        it. ``per_gpu`` is the engine's metric for the same measurement, used when the bench's file is gone."""
        bench = self.bench(folder)
        # The engine's metric is the graded figure: the throughput for each GPU, unless the session is graded on
        # another.
        on_throughput = self.graded_on == "output_throughput"
        each = _number(bench.get("output_throughput")) or (_number(per_gpu) if on_throughput else None) or None
        total = _number(bench.get("output_throughput_total"))
        if total is None and each is not None:
            total = each * int(self.campaign.get("tp") or 1)
        return {
            "output_throughput": total,
            # The figure the session is graded on, when that is not the output throughput.
            **(
                {}
                if on_throughput
                else {self.graded_on: _number(bench.get(self.graded_on)) or _number(per_gpu) or None}
            ),
            # A round of inference_suite reports the means. The engine pack's own bench reports the median and the
            # 90th percentile only, and then these two are not measured.
            "ttft_mean_ms": _number(bench.get("ttft_mean_ms")),
            "e2el_mean_ms": _number(bench.get("e2el_mean_ms")),
            # The watts of the server's cards over the measured window, where the round recorded them; else none.
            "power": watts.of_reading(bench),
            "measured": {
                "by": bench.get("source") or ("engine" if bench else None),
                "output_throughput_per_gpu": each,
                **{key: bench[key] for key in _MEASURED if key in bench},
            },
        }

    def scored(self, arm: str) -> float | None:
        """The score the session's accuracy check gave one of its two launches (``baseline`` or ``optimized``);
        ``None`` when the session was never checked or that round did not score."""
        side = accuracy_check(self.session_dir).get(arm)
        return _number(side.get("accuracy")) if isinstance(side, dict) and side.get("status") == "ok" else None

    def baseline(self) -> dict[str, Any]:
        out = self.reading("root_baseline", self.session.get("baseline"))
        # The campaign's own score of its baseline; a campaign that scores none (AgentX) has the check's.
        own = _number(_read(self.engine / "baseline_accuracy.json").get("score"))
        out["accuracy"] = own if own is not None else self.scored("baseline")
        return out

    def keeps(self) -> list[dict[str, Any]]:
        return [row for row in self.rows if row.get("decision") == KEEP]

    def final(self) -> dict[str, Any]:
        """The reading of the tree the campaign ended on: its last kept change's own bench, which ran with every
        earlier kept change in place. With nothing kept, the tree is the baseline's."""
        kept = self.keeps()
        if not kept:
            return self.baseline()
        last = kept[-1]
        out = self.reading(f"iter_{last.get('iteration')}", last.get("metric"))
        own = _number(_read(self.engine / f"iter_{last.get('iteration')}" / "accuracy" / "accuracy.json").get("score"))
        out["accuracy"] = own if own is not None else self.scored("optimized")
        return out

    def gain_pct(self) -> float | None:
        base, final = self.baseline()[self.graded_on], self.final()[self.graded_on]
        if not base or final is None:
            return None
        return round((final / base - 1.0) * 100.0, 3)

    def lessons(self) -> list[dict[str, Any]]:
        """What each iteration of the campaign tried and what became of it, in order: the change in the agent's own
        words, the decision (``KEEP``, ``REVERT``, ``PROBE`` or ``INVALID``), the reason and the findings it recorded,
        and the figure for each GPU when one was measured."""
        out = []
        for row in self.rows:
            if row.get("decision") not in _ITERATION_DECISIONS:
                continue
            findings = row.get("findings")
            if isinstance(findings, str):
                try:
                    findings = json.loads(findings)
                except ValueError:
                    findings = [findings]
            metric = _number(row.get("metric"))
            out.append(
                {
                    "iteration": int(_number(row.get("iteration")) or 0),
                    "decision": row["decision"],
                    "change": str(row.get("change") or ""),
                    "reason": str(row.get("reason") or ""),
                    "findings": [str(item) for item in findings] if isinstance(findings, list) else [],
                    "tier": row.get("tier"),
                    "output_throughput_per_gpu": metric if metric else None,
                }
            )
        return out

    def directions(self) -> list[dict[str, Any]]:
        """The campaign's map at its end: each direction it considered, with its state (``open``, ``done``, or the
        word it was closed with, such as ``below_floor``), why it was closed, how many changes were kept in it, and
        the most it could give by the campaign's own estimate (``ceiling``, in the campaign's words; ``measured``
        when the estimate was made on a profile, with its ``rank`` among the others)."""
        held = _read(self.engine / "directions.json").get("directions")
        out = []
        for item in held if isinstance(held, list) else []:
            if not isinstance(item, dict) or not item.get("id"):
                continue
            out.append(
                {
                    "id": str(item["id"]),
                    "title": str(item.get("title") or ""),
                    "kind": item.get("kind"),
                    "tier": item.get("tier"),
                    "status": str(item.get("status") or ""),
                    "why": str(item.get("why") or ""),
                    "keeps": int(_number(item.get("keeps")) or 0),
                    "ceiling": str(item.get("ceiling") or ""),
                    "measured": item.get("measured") is True,
                    "rank": _number(item.get("rank")),
                }
            )
        return out

    def landed_patch(self) -> Path | None:
        """The source changes the campaign kept, when it kept any: a campaign whose kept changes are all in the
        launch leaves an empty patch, which is no deliverable."""
        patch = self.engine / "landed.patch"
        try:
            return patch if patch.stat().st_size > 0 else None
        except OSError:
            return None

    # -- the launch ---------------------------------------------------------------------------------------------

    def kept_launch(self) -> tuple[str, dict[str, str]]:
        """The server flags and environment the campaign ended on; the ones it started from when it kept none."""
        kept = _read(self.engine / "workspace_config.json").get("workspace_config")
        source = kept if isinstance(kept, dict) else self.config
        env = source.get("server_env") if isinstance(source.get("server_env"), dict) else {}
        return str(source.get("server_flags") or ""), {str(k): str(v) for k, v in env.items()}

    def added(self) -> tuple[str, dict[str, str]]:
        """What the kept launch adds to the one the campaign started from: flags, and environment."""
        flags, env = self.kept_launch()
        before = launch_module.groups(launch_module.split_words(str(self.config.get("server_flags") or "")))
        extra = [group for group in launch_module.groups(launch_module.split_words(flags)) if group not in before]
        first = self.config.get("server_env") if isinstance(self.config.get("server_env"), dict) else {}
        return (
            " ".join(launch_module.join_words(words) for _, words in extra),
            {name: value for name, value in env.items() if str(first.get(name)) != value},
        )


# -- session_breakdown.json ----------------------------------------------------------------------------------------

#: The fields of a base launch's ``source`` that name a location.
_SOURCE_LOCATIONS = ("repo", "path", "entry", "locator")


def _plain_location(value: object) -> object:
    """A location without what a URL can carry of a credential: its userinfo, and its query and fragment."""
    if not isinstance(value, str) or "://" not in value:
        return value
    try:
        parts = urlsplit(value)
    except ValueError:
        return value
    host = parts.netloc.rsplit("@", 1)[-1]
    return urlunsplit((parts.scheme, host, parts.path, "", ""))


def _base_launch(records: Records) -> dict[str, Any] | None:
    """Where the session's base launch came from, the image it names and its topology; ``None`` without one."""
    record = _read(records.session_dir / BASE_LAUNCH_FILE)
    if not record:
        return None
    found = {key: record[key] for key in ("source", "image", "topology") if key in record}
    if isinstance(found.get("source"), dict):
        found["source"] = {
            key: _plain_location(value) if key in _SOURCE_LOCATIONS else value for key, value in found["source"].items()
        }
    return found


def _metadata(records: Records, exported: str) -> dict[str, Any]:
    manifest, campaign, session = records.manifest, records.campaign, records.session
    recorded = manifest.get("recorded") or {}
    started = _number(session.get("start_epoch"))
    ended = records.exit.get("ts")
    elapsed = None
    if started and ended:
        try:
            end = datetime.strptime(str(ended), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()
            elapsed = round((end - started) / 60.0, 2)
        except ValueError:
            elapsed = None
    starts = manifest.get("starts") or [{}]
    engine = manifest.get("engine") or {}
    flags, env = str(records.config.get("server_flags") or ""), records.config.get("server_env") or {}
    base_launch = _base_launch(records)
    return {
        **({"base_launch": base_launch} if base_launch is not None else {}),
        "exported_at_utc": exported,
        "versions": {
            "framework": campaign.get("framework"),
            "framework_version": recorded.get("framework_version"),
            "tools": {
                "engine": {
                    "tool": "arbor",
                    "root_dir": str(engine.get("root") or ""),
                    "commit": str((records.exit.get("arbor") or {}).get("commit") or engine.get("commit") or ""),
                    "version": str((records.exit.get("arbor") or {}).get("version") or ""),
                }
            },
        },
        "session": {
            "session_id": manifest.get("session_id"),
            "created_at_utc": _iso(manifest.get("created_utc")),
            "start_ts": _iso(started) or _iso(manifest.get("created_utc")),
            "ended_at_utc": ended,
            # Where the session last ran, by its own record: a report written again elsewhere says the same. A
            # session from before starts kept their host is given the machine that writes.
            "host": str(starts[-1].get("host") or socket.gethostname()),
            "session_dir": str(records.session_dir),
            "user_data_path": str(manifest.get("user_data_path") or records.session_dir.parent.parent),
            "code_revision": str(manifest.get("hyperloom_version") or __version__),
            "pid": starts[-1].get("pid"),
            "max_minutes": int(round(float(campaign.get("max_hours") or 0) * 60)),
            "elapsed_minutes": elapsed,
            "total_elapsed_minutes": elapsed,
        },
        "task_config": {
            "model_name": records.config.get("model_name"),
            "model_path": campaign.get("model"),
            "framework_name": campaign.get("framework"),
            "framework_version": recorded.get("framework_version"),
            "gpu_type": manifest.get("gpu_type") or "",
            "tp": campaign.get("tp"),
            "ep": recorded.get("ep"),
            # The card's partition shape the session was measured in, as its start read it.
            "compute_partition": dict(manifest.get("compute_partition") or {}),
            "conc": campaign.get("conc"),
            "isl": campaign.get("isl"),
            "osl": campaign.get("osl"),
            "precision": recorded.get("precision"),
            "max_model_len": campaign.get("max_model_len"),
            "objective": {
                "metric": session.get("metric_name") or "output_throughput",
                "direction": session.get("metric_direction") or "max",
                "target_tput": campaign.get("target_tput")
                or (manifest.get("roofline") or {}).get("target_tok_per_sec"),
                "target_gain_pct": campaign.get("target_gain"),
            },
            "launch_env": {str(name): masked(str(name), str(value)) for name, value in env.items()},
            "launch_server_args": flags,
        },
        "warnings": list(records.warnings),
    }


def _variants(records: Records) -> dict[str, Any]:
    kept = len(records.keeps())
    measured = [row for row in records.rows if row.get("decision") == REVERT and (_number(row.get("metric")) or 0) > 0]
    failed = [
        row
        for row in records.rows
        if row.get("decision") == INVALID
        or (row.get("decision") == REVERT and not (_number(row.get("metric")) or 0) > 0)
    ]
    runs = kept + len(measured) + len(failed)
    changes = {
        str(row.get("change") or "").split(" ", 1)[0]
        for row in records.rows
        if row.get("decision") in (KEEP, REVERT, INVALID)
    }
    return {
        "bench_runs": runs,
        "distinct": len(changes - {""}),
        "kept": kept,
        "reverted": len(measured),
        "failed": len(failed),
        "keep_rate_pct": round(100.0 * kept / runs, 1) if runs else None,
    }


def no_result(records: Records) -> str:
    """Why the session has no result to deliver though its campaign ended in its own way; "" when it has one.

    - **Nothing was measured:** the engine's session record is there and holds no baseline. Every measurement
      of such a campaign failed (a bench that cannot start, an eval that is not found), and it ends as any
      other, with nothing to report. A session with no engine record at all says nothing either way.
    - **The kept launch failed the accuracy check:** the session's accuracy report says the launch the campaign
      kept scores below the tolerance. Hyperloom 1.x never delivers such a launch.
    - **The baseline does not hold the campaign's power budget:** it drew more than the budget, or its power
      was not measured. No change can clear a budget the launch it is measured against already breaks.
      Hyperloom 1.x stops such a run at its baseline; here the engine holds only a kept change to the budget,
      so it is learned when the campaign has ended."""
    if records.session and not _number(records.session.get("baseline")):
        return "the campaign measured nothing: its baseline was not counted"
    if baseline_over_budget(records):
        return baseline_over_budget(records)
    if accuracy_check(records.session_dir).get("passed") is False:
        return "the launch the campaign kept failed the accuracy check"
    return ""


def baseline_over_budget(records: Records) -> str:
    """Why the session's baseline does not hold its campaign's power budget, or ``""``: also ``""`` for a
    campaign with no budget, and for a session that measured no baseline (which says so itself)."""
    budget = power_budget.of(records.campaign)
    if not budget or not _number(records.session.get("baseline")):
        return ""
    power = records.baseline().get("power")
    by_gpu = power.get(watts.BY_GPU_W) if isinstance(power, Mapping) else None
    why = power_budget.veto(by_gpu, budget)
    if not why:
        return ""
    if why == power_budget.UNMEASURED:
        return "the baseline does not hold the power budget: " + power_budget.said(by_gpu, budget)
    return "the baseline is over the power budget: " + power_budget.said(by_gpu, budget)


def _status(records: Records) -> str:
    """The session's status in 1.x's words. A campaign that completed with no result to deliver has failed: a
    reader of the reports (a launcher, a test leg) takes the status for whether there is something to use."""
    status = _STATUS.get(str(records.exit.get("outcome") or ""), "aborted")
    return "failed" if status == "completed" and no_result(records) else status


def _outcome(records: Records) -> dict[str, Any]:
    final = records.final()
    added_flags, added_env = records.added()
    gain = records.gain_pct()
    kept = records.keeps()
    return {
        # A baseline that does not hold the campaign's power budget ends the session under 1.x's name for it.
        "stop_reason": power_budget.BASELINE_OVER
        if baseline_over_budget(records)
        else str(records.exit.get("reason") or "no_exit_record"),
        "status": _status(records),
        "stage_reached": "optimize"
        if any(r.get("decision") in _ITERATION_DECISIONS for r in records.rows)
        else ("baseline" if records.session.get("baseline") else "start"),
        "derived_from_event_ids": {
            "baseline": ["baseline"] if records.session.get("baseline") else [],
            "validation": [],
        },
        "baseline": records.baseline(),
        "anchoring_eval": None,
        "final": {
            **final,
            "gain_pct": gain,
            "graded_on": records.graded_on,
            "action_path": [str(row.get("change") or "").split(" ", 1)[0] for row in kept],
            "extra_envs": {name: masked(name, value) for name, value in added_env.items()},
            "extra_server_args": added_flags,
            # What serves the final figure again: the kept launch's flags, in the tree the campaign changed.
            "invocation": {
                "framework_args": records.kept_launch()[0],
                "framework_args_source": "kept_launch",
                "workspace": records.manifest.get("workspace_root"),
            },
        },
        "validation": {
            "graded_on": records.graded_on,
            "chain_total_gain_pct": gain,
            # The whole stack measured again, when the session's sweep made the pair at the campaign's concurrency;
            # else none: the chain's figure is the last kept change's own reading.
            "validated_total_gain_pct": validated_gain_pct(records),
            "adoption_count": len(kept),
            "measurement_basis": "the last kept change's bench against the root baseline, one replay each",
            # 1.x's schema has no block for a check after the campaign: its verdict is a note, and its two scores
            # are the baseline's and the final's accuracy when the campaign scored none of its own.
            "notes": [line for line in _accuracy_lines(records.session_dir) if line],
        },
        "variants": _variants(records),
    }


def _timeline(records: Records) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for row in records.rows:
        decision = str(row.get("decision") or "")
        if decision == BASELINE:
            events.append(
                {
                    "type": "baseline",
                    "kind": "baseline",
                    "status": "succeeded",
                    "end_time": _iso(row.get("ts")),
                    "id": "baseline",
                    "ext": {"measurement": records.baseline()},
                }
            )
        elif decision in _ITERATION_DECISIONS:
            metric = _number(row.get("metric"))
            events.append(
                {
                    "type": "iteration",
                    "kind": decision.lower(),
                    "status": "failed" if decision == INVALID else "succeeded",
                    "business_outcome": {KEEP: "kept", REVERT: "reverted", PROBE: "learned"}.get(decision, "invalid"),
                    "start_time": _iso(row.get("started")),
                    "end_time": _iso(row.get("ts")),
                    "id": f"iter-{row.get('iteration')}",
                    "ext": {
                        "iteration": int(_number(row.get("iteration")) or 0),
                        "change": str(row.get("change") or ""),
                        "tier": row.get("tier"),
                        "output_throughput_per_gpu": metric if metric else None,
                        "wall_s": _number(row.get("wall_s")),
                    },
                }
            )
    return events


def breakdown(records: Records) -> dict[str, Any]:
    """The session's breakdown document."""
    exported = _now()
    final = records.final()
    added_flags, added_env = records.added()
    finished = records.exit.get("outcome") == "finished" and not no_result(records)
    return {
        "schema_version": SCHEMA_VERSION,
        "exported_at_utc": exported,
        "exporter_version": EXPORTER_VERSION,
        "metadata": _metadata(records, exported),
        "outcome": _outcome(records),
        "timeline": _timeline(records),
        "close": {
            "status": "succeeded" if finished else "failed",
            "source": "normal_close",
            "end_time": records.exit.get("ts") or exported,
            "close_sequence_done": True,
            "artifacts": {
                "breakdown": BREAKDOWN,
                "final_json": FINAL_JSON,
                "final_report": FINAL_MD,
                "current_setting": CURRENT_SETTING,
                **({"landed_patch": LANDED_PATCH} if records.landed_patch() else {}),
            },
            "final_recipe": {
                "throughput": final["output_throughput"],
                "ttft_mean_ms": None,
                "e2el_mean_ms": None,
                "action_path": [str(row.get("change") or "").split(" ", 1)[0] for row in records.keeps()],
                "extra_server_args": added_flags,
                "extra_envs": {name: masked(name, value) for name, value in added_env.items()},
            },
            # How far the session got against its roofline ceiling, as 1.x snapshots it at the close.
            "roofline_progress": roofline_progress(records),
        },
        # The concurrency sweep's summary, as its file holds it: there once a sweep has run, as in 1.x.
        **({"conc_sweep_summary": sweep_summary(records.session_dir)} if sweep_summary(records.session_dir) else {}),
    }


# -- current_setting.sh ----------------------------------------------------------------------------------------------


def current_setting(records: Records) -> str:
    """The launch the campaign ended on, as a script in 1.x's form. A variable whose name says it holds a secret is
    named and not written out. A variable the front door added for the engine's bench (``BENCH_ENV``) is left
    out, unless the session's base launch names it itself: it tells a server nothing."""
    campaign = records.campaign
    framework = str(campaign.get("framework") or "")
    flags, env = records.kept_launch()
    lines = ["#!/usr/bin/env bash", "# Auto-generated by hyperloom — current best launch recipe."]
    if campaign.get("model"):
        lines.append(f"export MODEL={shlex.quote(str(campaign['model']))}")
    if campaign.get("tp"):
        lines.append(f"export TP={int(campaign['tp'])}")
    if records.manifest.get("gpu_type"):
        lines.append(f"export GPU_TYPE={shlex.quote(str(records.manifest['gpu_type']))}")
    base = _read(records.session_dir / BASE_LAUNCH_FILE)
    golden = base.get("golden_al") if isinstance(base.get("golden_al"), dict) else {}
    own = {str(k) for layer in (base.get("env"), golden.get("env")) if isinstance(layer, dict) for k in layer}
    for name, value in env.items():
        if name in BENCH_ENV and name not in own:
            continue
        if isinstance(masked(name, value), dict):
            lines.append(f"# export {name}=<redacted; supply manually>")
        else:
            lines.append(f"export {name}={shlex.quote(value)}")
    command = "vllm serve $MODEL" if framework == "vllm" else "python3 -m sglang.launch_server --model-path=$MODEL"
    lines += ["", f"{command} {flags}".rstrip()]
    return "\n".join(lines) + "\n"


# -- reports/final.json and final.md ---------------------------------------------------------------------------------


#: The concurrency sweep's files in a session's reports (``hyperloom.frontdoor.sweep`` writes them).
SWEEP_SUMMARY, SWEEP_CURVE = "reports/conc_sweep_summary.json", "reports/conc_sweep_curve.png"


def sweep_summary(session_dir: Path) -> dict[str, Any]:
    """The session's concurrency sweep as its summary file holds it; empty when the session was never swept."""
    return _read(session_dir / SWEEP_SUMMARY)


#: The accuracy check's file in a session's reports (``hyperloom.frontdoor.accuracy`` writes it).
ACCURACY_REPORT = "reports/accuracy.json"


def accuracy_check(session_dir: Path) -> dict[str, Any]:
    """The session's accuracy check as its report holds it; empty when the session was never checked."""
    return _read(session_dir / ACCURACY_REPORT)


def _accuracy_pointer(session_dir: Path) -> dict[str, Any]:
    """What ``final.json`` says of the session's accuracy check: where its report is, how it ended, and the
    verdict. Nothing for a session never checked."""
    held = accuracy_check(session_dir)
    if not held:
        return {}
    keys = ("status", "passed", "task", "limit", "tolerance", "drop", "skip_reason")
    return {"accuracy_check": {"report_path": ACCURACY_REPORT, **{key: held.get(key) for key in keys}}}


def _accuracy_lines(session_dir: Path) -> list[str]:
    """The report's words on the session's accuracy check: the two scores and the verdict, or why there is none.
    Empty for a session never checked."""
    held = accuracy_check(session_dir)
    if not held:
        return []
    status, task = str(held.get("status") or ""), str(held.get("task") or "the eval")
    side = {arm: held.get(arm) if isinstance(held.get(arm), dict) else {} for arm in ("baseline", "optimized")}
    began, kept = (_figure(side[arm].get("accuracy"), 4) for arm in ("baseline", "optimized"))
    of = f"{held['limit']} of its questions" if held.get("limit") else "all its questions"
    scores = (
        f"the kept launch scores {kept} on {task} against {began} for the launch the campaign began with ({of} each)"
    )
    tolerance = held.get("tolerance")
    if status == "passed":
        line = f"The accuracy check passed: {scores}, within the tolerance of {tolerance}."
    elif status == "dropped":
        line = (
            f"**The accuracy check failed:** {scores}, a drop of {_figure(held.get('drop'), 4)}, more than the "
            f"tolerance of {tolerance}. The kept launch's speed is not a result to use as it stands."
        )
    elif status == "skipped" and side["baseline"].get("status") == "ok":
        line = f"The accuracy check: the campaign kept no change; the launch it began with scores {began} on {task} ({of})."
    else:
        why = held.get("skip_reason") or held.get("reason") or ""
        line = (
            f"The accuracy check ended {status or 'with no status'}"
            + (f" ({_cell(why, 160)})" if why else "")
            + ": it gives no verdict."
        )
    return [line + f" Its report: `{ACCURACY_REPORT}`.", ""]


def validated_gain_pct(records: "Records") -> float | None:
    """The campaign's gain as a pair of readings measured it again, in percent: the launch it began with on the
    tree it began on against the launch it kept on the tree it kept, at the campaign's own concurrency, in one
    sweep on this machine. Each is the first round of a server just booted: the campaign's concurrency is the
    first point of the sweep's ladder. For a fixed workload the baseline's other points are read between the two.
    The session's concurrency sweep makes that pair; ``None`` for a session never swept, one whose
    pair did not both measure, or a sweep on another figure than the campaign is graded on."""
    held = sweep_summary(records.session_dir)
    summary = held.get("summary") if isinstance(held.get("summary"), dict) else {}
    if not held or str(summary.get("metric") or "output_throughput") != records.graded_on:
        return None
    conc = _number(records.campaign.get("conc"))
    for row in held.get("comparison") or []:
        if isinstance(row, dict) and _number(row.get("conc")) == conc:
            delta = _number(row.get("delta_pct"))
            return None if delta is None else round(delta, 3)
    return None


def _sweep_pointers(session_dir: Path) -> dict[str, Any]:
    """What ``final.json`` says of the session's concurrency sweep, under 1.x's keys: where its summary is, how it
    ended and its figures in short, and where its curve is when one was drawn. Nothing for a session never swept."""
    held = sweep_summary(session_dir)
    if not held:
        return {}
    out: dict[str, Any] = {
        "conc_sweep_summary": {
            "report_path": SWEEP_SUMMARY,
            "status": held.get("status"),
            "summary": held.get("summary") or {},
        }
    }
    if (session_dir / SWEEP_CURVE).is_file():
        out["conc_sweep_curve_png"] = SWEEP_CURVE
    return out


def _unread(held: Mapping[str, Any]) -> list[str]:
    """One line for each arm of the sweep that has points it could not read: at which concurrencies, and the first
    of them's cause in the round's own words. A campaign whose kept change mends a fault of the launch it began
    with has no baseline to compare with under the sweep's load, and the table alone does not say why."""
    lines = []
    for arm, name in (
        ("baseline", "The launch the campaign began with"),
        ("optimized", "The launch the campaign kept"),
    ):
        side = held.get(arm) if isinstance(held.get(arm), dict) else {}
        failed = [p for p in side.get("points") or [] if isinstance(p, dict) and p.get("status") == "failed"]
        if not failed:
            continue
        why = next((_cell(p.get("error"), 240) for p in failed if p.get("error")), "")
        at = ", ".join(str(p.get("conc")) for p in failed)
        lines.append(f"{name} could not be read at concurrency {at}" + (f": {why}" if why else "") + ".")
    return lines


def _across(session_dir: Path) -> list[str]:
    """The report's section on the concurrency sweep: a row for each concurrency, the launch the campaign began
    with against the one it kept. Empty for a session never swept."""
    held = sweep_summary(session_dir)
    if not held:
        return []
    summary = held.get("summary") if isinstance(held.get("summary"), dict) else {}
    metric = str(summary.get("metric") or "output_throughput")
    lines = ["", "## Across concurrencies", ""]
    rows = [row for row in held.get("comparison") or [] if isinstance(row, dict)]
    if not rows:
        why = held.get("skip_reason") or held.get("skip_detail") or ""
        ended = (
            f"The sweep ended {held.get('status')}"
            + (f" ({_cell(why, 160)})" if why else "")
            + ": it has no point to show."
        )
        return [*lines, ended, *(["", *_unread(held)] if _unread(held) else [])]
    lines += [
        f"The launch the campaign began with against the one it kept, at each concurrency, on `{metric}`. "
        f"The sweep ended {held.get('status')}; each figure is one round.",
        "",
        "| Concurrency | Began with | Kept | Change |",
        "| --- | --- | --- | --- |",
    ]
    for row in rows:
        delta = _number(row.get("delta_pct"))
        lines.append(
            f"| {row.get('conc')} | {_figure(row.get('baseline_value'))} | {_figure(row.get('optimized_value'))} "
            f"| {'not measured' if delta is None else f'{delta:+.1f}%'} |"
        )
    if _unread(held):
        lines += ["", *_unread(held)]
    lines += [
        "",
        f"The sweep in full: `{SWEEP_SUMMARY}`"
        + (f", and its curve: `{SWEEP_CURVE}`." if (session_dir / SWEEP_CURVE).is_file() else "."),
    ]
    return lines


def _ceilings(records: "Records") -> tuple[dict[str, Any], dict[str, Any]]:
    """The session's roofline ceiling as its manifest holds it, and the ceiling of the launch the campaign kept:
    the same one, unless the kept launch names another precision (``roofline.kept_ceiling``)."""
    held = records.manifest.get("roofline")
    held = held if isinstance(held, dict) else {}
    if not records.keeps():
        return held, held
    return held, roofline.kept_ceiling(held, records.kept_launch()[0])


def _row_ts(records: "Records", decision: str, last: bool = False) -> str:
    """When the first (or the last) row of ``decision`` ended, as the reports write a time; "" with none."""
    rows = [row for row in records.rows if row.get("decision") == decision]
    return (_iso((rows[-1] if last else rows[0]).get("ts")) or "") if rows else ""


def roofline_comparison(records: "Records") -> dict[str, Any] | None:
    """The session against its roofline ceiling, as 1.x's ``roofline_comparison``: the baseline's throughput as a
    share of the ceiling, and the kept launch's when the campaign kept a change. ``None`` for a session with no
    ceiling. The ceiling is a bound for the output throughput, so a session graded on another figure has the
    throughput of its two ends here all the same."""
    first, kept = _ceilings(records)
    if not first.get("available"):
        return None
    framework = str(records.campaign.get("framework") or "")
    base = roofline.snapshot(
        first, snapshot_id=1, ts=_row_ts(records, BASELINE), achieved=records.baseline()["output_throughput"],
        framework=framework,
    )  # fmt: skip
    if not records.keeps():
        return roofline.comparison(base)
    last = roofline.snapshot(
        kept, snapshot_id=2, ts=_row_ts(records, KEEP, last=True), achieved=records.final()["output_throughput"],
        framework=framework,
    )  # fmt: skip
    return roofline.comparison(base, last)


def roofline_progress(records: "Records") -> dict[str, Any]:
    """1.x's ``close.roofline_progress``: the ceiling of the launch the session ended on, 0.70 of it as the target,
    and the session's throughput curve: the baseline, then each kept change's own reading, for the whole server."""
    base = records.baseline()["output_throughput"]
    points: list[dict[str, Any]] = []
    if base:
        points.append({"ts": _row_ts(records, BASELINE), "tput": base, "label": "baseline", "action": "baseline",
                       "gain_pct": 0.0, "flags": "", "extra_envs": {}})  # fmt: skip
    for row in records.keeps() if base else []:
        tput = records.reading(f"iter_{row.get('iteration')}", row.get("metric"))["output_throughput"]
        if not tput:
            continue
        name = str(row.get("change") or "").split(" ", 1)[0]
        points.append({"ts": _iso(row.get("ts")) or "", "tput": tput, "label": name, "action": name,
                       "gain_pct": round((tput / base - 1.0) * 100.0, 4), "flags": "", "extra_envs": {}})  # fmt: skip
    gain = round((points[-1]["tput"] / base - 1.0) * 100.0, 4) if points else None
    return roofline.progress(_ceilings(records)[1], points, gain)


def machine_record(records: Records) -> dict[str, Any]:
    """What the session's start read of the machine, for ``reports/final.json``, where Hyperloom 1.x keeps it:
    the card's partition shape, and under ``platform.gpu`` that shape and the power settings (declared, read
    from each card, and the node's power management). ``platform`` is left out when neither was read."""
    shape = dict(records.manifest.get("compute_partition") or {})
    power = dict(records.manifest.get("gpu_power_settings") or {})
    gpu: dict[str, Any] = {}
    if shape:
        gpu["compute_partition"] = {
            key: shape[key] for key in ("mode", "partitions", "cu_per_partition") if key in shape
        }
    if power:
        gpu["power_settings"] = power
    return {"compute_partition": shape, **({"platform": {"gpu": gpu}} if gpu else {})}


def _partition_lines(records: Records) -> list[str]:
    """The report's section on a partitioned card: the session's numbers are those of the shape it names."""
    shape = records.manifest.get("compute_partition") or {}
    partitions = int(_number(shape.get("partitions")) or 0)
    if not shape.get("mode") or partitions <= 1:
        return []
    lines = [
        "",
        "## Compute partitioning",
        "",
        f"The card was split into {partitions} partitions (`{shape['mode']}`), so these numbers are not "
        "comparable with a run of the same launch on a card that is not split.",
        "",
        f"- mode: `{shape['mode']}` ({partitions} partitions)",
    ]
    if shape.get("cu_per_partition"):
        lines.append(f"- compute units a partition: {shape['cu_per_partition']}")
    if shape.get("gib_per_partition"):
        lines.append(f"- memory a partition: {float(shape['gib_per_partition']):.0f} GiB")
    return lines


def _per_watt(reading: Mapping[str, Any]) -> float | None:
    """A reading's output throughput for each watt of the server's cards (tokens a second for each watt, which is
    tokens for each joule); ``None`` without both figures."""
    power = reading.get("power") if isinstance(reading.get("power"), Mapping) else {}
    throughput, total = _number(reading.get("output_throughput")), _number(power.get(watts.TOTAL_W))
    return round(throughput / total, 4) if throughput and total else None


def power_report(document: Mapping[str, Any], budget: power_budget.Budget | None = None) -> dict[str, Any] | None:
    """The session's watts beside its throughput: the baseline's and the kept launch's, each with its throughput
    for each watt, and the change of that from one to the other. ``None`` when neither reading has watts: a
    session whose rounds recorded no power says nothing of it. With a power ``budget`` the report is there
    with or without watts: it holds the budget (``budget``), and for each reading why it does not hold it
    (``""`` when it does), in Hyperloom 1.x's words."""
    outcome = document["outcome"]
    sides = {}
    for name, reading in (("baseline", outcome["baseline"]), ("final", outcome["final"])):
        power = reading.get("power")
        sides[name] = (
            {**power, "output_throughput_per_watt": _per_watt(reading)} if isinstance(power, Mapping) else None
        )
    if not any(sides.values()) and not budget:
        return None
    held = (
        {
            "budget": {
                **budget.document(),
                **{name: power_budget.veto((sides[name] or {}).get(watts.BY_GPU_W), budget) for name in sides},
            }
        }
        if budget
        else {}
    )
    before = (sides["baseline"] or {}).get("output_throughput_per_watt")
    after = (sides["final"] or {}).get("output_throughput_per_watt")
    return {
        **sides,
        "output_throughput_per_watt_gain_pct": round((after / before - 1.0) * 100.0, 3) if before and after else None,
        "basis": "the mean power of the server's cards over each measured window, summed over the cards",
        **held,
    }


def _power_lines(document: Mapping[str, Any], budget: power_budget.Budget | None = None) -> list[str]:
    """The watts for a person: a small table, when a reading has them, and the campaign's power budget."""
    report = power_report(document, budget)
    if not report:
        return []
    lines = ["", "## Power", "", "| | GPU power, W | Output tokens per joule |", "| --- | --- | --- |"]
    for label, name in (("Baseline", "baseline"), ("The kept launch", "final")):
        side = report[name] or {}
        lines.append(
            f"| {label} | {_figure(side.get(watts.TOTAL_W))} | {_figure(side.get('output_throughput_per_watt'), 3)} |"
        )
    gain = report["output_throughput_per_watt_gain_pct"]
    lines += [
        "",
        "The power is the mean of the server's cards over each measured window, summed over the cards; tokens per "
        "joule is the output throughput for each of those watts."
        + (f" The kept launch serves {gain:+.1f}% tokens for each joule." if gain is not None else ""),
    ]
    if budget:
        each = ", ".join(f"GPU {card} at most {limit:g} W" for card, limit in sorted(budget.per_gpu_w.items()))
        total = f"the server's cards together at most {budget.total_w:g} W" if budget.total_w else ""
        lines += [
            "",
            f"The campaign's power budget: {'; '.join(part for part in (total, each) if part)}. A change over it "
            "was not kept, nor one whose round reported no power.",
        ]
    return lines


def final_json(records: Records, document: Mapping[str, Any]) -> dict[str, Any]:
    """The result in short, under the keys 1.x's ``reports/final.json`` always has."""
    outcome, final = document["outcome"], document["outcome"]["final"]
    return {
        "report_complete": bool(records.exit) and bool(records.session),
        "producer": PRODUCER,
        "session_id": records.manifest.get("session_id"),
        "model_name": records.config.get("model_name"),
        "model_path": records.campaign.get("model"),
        "framework": records.campaign.get("framework"),
        "gpu_type": records.manifest.get("gpu_type") or "",
        "phase": "CLOSED",
        "stop_reason": outcome["stop_reason"],
        "status": outcome["status"],
        "baseline_tput": outcome["baseline"]["output_throughput"],
        "baseline_accuracy": outcome["baseline"]["accuracy"],
        "current_best": {
            "throughput": final["output_throughput"],
            "accuracy": final["accuracy"],
            "gain_pct": final["gain_pct"],
            "extra_server_args": final["extra_server_args"],
            "extra_envs": final["extra_envs"],
        },
        # A session graded on another figure than the throughput says which, and that figure at both ends.
        **(
            {
                "graded_on": records.graded_on,
                "graded": {
                    "baseline": outcome["baseline"].get(records.graded_on),
                    "final": final.get(records.graded_on),
                },
            }
            if records.graded_on != "output_throughput"
            else {}
        ),
        **_sweep_pointers(records.session_dir),
        **_accuracy_pointer(records.session_dir),
        # What the session's start read of the machine: the partition shape, and the power settings.
        **machine_record(records),
        # The watts beside the throughput, at both ends; left out when no round recorded any.
        **(
            {"power": power_report(document, power_budget.of(records.campaign))}
            if power_report(document, power_budget.of(records.campaign))
            else {}
        ),
        # The session against its roofline ceiling; left out with no ceiling, as 1.x leaves it out with no snapshot.
        **({"roofline_comparison": roofline_comparison(records)} if roofline_comparison(records) else {}),
        # The whole stack measured again by the sweep's pair at the campaign's concurrency, when there is one.
        "cumulative_gain_validated": validated_gain_pct(records),
        "optimization_stack_len": len(records.keeps()),
        "iterations": int(_number(records.exit.get("iteration") or records.session.get("iteration")) or 0),
        "max_minutes": document["metadata"]["session"]["max_minutes"],
        "report_generated_at": document["exported_at_utc"],
    }


def _figure(value: object, digits: int = 1) -> str:
    number = _number(value)
    return "not measured" if number is None else f"{number:,.{digits}f}"


def _cell(text: object, most: int) -> str:
    """``text`` as one cell of a table: one line, no cell break, at most ``most`` characters."""
    one = " ".join(str(text or "").split()).replace("|", "/")
    return one if len(one) <= most else one[: most - 1].rstrip() + "…"


def _considered(directions: list[dict[str, Any]]) -> list[str]:
    """The report's section on the campaign's map: each direction it considered, the most it could give by the
    campaign's own estimate, and how it ended. Empty for a campaign that ended before it made a map."""
    if not directions:
        return []
    ranked = sorted(directions, key=lambda d: (d["rank"] is None, d["rank"] or 0))  # the ranked first, in order
    lines = [
        "",
        "## What the campaign considered",
        "",
        "Each direction of the campaign's map, the most it could give by the campaign's own estimate, and how it "
        "ended. An estimate marked measured was made on a profile of the served model.",
        "",
        "| Direction | The most it could give | How it ended | Kept |",
        "| --- | --- | --- | --- |",
    ]
    for held in ranked:
        most = _cell(held["ceiling"], 60) or "not estimated"
        ended = _cell(held["status"] or "open", 30) + (f": {_cell(held['why'], 110)}" if held["why"] else "")
        lines.append(
            f"| {_cell(held['title'] or held['id'], 90)} | {most}{' (measured)' if held['measured'] else ''} "
            f"| {ended} | {held['keeps'] or ''} |"
        )
    return lines


def final_md(records: Records, document: Mapping[str, Any]) -> str:
    """The result for a person: what was run, where it started and ended, and what was kept."""
    outcome = document["outcome"]
    task = document["metadata"]["task_config"]
    base, final, variants = outcome["baseline"], outcome["final"], outcome["variants"]
    gain = "not measured" if final["gain_pct"] is None else f"{final['gain_pct']:+.1f}%"
    lines = [
        f"# {task['model_name']} on {task['framework_name']}: {gain}",
        "",
        f"The campaign {_STATUS.get(str(records.exit.get('outcome') or ''), 'aborted')} ({outcome['stop_reason']}). "
        f"It benched {variants['bench_runs']} changes and kept {variants['kept']}."
        + (f" **It has no result to deliver: {no_result(records)}.**" if no_result(records) else ""),
        "",
        "| | Output throughput, tok/s | Accuracy |",
        "| --- | --- | --- |",
        f"| Baseline | {_figure(base['output_throughput'])} | {_figure(base['accuracy'], 4)} |",
        f"| The kept launch | {_figure(final['output_throughput'])} | {_figure(final['accuracy'], 4)} |",
        "",
        (
            f"The workload: the AgentX trace replay at concurrency {task['conc']}, tensor-parallel size {task['tp']}. "
            f"The campaign is graded on the p50 of normalized interactivity: "
            f"{_figure(base.get(records.graded_on), 2)} at the baseline, {_figure(final.get(records.graded_on), 2)} "
            f"for the kept launch. Each figure is one replay."
            if records.graded_on != "output_throughput"
            else f"The workload: concurrency {task['conc']}, {task['isl']} tokens in, {task['osl']} out, "
            f"tensor-parallel size {task['tp']}. Each figure is one replay, for the whole server."
        ),
        "",
        *_accuracy_lines(records.session_dir),
        "## What was kept",
        "",
    ]
    kept = records.keeps()
    if not kept:
        lines.append("Nothing: the launch is the one the campaign started from.")
    for row in kept:
        lines.append(f"- Iteration {row.get('iteration')}: {str(row.get('change') or '').strip()}")
    again = validated_gain_pct(records)
    if again is not None:
        # The headline is the last kept change's own reading against a first measurement; this is the pair.
        lines[4:4] = [
            f"Measured again as a pair, the launch the campaign began with and then the one it kept: {again:+.1f}%.",
            "",
        ]
    lines += _power_lines(document, power_budget.of(records.campaign))
    lines += _across(records.session_dir)
    if roofline_comparison(records):
        lines += roofline.comparison_lines(roofline_comparison(records))
    lines += _partition_lines(records)
    lines += _considered(records.directions())
    lines += [
        "",
        "## Files",
        "",
        f"- `{CURRENT_SETTING}`: the kept launch, as a script.",
        f"- `{BREAKDOWN}`: the session in full, for a program.",
    ]
    if records.landed_patch():
        lines.append(f"- `{LANDED_PATCH}`: the source changes that were kept.")
    lines.append(f"- `{ENGINE_DIR}/`: the engine's own records of every iteration.")
    if records.warnings:
        lines += ["", "## Missing", ""] + [f"- {warning}" for warning in records.warnings]
    return "\n".join(lines) + "\n"


# -- the whole set ---------------------------------------------------------------------------------------------------


def write(session_dir: Path) -> list[Path]:
    """Write the deliverables of the session in ``session_dir``, and return their paths."""
    records = Records(Path(session_dir))
    document = breakdown(records)
    written = [
        _atomic(records.session_dir / BREAKDOWN, json.dumps(document, indent=2) + "\n"),
        _atomic(records.session_dir / FINAL_JSON, json.dumps(final_json(records, document), indent=2) + "\n"),
        _atomic(records.session_dir / FINAL_MD, final_md(records, document)),
        _atomic(records.session_dir / CURRENT_SETTING, current_setting(records)),
    ]
    landed = records.landed_patch()
    if landed is not None:
        target = records.session_dir / LANDED_PATCH
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(landed, target)
        written.append(target)
    return written


#: The session a command is about when its command line names none: the variable Hyperloom 1.x's launcher sets.
ENV_SESSION = "INFERENCE_OPTIMIZER_CURRENT_SESSION_DIR"


def summary_line(document: Mapping[str, Any]) -> str:
    """One line on a breakdown, with Hyperloom 1.x's fields in its order, two spaces between them."""
    metadata, outcome = document.get("metadata") or {}, document.get("outcome") or {}
    held = metadata.get("session") or {}
    gain = (outcome.get("final") or {}).get("gain_pct")
    shown = f"{gain:.2f}%" if isinstance(gain, (int, float)) and not isinstance(gain, bool) and gain == gain else "n/a"
    return "  ".join(
        (
            f"session_id={held.get('session_id', '?')}",
            f"claw_session_id={held.get('claw_session_id') or '(none)'}",
            f"stop_reason={outcome.get('stop_reason') or '?'}",
            f"gain_validated={shown}",
            "geak=0",
            f"adopted={int((outcome.get('validation') or {}).get('adoption_count') or 0)}",
            f"events={len(document.get('timeline') or [])}",
            f"close={(document.get('close') or {}).get('status') or '?'}",
            f"warnings={len(metadata.get('warnings') or [])}",
        )
    )


def main(argv: list[str] | None = None) -> int:
    """``hyperloom session breakdown``: write the deliverables of a session again from its records.

    The command line is Hyperloom 1.x's: ``--session-dir D`` (else ``$INFERENCE_OPTIMIZER_CURRENT_SESSION_DIR``),
    ``-o FILE`` for the breakdown alone in another place, ``--dry-run`` to write nothing, ``--print`` for the whole
    document; the directory may also be given as a bare word. It prints ``Wrote <path>`` and then one line on the
    session, as 1.x does, and after them the other files it wrote. Exit code 0, 1 when a write failed, 2 for a
    directory that is not there or holds no session."""
    import argparse
    import os
    import sys

    parser = argparse.ArgumentParser(
        prog="hyperloom session breakdown",
        description="Write session_breakdown.json and the other deliverables of a session from its records.",
    )
    parser.add_argument("session", nargs="?", default=None, help="The session directory")
    parser.add_argument("--session-dir", default=None, help=f"The session directory (default: ${ENV_SESSION})")
    parser.add_argument("--output", "-o", default=None, help="Write the breakdown here, and nothing into the session")
    parser.add_argument("--dry-run", action="store_true", help="Build the breakdown and print its line; write nothing")
    parser.add_argument("--print", dest="print_json", action="store_true", help="Also print the whole document")
    parser.add_argument("--verbose", "-v", action="count", default=0, help="Taken for 1.x's command line")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.session and args.session_dir:
        print("ERROR: the session directory is given twice: as a word and with --session-dir", file=sys.stderr)
        return 2
    named = args.session or args.session_dir or os.environ.get(ENV_SESSION, "").strip()
    if not named:
        print(f"ERROR: no session is named: give --session-dir, or set ${ENV_SESSION}", file=sys.stderr)
        return 2
    session_dir = Path(named).expanduser().resolve()
    if not session_dir.exists():
        print(f"ERROR: session-dir does not exist: {session_dir}", file=sys.stderr)
        return 2
    if not (session_dir / MANIFEST).is_file():
        print(f"ERROR: {session_dir} holds no session (no {MANIFEST})", file=sys.stderr)
        return 2
    others: list[Path] = []
    try:
        if args.dry_run:
            document = breakdown(Records(session_dir))
        elif args.output:
            document = breakdown(Records(session_dir))
            out = _atomic(Path(args.output).expanduser(), json.dumps(document, indent=2) + "\n")
        else:
            out, *others = write(session_dir)
            document = json.loads(out.read_text(encoding="utf-8"))
    except Exception as error:  # noqa: BLE001 - 1.x's answer to a write that failed: one line, and exit code 1
        print(f"ERROR: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    if not args.dry_run:
        print(f"Wrote {out}")
    print(summary_line(document))
    for path in others:
        print(f"Wrote {path}")
    if args.print_json:
        print(json.dumps(document, indent=2, sort_keys=True))
    return 0


__all__ = [
    "BREAKDOWN", "CURRENT_SETTING", "ENV_SESSION", "FINAL_JSON", "FINAL_MD", "LANDED_PATCH", "Records", "breakdown",
    "summary_line", "write",
]  # fmt: skip
