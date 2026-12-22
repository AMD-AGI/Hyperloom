# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A plain-text digest of the view at the clock, for the narrator's LLM.

It reads only the watcher's snapshot, which holds nothing later than the clock: the blackboard as it stood then, the
decisions and judge calls released by then and, in replay, the report only once it was written. The snapshot is
masked already; the digest is masked again and capped, since it goes into a prompt.
"""

from __future__ import annotations

import datetime as dt
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from hyperloom.inspector.redact import redact_text

MAX_CHARS = 24_000
LINE = 240
_DECISIONS, _FINISHED, _EARLIER_TEXT = 25, 12, 1500
_REPLAY = "replay"
_IN_FLIGHT, _UNFINISHED = "in_flight", "unfinished"
#: What a test's health adds to its state; a test in flight may still wait in the queue, so the time since its request
#: is not how long it has run.
_HEALTH = {
    "ok": "",
    _IN_FLIGHT: ", queued or running (the session does not record which)",
    _UNFINISHED: ", unfinished: the run ended before it was measured",
}


def ymd_hms(t: float | None) -> str:
    return "?" if t is None else dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def ago(t: float | None, clock: float) -> str:
    if t is None:
        return "?"
    sec = max(0, int(clock - t))
    return f"{sec}s ago" if sec < 90 else f"{sec // 60}m ago" if sec < 5400 else f"{sec / 3600:.1f}h ago"


def clip(text: Any, n: int = LINE) -> str:
    text = " ".join(compact(text).split())
    return text if len(text) <= n else text[: n - 1] + "…"


def compact(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, default=str, separators=(",", ":"))


def short(commit_or_request: str | None) -> str:
    return (commit_or_request or "")[:12]


def clock_of(view: Mapping) -> float:
    return float(view["clock"]["now"])


def test_line(test: Mapping, clock: float, room: int = 160) -> str:
    """One test: where it ran, what it was for, how it went and when, then why and what it changed, each in *room*."""
    end = test["measured_at"] or test["withdrawn_at"]
    line = f"test {short(test['request_id'])} on {test['branch']} ({test['kind']}, {test['purpose']}): {test['state']}"
    line += _HEALTH.get(test["health"], f", {test['health']}")
    line += f", requested {ago(test['requested_at'], clock)}" + (f", ended {ago(end, clock)}" if end else "")
    if test["conclusion"]:
        line += f", concluded {test['conclusion']}" + (f" as {short(test['commit_id'])}" if test["commit_id"] else "")
    if test["verdict"]:
        line += f", {test['verdict']} at {test['gain_pct']:+.2f}% over its parent"
    why = test["failure_reason"] or test["withdrawal_reason"]
    return line + (f": {clip(why, room)}" if why else "") + f"; its change: {clip(test['change'], room)}"


def branch_line(branch: Mapping, clock: float, room: int = 120) -> str:
    line = f"branch {branch['branch']} ({branch['origin']}, opened {ago(branch['opened_at'], clock)})"
    line += f", head {short(branch['head_commit'])}"
    if branch["stopped_at"] is not None:
        line += f", stopped {ago(branch['stopped_at'], clock)}: {clip(branch['stop_reason'] or '', room)}"
    if branch["crashed_out"]:
        line += ", its specialist gave up after crashing again and again"
    if branch["probations"]:
        line += f", held through {branch['probations']} stalls"
    if branch["last_output_at"] is not None:
        line += f", its specialist last wrote its process or dsh session log {ago(branch['last_output_at'], clock)}"
    return line


def commit_line(commit: Mapping, metric: str) -> str:
    line = f"commit {short(commit['commit_id'])} on {commit['branch']}: {commit['gain_pct']:+.2f}% {metric}"
    line += f" over {short(commit['parent_commit'])} (test {short(commit['request_id'])})"
    if commit["merged_into"]:
        return line + f", merged into {short(commit['merged_into'])}"
    merge = commit["last_merge"]
    return line + (f", last merge {merge['outcome']}: {clip(merge['reason'], 120)}" if merge else ", not merged")


def decision_line(decision: Mapping, clock: float, room: int = 200) -> str:
    where = f" [{decision['branch']}]" if decision["branch"] else ""
    line = f"{ago(decision['at'], clock)} {decision['kind']}{where}: {clip(decision['reason'], room)}"
    held = decision["detail"].get("held")
    return line + (f"; orders refused, by branch: {clip(held, room)}" if held else "")


def _run(view: Mapping) -> list[str]:
    run, clock = view["run"], view["clock"]
    lines = [f"Session {run['session_id']} ({clock['mode']}); clock {ymd_hms(clock['now'])} UTC"]
    if clock["mode"] == _REPLAY:
        lines[0] += f", replayed from {ymd_hms(clock['start'])} to {ymd_hms(clock['end'])}"
    manifest = run["manifest"]
    if manifest is not None:
        settings, workload = manifest["settings"], manifest["settings"]["workload"]
        lines += [
            f"Workload: {workload['model']} on {workload['framework']}, {workload['gpu_type']} TP={workload['tp']} "
            f"EP={workload['ep']}, concurrency {workload['conc']}, {workload['precision']}",
            f"Optimizes {manifest['metric']}; started {ago(manifest['started_at'], clock['now'])}, deadline "
            f"{ymd_hms(manifest['deadline'])} UTC; caps {compact(settings['caps'])}",
        ]
    if run["scheduler"] is not None:
        lines.append(f"Scheduler: {run['scheduler']['state']}")
    end = run["end"]
    if end is not None and end["recorded"]:
        lines.append(f"The run ended {ago(end['at'], clock['now'])}")
    elif end is not None:
        lines.append(f"The run ended at a time not recorded; its last activity was {ago(end['at'], clock['now'])}")
    if run["report"] is not None:
        lines.append(f"Report written {ago(run['report']['closed_at'], clock['now'])}")
    return lines


def _state(view: Mapping) -> list[str]:
    summary, gain = view["summary"], view["gain"]
    lines = [f"Phase {summary['phase'] or 'not started'}"]
    if summary["board_at"] is None:
        lines.append("The blackboard is not shown at this clock yet.")
    else:
        lines.append(
            f"Spent ${summary['llm_usd']:.2f} on LLMs, {summary['gpu_hours']:.2f} GPU hours, "
            f"{summary['held_card_hours']:.2f} held card hours"
        )
    if gain is not None and gain["baseline"] is not None:
        lines.append(f"Baseline {gain['metric']} {gain['baseline']:.6g}")
    lines += [f"Badge ({badge['level']}): {badge['text']}" for badge in view["badges"]]
    container = view["agent_resources"]["container"]
    if container is not None and container["oom_kill"]:
        lines.append(f"The container's OOM killer fired {container['oom_kill']} times")
    return lines


def _tests(view: Mapping) -> list[str]:
    tests, clock = view["tests"], clock_of(view)
    counts = Counter(f"{t['state']}/{t['health']}" for t in tests)
    lines = ["Tests: " + (", ".join(f"{key} {n}" for key, n in sorted(counts.items())) or "none")]
    lines += ["In flight: " + test_line(t, clock) for t in tests if t["health"] == _IN_FLIGHT]
    lines += ["Unfinished: " + test_line(t, clock) for t in tests if t["health"] == _UNFINISHED]
    done = sorted(
        (t for t in tests if t["state"] != _IN_FLIGHT), key=lambda t: t["measured_at"] or t["withdrawn_at"] or 0
    )
    return lines + ["Ended: " + test_line(t, clock) for t in done[-_FINISHED:]]


def _commits(view: Mapping) -> list[str]:
    commits, gain = view["summary"]["commits"], view["gain"]
    metric = gain["metric"] if gain is not None else "the session's metric"
    return [commit_line(c, metric) for c in commits or ()]


def _decisions(view: Mapping) -> list[str]:
    decisions, clock = view["streams"]["decision"], clock_of(view)
    lines = [f"{len(decisions)} decisions so far; the last {min(len(decisions), _DECISIONS)}:"] if decisions else []
    return lines + ["  " + decision_line(d, clock) for d in decisions[-_DECISIONS:]]


def _judge_and_spend(view: Mapping) -> list[str]:
    calls, clock = view["judge_calls"], clock_of(view)
    lines = []
    if calls:
        failed = sum(c["failed"] for c in calls)
        lines.append(f"Judge calls: {len(calls)}, {failed} failed, the last {ago(calls[-1]['at'], clock)}")
    for usage in view["usage"]:
        who = usage["branch"] or "the scheduler"
        tokens = usage["tokens"]
        lines.append(
            f"LLM {usage['source']} for {who}: ${usage['cost_usd']:.2f} over {usage['rows']} usage rows "
            f"({usage['unpriced_rows']} unpriced), {tokens['input']} input, {tokens['output']} output, "
            f"{tokens['cache_read']} cache-read tokens"
        )
    return lines


def _earlier(entries: Sequence[Mapping], clock: float) -> list[str]:
    lines = []
    for entry in entries:
        head = f"{'Narration' if entry['kind'] == 'narration' else 'Answer'} at {ymd_hms(entry['clock'])}"
        head += f" ({ago(entry['clock'], clock)})" + (
            f", Q: {clip(entry['question'], 300)}" if entry["question"] else ""
        )
        lines += [head, clip(entry["text"], _EARLIER_TEXT)]
    return lines


def build(view: Mapping, earlier: Sequence[Mapping] = ()) -> str:
    """The digest of *view* (a snapshot with its streams); *earlier* are prior narrations and answers, oldest first,
    none later than the view's clock."""
    sections = [
        ("Run", _run(view)),
        ("State", _state(view)),
        ("Branches", [branch_line(b, clock_of(view)) for b in view["graph"]["branches"]]),
        ("Tests", _tests(view)),
        ("Commits", _commits(view)),
        ("The scheduler's decisions", _decisions(view)),
        ("Judge and LLM spend", _judge_and_spend(view)),
        ("Earlier narration and questions", _earlier(earlier, clock_of(view))),
    ]
    text = redact_text("\n\n".join(f"## {title}\n" + "\n".join(lines) for title, lines in sections if lines))
    return text if len(text) <= MAX_CHARS else text[: MAX_CHARS - 40] + "\n[digest truncated]"
