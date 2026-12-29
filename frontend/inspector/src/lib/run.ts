// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// What the header says of the run as a whole: whether its scheduler runs, when the run ended, and its facts.

import { fmtTime } from "./format";
import type { Baseline, RunInfo } from "./types";

export interface Status {
  text: string;
  /** A text class from app.css. */
  cls: string;
}

const UNKNOWN = "unknown: ";

/** The newest scheduler's state. An unknown state is shown as unknown with its reason, never as ended. */
export function schedulerStatus(run: RunInfo, replay: boolean): Status {
  if (replay) return { text: "not read in a replay", cls: "muted" };
  const s = run.scheduler;
  if (s == null) return { text: "none recorded", cls: "muted" };
  if (s.state === "running") return { text: `running since ${fmtTime(s.started_at)}`, cls: "h-ok" };
  if (s.state === "ended") return { text: "ended", cls: "h-idle" };
  return { text: `unknown (${s.state.slice(UNKNOWN.length)})`, cls: "h-stalled" };
}

/** When the run ended, or why that is not shown. */
export function runEnd(run: RunInfo, replay: boolean): Status {
  if (run.end?.recorded) return { text: fmtTime(run.end.at), cls: "" };
  if (run.end) return { text: `ended, time not recorded (last activity ${fmtTime(run.end.at)})`, cls: "muted" };
  if (replay)
    return run.report
      ? { text: `report closed ${fmtTime(run.report.closed_at)}`, cls: "" }
      : { text: "not reached at the clock", cls: "muted" };
  if (run.scheduler?.state.startsWith(UNKNOWN)) return { text: "cannot tell", cls: "muted" };
  return { text: "still running", cls: "h-running" };
}

/** The fields of the manifest and the report that are epoch seconds. */
const TIMES = new Set(["started_at", "deadline", "closed_at"]);

const flat = (v: unknown): string =>
  v && typeof v === "object"
    ? Object.entries(v)
        .map(([k, x]) => `${k}=${x && typeof x === "object" ? JSON.stringify(x) : x}`)
        .join("  ")
    : String(v);

const fact = (key: string, v: unknown): string => (TIMES.has(key) && typeof v === "number" ? fmtTime(v) : flat(v));

/** Run information's rows: the session directory, the manifest, the scheduler's start, the baseline and the report. */
export function runFacts(run: RunInfo, baseline: Baseline | null): [string, string][] {
  const out: [string, string][] = [["session dir", run.session_dir]];
  for (const [k, v] of Object.entries(run.manifest ?? {})) out.push([k, fact(k, v)]);
  if (run.scheduler) out.push(["scheduler started", fmtTime(run.scheduler.started_at)]);
  if (baseline) out.push(["baseline", flat(baseline.values)]);
  if (run.report) {
    for (const k of ["closed_at", "stop_reason", "error"]) out.push([`report ${k}`, fact(k, run.report[k])]);
    const final = run.report.final;
    if (final && typeof final === "object" && "reason" in final) out.push(["final choice", String(final.reason)]);
  }
  return out;
}
