// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// What the header says of the run as a whole: whether its scheduler runs, and when the run ended.

import { fmtTime } from "./format";
import type { RunInfo } from "./types";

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
