// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

import { describe, expect, it } from "vitest";
import { runEnd, schedulerStatus } from "./run";
import type { RunInfo, SchedulerState } from "./types";

const run = (state: SchedulerState | null, ended_at: number | null = null): RunInfo => ({
  session_dir: "/s",
  session_id: "s",
  manifest: null,
  report: null,
  scheduler: state == null ? null : { started_at: state === "unknown: damaged pid file" ? null : 100, state },
  ended_at,
  watcher_error: null,
});

describe("scheduler status and run end", () => {
  it("shows an unknown state as unknown with its reason, never as ended", () => {
    for (const state of ["unknown: other environment", "unknown: unobservable scope", "unknown: damaged pid file"]) {
      const s = schedulerStatus(run(state as SchedulerState), false);
      expect(s.text).toBe(`unknown (${state.slice("unknown: ".length)})`);
      expect(s.text).not.toMatch(/ended/);
      expect(runEnd(run(state as SchedulerState), false).text).toBe("cannot tell");
    }
  });
  it("tells a running run from an ended one", () => {
    expect(schedulerStatus(run("running"), false).text).toMatch(/^running since /);
    expect(runEnd(run("running"), false).text).toBe("still running");
    expect(schedulerStatus(run("ended", 200), false).text).toBe("ended");
    expect(runEnd(run("ended", 200), false).text).not.toBe("still running");
  });
  it("says a replay reads no scheduler, and shows the report's close once the clock passed it", () => {
    expect(schedulerStatus(run(null), true).text).toBe("not read in a replay");
    expect(runEnd(run(null), true).text).toBe("not reached at the clock");
    expect(runEnd({ ...run(null), report: { closed_at: 50 } }, true).text).toMatch(/^report closed /);
  });
});
