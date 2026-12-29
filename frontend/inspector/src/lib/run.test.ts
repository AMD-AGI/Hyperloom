// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

import { describe, expect, it } from "vitest";
import { fmtTime } from "./format";
import { runEnd, runFacts, schedulerStatus } from "./run";
import type { RunEnd, RunInfo, SchedulerState } from "./types";

const run = (state: SchedulerState | null, end: RunEnd | null = null): RunInfo => ({
  session_dir: "/s",
  session_id: "s",
  manifest: null,
  report: null,
  scheduler: state == null ? null : { started_at: state === "unknown: damaged pid file" ? null : 100, state },
  end,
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
    expect(schedulerStatus(run("ended", { at: 200, recorded: true }), false).text).toBe("ended");
    expect(runEnd(run("ended", { at: 200, recorded: true }), false).text).toBe(fmtTime(200));
  });
  it("says a scheduler that exited without a stop or report ended at no recorded time", () => {
    expect(runEnd(run("ended", { at: 200, recorded: false }), false).text).toBe(
      `ended, time not recorded (last activity ${fmtTime(200)})`,
    );
  });
  it("says a replay reads no scheduler, and shows the report's close once the clock passed it", () => {
    expect(schedulerStatus(run(null), true).text).toBe("not read in a replay");
    expect(runEnd(run(null), true).text).toBe("not reached at the clock");
    expect(runEnd({ ...run(null), report: { closed_at: 50 } }, true).text).toMatch(/^report closed /);
  });
});

describe("run facts", () => {
  it("shows the manifest's and the report's times as times, the rest as written", () => {
    const facts = new Map(
      runFacts(
        {
          ...run("ended"),
          manifest: { started_at: 1000, deadline: 4600, metric: "output_throughput" },
          report: { closed_at: 4000, stop_reason: "time_exhausted" },
        },
        null,
      ),
    );
    expect([facts.get("started_at"), facts.get("deadline"), facts.get("report closed_at")]).toEqual(
      [1000, 4600, 4000].map((t) => fmtTime(t)),
    );
    expect([facts.get("metric"), facts.get("report stop_reason")]).toEqual(["output_throughput", "time_exhausted"]);
  });
});
