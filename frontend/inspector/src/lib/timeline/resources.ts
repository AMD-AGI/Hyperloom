// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// What the memory and GPU strip says when it has no samples in its range.

import type { SchedulerState } from "../types";

export interface SampleContext {
  replay: boolean;
  /** The state of the run's newest scheduler, live; null when there is none to tell. */
  scheduler: SchedulerState | null;
  /** Live, whether the run has ended. */
  ended: boolean;
}

/** Why the strip is empty: the Inspector samples its own machine, live only, and not when the run is elsewhere. */
export function noSamplesNote({ replay, scheduler, ended }: SampleContext): string {
  if (replay) return "no host metrics in a replay (this machine is sampled only while an Inspector runs live)";
  if (scheduler === "unknown: other environment")
    return "the run's scheduler is in another environment, so this machine's figures would not be the run's";
  if (ended) return "the run ended before this Inspector sampled anything (samples are kept only while one runs live)";
  return "waiting for samples";
}
