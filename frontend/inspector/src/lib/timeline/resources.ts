// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// What the page says of memory and GPU readings, a missing one never taken for a figure, and what the strip says when it
// has no samples in its range.

import { fmtBytes, fmtNum } from "../format";
import type { GpuReading, SchedulerState } from "../types";

/** The mean GFX use of the cards that have a reading, 0 being one; null when none has. */
export function meanGfx(gpus: GpuReading[]): number | null {
  const read = gpus.flatMap((g) => g.gfx_pct ?? []);
  return read.length ? read.reduce((a, b) => a + b, 0) / read.length : null;
}

/** A card's VRAM in GiB, `12/192G`, with a dash for a figure that was not read. */
export function vramLabel({ vram_used_mb: used, vram_total_mb: total }: GpuReading): string {
  const gib = (mb: number | null) => fmtNum(mb == null ? null : mb / 1024, 0);
  return `${gib(used)}/${gib(total)}G`;
}

/** A memory limit. Without one it is `no limit` only when *read*, that is when the memory figures beside it were read:
 *  the readers give null for an unlimited container and for one whose limit they could not read. */
export function limitLabel(limit: number | null | undefined, read: boolean): string {
  return limit == null && read ? "no limit" : fmtBytes(limit);
}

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
