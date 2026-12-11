// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// How a test's health and a branch's state are coloured. Each tone is a colour in app.css (`--<tone>`) and a text
// class (`h-<tone>`).

import type { Branch, TestHealth } from "./types";

export type Tone = "ok" | "running" | "cancelled" | "failed" | "crashed" | "stalled" | "idle";

const TEST_TONE: Record<TestHealth, Tone> = {
  running: "running",
  ok: "ok",
  withdrawn: "cancelled",
  candidate_failed: "failed",
  infra_failed: "crashed",
  unclear: "stalled",
};

export const testTone = (health: TestHealth): Tone => TEST_TONE[health];
export const toneColor = (tone: Tone): string => `var(--${tone})`;
export const toneClass = (tone: Tone): string => `h-${tone}`;

/** Where a branch stands: still open, open with a specialist gone quiet, stopped, or given up after crashing. */
export type BranchStatus = "open" | "silent" | "stopped" | "crashed out";

const BRANCH_TONE: Record<BranchStatus, Tone> = {
  open: "running",
  silent: "stalled",
  stopped: "idle",
  "crashed out": "crashed",
};

export function branchStatus(b: Branch): BranchStatus {
  if (b.crashed_out) return "crashed out";
  if (b.stopped_at != null) return "stopped";
  return b.silent ? "silent" : "open";
}

export const branchTone = (b: Branch): Tone => BRANCH_TONE[branchStatus(b)];
