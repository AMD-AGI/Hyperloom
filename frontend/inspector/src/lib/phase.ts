// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// One colour per session phase, shared by the replay scrubber and the timeline's phase bands.

/** The phases the scheduler's decision log records a run entering; each has a `--phase-*` colour in app.css. */
const PHASES = new Set(["prelude", "explore", "final", "resume", "close"]);

/** The CSS colour of *phase*; neutral for any other name and for the unnamed time before the first phase. */
export function phaseColor(phase: string | null | undefined): string {
  if (!phase || !PHASES.has(phase)) return "var(--phase-other)";
  return `var(--phase-${phase})`;
}
