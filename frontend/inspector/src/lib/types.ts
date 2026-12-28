// SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Shapes of the Inspector API, as the server's watcher and session readers send them. Every record is redacted
// server-side. Documents the page renders as given (the manifest, the report, a decision's detail) stay open records.

export const STREAM_NAMES = ["decision", "metrics"] as const;
export type StreamName = (typeof STREAM_NAMES)[number];

/** A stream record; `_t` is its release time in epoch seconds. */
export interface Streamed {
  _t: number;
}
export type Cursors = Partial<Record<StreamName, number>>;

/** One line of the scheduler's decision log; `branch` is empty for a session-wide decision. */
export interface Decision extends Streamed {
  at: number;
  kind: string;
  reason: string;
  branch: string;
  detail: Record<string, unknown>;
}

export interface MemoryReading {
  used_bytes: number;
  limit_bytes: number | null;
}

export interface GpuReading {
  gfx_pct: number | null;
  vram_used_mb: number | null;
  vram_total_mb: number | null;
}

/** One reading of the machine the Inspector runs on; live only. */
export interface MetricSample extends Streamed {
  memory: MemoryReading | null;
  gpus: GpuReading[];
}

export interface StreamItems {
  decision: Decision[];
  metrics: MetricSample[];
}

export interface Clock {
  mode: "live" | "replay";
  now: number;
  start: number | null;
  end: number | null;
  speed: number;
  paused: boolean;
}

export type SchedulerState =
  "running" | "ended" | "unknown: other environment" | "unknown: unobservable scope" | "unknown: damaged pid file";

/** The newest scheduler the session recorded; `started_at` is null only for a damaged pid file. */
export interface SchedulerStatus {
  started_at: number | null;
  state: SchedulerState;
}

/** How the run ended: at the time a stop decision or the report recorded, or the last result or withdrawal of the
 *  tests requested after it once each has one; or, when its scheduler exited without either, at no recorded time, `at`
 *  being then its last activity. */
export interface RunEnd {
  at: number;
  recorded: boolean;
}

export interface RunInfo {
  session_dir: string;
  session_id: string;
  manifest: Record<string, unknown> | null;
  /** In replay, only once the clock has passed its `closed_at`. */
  report: (Record<string, unknown> & { closed_at: number }) | null;
  /** Live only; null in replay and when the session records no scheduler. */
  scheduler: SchedulerStatus | null;
  /** Live, how the run ended; null while it runs, when that cannot be told, and in replay. */
  end: RunEnd | null;
  watcher_error: string | null;
}

export interface Baseline {
  root_commit: string;
  values: Record<string, number>;
  dispersion_pct: Record<string, number>;
  threshold_pct: Record<string, number>;
  request_ids: string[];
}

export interface MergeState {
  outcome: string;
  integration_head: string;
  request_id: string | null;
  merged_commit: string | null;
  reason: string;
  at: number;
}

export interface Commit {
  commit_id: string;
  branch: string;
  parent_commit: string;
  request_id: string;
  gain_pct: number;
  fixes_correctness: boolean;
  foundation_fix: boolean;
  merged_into: string | null;
  last_merge: MergeState | null;
  merge_attempts: number;
  not_stackable: number;
  first_failed_at: number | null;
}

/** The blackboard's figures are null while the board is not shown (in replay, until it has been read at the clock). */
export interface Summary {
  /** The phase the released decisions last record the session entering: "" before the first, "prelude", "explore",
   *  "final", "resume" or "close". */
  phase: string;
  board_at: number | null;
  baseline: Baseline | null;
  commits: Commit[] | null;
  llm_usd: number | null;
  gpu_hours: number | null;
  held_card_hours: number | null;
}

export type TestState = "in_flight" | "measured" | "judged" | "withdrawn";
/** `in_flight`: requested, not measured yet, queued or running (the session does not record which); `unfinished`: the
 *  run ended before it was measured. */
export type TestHealth =
  "in_flight" | "unfinished" | "ok" | "withdrawn" | "candidate_failed" | "infra_failed" | "unclear";

export interface Judgement {
  verdict: "improved" | "flat" | "regressed" | "needs_confirm" | "blocked" | "inconclusive";
  /** The gain over the test's parent, and the bar it had to pass, in percent. */
  gain_pct: number;
  threshold_pct: number;
  /** The tests behind it: the first one, and its retest once there is one. */
  request_ids: string[];
  recorded_value: Record<string, number>;
  accuracy: "passed" | "failed" | "not_measured";
  /** The checks that kept it from `improved`. */
  refused_by: string[];
  fixes_correctness: boolean;
  foundation_fix: boolean;
  cache_states_differ: string[];
}

export interface Test {
  request_id: string;
  branch: string;
  kind: string;
  purpose: string;
  parent_commit: string;
  /** What it changes in the recipe, and what for. */
  change: string;
  state: TestState;
  requested_at: number;
  /** When its measurement ran, as its result says; null before the result or when the result does not say. */
  started_at: number | null;
  finished_at: number | null;
  measured_at: number | null;
  judged_at: number | null;
  withdrawn_at: number | null;
  withdrawal_reason: string;
  validity: string | null;
  failure_class: string | null;
  failure_reason: string | null;
  health: TestHealth;
  /** The test a retest repeats. */
  retest_of: string | null;
  /** The gate's judgement and what its commit table asks for on it; null before the gate judged the test. */
  judgement: Judgement | null;
  action: "retest" | "commit" | "request_fork" | "diagnose" | "record_only" | null;
  conclusion: string | null;
  commit_id: string | null;
}

export interface Claim {
  holder: string;
  parent_commit: string;
  status: string;
  request_id: string | null;
  acquired_at: number;
  expires_at: number;
}

export interface JudgeCall {
  call_id: number;
  at: number;
  failed: boolean;
}

/** The roles that write the blackboard besides the branches' specialists. */
export type Writer = "scheduler" | "gate" | "integrator" | "toolbox";

export interface Branch {
  branch: string;
  origin: "root" | "open" | "split";
  opened_at: number;
  stopped_at: number | null;
  stop_reason: string | null;
  /** Its specialist gave up after crashing again and again. */
  crashed_out: boolean;
  /** How many stalls it was held through. */
  probations: number;
  head_commit: string;
  /** Live and while it is open, when its specialist last wrote its process log or its dsh session log. */
  last_output_at: number | null;
}

/** `target` forked from `source` at `commit`, or `source`'s `commit` merged into `target`. */
export interface BranchEdge {
  source: string;
  target: string;
  kind: "fork" | "merge";
  commit: string;
  at: number;
}

export interface Graph {
  writers: Writer[];
  branches: Branch[];
  edges: BranchEdge[];
}

/** A test on its branch's lane, waiting from its request (`queued`) to `start`, then running to `end`: a measured test
 *  from its measurement's start to its finish; one whose result does not say, or that was withdrawn, from its request
 *  to its measurement or withdrawal; one in flight from its request to the clock, a test requested after the run's end
 *  included; one the run left unfinished to the run's end. */
export interface TestBar {
  request_id: string;
  branch: string;
  queued: number;
  start: number;
  end: number;
  health: TestHealth;
}

/** A phase the scheduler entered, until the next began; `end` is null for the current one. */
export interface PhaseBand {
  phase: string;
  start: number;
  end: number | null;
}

export interface Timeline {
  bars: TestBar[];
  bands: PhaseBand[];
}

/** One specialist run as the agent runner sampled it. */
export interface SpecialistResources {
  kind: "specialist_resources";
  task_id: string;
  backend: string;
  location: string;
  gpus: number;
  wall_seconds: number;
  peak_rss_bytes: number;
  cpu_seconds: number;
  concurrent_specialists_at_start: number;
  ended_by: string;
  ts_unix: number;
}

/** The container's last reading; its peaks and kill count cover the run up to it. */
export interface ContainerResources {
  kind: "container_resources";
  memory_max_bytes: number | null;
  memory_peak_bytes: number | null;
  oom_kill: number | null;
  cpu_quota_us: number | null;
  cpu_period_us: number | null;
  max_concurrent_specialists: number;
  ts_unix: number;
}

export interface AgentResources {
  specialists: SpecialistResources[];
  container: ContainerResources | null;
  /** Why there are no samples when the runner's file is there and cannot be read. */
  unreadable: string | null;
}

/** One measured round of a test that succeeded; `metrics` keeps the names of the round's report.json. */
export interface RoundPoint {
  request_id: string;
  branch: string;
  concurrency: number | null;
  metrics: Record<string, number>;
}

/** What the gate grades on: the session's metric, the root's baseline in it (null until PRELUDE measured it). */
export interface GradedGain {
  metric: string;
  baseline: number | null;
}

/** Tokens by how they are billed; `input` is the uncached prompt only. */
export interface TokenCounts {
  input: number;
  output: number;
  cache_read: number;
  cache_write: number;
  cache_write_1h: number;
}

export type UsageSource = "specialist" | "judge" | "resolver" | "critic" | "scorer" | "curator";

/** What one source's LLM spent for one branch ("" for the scheduler's own); unpriced rows add tokens, no dollars. */
export interface UsageTotal {
  branch: string;
  source: UsageSource;
  rows: number;
  unpriced_rows: number;
  cost_usd: number;
  tokens: TokenCounts;
}

export interface Badge {
  level: "error" | "warning" | "info";
  text: string;
}

/** `/api/snapshot` without streams, as the SSE `view` event sends it. */
export interface View {
  version: number;
  clock: Clock;
  run: RunInfo;
  summary: Summary;
  tests: Test[];
  /** Null in replay: the session keeps only each claim's current state. */
  claims: Claim[] | null;
  judge_calls: JudgeCall[];
  graph: Graph;
  timeline: Timeline;
  points: RoundPoint[];
  /** Null while the blackboard or the manifest is not shown. */
  gain: GradedGain | null;
  usage: UsageTotal[];
  agent_resources: AgentResources;
  badges: Badge[];
  artifact_count: number;
  /** Where the artifact list stops when the session holds more files than the index lists; null when it is whole. */
  artifacts_cut_at: number | null;
  released: Record<StreamName, number>;
}

export interface Snapshot extends View {
  streams: StreamItems;
}

export interface Artifact {
  path: string;
  /** Null for a repository, listed as one entry. */
  size: number | null;
  mtime: number;
  type: string;
  /** The large subtree (more than 200 files) the file sits in; such files collapse into one tree entry. */
  bulk?: string;
}

/** `/api/diff`: rows are [tag, line a, text a, line b, text b]; a "hunk" row separates hunks. */
export type DiffRow = [string, number | null, string, number | null, string];
export interface DiffPayload {
  a: string;
  b: string;
  rows: DiffRow[];
  identical: boolean;
}

/** `/api/conversation`: one exchange of the judge's log. */
export interface JudgeConversation {
  call_id: number;
  at: number;
  prompt: string;
  reply: string;
  error: string;
}

export interface ArtifactPayload {
  path: string;
  type: string;
  mode: "json" | "jsonl" | "text" | "meta";
  size: number;
  mtime: number;
  note?: string;
  data?: unknown;
  rows?: Record<string, unknown>[];
  offset?: number;
  total?: number;
  text?: string;
  start?: number;
  end?: number;
  truncated?: boolean;
  [key: string]: unknown;
}

/** What "Explain this" names (POST /api/ask `item`): a test by request id, a branch by name, a commit by id, a decision
 * by its place in the decision stream and a judge call by its number. The server looks it up at the clock. */
export interface ItemRef {
  kind: "test" | "branch" | "commit" | "decision" | "judge_call";
  id: string;
}

/** A narration or an answer; times are epoch seconds, `clock` the session time it describes. */
export interface NarratorEntry {
  id: string;
  kind: "narration" | "answer";
  clock: number;
  written_at: number;
  duration_sec: number;
  model: string;
  text: string;
  /** "" when none was pinned or asked. */
  focus: string;
  question: string;
  /** The item an answer explains (null for a plain question or a narration), and the name the server gave it. */
  item: ItemRef | null;
  label: string;
}

/** GET /api/narrator: whether the Inspector was started with --narrate, and the entries at or before the clock. */
export interface NarratorStatus {
  available: boolean;
  reason: string | null;
  model: string | null;
  entries: NarratorEntry[];
}
