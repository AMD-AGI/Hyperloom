<!-- SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc. -->
<!-- SPDX-License-Identifier: MIT -->
<!-- The run's facts, folded: its manifest, its report once written, and what the agent runner sampled. -->
<script lang="ts">
  import { slide } from "svelte/transition";
  import { fmtBytes, fmtDur, fmtNum, fmtTime } from "./format";
  import { ms } from "./motion";
  import DataTable from "./tabs/DataTable.svelte";
  import type { Col } from "./tabs/rows";
  import type { SpecialistResources, View } from "./types";

  let { view }: { view: View } = $props();

  let open = $state(false);

  const flat = (v: unknown): string =>
    v && typeof v === "object"
      ? Object.entries(v)
          .map(([k, x]) => `${k}=${x && typeof x === "object" ? JSON.stringify(x) : x}`)
          .join("  ")
      : String(v);

  const rows = $derived.by(() => {
    const { run, summary } = view;
    const out: [string, string][] = [["session dir", run.session_dir]];
    for (const [k, v] of Object.entries(run.manifest ?? {})) out.push([k, flat(v)]);
    if (run.scheduler) out.push(["scheduler started", fmtTime(run.scheduler.started_at)]);
    if (summary.baseline) out.push(["baseline", flat(summary.baseline.values)]);
    if (run.report) {
      for (const k of ["closed_at", "stop_reason", "error"]) out.push([`report ${k}`, flat(run.report[k])]);
      const final = run.report.final;
      if (final && typeof final === "object" && "reason" in final) out.push(["final choice", String(final.reason)]);
    }
    return out;
  });
  const resources = $derived(view.agent_resources);
  const container = $derived(resources.container);
  const cols: Col<SpecialistResources>[] = [
    { head: "time", text: (r) => fmtTime(r.ts_unix) },
    { head: "run", text: (r) => r.task_id, cls: "mono" },
    { head: "backend", text: (r) => r.backend },
    { head: "GPUs", text: (r) => r.gpus },
    { head: "wall", text: (r) => fmtDur(r.wall_seconds) },
    { head: "peak memory", text: (r) => fmtBytes(r.peak_rss_bytes) },
    { head: "CPU s", text: (r) => fmtNum(r.cpu_seconds, 0) },
    { head: "ended by", text: (r) => r.ended_by },
  ];
</script>

<button class="toggle" aria-expanded={open} onclick={() => (open = !open)} data-testid="run-info">
  <span class="chev" class:open>▸</span> Run information
</button>
{#if open}
  <div transition:slide={{ duration: ms(200) }}>
    <div class="grid">
      {#each rows as [k, v], i (i)}
        <span class="muted">{k}</span><span class="mono">{v}</span>
      {/each}
    </div>
    <h4 class="muted">Agent resources</h4>
    {#if container}
      <p class="mono" data-testid="container-resources">
        container: memory peak {fmtBytes(container.memory_peak_bytes)} of {container.memory_max_bytes == null
          ? "no limit"
          : fmtBytes(container.memory_max_bytes)}, {container.oom_kill ?? "?"} OOM kills, at most {container.max_concurrent_specialists}
        specialists at once ({fmtTime(container.ts_unix)})
      </p>
    {/if}
    {#if resources.specialists.length}
      <DataTable testid="specialist-resources" rows={resources.specialists} {cols} />
    {:else}
      <p class="muted">The agent runner has sampled no specialist run.</p>
    {/if}
  </div>
{/if}

<style>
  .toggle {
    margin-top: 6px;
    padding: 0;
    border: 0;
    background: none;
    color: var(--muted);
    font: inherit;
    cursor: pointer;
  }
  .chev {
    display: inline-block;
    transition: transform 0.2s ease-out;
  }
  .chev.open {
    transform: rotate(90deg);
  }
  .grid {
    display: grid;
    grid-template-columns: max-content 1fr;
    gap: 2px 12px;
    margin-top: 6px;
  }
  .mono {
    font-family: var(--mono);
    font-size: 12px;
    word-break: break-word;
  }
  .muted {
    color: var(--muted);
  }
  h4 {
    margin: 0.6rem 0 0.2rem;
    font-size: 12px;
  }
  p {
    margin: 0.2rem 0;
  }
</style>
