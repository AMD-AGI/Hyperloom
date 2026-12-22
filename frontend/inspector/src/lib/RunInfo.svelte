<!-- SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc. -->
<!-- SPDX-License-Identifier: MIT -->
<!-- The run's facts, folded: its manifest, its report once written, and what the agent runner sampled. -->
<script lang="ts">
  import { slide } from "svelte/transition";
  import { fmtBytes, fmtDur, fmtNum, fmtTime } from "./format";
  import { ms } from "./motion";
  import { runFacts } from "./run";
  import DataTable from "./tabs/DataTable.svelte";
  import type { Col } from "./tabs/rows";
  import { limitLabel } from "./timeline/resources";
  import type { SpecialistResources, View } from "./types";

  let { view }: { view: View } = $props();

  let open = $state(false);

  const rows = $derived(runFacts(view.run, view.summary.baseline));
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
        container: memory peak {fmtBytes(container.memory_peak_bytes)} of {limitLabel(
          container.memory_max_bytes,
          container.memory_peak_bytes != null || container.oom_kill != null,
        )}, {container.oom_kill ?? "?"} OOM kills, at most {container.max_concurrent_specialists}
        specialists at once ({fmtTime(container.ts_unix)})
      </p>
    {/if}
    {#if resources.specialists.length}
      <DataTable testid="specialist-resources" rows={resources.specialists} {cols} />
    {:else if resources.unreadable}
      <p class="muted" data-testid="resources-unreadable">{resources.unreadable}</p>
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
