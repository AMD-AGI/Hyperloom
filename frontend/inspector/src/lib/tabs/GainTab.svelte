<!-- SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc. -->
<!-- SPDX-License-Identifier: MIT -->
<!-- Each commit's gain over its parent commit as the gate graded it, in the order it graded them, in the session's
  metric; a merged commit is drawn solid. A bar opens the commit's test. -->
<script lang="ts">
  import { fmtNum } from "../format";
  import { fmtGain, gainRange, gainRows, gainTitle } from "../gain";
  import type { InspectorStore } from "../store.svelte";
  import type { UiState } from "../ui.svelte";

  let { store, ui }: { store: InspectorStore; ui: UiState } = $props();

  const H = 220;
  const [LEFT, RIGHT, TOP, BOTTOM] = [48, 12, 14, 30];

  let width = $state(0);
  const gain = $derived(store.view!.gain);
  const rows = $derived(gain ? gainRows(store.view!, ui.filter) : []);
  const [lo, hi] = $derived(gainRange(rows));
  const W = $derived(Math.max(300, width));
  const slot = $derived((W - LEFT - RIGHT) / Math.max(rows.length, 1));
  const bar = $derived(Math.min(slot * 0.7, 56));
  const Y = (v: number) => TOP + ((hi - v) / (hi - lo || 1)) * (H - TOP - BOTTOM);
</script>

{#if !gain}
  <p class="muted">The blackboard or the run's manifest is not shown yet.</p>
{:else}
  <p class="muted" data-testid="gain-metric">
    Graded gain per commit in <b>{gain.metric}</b> · baseline
    {gain.baseline == null ? "not measured yet" : fmtNum(gain.baseline)} · {rows.length} commit(s){ui.filter
      ? ` on ${ui.filter}`
      : ""} · solid: merged
  </p>
  <div class="chart" bind:clientWidth={width}>
    <svg viewBox="0 0 {W} {H}" width={W} height={H} data-testid="gain-chart">
      {#if !rows.length}
        <text x="10" y="20" class="dim">no commit yet</text>
      {:else}
        <line class="zero" x1={LEFT} x2={W - RIGHT} y1={Y(0)} y2={Y(0)} />
        <text class="dim" x={LEFT - 4} y={Y(hi) + 3} text-anchor="end">{fmtGain(hi)}</text>
        <text class="dim" x={LEFT - 4} y={Y(0) + 3} text-anchor="end">0%</text>
        {#if lo < 0}<text class="dim" x={LEFT - 4} y={Y(lo) + 3} text-anchor="end">{fmtGain(lo)}</text>{/if}
        {#each rows as c, i (c.commit_id)}
          {@const x = LEFT + i * slot + (slot - bar) / 2}
          <rect
            class="bar"
            class:down={c.gain_pct < 0}
            class:open={!c.merged_into}
            data-testid="gain-bar"
            {x}
            y={Math.min(Y(c.gain_pct), Y(0))}
            width={bar}
            height={Math.max(1, Math.abs(Y(c.gain_pct) - Y(0)))}
            role="button"
            tabindex="-1"
            onclick={() => ui.select({ kind: "test", id: c.request_id })}
            onkeydown={() => {}}
          >
            <title>{gainTitle(c, gain.metric)}</title>
          </rect>
          <text class="dim" x={x + bar / 2} y={H - BOTTOM + 13} text-anchor="middle">{c.branch}</text>
          <text class="dim" x={x + bar / 2} y={H - BOTTOM + 25} text-anchor="middle">{c.commit_id.slice(0, 8)}</text>
        {/each}
      {/if}
    </svg>
  </div>
{/if}

<style>
  p {
    margin: 0.4rem 0;
    font-size: 12px;
  }
  .chart {
    width: 100%;
  }
  svg {
    display: block;
  }
  .dim {
    fill: var(--muted);
    font-size: 10px;
  }
  .zero {
    stroke: var(--line);
  }
  .bar {
    fill: var(--ok);
    stroke: var(--ok);
    cursor: pointer;
  }
  .bar.down {
    fill: var(--failed);
    stroke: var(--failed);
  }
  .bar.open {
    fill-opacity: 0.25;
  }
</style>
