<!-- SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc. -->
<!-- SPDX-License-Identifier: MIT -->
<!-- Output throughput against the picked latency for every measured round of a test that succeeded; upper left is
  better. A point opens its test. A round records no unit: its output is tokens, or images for an xdit workload. -->
<script lang="ts">
  import { fmtNum } from "../format";
  import { defaultLatency, latencyKeys, scatterPoints, THROUGHPUT, tickDigits } from "../latency";
  import type { InspectorStore } from "../store.svelte";
  import type { UiState } from "../ui.svelte";

  let { store, ui }: { store: InspectorStore; ui: UiState } = $props();

  const H = 260;
  const [LEFT, RIGHT, TOP, BOTTOM] = [56, 12, 10, 34];
  const TICKS = [0, 0.25, 0.5, 0.75, 1];

  let width = $state(0);
  let picked = $state<string | null>(null);
  const keys = $derived(latencyKeys(store.view!.points));
  const latency = $derived(picked != null && keys.includes(picked) ? picked : defaultLatency(keys));
  const pts = $derived(latency == null ? [] : scatterPoints(store.view!.points, latency, ui.filter));
  const W = $derived(Math.max(300, width));
  const span = (vals: number[]): [number, number] => [Math.min(...vals) * 0.95, Math.max(...vals) * 1.05];
  const [xlo, xhi] = $derived(span(pts.map((p) => p.latency)));
  const [ylo, yhi] = $derived(span(pts.map((p) => p.throughput)));
  const X = (v: number) => LEFT + ((v - xlo) / (xhi - xlo || 1)) * (W - LEFT - RIGHT);
  const Y = (v: number) => H - BOTTOM - ((v - ylo) / (yhi - ylo || 1)) * (H - TOP - BOTTOM);
</script>

<p class="muted">
  {pts.length} measured round(s){ui.filter ? ` on ${ui.filter}` : ""}: {THROUGHPUT} (output/s) against
  <select bind:value={() => latency, (v) => (picked = v)} data-testid="latency-pick" disabled={!keys.length}>
    {#each keys as k (k)}<option value={k}>{k}</option>{/each}
  </select>
</p>
<div class="chart" bind:clientWidth={width}>
  <svg viewBox="0 0 {W} {H}" width={W} height={H} data-testid="throughput-chart">
    {#if !pts.length}
      <text x="10" y="20" class="dim">no measured round reports {THROUGHPUT} and a latency yet</text>
    {:else}
      {#each TICKS as t (t)}
        {@const yv = ylo + (yhi - ylo) * t}
        {@const xv = xlo + (xhi - xlo) * t}
        <line class="grid" x1={LEFT} x2={W - RIGHT} y1={Y(yv)} y2={Y(yv)} />
        <text class="dim" x={LEFT - 4} y={Y(yv) + 3} text-anchor="end">{fmtNum(yv, tickDigits(yhi - ylo))}</text>
        <text class="dim" x={X(xv)} y={H - BOTTOM + 14} text-anchor="middle">{fmtNum(xv, tickDigits(xhi - xlo))}</text>
      {/each}
      <text class="dim" x={(LEFT + W - RIGHT) / 2} y={H - 4} text-anchor="middle">{latency}</text>
      {#each pts as p (p)}
        <circle
          class="pt"
          data-testid="throughput-point"
          cx={X(p.latency)}
          cy={Y(p.throughput)}
          r="4.5"
          role="button"
          tabindex="-1"
          onclick={() => ui.select({ kind: "test", id: p.point.request_id })}
          onkeydown={() => {}}
        >
          <title
            >{p.point.request_id} on {p.point.branch}: {fmtNum(p.throughput)} output/s, {latency}
            {fmtNum(p.latency, 2)}{p.point.concurrency == null ? "" : ` at concurrency ${p.point.concurrency}`}</title
          >
        </circle>
      {/each}
    {/if}
  </svg>
</div>

<style>
  p {
    margin: 0.4rem 0;
    font-size: 12px;
  }
  select {
    font: inherit;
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
  .grid {
    stroke: var(--line);
    stroke-width: 0.5;
  }
  .pt {
    fill: var(--accent);
    cursor: pointer;
  }
</style>
