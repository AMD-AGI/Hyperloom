<!-- SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc. -->
<!-- SPDX-License-Identifier: MIT -->
<script lang="ts">
  import { BaseEdge, EdgeLabel, type EdgeProps } from "@xyflow/svelte";
  import { strokeWidth } from "./edges";
  import type { GraphEdgeType } from "./types";

  // The graph computes the curve and label spot from its own node positions (see Graph.svelte), so every label
  // is placed knowing the others.
  let { id, data, markerEnd }: EdgeProps<GraphEdgeType> = $props();

  const title = $derived(data ? `${data.pair.label}: ${data.pair.commits.map((c) => c.slice(0, 12)).join(", ")}` : "");
</script>

{#if data}
  <g class="edge {data.pair.kind}" class:faded={data.faded} data-testid="graph-edge" data-kind={data.pair.kind}>
    <BaseEdge
      {id}
      path={data.path}
      {markerEnd}
      style="stroke-width: {strokeWidth(data.pair.commits.length)}px"
      interactionWidth={12}
    />
    <title>{title}</title>
  </g>
  {#if data.label}
    <EdgeLabel x={data.label.x} y={data.label.y} class="edge-label{data.faded ? ' faded' : ''}" {title}>
      {data.label.text}
    </EdgeLabel>
  {/if}
{/if}

<style>
  .edge :global(.svelte-flow__edge-path) {
    stroke: var(--muted);
  }
  .edge.fork :global(.svelte-flow__edge-path) {
    stroke-dasharray: 5 4;
  }
  .edge.merge :global(.svelte-flow__edge-path) {
    stroke: var(--ok);
  }
  .edge.faded {
    opacity: 0.25;
  }
  :global(.edge-label) {
    font-size: 10px;
    color: var(--muted);
    background: color-mix(in srgb, var(--bg) 80%, transparent);
    padding: 0 3px;
    border-radius: 3px;
    white-space: nowrap;
    pointer-events: all;
  }
  :global(.edge-label.faded) {
    opacity: 0.25;
  }
</style>
