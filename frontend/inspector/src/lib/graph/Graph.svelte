<!-- SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc. -->
<!-- SPDX-License-Identifier: MIT -->
<script lang="ts">
  import "@xyflow/svelte/dist/style.css";
  import { Background, Controls, getViewportForBounds, MarkerType, SvelteFlow } from "@xyflow/svelte";
  import type { EdgeTypes, NodeTypes, Viewport } from "@xyflow/svelte";
  import { untrack } from "svelte";
  import { ms } from "../motion";
  import { sessionTick } from "../now.svelte";
  import type { InspectorStore } from "../store.svelte";
  import type { UiState } from "../ui.svelte";
  import FitView from "./FitView.svelte";
  import GraphEdge from "./GraphEdge.svelte";
  import GraphNode from "./GraphNode.svelte";
  import { pairEdges } from "./edges";
  import { branchId, graphNodes, type NodePick } from "./nodes";
  import { reuse } from "./reuse";
  import {
    curve,
    curvePath,
    FORCE_H,
    forceLayout,
    layered,
    layeredHeight,
    lerpPositions,
    NH,
    NW,
    placeLabels,
    type Positions,
  } from "./layout";
  import { theme } from "../theme.svelte";
  import type { GraphEdgeType, GraphNodeType } from "./types";
  import { bounds, CLICK_SLIP, viewerMoved } from "./viewport";

  let { store, ui }: { store: InspectorStore; ui: UiState } = $props();

  const nodeTypes: NodeTypes = { run: GraphNode };
  const edgeTypes: EdgeTypes = { run: GraphEdge };
  const MORPH_MS = 550;
  const [MIN_ZOOM, MAX_ZOOM] = [0.3, 2.5];
  const FIT = { padding: 0.08 };

  let width = $state(0);
  const W = $derived(Math.max(600, width || 1100));
  const view = $derived(store.view!);
  const tick = sessionTick(() => store);
  const runNodes = $derived(graphNodes(view, store.streams.decision.length, tick.current));
  const pairs = $derived(pairEdges(view.graph.edges));
  const height = $derived(ui.layout === "force" ? FORCE_H + 20 : Math.max(220, layeredHeight(runNodes, W)));
  const filterId = $derived(ui.filter == null ? null : branchId(ui.filter));

  // Positions change only when the node set, the layout or the width does; data updates keep them.
  const shape = $derived(
    runNodes
      .map((n) => `${n.id}|${n.row}`)
      .sort()
      .join(","),
  );
  let forcePos: Positions = {};
  let shown = $state.raw<Positions>({});
  let frame = 0;

  // The graph is fitted each time its nodes are placed until the viewer pans or zooms it, and again once they press the
  // fit button or switch the layout.
  let fitting = true;
  let fitted = $state.raw<Viewport | null>(null);
  let moveStart: Viewport = { x: 0, y: 0, zoom: 1 };
  $effect(() => {
    void ui.layout;
    fitting = true;
  });

  function morph(from: Positions, to: Positions): void {
    cancelAnimationFrame(frame);
    const duration = ms(MORPH_MS);
    const done = () => {
      shown = to;
      if (fitting && width) fitted = getViewportForBounds(bounds(to), width, height, MIN_ZOOM, MAX_ZOOM, FIT.padding);
    };
    if (!duration || !Object.keys(from).length) return done();
    const t0 = performance.now();
    const step = (now: number) => {
      const t = (now - t0) / duration;
      if (t >= 1) return done();
      shown = lerpPositions(from, to, t);
      frame = requestAnimationFrame(step);
    };
    frame = requestAnimationFrame(step);
  }

  $effect(() => {
    void [shape, width];
    const layout = ui.layout;
    const w = W;
    untrack(() => {
      const target = layout === "force" ? (forcePos = forceLayout(runNodes, pairs, forcePos, w)) : layered(runNodes, w);
      morph(shown, target);
    });
  });
  $effect(() => () => cancelAnimationFrame(frame));

  let nodes = $state.raw<GraphNodeType[]>([]);
  let edges = $state.raw<GraphEdgeType[]>([]);
  $effect(() => {
    const filter = filterId;
    const next = runNodes
      .filter((n) => shown[n.id])
      .map((n) => ({
        id: n.id,
        type: "run" as const,
        position: { x: shown[n.id].x - NW / 2, y: shown[n.id].y - NH / 2 },
        width: NW,
        height: NH,
        draggable: false,
        connectable: false,
        data: { node: n, selected: filter === n.id, faded: !!filter && filter !== n.id && n.pick.kind === "branch" },
      }));
    nodes = untrack(() => reuse(nodes, next));
  });
  const geometry = $derived.by(() => {
    const pos = shown;
    const drawn = pairs.filter((p) => pos[p.source] && pos[p.target]);
    const curves = drawn.map((p) => curve(pos[p.source], pos[p.target], p.back));
    const labels = placeLabels(
      Object.values(pos),
      drawn.map((p, i) => ({ curve: curves[i], texts: [p.label] })),
    );
    return { drawn, curves, labels };
  });
  $effect(() => {
    const filter = filterId;
    const { drawn, curves, labels } = geometry;
    const next = drawn.map((p, i) => ({
      id: p.id,
      source: p.source,
      target: p.target,
      type: "run" as const,
      markerEnd: {
        type: MarkerType.ArrowClosed,
        width: 14,
        height: 14,
        markerUnits: "userSpaceOnUse",
        color: p.kind === "merge" ? "var(--ok)" : "var(--muted)",
      },
      data: {
        pair: p,
        faded: !!filter && filter !== p.source && filter !== p.target,
        path: curvePath(curves[i]),
        label: labels[i],
      },
    }));
    edges = untrack(() => reuse(edges, next));
  });

  function pick(id: string): void {
    const node = runNodes.find((n) => n.id === id);
    if (!node) return;
    const p: NodePick = node.pick;
    if (p.kind === "branch") ui.pickBranch(p.branch);
    else ui.select({ kind: "writer", id: p.writer });
  }
</script>

<section class="graph" data-testid="graph">
  <header>
    <h2>Branches</h2>
    <div class="layouts" role="radiogroup" aria-label="Graph layout">
      {#each ["layered", "force"] as const as l (l)}
        <button
          role="radio"
          aria-checked={ui.layout === l}
          class:on={ui.layout === l}
          data-testid="layout-{l}"
          onclick={() => ui.setLayout(l)}>{l}</button
        >
      {/each}
    </div>
    {#if ui.filter}
      <button class="filter" data-testid="graph-filter" onclick={() => (ui.filter = null)}>
        filter: {ui.filter} ✕
      </button>
    {/if}
  </header>
  <div class="canvas" bind:clientWidth={width} style:height="{height}px">
    <SvelteFlow
      bind:nodes
      bind:edges
      {nodeTypes}
      {edgeTypes}
      fitView
      fitViewOptions={FIT}
      colorMode={theme.current}
      nodesDraggable={false}
      nodesConnectable={false}
      elementsSelectable={false}
      zoomOnDoubleClick={false}
      minZoom={MIN_ZOOM}
      maxZoom={MAX_ZOOM}
      paneClickDistance={CLICK_SLIP}
      onmovestart={(_, from) => (moveStart = from)}
      onmove={(event, to) => {
        if (viewerMoved(event, moveStart, to)) fitting = false;
      }}
      onnodeclick={({ node }) => pick(node.id)}
      onpaneclick={() => (ui.filter = null)}
    >
      <FitView to={fitted} />
      <Controls
        showLock={false}
        fitViewOptions={FIT}
        onclick={({ target }) => (fitting = !!(target as Element).closest(".svelte-flow__controls-fitview"))}
      />
      <Background gap={24} />
    </SvelteFlow>
  </div>
</section>

<style>
  .graph {
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 8px;
    overflow: hidden;
  }
  header {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    padding: 0.4rem 0.75rem;
    border-bottom: 1px solid var(--line);
  }
  h2 {
    margin: 0;
    font-size: 13px;
  }
  .layouts {
    display: flex;
    border: 1px solid var(--line);
    border-radius: 5px;
    overflow: hidden;
  }
  button {
    font: inherit;
    font-size: 12px;
    color: var(--muted);
    background: transparent;
    border: 0;
    padding: 2px 10px;
    cursor: pointer;
    transition:
      background 0.2s ease,
      color 0.2s ease;
  }
  button.on {
    background: var(--panel2);
    color: var(--fg);
  }
  .filter {
    margin-left: auto;
    color: var(--accent);
    border: 1px solid var(--line);
    border-radius: 5px;
  }
  /* No height transition: every frame of one would fire Svelte Flow's resize observer and re-render the graph. */
  .canvas {
    --xy-background-color: var(--panel);
    --xy-background-pattern-dots-color: var(--line);
    --xy-edge-label-background-color: transparent;
    --xy-controls-button-background-color: var(--panel2);
    --xy-controls-button-background-color-hover: var(--line);
    --xy-controls-button-color: var(--fg);
    --xy-controls-button-border-color: var(--line);
    --xy-attribution-background-color: transparent;
  }
  .canvas :global(.svelte-flow__node) {
    border: 0;
    padding: 0;
    background: none;
    box-shadow: none;
  }
</style>
