<!-- SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc. -->
<!-- SPDX-License-Identifier: MIT -->
<script lang="ts">
  import { Handle, Position, type NodeProps } from "@xyflow/svelte";
  import { toneColor } from "../health";
  import type { GraphNodeType } from "./types";

  let { data }: NodeProps<GraphNodeType> = $props();

  const n = $derived(data.node);
</script>

<div
  class="node"
  class:writer={n.pick.kind === "writer"}
  class:selected={data.selected}
  class:faded={data.faded}
  style:--tone={toneColor(n.tone)}
  title={n.tip}
  data-testid="graph-node"
  data-node={n.id}
>
  <Handle type="target" position={Position.Top} isConnectable={false} />
  <div class="label">{n.label}</div>
  <div class="sub">{n.sub}</div>
  <Handle type="source" position={Position.Bottom} isConnectable={false} />
</div>

<style>
  .node {
    box-sizing: border-box;
    width: 150px;
    height: 42px;
    padding: 3px 8px;
    border: 2px solid var(--tone);
    border-radius: 6px;
    background: var(--panel2);
    color: var(--fg);
    cursor: pointer;
    transition:
      border-color 0.6s ease,
      border-width 0.2s ease;
    animation: pop 0.4s cubic-bezier(0.2, 0.9, 0.3, 1.2);
  }
  .writer {
    border-style: dashed;
  }
  .node:hover {
    box-shadow: 0 0 0 3px color-mix(in srgb, var(--tone) 25%, transparent);
  }
  .selected {
    border-width: 4px;
    padding: 1px 6px;
  }
  /* Faded nodes keep an opaque background, so edges behind them stay hidden. */
  .faded {
    border-color: color-mix(in srgb, var(--tone) 35%, var(--panel2));
  }
  .faded .label,
  .faded .sub {
    opacity: 0.4;
  }
  .label,
  .sub {
    transition: opacity 0.3s ease;
    overflow: hidden;
    white-space: nowrap;
    text-overflow: ellipsis;
  }
  .label {
    font-weight: 600;
    font-size: 12px;
  }
  .sub {
    color: var(--muted);
    font-size: 10px;
  }
  .node :global(.svelte-flow__handle) {
    opacity: 0;
    pointer-events: none;
  }
  @keyframes pop {
    from {
      opacity: 0;
      transform: scale(0.8);
    }
  }
</style>
