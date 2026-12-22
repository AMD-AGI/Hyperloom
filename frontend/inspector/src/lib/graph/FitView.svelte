<!-- SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc. -->
<!-- SPDX-License-Identifier: MIT -->
<script lang="ts">
  // Moves the graph to each new viewport `to`; lives inside <SvelteFlow> for useSvelteFlow(). Not by its fitView():
  // one that the viewer's own move interrupts stays queued, and fits again at the next change of a node.
  import { useSvelteFlow, type Viewport } from "@xyflow/svelte";
  import { untrack } from "svelte";
  import { ms } from "../motion";

  let { to }: { to: Viewport | null } = $props();
  const flow = useSvelteFlow();

  $effect(() => {
    // setViewport reads and writes the viewport state; untracked, so only `to` reruns this.
    if (to) untrack(() => void flow.setViewport(to, { duration: ms(400) }));
  });
</script>
