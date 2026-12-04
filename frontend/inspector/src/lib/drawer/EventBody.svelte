<!-- SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc. -->
<!-- SPDX-License-Identifier: MIT -->
<script lang="ts">
  import { fmtTime } from "../format";
  import JsonTree from "../JsonTree.svelte";
  import type { InspectorStore } from "../store.svelte";
  import { tsOf } from "../timeline/scale";
  import type { StreamItem } from "../types";
  import type { UiState } from "../ui.svelte";
  import { eventTask } from "./related";
  import Section from "./Section.svelte";

  let { event, store, ui }: { event: StreamItem; store: InspectorStore; ui: UiState } = $props();

  const task = $derived(eventTask(event, store.view!));
</script>

<p>{event.from_agent} → {event.to_agent} at {fmtTime(tsOf(event))}</p>
{#if task}
  {@const id = task.task_id}
  <p>task <button class="link mono" onclick={() => ui.follow({ kind: "task", id })}>{id}</button></p>
{/if}
<Section title="Record" testid="dr-record"><JsonTree value={event} /></Section>

<style>
  p {
    margin: 0.3rem 0;
    font-size: 12.5px;
  }
</style>
