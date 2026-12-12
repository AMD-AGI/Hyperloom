<!-- SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc. -->
<!-- SPDX-License-Identifier: MIT -->
<script lang="ts">
  import { fmtTime } from "../format";
  import JsonTree from "../JsonTree.svelte";
  import type { Decision } from "../types";
  import type { UiState } from "../ui.svelte";
  import Section from "./Section.svelte";

  let { decision, ui }: { decision: Decision; ui: UiState } = $props();
</script>

<p>
  {fmtTime(decision.at)}
  {#if decision.branch}
    · branch
    <button class="link" onclick={() => ui.follow({ kind: "branch", id: decision.branch })}>{decision.branch}</button>
  {:else}
    · the whole session
  {/if}
</p>
<p data-testid="dr-reason">{decision.reason}</p>
<Section title="Detail" testid="dr-detail"><JsonTree value={decision.detail} /></Section>
<Section title="Record" open={false} testid="dr-record"><JsonTree value={decision} /></Section>

<style>
  p {
    margin: 0.3rem 0;
    font-size: 12.5px;
  }
</style>
