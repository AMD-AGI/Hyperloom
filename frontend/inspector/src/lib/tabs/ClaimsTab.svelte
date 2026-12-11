<!-- SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc. -->
<!-- SPDX-License-Identifier: MIT -->
<script lang="ts">
  import { fmtTime } from "../format";
  import type { InspectorStore } from "../store.svelte";
  import type { Claim } from "../types";
  import type { UiState } from "../ui.svelte";
  import DataTable from "./DataTable.svelte";
  import { claimRows, shortId, type Col } from "./rows";

  let { store, ui }: { store: InspectorStore; ui: UiState } = $props();

  const claims = $derived(store.view!.claims);
  const cols: Col<Claim>[] = [
    { head: "holder", text: (c) => c.holder },
    { head: "parent commit", text: (c) => shortId(c.parent_commit), cls: "mono" },
    { head: "status", text: (c) => c.status },
    { head: "test", text: (c) => shortId(c.request_id), cls: "mono" },
    { head: "acquired", text: (c) => fmtTime(c.acquired_at) },
    { head: "expires", text: (c) => fmtTime(c.expires_at) },
  ];
</script>

{#if claims == null}
  <p class="muted" data-testid="claims-none">
    Claims are not kept for past times: the session holds only each claim's current state, so a replay shows none.
  </p>
{:else}
  {@const rows = claimRows(claims, ui.filter)}
  <p class="muted">{rows.length} claim(s) as they stand, newest first</p>
  <DataTable
    testid="claims-table"
    {rows}
    {cols}
    key={(c) => `${c.holder}|${c.parent_commit}|${c.acquired_at}`}
    onpick={(c) => ui.select({ kind: "raw", title: `Claim of ${c.holder}`, data: c })}
  />
{/if}

<style>
  p {
    margin: 0.4rem 0;
    font-size: 12px;
  }
</style>
