<!-- SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc. -->
<!-- SPDX-License-Identifier: MIT -->
<!-- The LLM spend the blackboard recorded, by branch and by source: dollars of the priced rows and every row's tokens.
  A row is written once a turn ends, so a turn in flight is not counted yet. -->
<script lang="ts">
  import { fmtNum, fmtUsd } from "../format";
  import type { InspectorStore } from "../store.svelte";
  import { branchName, byBranch, bySource, SOURCE_NAMES, tokenSum, total, type Spend } from "../tokens";
  import type { UsageTotal } from "../types";
  import type { UiState } from "../ui.svelte";
  import DataTable from "./DataTable.svelte";
  import type { Col } from "./rows";

  let { store, ui }: { store: InspectorStore; ui: UiState } = $props();

  const usage = $derived(store.view!.usage.filter((u) => !ui.filter || u.branch === ui.filter));
  const all = $derived(total(usage));
  const groups = $derived([
    ["by branch", byBranch(usage)],
    ["by source", bySource(usage)],
  ] as [string, Spend[]][]);

  const cols: Col<UsageTotal>[] = [
    { head: "branch", text: (u) => branchName(u.branch) },
    { head: "source", text: (u) => SOURCE_NAMES[u.source] },
    { head: "rows", text: (u) => u.rows },
    { head: "unpriced rows", text: (u) => u.unpriced_rows || "", cls: (u) => (u.unpriced_rows ? "h-stalled" : "") },
    { head: "input", text: (u) => fmtNum(u.tokens.input, 0) },
    { head: "output", text: (u) => fmtNum(u.tokens.output, 0) },
    { head: "cache read", text: (u) => fmtNum(u.tokens.cache_read, 0) },
    { head: "cache write", text: (u) => fmtNum(u.tokens.cache_write + u.tokens.cache_write_1h, 0) },
    { head: "tokens", text: (u) => fmtNum(tokenSum(u.tokens), 0) },
    { head: "USD", text: (u) => fmtUsd(u.cost_usd) },
  ];
</script>

<p class="muted" data-testid="tokens-total">
  {fmtUsd(all.cost_usd)} over {fmtNum(all.tokens, 0)} tokens in {all.rows} usage row(s){ui.filter
    ? ` on ${ui.filter}`
    : ""}{all.unpriced_rows
    ? `; ${all.unpriced_rows} row(s) of a model the price sheet does not list add tokens and no dollars`
    : ""}. A turn counts once it ends.
</p>
<div class="groups">
  {#each groups as [title, spend] (title)}
    <div>
      <h3>{title}</h3>
      {#each spend as s (s.name)}
        <div class="row" title="{s.name}: {fmtUsd(s.cost_usd)}, {fmtNum(s.tokens, 0)} tokens in {s.rows} row(s)">
          <span class="name">{s.name}</span>
          <span class="track"
            ><span class="fill" style:width="{all.cost_usd ? (s.cost_usd / all.cost_usd) * 100 : 0}%"></span></span
          >
          <span class="usd">{fmtUsd(s.cost_usd)}</span>
        </div>
      {/each}
    </div>
  {/each}
</div>
<DataTable
  testid="tokens-table"
  rows={usage}
  {cols}
  key={(u) => `${u.branch}/${u.source}`}
  onpick={(u) => u.branch && ui.select({ kind: "branch", id: u.branch })}
/>

<style>
  p {
    margin: 0.4rem 0;
    font-size: 12px;
  }
  .groups {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(16rem, 1fr));
    gap: 0.5rem 1.5rem;
    margin-bottom: 0.75rem;
    font-size: 12px;
  }
  h3 {
    margin: 0.2rem 0;
    font-size: 12px;
    color: var(--muted);
  }
  .row {
    display: grid;
    grid-template-columns: 8rem 1fr 5rem;
    gap: 0.5rem;
    align-items: center;
  }
  .name {
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .track {
    height: 8px;
    background: var(--panel2);
    border-radius: 4px;
  }
  .fill {
    display: block;
    height: 100%;
    background: var(--accent);
    border-radius: 4px;
  }
  .usd {
    text-align: right;
    font-variant-numeric: tabular-nums;
  }
</style>
