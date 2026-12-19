<!-- SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc. -->
<!-- SPDX-License-Identifier: MIT -->
<script lang="ts">
  import { healthLabel, testTone, toneClass } from "../health";
  import { judgedBy, writerFacts } from "../graph/nodes";
  import type { InspectorStore } from "../store.svelte";
  import DataTable from "../tabs/DataTable.svelte";
  import { shortId, type Col } from "../tabs/rows";
  import type { Test, Writer } from "../types";
  import type { Tab, UiState } from "../ui.svelte";
  import Section from "./Section.svelte";

  let { writer, store, ui }: { writer: Writer; store: InspectorStore; ui: UiState } = $props();

  const view = $derived(store.view!);
  const tabs: Record<Writer, [Tab, string][]> = {
    scheduler: [
      ["decisions", "its decisions"],
      ["judge", "the judge's calls"],
    ],
    toolbox: [["tests", "the tests it measured"]],
    gate: [],
    integrator: [],
  };
  const cols: Col<Test>[] = [
    { head: "test", text: (t) => shortId(t.request_id), cls: "mono" },
    { head: "branch", text: (t) => t.branch },
    { head: "health", text: (t) => healthLabel(t.health), cls: (t) => toneClass(testTone(t.health)) },
    { head: "conclusion", text: (t) => t.conclusion },
  ];
</script>

<p data-testid="dr-writer">{writerFacts(writer, view, store.streams.decision.length)}</p>
{#each tabs[writer] as [tab, what] (tab)}
  <p><button class="link" onclick={() => (ui.tab = tab)}>Open {what}</button></p>
{/each}
{#if writer === "gate" || writer === "integrator"}
  {@const judged = judgedBy(writer, view)}
  <Section title="Tests it judged ({judged.length})">
    <DataTable
      rows={judged}
      {cols}
      key={(t) => t.request_id}
      onpick={(t) => ui.follow({ kind: "test", id: t.request_id })}
    />
  </Section>
{/if}

<style>
  p {
    margin: 0.3rem 0;
    font-size: 12.5px;
  }
</style>
