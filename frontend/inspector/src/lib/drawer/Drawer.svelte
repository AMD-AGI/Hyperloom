<!-- SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc. -->
<!-- SPDX-License-Identifier: MIT -->
<!-- The click-through drawer: the selected record (redacted by the server), the records related to it and its
     files, and "Explain" when the narrator is on. Links inside it keep a trail for the back button; Escape closes
     it. -->
<script lang="ts">
  import { cubicOut } from "svelte/easing";
  import { fade, fly } from "svelte/transition";
  import Conversation from "../Conversation.svelte";
  import { refFor } from "../explain";
  import ExplainButton from "../ExplainButton.svelte";
  import JsonTree from "../JsonTree.svelte";
  import { ms } from "../motion";
  import type { NarratorStore } from "../narrator-store.svelte";
  import type { InspectorStore } from "../store.svelte";
  import { shortId } from "../tabs/rows";
  import type { UiState } from "../ui.svelte";
  import BranchBody from "./BranchBody.svelte";
  import DecisionBody from "./DecisionBody.svelte";
  import Section from "./Section.svelte";
  import TestBody from "./TestBody.svelte";
  import WriterBody from "./WriterBody.svelte";

  let { store, ui, narrator }: { store: InspectorStore; ui: UiState; narrator: NarratorStore } = $props();

  const sel = $derived(ui.selection);
  const view = $derived(store.view);
  const test = $derived(sel?.kind === "test" ? (view?.tests.find((t) => t.request_id === sel.id) ?? null) : null);
  const branch = $derived(
    sel?.kind === "branch" ? (view?.graph.branches.find((b) => b.branch === sel.id) ?? null) : null,
  );
  const commit = $derived(
    sel?.kind === "commit" ? (view?.summary.commits?.find((c) => c.commit_id === sel.id) ?? null) : null,
  );
  const explainRef = $derived(sel ? refFor(sel, store.streams.decision) : null);

  const title = $derived.by(() => {
    if (!sel) return "";
    if (sel.kind === "branch") return `Branch ${sel.id}`;
    if (sel.kind === "writer") return `Writer ${sel.id}`;
    if (sel.kind === "test") return `Test ${shortId(sel.id)}`;
    if (sel.kind === "commit") return `Commit ${shortId(sel.id)}`;
    if (sel.kind === "decision") return `Decision: ${sel.item.kind}`;
    if (sel.kind === "judge") return `Judge call ${sel.id}`;
    return sel.title;
  });

  function onkeydown(e: KeyboardEvent): void {
    if (e.key === "Escape" && ui.selection) ui.select(null);
  }
</script>

<svelte:window {onkeydown} />

{#if sel && view}
  <aside
    class="drawer"
    data-testid="drawer"
    aria-label="details"
    transition:fly={{ x: 480, opacity: 1, duration: ms(280), easing: cubicOut }}
  >
    <header>
      {#if ui.trail.length}
        <button onclick={() => ui.back()} aria-label="back" data-testid="dr-back">←</button>
      {/if}
      <b class="title" data-testid="dr-title" {title}>{title}</b>
      <ExplainButton {narrator} {store} ref={explainRef} />
      <button onclick={() => ui.select(null)} aria-label="close" data-testid="dr-close">✕</button>
    </header>
    {#key sel}
      <div class="body" in:fade={{ duration: ms(160) }}>
        {#if sel.kind === "test"}
          {#if test}<TestBody {test} {store} {ui} />{:else}<p class="muted">
              This test is not in the view at the current clock.
            </p>{/if}
        {:else if sel.kind === "branch"}
          {#if branch}<BranchBody {branch} {store} {ui} />{:else}<p class="muted">
              This branch is not in the view at the current clock.
            </p>{/if}
        {:else if sel.kind === "commit"}
          {#if commit}<Section title="Record" testid="dr-record"><JsonTree value={commit} /></Section>{:else}<p
              class="muted"
            >
              This commit is not in the view at the current clock.
            </p>{/if}
        {:else if sel.kind === "writer"}
          <WriterBody writer={sel.id} {store} {ui} />
        {:else if sel.kind === "decision"}
          <DecisionBody decision={sel.item} {ui} />
        {:else if sel.kind === "judge"}
          <Conversation callId={sel.id} />
        {:else}
          <Section title="Record" testid="dr-record"><JsonTree value={sel.data} /></Section>
        {/if}
      </div>
    {/key}
  </aside>
{/if}

<style>
  .drawer {
    position: fixed;
    top: 0;
    right: 0;
    bottom: 0;
    width: min(42rem, 94vw);
    z-index: 50;
    display: flex;
    flex-direction: column;
    background: var(--panel);
    border-left: 1px solid var(--line);
    box-shadow: -12px 0 32px rgb(0 0 0 / 0.28);
  }
  header {
    display: flex;
    gap: 0.5rem;
    align-items: center;
    padding: 0.6rem 0.9rem;
    border-bottom: 1px solid var(--line);
  }
  .title {
    flex: 1;
    min-width: 0;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  header button {
    font: inherit;
    color: var(--muted);
    background: none;
    border: 0;
    cursor: pointer;
    padding: 0 0.3rem;
  }
  header button:hover {
    color: var(--fg);
  }
  .body {
    flex: 1;
    overflow: auto;
    padding: 0.4rem 0.9rem 1rem;
  }
  p {
    margin: 0.3rem 0;
    font-size: 12.5px;
  }
</style>
