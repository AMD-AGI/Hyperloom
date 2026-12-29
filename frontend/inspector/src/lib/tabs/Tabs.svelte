<!-- SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc. -->
<!-- SPDX-License-Identifier: MIT -->
<!-- The tab bar, with an indicator that slides to the open tab, and the tabs, which fade in. -->
<script lang="ts">
  import { fade } from "svelte/transition";
  import { ms } from "../motion";
  import type { InspectorStore } from "../store.svelte";
  import { TABS, type Tab, type UiState } from "../ui.svelte";
  import ArtifactsTab from "./ArtifactsTab.svelte";
  import BenchmarkScatter from "./BenchmarkScatter.svelte";
  import ClaimsTab from "./ClaimsTab.svelte";
  import DecisionsTab from "./DecisionsTab.svelte";
  import GainTab from "./GainTab.svelte";
  import JudgeTab from "./JudgeTab.svelte";
  import TestsTab from "./TestsTab.svelte";
  import TokensTab from "./TokensTab.svelte";

  let { store, ui }: { store: InspectorStore; ui: UiState } = $props();

  const NAMES: Record<Tab, string> = {
    tests: "Tests",
    throughput: "Throughput",
    gain: "Gain",
    tokens: "Tokens",
    decisions: "Decisions",
    judge: "Judge",
    claims: "Claims",
    artifacts: "Artifacts",
  };
  const counts = $derived<Record<Tab, number | null>>({
    tests: store.view?.tests.length ?? 0,
    throughput: store.view?.points.length ?? 0,
    gain: store.view?.summary.commits?.length ?? null,
    tokens: store.view?.usage.reduce((n, u) => n + u.rows, 0) ?? 0,
    decisions: store.streams.decision.length,
    judge: store.view?.judge_calls.length ?? 0,
    claims: store.view?.claims?.length ?? null,
    artifacts: store.artifacts.length,
  });

  // A "+" once the artifact list stops at the index's cap.
  const cut = $derived(store.view?.artifacts_cut_at ?? null);
  const shown = (t: Tab) => {
    const n = counts[t];
    if (n == null) return "–";
    return n.toLocaleString() + (t === "artifacts" && cut != null && n >= cut ? "+" : "");
  };

  const buttons: Partial<Record<Tab, HTMLButtonElement>> = $state({});
  const ind = $derived.by(() => {
    void counts; // the counts change the button widths
    const b = buttons[ui.tab];
    return b ? { x: b.offsetLeft, w: b.offsetWidth } : { x: 0, w: 0 };
  });
</script>

<section class="tabs" data-testid="tabs">
  <nav>
    {#each TABS as t (t)}
      <button
        bind:this={buttons[t]}
        class:on={ui.tab === t}
        onclick={() => (ui.tab = t)}
        data-testid="tab-{t}"
        aria-pressed={ui.tab === t}
      >
        {NAMES[t]} <span class="n">{shown(t)}</span>
      </button>
    {/each}
    <span class="ind" style="transform: translateX({ind.x}px); width: {ind.w}px"></span>
    {#if ui.filter}<span class="muted filter">filtered to branch {ui.filter}</span>{/if}
  </nav>
  {#key ui.tab}
    <div class="pane" data-testid="pane-{ui.tab}" in:fade={{ duration: ms(180) }}>
      {#if ui.tab === "tests"}
        <TestsTab {store} {ui} />
      {:else if ui.tab === "throughput"}
        <BenchmarkScatter {store} {ui} />
      {:else if ui.tab === "gain"}
        <GainTab {store} {ui} />
      {:else if ui.tab === "tokens"}
        <TokensTab {store} {ui} />
      {:else if ui.tab === "decisions"}
        <DecisionsTab {store} {ui} />
      {:else if ui.tab === "judge"}
        <JudgeTab {store} {ui} />
      {:else if ui.tab === "claims"}
        <ClaimsTab {store} {ui} />
      {:else}
        <ArtifactsTab {store} {ui} />
      {/if}
    </div>
  {/key}
</section>

<style>
  .tabs {
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 8px;
    min-width: 0;
  }
  nav {
    position: relative;
    display: flex;
    align-items: center;
    gap: 0.25rem;
    padding: 0 0.5rem;
    border-bottom: 1px solid var(--line);
  }
  button {
    font: inherit;
    color: var(--muted);
    background: none;
    border: 0;
    padding: 0.5rem 0.7rem;
    cursor: pointer;
    transition: color 0.2s ease;
  }
  button.on {
    color: var(--fg);
  }
  .n {
    font-size: 11px;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }
  .ind {
    position: absolute;
    left: 0;
    bottom: -1px;
    height: 2px;
    background: var(--accent);
    border-radius: 2px;
    transition:
      transform 0.3s cubic-bezier(0.3, 1.2, 0.5, 1),
      width 0.3s ease;
  }
  .filter {
    margin-left: auto;
    font-size: 12px;
  }
  .pane {
    padding: 0.5rem 0.75rem 0.75rem;
    max-height: 40rem;
    overflow: auto;
  }
</style>
