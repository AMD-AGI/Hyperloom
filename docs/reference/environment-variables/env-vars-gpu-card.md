---
myst:
    html_meta:
        "description": "GPU card environment variables for Hyperloom: card identity read by the session, GFX arch override, runner card recording, and ROCm compile target."
        "keywords": "Hyperloom, environment variables, GPU card, HYPERLOOM_GPU_CARD, HYPERLOOM_GFX_ARCH, HYPERLOOM_RUNNER_GPU_CARD, PYTORCH_ROCM_ARCH"
---
# Hyperloom GPU card

A session reads its GPUs once per process start, fresh launch and resume
alike: the cards of this host the first set visible-device mask names (all of
them without one), or, for `--nodes >= 2`, the cards of a remote node through
the cluster hand-off. It asks, in turn, until one describes a card:

1. `amd-smi static --json`: every fact.
2. `rocm-smi --showproductname --showmeminfo vram --json`: name, arch and
   memory. No compute-unit count, bandwidth or clock, so there is no vendor
   peak or AITER CSV check.
3. torch's device properties (`gcnArchName`): name, arch and memory, as
   `rocm-smi`.

When the visible cards are not one kind (same arch, compute units and memory
size) the launch warns, listing each kind, and takes the first card. A device
mask may name cards by ROCm number or UUID; one naming a card the machine does
not have exits 2. When none of the three describes a card the session prints
each one's reason and runs without a card:
it uses no arch-specific launch row, opens no arch-specific gate and has no
vendor peak. Nothing in Hyperloom keeps a list of boards; every hardware fact
comes from the card.

The GPU type is only the label results, recipes and scripts are filed under.
It is the card's market name reduced to its model designation (`AMD Instinct
MI355X` becomes `mi355x`); the card's own name wins over a given one, with a
warning naming both, so that recipes and KB rows match the hardware. When the
driver gives the card no model name, or no card was read, `--gpu-type`, then
`TARGET_GPU_TYPE`, then `GPU_TYPE`, name it (any name is accepted); with none
of them an unnamed card is filed under its arch (`gfx1201`). A multi-branch
session is filed under the `--gpu-type` it is given, and warns when the card
names itself otherwise.

| Variable | Set by | Description |
|----------|--------|-------------|
| `HYPERLOOM_GPU_CARD` | The session | The card the session read, as JSON (`name`, `device_id`, `gfx`, `compute_units`, `memory_mib`, `memory_bandwidth_gbps`, `engine_clock_mhz`); unset when it read none. Every process the session starts on its own host inherits it, specialists included, and reads the card from it instead of probing the GPU again. Not an operator setting: each start and resume overwrites or clears it. The manifest archives the same card as `gpu_card`. |
| `HYPERLOOM_GFX_ARCH` (or `GFX_ARCH`) | Operator | Overrides the arch recorded in provenance and the platform fingerprint (`gfx_arch`), which is otherwise the card's. A native build (the llama.cpp server a session compiles) and its knob sweep read it too; the launch row, the FP4 gate and every other arch decision follow the card. |
| `HYPERLOOM_RUNNER_GPU_CARD` | Operator, on the app host | Path on the app host to a recording of `amd-smi static --json` taken on a node the measurement sandboxes run on. Required for a hosted multi-branch session whose tests run in measurement sandboxes: the app container holds none of their cards, so the session takes its card from this file and every runner checks its own cards against it before a test. A missing, unreadable or mixed recording stops the session before any test; see [Run hosted multi-branch on a new cluster](../../how-to/hosted-multibranch-new-cluster.md). |
| `PYTORCH_ROCM_ARCH` | Detected | Explicit GPU target architecture (e.g. `gfx942`, `gfx950`) injected into each compile. Set automatically to the arch of the session's card; operator-override applies to bare-metal installs outside the session. **Compile target only — it does not participate in architecture detection.** It names the archs a wheel is *built* for, not the installed device, so provenance ignores it entirely and resolves `gfx_arch` from `HYPERLOOM_GFX_ARCH`, then the session's card (see [GPU card](env-vars-gpu-card.md)). |
