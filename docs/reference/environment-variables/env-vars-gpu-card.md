---
myst:
    html_meta:
        "description": "GPU card environment variables for Hyperloom: card identity read by the session, GFX arch override, and runner card recording."
        "keywords": "Hyperloom, environment variables, GPU card, HYPERLOOM_GPU_CARD, HYPERLOOM_GFX_ARCH, HYPERLOOM_RUNNER_GPU_CARD"
---
# Hyperloom GPU card

A local session reads the GPUs selected by its visible-device mask, or all GPUs
when no mask is set. The first probe that describes a card supplies its hardware
measurements:

1. `amd-smi static --json`: name, architecture, memory, compute units, bandwidth
   and clock, where reported.
2. `rocm-smi --showproductname --showmeminfo vram --json`: name, arch and
   memory. No compute-unit count, bandwidth or clock, so there is no vendor
   peak or AITER CSV check.
3. torch's device properties (`gcnArchName`): name, arch and memory, as
   `rocm-smi`.

If SMI describes a card but reports an unusable product name such as `N/A` or
a PCI device ID, the local probe asks PyTorch for the name only. This extra
lookup can take up to 120 seconds. It matches cards by architecture and ROCm
device number when the order is known. Otherwise all possible matches must
agree on a usable name. The probe preserves SMI's measurements and keeps the
original record if the lookup fails or the name is ambiguous.

The local session requires its selected cards to be of one kind. It reports an
error if the probes cannot describe them or if the cards differ in architecture,
memory size or compute-unit count where both counts are known.

For a local `hyperloom run`, omitting `--gpu-type` uses the card's model name
as the workload label. A recovered `AMD Instinct MI300A` supplies `mi300a`.
An explicit `--gpu-type mi300x` keeps `mi300x` for results, recipe lookup and
custom script selection. The session still publishes the MI300A card and logs
a warning naming both labels. A hosted measurement requires an explicit GPU type.

| Variable | Set by | Description |
|----------|--------|-------------|
| `HYPERLOOM_GPU_CARD` | The session | The card the session read, as JSON (`name`, `device_id`, `gfx`, `compute_units`, `memory_mib`, `memory_bandwidth_gbps`, `engine_clock_mhz`); unset when it read none. Every process the session starts on its own host inherits it, specialists included, and reads the card from it instead of probing the GPU again. Not an operator setting: each start and resume overwrites or clears it. The manifest archives the same card as `gpu_card`. |
| `HYPERLOOM_GPU_POWER_SETTINGS` | The session | The power cap and perf level the session read from its cards, as JSON, recorded as `gpu.power_settings` in the platform fingerprint. Not an operator setting: each start and resume overwrites or clears it. |
| `HYPERLOOM_GFX_ARCH` | Operator | Stands in for the card's arch (`gfx950`; a suffix such as `:sramecc+` is dropped) wherever the session asks for its gfx target: provenance and the platform fingerprint (`gfx_arch`), the recipe KB identity, the enablement build's `PYTORCH_ROCM_ARCH`, quantization's scheme check, native builds (the llama.cpp server a session compiles) and their knob sweep. The launch row and the FP4 gate follow the card. |
| `HYPERLOOM_RUNNER_GPU_CARD` | Operator, on the app host | Path on the app host to a recording of `amd-smi static --json` taken on a node the measurement sandboxes run on. Required for a hosted multi-branch session whose tests run in measurement sandboxes: the app container holds none of their cards, so the session takes its card from this file and every runner checks its own cards against it before a test. A missing, unreadable or mixed recording stops the session before any test; see [Run hosted multi-branch on a new cluster](../../how-to/hosted-multibranch-new-cluster.md). |
