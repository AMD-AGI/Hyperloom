---
myst:
    html_meta:
        "description": "Framework and source-tree discovery variables for Hyperloom: source search roots, rescue paths, aiter JIT directory, the active image identity, and install version pins."
        "keywords": "Hyperloom, environment variables, framework discovery, HYPERLOOM_FRAMEWORK_SOURCE_ROOTS, HYPERLOOM_ACTIVE_IMAGE_REF, AITER_REF, ATOM_REF"
---
# Hyperloom framework discovery

The following variables configure framework source discovery and path overrides.

| Variable                                          | Default                                                                | Description                                                                                                                                            |
|---------------------------------------------------|------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------|
| `HYPERLOOM_FRAMEWORK_SOURCE_ROOTS`      | Merged with the installed, editable and explicit framework roots and the image defaults (`/sgl-workspace/{aiter,sglang,vllm}`, `/app/ATOM/atom/`, `/app/xDiT/`) | Colon-separated supplement to the search roots returned by `hyperloom.frameworks.framework_paths.resolve_kernel_search_roots`, used for source search and flag discovery. Non-absolute entries are dropped with a warning. Populated automatically by `examples/multi-run/hyperloom/host_setup/assets/install.sh`'s `_probe_framework_source_roots` step (using `hyperloom.frameworks.framework_paths.probe_framework_source_roots_for_env`).   |
| `HYPERLOOM_ACTIVE_IMAGE_REF` | Unset | Reference of the image the session runs in, named together with `HYPERLOOM_ACTIVE_IMAGE_DIGEST`: one of the two alone is refused. Nothing in a container states its own image: the operator or the launcher exports both before the launch. A session on this machine's cards that is given neither runs on the identity of its software stack, `hyperloom-stack/<framework>-<version>` at a `sha256` of the stack's probed versions and files, and sets both to it (see [Run a Hyperloom session](../../how-to/run-multibranch.md)). A hosted session requires both. |
| `HYPERLOOM_ACTIVE_IMAGE_DIGEST` | Unset | Digest of that image, as `sha256:<64 hex>`; a malformed or all-zero digest is refused the same way. |
| `HYPERLOOM_ENGINE_ROOT` | Unset: a checkout put in the folder `arbor/` at the root of a clone of Hyperloom, when there is one | The engine's checkout, which `hyperloom engine` runs and `--autonomous-agent engine` starts a branch from. A path that is no checkout of the engine is refused. Hyperloom's tree and its wheel carry no engine, so name a checkout here. See [Run a session with an engine branch](../../how-to/engine-branch.md). |
| `AITER_REF` | Unset | Optional bare-metal AITER install pin. When unset, the installer selects the newest tag compatible with the installed torch/triton stack. |
| `ATOM_REF` | `fe1099b15ddc52e6873e1932935f722864cdeee0` | Full commit SHA that `--install-framework atom` checks out from `ATOM_REPO` (default `https://github.com/ROCm/ATOM.git`) into `ATOM_ROOT` (default `<deps root>/atom`). The default is the commit `rocm/atom-dev:v0.1.7-rc0` was built from. |
