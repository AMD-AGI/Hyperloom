---
myst:
    html_meta:
        "description": "Framework and source-tree discovery variables for Hyperloom: source search roots, rescue paths, aiter JIT directory, the active image identity, and install version pins."
        "keywords": "Hyperloom, environment variables, framework discovery, INFERENCE_OPTIMIZER_FRAMEWORK_SOURCE_ROOTS, HYPERLOOM_ACTIVE_IMAGE_REF, AITER_REF, ATOM_REF"
---
# Hyperloom framework discovery

The following variables configure framework source discovery and path overrides.

| Variable                                          | Default                                                                | Description                                                                                                                                            |
|---------------------------------------------------|------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------|
| `INFERENCE_OPTIMIZER_FRAMEWORK_SOURCE_ROOTS`      | Merged with the installed, editable and explicit framework roots and the image defaults (`/sgl-workspace/{aiter,sglang,vllm}`, `/app/ATOM/atom/`, `/app/xDiT/`) | Colon-separated supplement to the search roots returned by `hyperloom.frameworks.framework_paths.resolve_kernel_search_roots`, used for source search and flag discovery. Non-absolute entries are dropped with a warning. Populated automatically by `src/hyperloom/host_setup/assets/install.sh`'s `_probe_framework_source_roots` step (using `hyperloom.frameworks.framework_paths.probe_framework_source_roots_for_env`).   |
| `INFERENCE_OPTIMIZER_AITER_JIT_DIR`               | Aiter default                                                          | Override the aiter just-in-time (JIT) cache root. See [Targeted builds (Rung 5)](env-vars-targeted-builds.md).  |
| `HYPERLOOM_ACTIVE_IMAGE_REF` | Unset | Reference of the image the session runs in. `hyperloom optimize --framework llamacpp` builds its server from the `--framework-path` checkout and keys every build by that image, so it refuses to start (exit 2) unless this and `HYPERLOOM_ACTIVE_IMAGE_DIGEST` are set. Nothing in a container states its own image and no step of this flow sets them: the operator exports both before the launch. Multi-branch sessions read the same pair; a multi-branch session on this machine's cards that is given neither runs on the identity of its software stack, `hyperloom-stack/<framework>-<version>` at a `sha256` of the stack's probed versions and files, and sets both to it (see [Run a multi-branch session](../../how-to/run-multibranch.md)). Hosted multi-branch sessions still require both. |
| `HYPERLOOM_ACTIVE_IMAGE_DIGEST` | Unset | Digest of that image, as `sha256:<64 hex>`; a malformed or all-zero digest is refused the same way. |
| `AITER_REF` | Unset | Optional bare-metal AITER install pin. When unset, the installer selects the newest tag compatible with the installed torch/triton stack. |
| `ATOM_REF` | `fe1099b15ddc52e6873e1932935f722864cdeee0` | Full commit SHA that `--install-framework atom` checks out from `ATOM_REPO` (default `https://github.com/ROCm/ATOM.git`) into `ATOM_ROOT` (default `<deps root>/atom`). The default is the commit `rocm/atom-dev:v0.1.7-rc0` was built from. |
