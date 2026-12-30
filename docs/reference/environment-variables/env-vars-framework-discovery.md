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
| `HYPERLOOM_FRAMEWORK_SOURCE_ROOTS`      | Merged with the installed, editable and explicit framework roots and the image defaults (`/sgl-workspace/{aiter,sglang,vllm}`, `/app/ATOM/atom/`, `/app/xDiT/`) | Colon-separated supplement to the search roots returned by `hyperloom.frameworks.framework_paths.resolve_kernel_search_roots`, used for source search and flag discovery. Non-absolute entries are dropped with a warning. Populated automatically by `hyperloom/program/hyperloom/host_setup/assets/install.sh`'s `_probe_framework_source_roots` step (using `hyperloom.frameworks.framework_paths.probe_framework_source_roots_for_env`).   |
| `HYPERLOOM_ACTIVE_IMAGE_REF` | Unset | Reference of the image the session runs in, named together with `HYPERLOOM_ACTIVE_IMAGE_DIGEST`: one of the two alone is refused. Nothing in a container states its own image: the operator or the launcher exports both before the launch. A session on this machine's cards that is given neither runs on the identity of its software stack, `hyperloom-stack/<framework>-<version>` at a `sha256` of the stack's probed versions and files, and sets both to it (see [Run a Hyperloom session](../../how-to/run-multibranch.md)). |
| `HYPERLOOM_ACTIVE_IMAGE_DIGEST` | Unset | Digest of that image, as `sha256:<64 hex>`; a malformed or all-zero digest is refused the same way. |
| `HYPERLOOM_ENGINE_ROOT` | Unset: the folder `hyperloom/campaign` of a clone of Hyperloom, when there is an engine in it; for an installed wheel, the engine it carries | A checkout of the engine, which `--autonomous-agent engine` starts a branch from in place of the clone's or the wheel's own. A path that is no checkout of the engine is refused. See [Run a session with an engine branch](../../how-to/engine-branch.md). |
| `AITER_REF` | Unset | Optional bare-metal AITER install pin. When unset, the installer selects the newest tag compatible with the installed torch/triton stack. |
| `ATOM_REF` | `fe1099b15ddc52e6873e1932935f722864cdeee0` | Full commit SHA that `--install-framework atom` checks out from `ATOM_REPO` (default `https://github.com/ROCm/ATOM.git`) into `ATOM_ROOT`. The default is the commit `rocm/atom-dev:v0.1.7-rc0` was built from. |
| `SGLANG_ROOT`, `AITER_ROOT`, `ATOM_ROOT` | `/opt/hyperloom/sglang`, `/opt/hyperloom/aiter`, `/opt/hyperloom/atom` | Where a bare-metal `--install-framework` builds SGLang, AITER and ATOM from source, beside `VLLM_ROOT` (`/opt/hyperloom/vllm`). A multi-branch session lays its patches over a framework only inside the image (`/opt`, `/app`, `/usr` or `/sgl-workspace`), so a root outside those, such as the workspace cache, stops its start with `neither installed in site-packages nor an editable tree inside the image`. |
