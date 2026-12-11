---
myst:
    html_meta:
        "description": "Targeted build (Rung 5) variables for Hyperloom: auto-escalation disable switch, aiter JIT directory, GPU target architecture, and framework Python interpreter."
        "keywords": "Hyperloom, environment variables, targeted builds, Rung 5, HYPERLOOM_ENABLEMENT_DISABLE_TARGETED_BUILD, PYTORCH_ROCM_ARCH, HYPERLOOM_FRAMEWORK_PYTHON, aiter"
---
# Hyperloom Targeted builds (Rung 5)

These variables control the Rung-5 off-loop compiled-component acquisition
step (AITER FP4/MLA/NSA kernels, sgl-kernel, and vLLM from source).  All are
optional; defaults are safe for standard single-node deployments.

| Variable | Default | Description |
|---|---|---|
| `HYPERLOOM_ENABLEMENT_DISABLE_TARGETED_BUILD` | Unset (`0`) | Set to `1` to completely disable Rung-5 auto-escalation.  When set, compiled-gap failures proceed to the stall gate without attempting a build.  Useful when the compile toolchain is unavailable or the session budget is too tight. |
| `INFERENCE_`<br>`OPTIMIZER_`<br>`AITER_JIT_DIR` | Aiter default | Per-attempt override set automatically to `<attempt_root>/aiter_jit` by each targeted build.  Override manually only when you need the global JIT cache to point at a pre-built location; leaving it unset lets each build use its own isolated directory. |
| `PYTORCH_ROCM_ARCH` | Detected | Explicit GPU target architecture (e.g. `gfx942`, `gfx950`) injected into each compile.  Set automatically to the arch of the session's card; operator-override applies to bare-metal installs outside the session.  **Compile target only — it does not participate in architecture detection.**  It names the archs a wheel is *built* for, not the installed device, so provenance ignores it entirely and resolves `gfx_arch` from `HYPERLOOM_GFX_ARCH`, then the session's card (see [GPU card](env-vars-gpu-card.md)). |
| `HYPERLOOM_`<br>`FRAMEWORK_PYTHON` | Unset | Explicit interpreter that launches the server for a from-source build (the venv Python the artifact was compiled against).  Set automatically from `FrameworkRuntime.runtime_python_exe` through `apply_runtime_override` into the per-variant YAML `benchmark.envs`.  Both backends export that mapping to the server env; the bypass backend additionally uses this value as the `python -m` interpreter.  Operators normally do not set this by hand. |

A multi-branch session's native builds read these from the `build.env` that
`python -m hyperloom_multibranch.toolbox.build_setup` writes; source it before
`hyperloom-multibranch run` rather than setting them by hand:

| Variable | Default | Description |
|---|---|---|
| `HYPERLOOM_BUILD_SIGNING_KEY` | Written by `build_setup` (`<root>/signing.pem`) | The build service's Ed25519 private key (mode 0600, this user's); its public key must be in the trust file. |
| `HYPERLOOM_BUILD_SOURCES` | Written by `build_setup` (`<root>/sources`) | Upstream checkouts, `<dir>/<component>/<commit>`, at the commits the image installs. |
| `HYPERLOOM_BUILD_IMAGE_ROOT` | Written by `build_setup` (`--image-root`) | The image's `site-packages`, from which the installed upstream commits are read. |
| `HYPERLOOM_BUILDER_IMAGE` | Unset (the active image) | Digest of the image the build runs in (`build_setup --builder-image`). |
| `HYPERLOOM_BUILD_SGLANG_REF` | Unset (the image's own commit) | Full sglang commit for an image that names none (`build_setup --sglang-ref`). |
| `HYPERLOOM_BUILD_CMAKE_ARGS` | Unset (none) | Shell-quoted arguments for llama.cpp's CMake configure step, one per `build_setup --cmake-arg=ARG` (the `=` is required, since `ARG` starts with `-`). They follow the runner's own arguments, so one that repeats a `-D` name overrides the runner's value; an argument CMake rejects fails the base build when the session starts. The argument text is part of the build key: changing, reordering or removing an argument rebuilds, and builds made with none are still reused. `build_setup` writes `build.env` from its own command line alone, so every run repeats each `--cmake-arg`; a run without them leaves the variable out, and a shell that sourced the earlier file keeps exporting it until `unset`. The files under a path an argument names are not part of the key, so give a rebuilt dependency a new, versioned prefix. See [Build against an external dependency](../../how-to/framework-from-checkout.md#build-against-an-external-dependency). |
| `HYPERLOOM_BUILD_DEP_PREFIX` | Unset (none) | A directory outside the system roots (`/usr`, `/opt`, ...) that llama.cpp's build and the measured server read, such as a dependency's install prefix (`build_setup --dep-prefix=DIR`). The bubblewrap sandbox of the compile and the test sandboxes of a session measured on this host show it read-only at the same path; a dependency under a system root needs none. Like `--cmake-arg`, it is repeated on every `build_setup` run. Its files are not part of the build key, so give a rebuilt dependency a new, versioned path. A directory that is itself a credential location (the home, `~/.ssh`) fails the base build, and one in a hidden entry of the home is refused when a session measured on this host starts. A session measured through the sandbox service needs the directory at the same path in its runner image. |
