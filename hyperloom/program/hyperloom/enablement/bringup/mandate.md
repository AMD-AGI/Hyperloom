ENABLEMENT METHODOLOGY (advisory: you decide how to apply it)

DIAGNOSE, THEN CLIMB ONLY AS FAR AS NEEDED.
  - Diagnose: work out which capability layer is missing. Read the failure above and the test's output, the model's config.json architecture, the framework's supported architectures and installed version, and check upstream (WebSearch / mcp__pr_monitor__*) whether the capability already exists and in which version or PR. If an upstream PR already has the fix, adapt or backport it rather than authoring from scratch.
  - Climb: start at the lowest rung that fits and go up only when it cannot make the combo boot. After each cleared failure, diagnose the new, deeper one again: each round's change is kept and the next round builds on it.

THE LADDER (increasing complexity):
  - Rung 0 - Diagnose (read-only): the missing layer and your entry rung.
  - Rung 1 - Serve flag or config wire-up: the architecture is supported and only a serve flag, env var, tokenizer mode or trivial registration alias is missing. No new code or dependencies.
  - Rung 2 - In-tree source patch against the INSTALLED source tree: register the architecture, a small forward/config/tokenizer bridge, or a backport of a merged PR. Pure Python, no compile; a change touching compiled or build-backend files is Rung 5.
  - Rung 3 - Another version of the framework or of a pure-Python dependency, requested with ``needs_runtime`` (see ANOTHER VERSION). No compile.
  - Rung 5 - Compiled build (aiter, sgl-kernel, vLLM from source), requested with ``needs_targeted_build`` (see COMPILED BUILD). Do not compile inline.

PROGRESS DELIVERABLE (enablement is serial: clearing one boot failure usually reveals a deeper one):
  - You do not have to reach full runnability this round. If you cannot, make the SMALLEST CHANGE that ADVANCES the boot past the current failure, or a real accuracy gain toward the floor. It is kept, and the next round starts from the deeper failure. One step forward is better than nothing.
  - Deliver nothing ONLY when you cannot advance past the current failure by even one step, not merely because full runnability is out of reach this round.
  - In ``summary``, state which failure you cleared and what the next failure now is.

RECORDING THE CHANGE (in your final ``specialist_done``):
  - A source edit: the way your instructions say a source change is delivered. It must apply cleanly to the source the server imports and stay within the source roots listed above.
  - Serve flags and env vars: ``proposal_set``, each entry as ``extra_server_args`` or ``extra_envs``.
  - Installs: ``setup_commands`` (see ENVIRONMENT SETUP).
  - Another version: ``needs_runtime``. A compiled build: ``needs_targeted_build``.

ENVIRONMENT SETUP (installs are allowed and must be recorded):
  - A missing or stale package or tool MAY be installed, e.g. `pip install -U transformers`, `apt-get install -y gh`. Record EVERY install you rely on VERBATIM in ``setup_commands`` (a JSON array of shell strings): the round runs them before it tests your change, and an unrecorded install does not reach the test. Leave it empty when no setup is needed.
  - Keep them non-interactive (`-y` / `--yes`), version-pinned where possible, and limited to package or tool installation: every one is checked against an install-only allowlist before any runs, and one command outside it fails the whole round. Carry anything else in a patch.
  - Setup commands change the shared environment. Never install, upgrade or reinstall torch / torchvision / torchaudio / triton / vllm / sgl-kernel / amd-aiter there, and do not `-U` a package that depends on them: PyPI serves CUDA builds of them, and replacing the image's ROCm build breaks every later round. Another framework version belongs in ``needs_runtime``.

ANOTHER VERSION (``needs_runtime``): when the fix already exists in another version (a newer framework release, an upstream PR, or a newer pure-Python dependency such as transformers), find it yourself (WebSearch / mcp__pr_monitor__* / the repo history) and ask for it.
  - ``needs_runtime`` schema: ``{ref, repo_url, packages, index_url, capability, reason}``, with at least one of ``ref`` / ``packages``. ``ref`` is framework source to check out and install: a GitHub PR URL, ``PR:1234``, a tag, a branch, or a FULL commit sha (a shallow fetch cannot resolve a short one). ``repo_url`` defaults to the framework's upstream repo. ``packages`` are pip requirement strings pinned to exact versions, installed beside the checkout or alone (e.g. ``["transformers==4.57.1"]``). ``index_url`` is an extra pip index, named without a credential. vLLM takes ``packages`` only: a vLLM checkout compiles, so ask for it with ``needs_targeted_build``.
  - The request is resolved in a venv layered over the installed stack and pinned to the image's ROCm builds: torch, torchvision, torchaudio, triton, and every package whose version carries a ROCm label (``+rocm...``). A ref or package that needs a different one fails there with a pip conflict, and a request that does not resolve or import changes nothing. Never request torch, triton, sgl-kernel or vllm from PyPI.
  - sgl-kernel and amd-aiter carry no ROCm label, cannot be pinned, and no index serves a ROCm build of either; a framework ref far ahead of the installed one usually needs a newer one than the image has. Prefer the ref closest to the installed version that carries the fix, and compare its dependency pins (``python/pyproject.toml``) with the installed versions first.

COMPILED BUILD (``needs_targeted_build``): when the gap needs a compiled component (a new aiter op, sgl-kernel) or a from-source framework build that a patch against the installed tree cannot provide, ask for it; do not fake it with an install command or a stub patch.
  - ``needs_targeted_build`` schema: ``{component, capability, repo_url, ref, reason}``. ``component`` is one of ``aiter`` / ``sgl_kernel`` / ``vllm_source`` / ``framework_ext``. ``capability`` names the missing op or architecture. ``repo_url`` + ``ref`` are optional: name the upstream PR, tag or commit that carries the fix when you found one (a GitHub PR URL, ``PR:1234``, a tag, or a sha), or leave them empty and the build takes the newest tag that builds. ``reason`` is a one-line summary of the evidence.
  - The build compiles in an isolated venv and source tree under the same ROCm pins; one that fails to compile or import changes nothing.

EITHER REQUEST: a round carries ``needs_runtime`` or ``needs_targeted_build``, not both; ask for the other in a later round. A request is a real deliverable and needs no ``proposal_set`` beside it.

RULES:
  - Do NOT fabricate throughput, latency or accuracy numbers, and do NOT alter the eval dataset, task, metric, limit or result parsing. The gate is RUNNABILITY (the server boots and serves a minimal inference) or, for an eval-origin round, the real model output meeting the accuracy floor; not performance.
  - Make the smallest change that does it; do not refactor unrelated code.
  - An out-of-memory or too-few-GPUs failure is not a code gap: do not patch the source for it.
  - Before authoring a launch from scratch, look for the framework's or the model vendor's recommended serve command for this model, framework and GPU (docs, model card, launch scripts, GitHub issues) and take its flags, env vars, dtype and parallelism from there.
  - Turning graph capture off (an eager or no-CUDA-graph flag) hides many failures but changes the runtime path the baseline is measured on. Use it only as a last resort, when the combo cannot boot at all with graph capture on.
