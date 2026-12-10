# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The authoring task handed to the enablement specialist.

The mandate says what to repair and how to choose a repair. How a result is handed in (where a source edit goes, which
file names it, who runs a recorded install) differs between the callers that render it, so each caller's own
instructions say that and the mandate names no such mechanism.

:func:`build_mandate` turns a framework/model and a :class:`.FailureSignature`
into the task text: the failure, the source roots, the rung ladder and the
patch invariants.

No network or LLM access; :func:`build_mandate` reads the local filesystem
(source-root probe + installed package version).
"""

from __future__ import annotations

import importlib.metadata

from hyperloom.common.failure_signature import FailureSignature
from hyperloom.inference_optimizer.framework_paths import (
    resolve_kernel_search_roots,
    summarise_framework_root_discovery,
)
from hyperloom.inference_optimizer.framework_registry import python_package


# Source-root families the authored patch may target (fallback when discovery fails).
_FRAMEWORK_ROOT_HINT = "the serving-framework source tree (e.g. sglang / vllm / atom)"
_ROCM_HIP_ROOT_HINT = "the ROCm / HIP / aiter source tree (/opt/rocm, aiter)"


def _resolve_package_version(package: str) -> str:
    """Return the installed version of *package*, or empty string when it is not installed."""
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return ""


def _resolve_actual_root_hints(framework: str) -> list[str]:
    """Return concrete source-root strings for the mandate (never empty).

    Falls back to the generic prose hints when discovery yields nothing. Also
    appends version info for the target framework package.
    """
    roots = resolve_kernel_search_roots()
    if roots:
        hints: list[str] = list(roots)
        hints.append(f"(discovery summary: {summarise_framework_root_discovery(':'.join(roots))})")
        pkg_name = python_package(framework)
        ver = _resolve_package_version(pkg_name) if pkg_name else ""
        if ver:
            hints.append(f"({pkg_name} installed version: {ver})")
        # Always include the ROCm/HIP root hint (authoring sub-agent always
        # has /opt/rocm in scope for ROCm-side fixes, regardless of whether
        # probe discovered it or not).
        if not any(_ROCM_HIP_ROOT_HINT in h for h in hints):
            hints.append(_ROCM_HIP_ROOT_HINT)
        # Keep the generic framework hint as context even when real paths exist.
        if not any(_FRAMEWORK_ROOT_HINT in h for h in hints):
            hints.append(_FRAMEWORK_ROOT_HINT)
        return hints
    return [_FRAMEWORK_ROOT_HINT, _ROCM_HIP_ROOT_HINT]


# Invariants every enablement deliverable must respect.
ENABLEMENT_PATCH_INVARIANTS: tuple[str, ...] = (
    "If the fix requires a source edit, it MUST apply cleanly to the source the "
    "server imports; hand it in the way your instructions say a source change is "
    "delivered. A serve-flag, env-var, or dependency-install fix requires no "
    "source edit at all — record the change in ``proposal_set`` (for env/flag) "
    "or ``setup_commands`` (for installs).",
    "Keep *source edits* to the code of the source roots listed below; changing "
    "any other code is outside this mandate. (Environment setup via ENVIRONMENT "
    "SETUP below is separate and allowed.)",
    "Do NOT fabricate throughput/latency/accuracy numbers, and do NOT alter the "
    "eval dataset/task/metric/limit or the result parsing to inflate a score — the "
    "gate here is RUNNABILITY (server boots + minimal inference) or, for an "
    "eval-origin round, the real model output meeting the accuracy floor; not perf.",
    "Prefer the smallest bridging change that makes the combo run correctly — or, "
    "when that is out of reach this round, the SMALLEST CHANGE (patch, serve flag, "
    "env var, or install) that ADVANCES past the current failure (a deeper boot gap, "
    "or a real accuracy gain toward the floor) (see PROGRESS DELIVERABLE below); "
    "do not refactor unrelated code.",
    "If an upstream PR already implements the fix, adapt/backport it rather than authoring from scratch.",
)

# Environment-setup authorization: a dependency or tool install is a valid
# repair, recorded verbatim in ``specialist_done.setup_commands`` so the round
# runs it before its test.
ENABLEMENT_SETUP_GUIDANCE: tuple[str, ...] = (
    "A missing/stale package or CLI tool MAY be installed when that is what the "
    "model needs to build or run — e.g. `pip install -U transformers`, "
    "`pip install <dep>`, `apt-get install -y gh`, `npm install -g <tool>`. Use "
    "non-interactive, version-pinned commands where possible.",
    "For EVERY install/setup command you rely on, record it VERBATIM in the "
    "`setup_commands` list of your final `specialist_done` (a JSON array of "
    "shell strings). The round runs these (allowlisted) before it tests your "
    "change, so an install you depend on is there for the test. An unrecorded "
    "install will NOT reach it.",
    "Keep setup commands minimal and deterministic (pin versions), non-"
    "interactive (`-y` / `--yes`), and limited to package/tool installation. "
    "Every one is validated against an install-only allowlist BEFORE "
    "running any of them, and a single command that is not an install fails "
    "the whole round — carry anything else in a patch instead.",
    "Setup commands change the SHARED environment. Never install, upgrade or "
    "reinstall torch / torchvision / torchaudio / triton / vllm / sgl-kernel / "
    "amd-aiter there, and do not `-U` a package that depends on them: PyPI "
    "serves CUDA builds of all of them, and replacing the image's ROCm build "
    "breaks every later round. A different framework version belongs in a "
    "``needs_runtime`` request instead.",
    "If NO environment setup is needed (a pure source fix), leave `setup_commands` empty.",
)

# Serial-enablement progress contract. A brand-new architecture or a large
# capability gap rarely becomes fully runnable inside a single budget window.
# The gate REWARDS partial progress: a change that only advances the boot to a
# *new, deeper* failure is KEPT and stacked as a base for the next round (see
# ``bringup.observe.round_advanced``). Advancing the boot ONE step is therefore
# an explicit, valid deliverable rather than grounds for returning nothing.
ENABLEMENT_PROGRESS_GUIDANCE: tuple[str, ...] = (
    "INCREMENTAL PROGRESS IS A FIRST-CLASS DELIVERABLE. Enablement gaps are "
    "serial: clearing one boot failure usually reveals a deeper one. You do NOT "
    "have to reach full end-to-end runnability in this one budget window.",
    "If you cannot make the combo fully run, apply the SMALLEST CHANGE that "
    "ADVANCES the boot PAST THE CURRENT failure — clear THIS error even if a "
    "new, different failure then appears. The change is kept permanently in the "
    "tree; the next round builds on it from the deeper failure. One step forward "
    "is strictly better than returning nothing. The change may be a source patch, "
    "a serve flag, an env var, or a dependency install — whichever is simplest.",
    "Record the change: a source change the way your instructions say one is "
    "delivered, serve-flag or env-var changes in ``proposal_set`` (each entry "
    "as ``extra_server_args`` or ``extra_envs``), dependency installs in "
    "``setup_commands``. In ``summary`` state which failure you cleared and "
    "what the next (deeper) failure now is.",
    "Deliver nothing ONLY when you cannot advance past the CURRENT failure "
    "by even one step — NOT merely because full runnability is out of reach this "
    "round.",
)


# Rung 5 contract: the specialist names the compiled component and, when it found one, the ref that carries the fix.
# The build runs in an isolated venv and tree under the image's ROCm pins; what it built is installed into the
# environment the server runs in only once the build compiled and imports.
ENABLEMENT_BUILD_REQUEST_GUIDANCE: tuple[str, ...] = (
    "REQUESTING A COMPILED / FROM-SOURCE BUILD. If clearing this gap needs a "
    "*compiled* component (a new AITER FP4/MLA/NSA op, sgl-kernel) or a "
    "from-source framework build (e.g. a newer vLLM that NATIVELY implements "
    "this architecture, which a source patch against the INSTALLED tree cannot "
    "provide), do NOT fake it with an install command or a stub patch, and do "
    "not compile inline. Emit a ``needs_targeted_build`` object in your final "
    "``specialist_done``.",
    "``needs_targeted_build`` schema: ``{component, capability, repo_url, ref, "
    "reason}``. ``component`` is one of ``aiter`` / ``sgl_kernel`` / "
    "``vllm_source`` / ``framework_ext``. ``capability`` names the missing op / "
    "arch (e.g. ``deepseek_v4_nsa`` / ``fp4_moe``). ``repo_url`` + ``ref`` are "
    "OPTIONAL but HIGH-VALUE: if you found (via WebSearch / mcp__pr_monitor__*) "
    "a specific upstream PR / tag / commit that implements the fix, name it "
    "(a GitHub PR URL, ``PR:1234``, a tag, or a sha) so the build checks out "
    "exactly that; leave them empty for tag-descending autoselect. ``reason`` "
    "is a one-line evidence summary.",
    "The build compiles in an isolated venv and source tree, pinned to the "
    "image's ROCm stack; a build that fails to compile or import changes "
    "nothing and the round is discarded. One that succeeds is packaged as "
    "wheels and INSTALLED INTO THE ENVIRONMENT THE SERVER RUNS IN, where it "
    "replaces the image's build of that component, and the round's test then "
    "runs on it. See the install rules below.",
)

# Rung 3 contract: the specialist names the version that carries the fix. It is resolved in a throwaway venv pinned to
# the image's ROCm stack, and what resolved there is installed into the environment the server runs in.
ENABLEMENT_RUNTIME_REQUEST_GUIDANCE: tuple[str, ...] = (
    "REQUESTING ANOTHER VERSION. When the fix already exists in another "
    "version — a newer framework release, an upstream PR, or a newer pure-Python "
    "dependency such as transformers — find it yourself (WebSearch / "
    "mcp__pr_monitor__* / the repo history) and emit a ``needs_runtime`` object "
    "in your final ``specialist_done``. Nothing else enables it — no operator "
    "setting, no failure-kind gate.",
    "``needs_runtime`` schema: ``{ref, repo_url, packages, index_url, "
    "capability, reason}``, with at least one of ``ref`` / ``packages``. ``ref`` "
    "is framework source to check out, build and install: a GitHub PR URL, "
    "``PR:1234``, a tag, a branch, or a FULL commit sha (a shallow fetch cannot "
    "resolve a short one). ``repo_url`` defaults to the framework's upstream "
    "repo. ``packages`` are pip requirement strings installed beside the "
    'checkout, or alone without a ref (e.g. ``["transformers==4.57.1"]``) — pin '
    "exact versions. ``index_url`` is an extra pip index, named without a "
    "credential. vLLM accepts ``packages`` only: a vLLM checkout compiles, so "
    "ask for it via ``needs_targeted_build``.",
    "The request is first resolved in a throwaway venv layered over the "
    "installed stack. A request that does not resolve or import there changes "
    "nothing and the round is discarded. One that does is INSTALLED INTO THE "
    "ENVIRONMENT THE SERVER RUNS IN — the checkout as a wheel built from it, "
    "each package at the version the venv resolved — and the round's test then "
    "runs on it. See the install rules below.",
    "TORCH / ROCm RISK — check before you pick a version. The install pins "
    "the image's ROCm builds: torch, torchvision, torchaudio, triton, and every "
    "package whose version carries a ROCm label (``+rocm...``). A ref or package "
    "that needs a different torch / triton fails in the venv with a pip conflict "
    "instead of swapping the GPU stack. PyPI serves only CUDA builds of torch, "
    "triton, sgl-kernel and vllm — never request those from PyPI.",
    "Compiled ROCm packages WITHOUT a ROCm label — sglang-kernel (sgl-kernel) "
    "and amd-aiter — cannot be pinned, so a request whose resolution would "
    "replace either with an index build is refused. A framework ref far ahead "
    "of the installed one usually requires a newer sglang-kernel / aiter the "
    "image does not have. Prefer the ref closest to the installed version that "
    "carries the fix (a backport PR, or the release just after it), and compare "
    "its dependency pins (``python/pyproject.toml``) with the installed versions "
    "first.",
)

# What holds for either request once it is installed: nothing undoes it.
ENABLEMENT_INSTALL_RULES: tuple[str, ...] = (
    "AN INSTALL IS NOT UNDONE. It replaces packages of the environment every "
    "later round, and every session started from this repair, runs on. The "
    "round's test runs AFTER the install: if it does not pass or stop at a "
    "deeper failure than before, the whole repair ENDS there, with the "
    "environment changed. Ask for an install only when no lower rung can clear "
    "the failure, and only for a version or ref you have evidence carries the "
    "fix.",
    "A round carries ``needs_runtime`` or ``needs_targeted_build``, not both; "
    "ask for the other in a later round. Launch changes (``proposal_set``) may "
    "accompany it.",
    "A round that asks for an install delivers NO source patch: your worktree "
    "holds the packages the install replaces. Patch what was installed in the "
    "next round, whose worktree holds it. An install that replaces a component "
    "an earlier kept patch is cut against is refused, so when both are needed, "
    "ask for the install first.",
    "An install counts as a real deliverable: the round is tested on it even with an empty ``proposal_set``.",
)


_LADDER_TWO_AXES: tuple[str, ...] = (
    "DIAGNOSE ONCE, THEN CLIMB ONLY AS FAR AS NEEDED. Enablement has two axes:",
    "  - Diagnosis: work out WHICH capability layer is missing. Read the failure "
    "signature below, read the model's config.json architecture, check the "
    "framework's supported-architecture registry and installed version, and check "
    "upstream (WebSearch / mcp__pr_monitor__*) whether the capability already "
    "exists and in which version/PR. This picks your ENTRY rung.",
    "  - Climb: start at the LOWEST plausible rung and go up only when the current "
    "rung cannot make it boot. A model whose architecture is already supported but "
    "merely un-wired needs only the cheap top rungs (a flag / a small patch) — do "
    "NOT pull code or compile for it. A genuinely-new architecture climbs higher.",
    "After each cleared boot failure, RE-DIAGNOSE the new (deeper) failure and pick "
    "a rung again — enablement is serial and each round's fix is cumulative.",
)

_LADDER_RUNGS: tuple[str, ...] = (
    "Rung 0 - Diagnose / capability-gap localization (read-only): classify the "
    "failure, read config.json, check the supported-arch registry + version, look "
    "up upstream. Output: the missing layer and your chosen entry rung.",
    "Rung 1 - Serve-flag / config wire-up: the architecture is supported and only a "
    "serve flag / env / tokenizer-mode / trivial registration alias is missing. No "
    "new code or dependencies.",
    "Rung 2 - In-tree source patch: a unified diff against the INSTALLED source tree "
    "— register the arch, a small forward/config/tokenizer bridge, or backport a "
    "merged PR. Pure Python, no compile; a change touching compiled or "
    "build-backend files defers to Rung 5.",
    "Rung 3 - Another version: the capability lives in a DIFFERENT version of the "
    "framework or of a pure-Python dependency — request that ref / those "
    "packages via needs_runtime (see below). It is tried in a throwaway venv, "
    "then installed into the environment the server runs in. No compile.",
    "Rung 5 - Compiled build: AITER / sgl-kernel / vLLM-from-source, built in an "
    "isolated venv with the same ROCm pins as Rung 3, then installed into the "
    "environment the server runs in. Request it via needs_targeted_build (see "
    "below); do not compile inline.",
)

_LADDER_KIND_TO_RUNG: tuple[str, ...] = (
    "serve_flag / tokenizer_error -> Rung 1",
    "missing_model_arch (pure registration) / capability_disabled -> Rung 2",
    "missing_model_arch / missing_weight (absent here, present in another version) -> Rung 3",
    "import_error -> Rung 2 (pure Python) or Rung 5 (compiled / build-backend files)",
    "hip_kernel_missing / hip_runtime_error / native unsupported_dtype / missing compiled symbol -> Rung 5",
    "resource_constraint (OOM / GPU count) -> NOT a code gap; cannot be patched",
    "accuracy_below_floor / eval_generation_pathology / eval_runtime_failure -> "
    "re-diagnose against the failing eval contract (answer quality, or generation "
    "that never terminates), then enter at the rung the underlying gap implies",
)


# Hard-won operational heuristics, distilled from repeated enablement rounds.
# Unlike the patch invariants (hard rules) and ladder rungs (methodology),
# these are judgment calls the specialist should weigh before reaching for a
# fix — read before you start.
ENABLEMENT_HEURISTICS: tuple[str, ...] = (
    "`--enforce-eager` / `--disable-cuda-graph` / `--disable-decode-cuda-graph` / "
    "`--disable-prefill-cuda-graph` (or any equivalent force-eager "
    "flag) is a DANGEROUS lever. Disabling graph capture papers over many "
    "unrelated failures, but it also silently changes the runtime path and can "
    "cause the baseline itself to regress or behave abnormally (different "
    "latency/throughput profile, masked kernel issues) relative to the graphed "
    "path. Treat it as a measure of LAST RESORT with a narrow, limited scope — "
    "reach for it only when the combo genuinely cannot boot AT ALL with graph "
    "capture enabled — never as a default, a convenience shortcut, or a way to "
    "quietly make an eval pass.",
    "SEARCH FOR THE OFFICIAL LAUNCH COMMAND BEFORE AUTHORING FROM SCRATCH. You "
    "can read the current framework (e.g. sglang / vllm), the model "
    "architecture, and the GPU type from the task context — use WebSearch (or "
    "mcp__pr_monitor__*) to find the framework's or model vendor's own "
    "recommended serve command for that (model, backend, GPU) combination "
    "(official docs, model card, launch scripts, GitHub examples/issues). Mine "
    "it for the right flags, env vars, dtype, and parallelism settings instead "
    "of guessing blind. This is an important step that keeps you from "
    "reinventing the wheel behind closed doors.",
)


#: The guidance the ladder book folds in after its rungs, each under its heading.
_GUIDANCE_SECTIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("ENVIRONMENT SETUP (installs are allowed AND must be recorded):", ENABLEMENT_SETUP_GUIDANCE),
    ("PROGRESS DELIVERABLE (serial enablement — advancing the boot one step counts):", ENABLEMENT_PROGRESS_GUIDANCE),
    (
        "ANOTHER VERSION (request a framework / dependency version that already has the fix):",
        ENABLEMENT_RUNTIME_REQUEST_GUIDANCE,
    ),
    (
        "COMPILED BUILD (request a compiled / from-source component when a patch cannot deliver it):",
        ENABLEMENT_BUILD_REQUEST_GUIDANCE,
    ),
    ("INSTALL RULES (for a needs_runtime or needs_targeted_build request):", ENABLEMENT_INSTALL_RULES),
    ("HEURISTICS (judgment calls worth weighing before you reach for a fix):", ENABLEMENT_HEURISTICS),
)


def build_enablement_ladder_book(signature: FailureSignature | None = None) -> str:
    """Render the advisory enablement methodology (the "ladder book").

    Prose only: the two axes (diagnose once / climb as needed), the rung
    ladder, an advisory ``kind -> recommended entry rung`` table, and the folded
    environment-setup / incremental-progress / another-version / compiled-build guidance. When a
    ``signature`` is given, a one-line entry-rung hint is added; it never routes
    deterministically.
    """
    lines: list[str] = ["ENABLEMENT METHODOLOGY (advisory — you decide how to apply it):", ""]
    lines.extend(_LADDER_TWO_AXES)
    lines.append("")
    lines.append("THE LADDER (increasing complexity — enter at the lowest rung that fits):")
    for rung in _LADDER_RUNGS:
        lines.append(f"  - {rung}")
    lines.append("")
    lines.append("FAILURE-KIND -> RECOMMENDED ENTRY RUNG (advisory, not a hard mapping):")
    for m in _LADDER_KIND_TO_RUNG:
        lines.append(f"  - {m}")
    kind = (getattr(signature, "kind", "") or "").strip() if signature is not None else ""
    if kind:
        lines.append("")
        lines.append(f"This failure classified as `{kind}` — use the table above to pick your entry rung.")
    for title, guidance in _GUIDANCE_SECTIONS:
        lines += ["", title, *(f"  - {entry}" for entry in guidance)]
    return "\n".join(lines)


def build_mandate(
    framework: str,
    model: str,
    signature: FailureSignature,
    *,
    source_context: str = "",
) -> str:
    """Render the authoring task handed to the enablement specialist.

    Args:
        framework: Target serving framework.
        model: Model id/path that must become runnable.
        signature: The verdict the round was dispatched on. The caller owns it;
            the mandate never re-derives a signature from prompt text.
        source_context: Optional snippet of source lines near the offending
            site, injected verbatim to ground the authoring sub-agent. Empty
            omits the block.

    Returns:
        str: A multi-line prompt body for the authoring sub-agent.
    """
    lines: list[str] = []
    lines.append(
        f"GOAL: make model `{model}` run correctly under the `{framework}` backend. "
        "It currently fails to start, or it starts but fails its accuracy eval."
    )
    lines.append("")
    lines.append(f"FAILURE CLASS: {signature.kind} (confidence {signature.confidence:.2f}).")
    if signature.secondary_kinds:
        lines.append(f"SECONDARY FAILURE CLASSES (also matched): {', '.join(signature.secondary_kinds)}")
    if signature.offending_file:
        lines.append(f"OFFENDING FILE (best guess): {signature.offending_file}")
    if signature.offending_symbol:
        lines.append(f"OFFENDING SYMBOL: {signature.offending_symbol}")
    if signature.raw_excerpt:
        lines.append(f"ERROR EXCERPT: {signature.raw_excerpt}")
    if source_context.strip():
        lines.append("")
        lines.append("SOURCE CONTEXT (near offending site):")
        lines.append("```")
        lines.append(source_context.rstrip("\n"))
        lines.append("```")
    lines.append("")
    lines.append("SOURCE ROOTS TO SEARCH (advisory — where this session's code lives):")
    for hint in _resolve_actual_root_hints(framework):
        lines.append(f"  - {hint}")
    lines.append("")
    lines.append(build_enablement_ladder_book(signature))
    lines.append("")
    lines.append("INVARIANTS:")
    for inv in ENABLEMENT_PATCH_INVARIANTS:
        lines.append(f"  - {inv}")
    return "\n".join(lines)


__all__ = [
    "ENABLEMENT_BUILD_REQUEST_GUIDANCE",
    "ENABLEMENT_HEURISTICS",
    "ENABLEMENT_INSTALL_RULES",
    "ENABLEMENT_PATCH_INVARIANTS",
    "ENABLEMENT_PROGRESS_GUIDANCE",
    "ENABLEMENT_RUNTIME_REQUEST_GUIDANCE",
    "ENABLEMENT_SETUP_GUIDANCE",
    "build_enablement_ladder_book",
    "build_mandate",
]
