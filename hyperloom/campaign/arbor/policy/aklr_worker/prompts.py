# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Aklr_worker: the AKLR worker's prompts: discovery, integration and the two retries, with the source excerpts an integration prompt quotes.

A part of ``arbor.policy.aklr_worker``, which gives every name here back; import from there.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from arbor.policy.aklr_worker.base import (
    _NOT_GIVEN,
    _PORT_KEY,
    _SERVER_LOG_KEY,
    _UTF8,
    _cfg,
    _find_kernel_catalog,
    _state_dir,
)


def _build_discovery_prompt(
    config: dict,
    container: str,
    aklr_src: str,
    session_dir: str = "",
) -> str:
    catalog = _find_kernel_catalog(config, config.get("arbor_root", ""))
    sd = _state_dir(session_dir) if session_dir else None
    nfs_manifest_path = str(sd / "aklr_native_discovery.json") if sd else ""

    return (
        _discovery_task_steps(config, container, aklr_src)
        + _discovery_manifest_step(container, nfs_manifest_path)
        + _discovery_closing_sections(catalog)
    )


def _discovery_task_steps(config: dict, container: str, aklr_src: str) -> str:
    """The discovery prompt's head and its task's steps 1 to 5, with the places the config names."""
    port = _cfg(config, _PORT_KEY)
    source_root = config.get("source_root", "")
    plugin_dir = config.get("plugin_dir", "")
    server_log = _cfg(config, _SERVER_LOG_KEY)
    models_path = _cfg(config, "models_path")
    hook_hint = config.get("hook_api_hint", "")

    return f"""\
# AKLR Native Discovery

Discover which AKLR kernels can be natively reimplemented for the target image.

**CRITICAL: NEVER use `find /` or broad recursive finds — they hang 30+ min.**

## TASK

1. **Identify the loaded model**:
```bash
docker exec {container} curl -sf http://localhost:{port}{models_path} 2>/dev/null | python3 -c "import sys,json; d=json.load(sys.stdin); [print(m['id']) for m in d.get('data',[])]"
docker exec {container} grep -i "architecture\\|model_path\\|model_config" {server_log} 2>/dev/null | head -5
```

2. **Read the AKLR kernel catalog** at `{aklr_src}/`:
   - Model-specific monokernels: `{aklr_src}/sgl_amd_mono/` (glm53/, deepseek_v4/, kimi_k3/, etc.)
   - Each subdirectory has: spec.py (dispatch logic), runner.py (runtime), weights.py (detection), kernel.py (GPU code)

3. **Inspect available APIs in the container**:
```bash
# Check what kernel/plugin APIs are available
docker exec {container} python3 -c "import flydsl; print(f'FlyDSL {{flydsl.__version__}}')" 2>&1
docker exec {container} python3 -c "import aiter; print('aiter available')" 2>&1
docker exec {container} python3 -c "import triton; print(f'triton {{triton.__version__}}')" 2>&1
{f"docker exec {container} ls {plugin_dir} 2>&1" if plugin_dir else "# (no plugin_dir configured)"}
{f"docker exec {container} ls {source_root} 2>&1" if source_root else "# (no source_root configured)"}
```
{f"Hook/plugin API hint: {hook_hint}" if hook_hint else ""}

4. **Match kernels to loaded model** — only include kernels for the model running in the container.

5. **For each kernel, read its source** to understand what it optimizes and estimate difficulty.

"""


def _discovery_manifest_step(container: str, nfs_manifest_path: str) -> str:
    """The discovery prompt's step 6: the manifest's form, written to the session folder and to the container."""
    return f"""\
6. **Write manifest** using Python to avoid shell quoting issues.
   Write to BOTH the session directory path and the container /tmp/:
```bash
python3 -I -c "
import json
manifest = {{...}}  # your manifest dict
json.dump(manifest, open('{nfs_manifest_path}', 'w'), indent=2)
print('Written to NFS')
"
docker exec {container} bash -c 'cat > /tmp/aklr_native_discovery.json << "JSONEOF"
{{
  "model": "<detected architecture>",
  "framework_version": "<detected version>",
  "available_apis": ["FlyDSL", "triton", ...],
  "kernels": [
    {{
      "name": "<kernel_name>",
      "description": "<what it optimizes>",
      "aklr_source_dir": "<relative path in sgl-amd-mono, e.g. sgl_amd_mono/glm53>",
      "aklr_key_files": ["spec.py", "gfx950/runner.py", "gfx950/weights.py"],
      "hook_target": "<function to hook, e.g. ModelClass.forward>",
      "optimization": "<what perf gain: decode latency, MoE dispatch, etc>",
      "priority": "high|medium|low",
      "difficulty": "easy|medium|hard",
      "notes": "<caveats>"
    }}
  ]
}}
JSONEOF'
```

"""


def _discovery_closing_sections(catalog: str) -> str:
    """The discovery prompt's end: the kernel catalog when there is one, the priorities and the rules."""
    return f"""\
{f"## KERNEL CATALOG{chr(10)}{catalog}" if catalog else ""}

## PRIORITY
1. MoE decode dispatch (expert selection + GEMM fusion) — HIGH
2. Attention decode (MLA/MQA persistent kernels) — HIGH
3. Full layer monokernels — HIGH but complex
4. Topk/routing — MEDIUM
5. Prefill — LOW at C=1

## RULES
- READ AKLR source only — never import at runtime
- Only kernels for the LOADED model
- Order by p90 interactivity impact
"""


# ── Integration prompt (the core of the worker) ─────────────────────────────


@dataclass(frozen=True)
class _PromptFacts:
    """What the sections of the integration prompt name: the kernel and its name as it is and as a Python name,
    the container, and the places and settings the config gives."""

    kernel: dict
    container: str
    plugin_dir: str
    port: str
    model_name: str
    aklr_src: str
    source_root: str
    models_dir: str
    server_log: str
    kname: str
    kname_py: str


def _build_integration_prompt(
    kernel: dict,
    config: dict,
    aklr_ref: str,
    container: str,
    plugin_dir: str,
) -> str:
    facts = _PromptFacts(
        kernel=kernel,
        container=container,
        plugin_dir=plugin_dir,
        port=_cfg(config, _PORT_KEY),
        model_name=(config.get("served_model_name") or config.get("model_name", "")),
        aklr_src=config.get("aklr_source") or config.get("aklr_root", ""),
        source_root=config.get("source_root", ""),
        models_dir=config.get("models_dir", ""),
        server_log=_cfg(config, _SERVER_LOG_KEY),
        kname=kernel["name"],
        kname_py=kernel["name"].replace("-", "_"),
    )

    # Build history from ALL prior attempts on this kernel
    history = _build_attempt_history(kernel)
    inspect_cmds = _inspect_cmds(kernel, container, facts.models_dir, facts.source_root)
    hook_target_cmd = _hook_target_cmd(kernel, container)
    spec_block = _spec_block(config.get("spec_decoding_hint", ""))
    workspace = _workspace_block(facts)
    reference_block = _reference_block(config, container, plugin_dir)

    # ── The prompt, in outline:
    # SOLE OBJECTIVE → CUDA GRAPH PATTERN → WHAT TO READ → WHAT TO WRITE → RULES
    return (
        _integration_pattern_sections(facts.kname, reference_block)
        + _integration_assignment_sections(facts, history)
        + _integration_write_sections(facts, aklr_ref, inspect_cmds, hook_target_cmd, spec_block)
        + _integration_closing_sections(facts, workspace)
    )


def _inspect_cmds(kernel: dict, container: str, models_dir: str, source_root: str) -> str:
    """The commands that show the framework's code to hook, one for each of the two paths the config names."""
    # Framework source inspection commands (only if paths configured)
    inspect_cmds = ""
    if models_dir:
        inspect_cmds += f'docker exec {container} grep -rn "class.*Layer\\|def forward" {models_dir} | head -20\n'
    if source_root:
        inspect_cmds += f'docker exec {container} grep -rn "{kernel.get("hook_target", "forward").split(".")[-1]}" {source_root} | head -20\n'

    return inspect_cmds


def _hook_target_cmd(kernel: dict, container: str) -> str:
    """The command that prints the source of the kernel's hook target, when the kernel names one."""
    hook_target_cmd = ""
    if kernel.get("hook_target"):
        hook_target_cmd = f"""docker exec {container} python3 -c "
import pkgutil
try:
    obj = pkgutil.resolve_name('{kernel["hook_target"]}')
    import inspect
    print(inspect.getsource(obj)[:2000])
except Exception as e:
    print(f'Target not found: {{e}}')
" 2>&1"""

    return hook_target_cmd


def _spec_block(spec_hint: str) -> str:
    """The prompt's section on speculative decoding, when the config gives a hint of it."""
    spec_block = ""
    if spec_hint:
        spec_block = f"""
## SPECULATIVE DECODING

{spec_hint}
Your integration must not break speculation. If the server uses speculative
decoding, your kernel must handle all forward modes (decode, verify, etc).
Check the server log's accept_len after every bench.
"""

    return spec_block


def _workspace_block(facts: _PromptFacts) -> str:
    """The lines of the prompt's workspace section: the places the agent reads and writes, and the commands."""
    aklr_src, source_root, models_dir = facts.aklr_src, facts.source_root, facts.models_dir
    container, plugin_dir, server_log = facts.container, facts.plugin_dir, facts.server_log
    workspace_lines = [f"- **AKLR source** (READ-ONLY): `{aklr_src}/`"]
    if source_root:
        workspace_lines.append(f"- **Framework source** (inside `{container}`): `{source_root}`")
    if models_dir:
        workspace_lines.append(f"- **Model code**: `{models_dir}`")
    workspace_lines.append(f"- **Plugin dir**: `{plugin_dir}`")
    workspace_lines.append(f"- **Server log**: `{server_log}`")
    workspace_lines.extend(
        [
            f"- Read: `docker exec {container} cat <path>`",
            f'- Grep: `docker exec {container} grep -rn "pattern" <dir>`',
            f"- Write: `docker exec {container} bash -c 'cat > <path> << \"PYEOF\"\\n...\\nPYEOF'`",
        ]
    )
    return "\n".join(workspace_lines)


def _reference_block(config: dict, container: str, plugin_dir: str) -> str:
    """The prompt's pointer to a working plugin that has the two-hook pattern, when the config names one."""
    # A working plugin with the two-hook CUDA graph pattern, only when the
    # config names one (no default)
    reference_block = ""
    ref_plugin = str(config.get("reference_plugin") or "")
    if ref_plugin:
        ref_path = ref_plugin if ref_plugin.startswith("/") else f"{plugin_dir}{ref_plugin}"
        reference_block = f"""
**Working reference**: Read `{ref_path}` in the
container. It uses EXACTLY this two-hook pattern and IT WORKS. Study its:
- `register()` function (registers both hooks)
- Hook 1 function (build + BS cap before graph capture)
- Hook 2 function (kernel dispatch during capture)

```bash
docker exec {container} head -100 {ref_path} 2>/dev/null || echo '(reference not found)'
docker exec {container} grep -n "def \\|HookRegistry.register" {ref_path} 2>/dev/null
```
"""

    return reference_block


def _integration_pattern_sections(kname: str, reference_block: str) -> str:
    """The integration prompt's head: the objective and the CUDA graph pattern, then the reference plugin's block."""
    return f"""\
# Native Kernel Integration: {kname}

You are a kernel integration engineer. Your SOLE OBJECTIVE is to read the
AKLR kernel source below as reference, understand what optimization it
provides, and write a NATIVE plugin that integrates it into the sglang
inference stack running in this container. No shims. No stubs. No importing
sgl-amd-mono at runtime. Write code that BELONGS in THIS image.

**CRITICAL: NEVER use `find /` or broad recursive finds — they hang 30+ min.
Use specific paths and grep -rn in the directories listed below.**

## ===== THE MOST IMPORTANT SECTION: CUDA GRAPH INJECTION PATTERN =====

sglang uses CUDA graph REPLAY for decode inference. During decode, Python
forward functions are NOT called — the captured CUDA graph is replayed
directly on the GPU. This means a simple AROUND hook on a forward function
ONLY fires during CUDA graph CAPTURE (at server startup), NOT during
inference. If you only hook forward, your kernel gets captured into the
graph once, but to make it WORK you need the TWO-HOOK pattern:

**Hook 1 — AROUND on `sglang.srt.managers.scheduler.Scheduler.init_all_cuda_graphs`:**
In this hook, BUILD and INITIALIZE your kernel BEFORE calling the original
`init_all_cuda_graphs()`. This ensures your kernel objects, weights, and
compiled code are READY when CUDA graphs are captured. You can also cap
decode CUDA graph batch sizes here (e.g. max 12 for FP4 at TP8).

**Hook 2 — AROUND on the model forward function** (e.g.
`sglang.srt.models.glm4_moe.GlmMoeDsaForCausalLM.forward`):
This hook fires during CUDA graph CAPTURE. Your kernel dispatch code runs
and gets CAPTURED into the CUDA graph. During inference, graph replay
replays YOUR kernel's GPU operations, not the original ones.

**BOTH hooks are REQUIRED.** Without Hook 1, your kernel isn't built before
graph capture. Without Hook 2, there's nothing to capture. The forward hook
does NOT fire during normal inference — but it doesn't need to, because
the graph replay handles it.
{reference_block}
"""


def _integration_assignment_sections(facts: _PromptFacts, history: str) -> str:
    """The integration prompt's sections on plugin loading, the hard scope and the assignment, then the history."""
    kernel, container, plugin_dir = facts.kernel, facts.container, facts.plugin_dir
    kname, kname_py, port, model_name = facts.kname, facts.kname_py, facts.port, facts.model_name
    return f"""\
## PLUGIN LOADING — HOW YOUR CODE GETS IMPORTED

The sglang plugins __init__.py has directory-based auto-discovery. When the
server starts, load_plugins() scans the plugins directory for .py files and
calls their register() function. This means:
1. Write your plugin as a single .py file in `{plugin_dir}`
2. Define a `register()` function that calls `HookRegistry.register()` for
   BOTH hooks (init_all_cuda_graphs AND model forward)
3. At the bottom of the file, auto-register on import:
   ```python
   if not os.environ.get("DISABLE_{kname_py.upper()}"):
       register()
   ```
4. That's it — the server restart will auto-discover and load your plugin.

## HARD SCOPE — KERNEL ONLY

You may ONLY write a native plugin that reimplements the `{kname}` kernel.
You MUST NOT:
- Change server launch flags or configuration
- Modify existing source files (ONLY ADD new plugin files)
- Install or upgrade packages
- Restart the server (the harness does that)
- Run git commands (the harness tracks changes)

## ASSIGNMENT

| Field | Value |
|-------|-------|
| Kernel | `{kname}` |
| Description | {kernel.get("description", _NOT_GIVEN)} |
| Optimization | {kernel.get("optimization", _NOT_GIVEN)} |
| Hook target | `{kernel.get("hook_target", _NOT_GIVEN)}` |
| Container | `{container}` |
| Plugin dir | `{plugin_dir}` |
| Port | {port} |
| Model | {model_name} |
{history}
"""


def _integration_write_sections(
    facts: _PromptFacts,
    aklr_ref: str,
    inspect_cmds: str,
    hook_target_cmd: str,
    spec_block: str,
) -> str:
    """The integration prompt's sections on what to read and what to write, then the block on speculation."""
    container, plugin_dir, kname_py = facts.container, facts.plugin_dir, facts.kname_py
    return f"""\
## WHAT TO READ — AKLR KERNEL SOURCE (REFERENCE ONLY)

Study this carefully. The sgl-amd-mono package assumes a different version of
the inference framework. Do NOT add it to sys.path, do NOT import from it at
runtime. Instead, READ its source to understand:
- WHAT optimization does this kernel provide?
- HOW does the data flow through the kernel?
- WHAT GPU operations does it fuse?
- WHAT is the speedup mechanism?

{aklr_ref}

## WHAT TO WRITE

Produce a plugin file that:

(a) Implements the TWO-HOOK CUDA graph pattern described above. BOTH hooks
    are MANDATORY. Inspect the target code:
```bash
{inspect_cmds}{hook_target_cmd}
```

(b) Implements the SAME optimization as the AKLR kernel using APIs available
    in this image (FlyDSL, triton, aiter, raw HIP, etc). The kernel must do
    REAL WORK — fused GPU launches, reduced memory traffic, better data
    layouts. A wrapper that just calls the original is worthless.

(c) Falls through to the original function for cases the kernel cannot handle:
    prefill, large batch sizes, unsupported configs. Never crash.

(d) Has an opt-out env var: `DISABLE_{kname_py.upper()}=1`

(e) Is a single self-contained .py file. Write it using docker exec:
```bash
docker exec {container} python3 -I -c "
code = '''
# ... your plugin code (triple-quoted string) ...
'''
open('{plugin_dir}{kname_py}_native.py', 'w').write(code)
print('Written OK')
"
```
(If the code is too long for a python -c one-liner, write it in multiple
chunks, or use `docker exec {container} bash -c 'cat > path << "PYEOF"'`
with a heredoc. The key: make sure the file is written inside the container.)
{spec_block}
"""


def _integration_closing_sections(facts: _PromptFacts, workspace: str) -> str:
    """The integration prompt's end: the checks before finishing, the workspace, the metric and what follows."""
    container, plugin_dir, kname_py = facts.container, facts.plugin_dir, facts.kname_py
    return f"""\
## VERIFY BEFORE FINISHING

1. Plugin loads:
```bash
docker exec {container} python3 -c "
import importlib.util
spec = importlib.util.spec_from_file_location('t', '{plugin_dir}{kname_py}_native.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
print('Plugin loaded OK')
# Check register() registered BOTH hooks
from sglang.srt.plugins.hook_registry import HookRegistry
print('Registered hooks:', [(t, h.__name__) for t, h, ht in HookRegistry._registered])
"
```

2. Confirm TWO hooks registered: one on `Scheduler.init_all_cuda_graphs`,
   one on the model forward function. If only one hook, the plugin WILL NOT
   WORK during decode inference.

3. Think: during CUDA graph capture, will the forward hook's code path
   actually dispatch YOUR kernel? Trace the call chain carefully.

## WORKSPACE

{workspace}

## p90 INTERACTIVITY IS THE METRIC

We care about e2e_norm_intvty_p90 (tok/s/user), not raw throughput. Decode
latency improvements directly improve this metric.

## AFTER YOU

The harness will:
1. Verify plugin loads without import errors
2. Restart the server with your plugin active (auto-discovered from {plugin_dir})
3. Send inference request → check if kernel fires during decode
4. Run E2E benchmark → check for p90 interactivity regression
5. KEEP if fires + no regression, REVERT otherwise
"""


def _build_attempt_history(kernel: dict) -> str:
    """Build a history block from prior attempts so the agent learns from failures.

    Each attempt in a fresh context window gets the full history of what was
    tried before and why it failed. This is the key mechanism that lets the
    agent iterate across context windows.
    """
    attempts = kernel.get("attempts_history", [])
    if not attempts:
        return ""

    lines = [
        f"\n## PRIOR ATTEMPTS ({len(attempts)} so far — this is attempt {kernel.get('attempt', len(attempts) + 1)})\n",
    ]

    for a in attempts:
        lines.append(
            f"### Attempt {a['attempt']} (iter {a['iteration']}): "
            f"**{a['outcome']}**\n"
            f"**Reason:** {a['reason']}\n"
            f"**Files written:** {a.get('plugin_files', [])}\n"
        )
        snippet = a.get("agent_output_snippet", "")
        if snippet:
            lines.append(f"**Agent approach (excerpt):**\n> {snippet[:300]}\n")

    lines.append(
        "**You MUST try a DIFFERENT approach than the ones above.** "
        "Each prior attempt failed for a specific reason — read those reasons "
        "carefully and change your strategy. If the hook target was wrong, "
        "find a different one. If FlyDSL compat failed, use triton instead. "
        "If the plugin loaded but didn't fire, trace the actual call chain.\n"
    )

    return "\n".join(lines)


def _build_load_retry_prompt(
    kernel: dict,
    container: str,
    plugin_dir: str,
    error: str,
) -> str:
    kname_py = kernel["name"].replace("-", "_")
    return (
        f"## PLUGIN LOAD FAILED\n\n"
        f"Your plugin `{kname_py}_native.py` failed to import:\n\n"
        f"```\n{error[-500:]}\n```\n\n"
        f"Fix the syntax/import error. File: `{plugin_dir}{kname_py}_native.py`\n"
        f"Container: `{container}`\n"
        f"**NEVER use `find /`.**"
    )


def _build_firing_retry_prompt(
    kernel: dict,
    config: dict,
    container: str,
    firing: dict,
    plugin_dir: str,
) -> str:
    port = _cfg(config, _PORT_KEY)
    model = config.get("served_model_name", "")
    inference_path = _cfg(config, "inference_path")
    server_log = _cfg(config, _SERVER_LOG_KEY)
    return f"""\
## KERNEL NOT FIRING — FIX REQUIRED

Your plugin for `{kernel["name"]}` loaded and the server started, but the
kernel did NOT fire during inference.

**Trace lines:** {firing.get("n_trace_lines", 0)}
**Log sample:** {firing.get("trace_lines", [])[:3]}

**NEVER use `find /` or broad recursive finds.**

Debug:
```bash
docker exec {container} curl -sf http://localhost:{port}{inference_path} \\
  -H 'Content-Type: application/json' \\
  -d '{{"model":"{model}","messages":[{{"role":"user","content":"Hi"}}],"max_tokens":20}}'
docker exec {container} tail -30 {server_log}
```

The function you hooked is either not called during decode in this version,
or your hook registration is wrong. Find the function that IS called during
decode and retarget your hook.

Plugin dir: `{plugin_dir}` | Container: `{container}`
"""


# ═══════════════════════════════════════════════════════════════════════════
# AKLR SOURCE READING
# ═══════════════════════════════════════════════════════════════════════════


def _read_aklr_source(aklr_src: str, kernel: dict) -> str:
    """Read the AKLR kernel source as reference material for the agent."""
    source_dir = kernel.get("aklr_source_dir", "")
    key_files = kernel.get("aklr_key_files", [])

    parts = [
        f"# AKLR Kernel: {kernel['name']}",
        f"Description: {kernel.get('description', _NOT_GIVEN)}",
        f"Optimization: {kernel.get('optimization', _NOT_GIVEN)}",
        f"Hook target: {kernel.get('hook_target', _NOT_GIVEN)}",
        "",
    ]

    if not source_dir:
        parts.append("(no source dir — agent should locate files)")
        return "\n".join(parts)

    full_dir = Path(aklr_src) / source_dir
    if not full_dir.is_dir():
        parts.append(f"(source dir {source_dir} not found)")
        return "\n".join(parts)

    # Read key files first, then remaining .py files
    seen: set[Path] = set()
    read_order: list[Path] = []

    for kf in key_files:
        p = full_dir / kf
        if p.exists():
            read_order.append(p)
            seen.add(p)

    for p in sorted(full_dir.rglob("*.py")):
        if p not in seen and p.stat().st_size < 50_000:
            read_order.append(p)

    for p in read_order:
        try:
            content = p.read_text(encoding=_UTF8, errors="replace")
            rel = p.relative_to(Path(aklr_src))
            parts.append(f"\n## {rel}\n```python\n{content}\n```")
        except OSError:  # a source file that cannot be read is left out of the prompt
            pass

    text = "\n".join(parts)
    if len(text) > 100_000:
        text = text[:100_000] + "\n\n... (truncated)"
    return text
