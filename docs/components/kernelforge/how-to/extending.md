---
myst:
  html_meta:
    "description": "Learn how to extend KernelForge: add a new kernel backend agent, add a GPU toolchain helper, or add knowledge-base entries to influence future kernel optimization."
    "keywords": "KernelForge, extending, add kernel backend, GPU toolchain helper, knowledge base, kernel_backends/base.py"
---

# Add backends, tools, and knowledge sources to KernelForge

KernelForge is designed to be extended. The three most common extension points
are a new kernel backend, a new GPU tool, and new knowledge.

## Add a new kernel backend agent

Follow these steps to register a new kernel backend in KernelForge.

1. Create `hyperloom/libs/kernelforge/kernel_backends/mybackend/` with:
   - `__init__.py`
   - `prompts.py` (defining `build_system_prompt(gpu_target, knowledge_content)`)
2. Add backend knowledge under
   `hyperloom/libs/kernelforge/knowledge/local_wiki/resources/languages/mybackend/`.
3. Register the backend in
   `hyperloom/libs/kernelforge/kernel_backends/constants.py:KERNEL_BACKEND_PROMPT_MODULES`.

`--kernel-backend mybackend` then selects it.

## Add a GPU toolchain helper

Follow these steps to add a new GPU tool function to the evaluation or utility layer.

1. Create the helper under `hyperloom/libs/kernelforge/evaluation/` when it measures or
   validates a kernel, or under `hyperloom/libs/kernelforge/utils/` when it is a
   cross-feature technical helper with no evaluation policy.
2. Call it from the loop stage that needs it — the tools are plain functions,
   invoked directly rather than through a protocol.

## Add knowledge

Drop a `.md` file into the shipped tree at
`hyperloom/libs/kernelforge/knowledge/local_wiki/resources/languages/<language>/`, following the
`INDEX.md` layout already there. It is automatically loaded and injected into
the relevant kernel backend's prompt. Keep each file under about 2K tokens so
prompts stay focused.

Lessons the loop distils for itself go somewhere else: each campaign's
`forge_experiments/lessons/` and `insights.md`, and the
{doc}`experience store </components/kernelforge/reference/experience-store>`. Nothing
under the installed package is written at runtime.
