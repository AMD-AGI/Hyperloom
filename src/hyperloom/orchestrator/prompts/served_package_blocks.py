# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a specialist is told of a framework whose checkout is the model its server loads (a Loom package): where the
package's execution knobs are, that they are patched rather than passed as launch flags, and where its request queue
is set."""

from __future__ import annotations

from hyperloom.common.outside_facts import SERVED_PACKAGE
from hyperloom.inference_optimizer.framework_registry import serves_framework_source

from ..specialists.prompt_inputs import SpecialistPromptInputs

__all__ = ["served_package_blocks"]


def served_package_blocks(inp: SpecialistPromptInputs) -> list[str]:
    """The section for a framework whose server loads its framework checkout as the model; empty for any other."""
    facts = SERVED_PACKAGE.get(str(inp.framework or "").strip().lower())
    if facts is None or not serves_framework_source(inp.framework):
        return []
    keys = ", ".join(f"``{key}``" for key in facts["execution_keys"].split())
    return [
        "",
        "### The framework checkout is the served model package",
        "",
        f"The server loads this checkout as the model. How it executes is ``{facts['execution']}`` in",
        f"``{facts['card']}`` ({keys}) and the programs ``{facts['programs']}``, which the server compiles when it loads",
        "them: change either with a source patch, measured like any other. None of these is a launch flag, so a",
        f"variant that passes one as a flag is refused before it runs; ``{facts['help_command']}`` lists the flags the",
        f"server takes. The requests queued beyond the running ones are capped by ``{facts['request_queue']}`` of a",
        f"``{facts['deployment_document']}`` in the checkout that references the card, which the server then loads in",
        "its place.",
    ]
