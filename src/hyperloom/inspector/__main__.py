# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``hyperloom inspect`` and ``python -m hyperloom.inspector``: the command line of the Inspector.

It needs the Hyperloom it ships with: it imports the owners of what it reads, Hyperloom's session layout
(``hyperloom.inference_optimizer.session``, which imports ``hyperloom.inference_optimizer.protocol``), its redaction
(``hyperloom.common``) and its price sheet and LLM client (``hyperloom_common``), all building on
``hyperloom_common``, and no package the ``hyperloom`` command does not need. A source tree copied into a pod
therefore carries ``src/hyperloom/common``, ``src/hyperloom/inference_optimizer/session``,
``src/hyperloom/inference_optimizer/protocol`` (with ``src/hyperloom/inference_optimizer/__init__.py``) and
``src/hyperloom_common`` beside ``src/hyperloom/inspector``
(and ``src/hyperloom/__init__.py``); with that, the Hyperloom installed in the pod is not used. This module and the
command line it parses import only the standard library, the session layout and the Inspector, so ``--help`` stays
fast.
"""

from __future__ import annotations

import argparse
import sys

from hyperloom.inspector.cli import add_inspect_arguments, run_inspect


def main(argv: list[str] | None = None, prog: str = "hyperloom inspect") -> int:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Serve the read-only Hyperloom Inspector for a session.",
    )
    add_inspect_arguments(parser)
    return run_inspect(parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main(prog="python -m hyperloom.inspector"))
