# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``hyperloom engine <args...>``: the engine's own command line, through Hyperloom.

An engine branch of a session starts the engine and reads what it leaves. The engine has commands of its own beside
that: its check of a config, a session's status, a pause, a restore, its review. This command passes its arguments to
the engine's command line as they are, so that ``hyperloom`` is the one entry point and nobody has to find the
engine's checkout or set its module path by hand.

It adds no meaning of its own: the engine is found by :func:`~hyperloom.common.engine_location.engine_root`, the
arguments, the standard streams and the exit code are the engine's, and the engine's help is the help. With no
engine here, ``--help`` says where one is looked for and exits 0, and any other command line exits 2.
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Sequence

from hyperloom.common.engine_location import ENGINE_PACKAGE, EngineNotFound, engine_root
from hyperloom.common.python_module import put_interpreter_first_on_path

#: The variable the engine reads its own checkout from.
ENV_ARBOR_ROOT = "ARBOR_ROOT"
EXIT_USAGE = 2
#: What a shell reports for a command ended by an interrupt from the terminal.
EXIT_INTERRUPTED = 130
USAGE = """usage: hyperloom engine <the engine's arguments...>

Passes its arguments to the engine's own command line, with the engine found and its module path set. The exit
code is the engine's. The engine's help follows when an engine is found here."""


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    asked_help = bool(args) and args[0] in ("-h", "--help")
    if asked_help:
        print(USAGE, flush=True)
    try:
        root = engine_root(os.environ)
    except EngineNotFound as exc:
        print(f"hyperloom engine: {exc}", file=sys.stdout if asked_help else sys.stderr)
        return 0 if asked_help else EXIT_USAGE
    if asked_help:
        print(flush=True)
    put_interpreter_first_on_path()
    module_path = os.pathsep.join(part for part in (str(root), os.environ.get("PYTHONPATH", "")) if part)
    env = {**os.environ, ENV_ARBOR_ROOT: str(root), "PYTHONPATH": module_path}
    try:
        return subprocess.call([sys.executable, "-m", ENGINE_PACKAGE, *args], env=env)
    except KeyboardInterrupt:
        # The terminal sent the interrupt to the engine as well, which ended in its own way.
        return EXIT_INTERRUPTED


if __name__ == "__main__":
    sys.exit(main())
