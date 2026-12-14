# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``hyperloom engine <args...>``: the engine's own command line, through Hyperloom.

``hyperloom optimize`` starts the engine and reads what it leaves. The engine has commands of its own beside that
one: its check of a config, a session's status, a pause, a restore, its review. This command passes its arguments
to the engine's command line as they are, so that Hyperloom is the one entry point and nobody has to find the
engine's copy or set its module path by hand.

It adds no meaning of its own:

- the engine is found as ``hyperloom optimize`` finds it (``engine.root``), and is given the environment a
  campaign gives it (``engine.environment``), with what setup found on this host under it (``hostenv``);
- the arguments, the standard streams and the exit code are the engine's;
- the engine's help is the help. With no engine here, ``--help`` says where one is looked for.

A session of Hyperloom's holds the engine's own: its session directory is ``<session>/engine`` and its config
``<session>/engine_config.json``.
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Sequence

from hyperloom.frontdoor import Refused, engine, hostenv

USAGE = """usage: hyperloom engine <the engine's arguments...>

Passes its arguments to the engine's own command line, with the engine found and its environment set as
`hyperloom optimize` does it. The engine's help follows when an engine is found here.

A Hyperloom session holds the engine's: its session directory is <session>/engine, its config
<session>/engine_config.json. For example:
  hyperloom engine status --session <session>/engine
  hyperloom engine check --config <session>/engine_config.json"""


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    asked_help = bool(args) and args[0] in ("-h", "--help")
    environ, _ = hostenv.under(os.environ)
    if asked_help:
        print(USAGE, flush=True)
    try:
        root = engine.root(environ)
    except Refused as refused:
        for line in refused.lines:
            print(f"hyperloom engine: {line}", file=sys.stdout if asked_help else sys.stderr)
        return engine.COMPLETED if asked_help else engine.INVALID
    if asked_help:
        print(flush=True)
    command = [sys.executable, "-m", "arbor", *args]
    try:
        return subprocess.call(command, env=engine.environment(root, environ))
    except KeyboardInterrupt:  # the terminal sent it to the engine as well, which ended in its own way
        return 130


if __name__ == "__main__":
    sys.exit(main())
