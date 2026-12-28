# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Serve an indexed run with the agent's stand-in (tests/agent_fake.py `reader`) in place of the
Anthropic client: the Ask panel's browser check (view_agent_check.mjs), with no key and no cost.

    PYTHONPATH=python python3 tests/viewers/view_agent_fake.py RUN [PORT]

Every question gets a look at the slowest steps and a picture of the view, then an answer that links the
slowest step and its range, with a table.
"""

import os
import sys
from http.server import ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
sys.path.insert(0, os.path.join(HERE, ".."))

from agent_fake import FakeClient, reader
from ruppell.view.agent import Agent
from ruppell.view.server import Handler, Run, _check


def main():
    run_dir, port = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 9178
    _check(run_dir)
    Handler.run = Run(run_dir)
    Handler.agent = Agent(Handler.run, FakeClient(forever=reader), "stand-in (tests/agent_fake.py)")
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"[view] {run_dir} with the agent's stand-in: http://127.0.0.1:{port}/", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
