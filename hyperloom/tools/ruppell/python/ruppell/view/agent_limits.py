# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The limits of the agent in `ruppell view` (agent.py): what one answer, one tool call, one result and one
conversation may be at most. A tool's description says its own where the model must know it (agent_tools.py).
"""

MAX_TOKENS = 16000
MAX_ROUNDS = 20  # tool rounds in one answer
RESULT_CHARS = 24000  # a tool result's text, at most
SHOT_WAIT_S = 20.0  # how long a tool waits for the page's picture
SHOT_MAX_B64 = 5_000_000  # a picture, base64, at most
SQL_TIMEOUT_S = 20.0
SQL_ROWS = 200
QUESTION_CHARS = 8000
JSON_RETRIES = 2
MAX_PROPOSED = 20  # the agent's markers that wait for the person to keep or dismiss them, at most
MARKERS_SHOWN = 200  # the newest markers the markers tool gives; it says how many it left out
