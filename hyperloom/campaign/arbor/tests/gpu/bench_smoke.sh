#!/usr/bin/env bash
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
# The GPU smoke layer's bench (arbor/tests/gpu/test_gpu_smoke.py): a few completions at a low concurrency, through the
# OpenAI endpoint, written as Arbor's bench_output.json. Standard library only, so it runs in any server image; a
# pack's own bench (packs/serving/validator/bench.sh) needs its framework's client.
#
# Arbor injects: PORT, MODEL_NAME, CONCURRENCY, NUM_PROMPTS, OSL, BENCH_OUTPUT.
set -euo pipefail
: "${PORT:?}" "${NUM_PROMPTS:?}" "${CONCURRENCY:?}" "${BENCH_OUTPUT:?}"
mkdir -p "$(dirname "$BENCH_OUTPUT")"
python3 - <<'PYEOF'
import json, os, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

port, n, conc = os.environ["PORT"], int(os.environ["NUM_PROMPTS"]), int(os.environ["CONCURRENCY"])
osl = int(os.environ.get("OSL") or 64)
url = f"http://127.0.0.1:{port}/v1/completions"
model = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=30))["data"][0]["id"]


def one(i):
    body = json.dumps({"model": model, "prompt": f"Count from {i} upwards:", "max_tokens": osl, "temperature": 0,
                       "ignore_eos": True}).encode()
    req = urllib.request.Request(url, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)["usage"]["completion_tokens"]


start = time.monotonic()
with ThreadPoolExecutor(conc) as pool:
    tokens = list(pool.map(one, range(n)))
took = time.monotonic() - start
ok = len(tokens) == n and sum(tokens) > 0
json.dump({"output_throughput": sum(tokens) / took, "num_requests_successful": len(tokens), "num_prompts": n,
           "conc": conc, "osl": osl, "duration_s": took, "status": "ok" if ok else "incomplete"},
          open(os.environ["BENCH_OUTPUT"], "w"))
print(f"[bench_smoke] {len(tokens)} requests, {sum(tokens)} tokens in {took:.1f} s")
PYEOF
