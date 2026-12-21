# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The agentx pack under a host: it passes Arbor's own pack check, and its bench finds a tokenizer where it runs."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

from arbor.pack.loader import load_pack, validate_pack

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "packs" / "agentx" / "validator" / "bench_agentx.sh"


def test_the_agentx_pack_passes_arbors_own_check():
    """Its tools/ (the KV-trace tools pack.yaml names) was refused as an unrecognized directory, so a host that
    validates the campaign at start refused Arbor's own pack."""
    assert validate_pack(load_pack(ROOT / "packs" / "agentx")) == []


def _model(tmp_path, **env) -> str:
    text = BENCH.read_text()
    block = text[text.index("# ---- Map Arbor env vars") : text.index("export SERVED_MODEL_NAME=")]
    script = tmp_path / "pick.sh"
    script.write_text("set -euo pipefail\n" + block + 'echo "MODEL=$MODEL"\n')
    out = subprocess.run(
        ["bash", str(script)], env={"PATH": "/usr/bin:/bin", **env}, capture_output=True, text=True, check=True
    )
    return out.stdout.strip().split("=", 1)[1]


def test_the_tokenizer_comes_from_where_the_bench_runs(tmp_path):
    local = tmp_path / "weights"
    local.mkdir()
    name = "org/model-1t-mxfp4"
    assert _model(tmp_path, MODEL_PATH=str(local), MODEL_NAME=name) == str(local)
    # The server's path, which is not a directory where the bench runs: the repo id, through the HF cache.
    assert _model(tmp_path, MODEL_PATH="/models/not-here", MODEL_NAME=name) == name
    assert _model(tmp_path, MODEL_PATH=str(local), MODEL_NAME=name, AGENTX_TOKENIZER="/hf/tok") == "/hf/tok"


def test_the_parallelism_sizes_are_the_arms(tmp_path):
    """A DCP8 arm's DCP_SIZE reached InferenceX's aggregation as 1: the bench pinned it, as it pinned PP and PCP."""
    text = BENCH.read_text()
    lines = [
        line for line in text.splitlines() if line.startswith(("export PP_SIZE", "export DCP_SIZE", "export PCP_SIZE"))
    ]
    script = tmp_path / "sizes.sh"
    script.write_text("set -euo pipefail\n" + "\n".join(lines) + '\necho "$PP_SIZE $DCP_SIZE $PCP_SIZE"\n')

    def sizes(**env) -> str:
        return subprocess.run(
            ["bash", str(script)], env={"PATH": "/usr/bin:/bin", **env}, capture_output=True, text=True, check=True
        ).stdout.strip()

    assert sizes() == "1 1 1"
    assert sizes(DCP_SIZE="8") == "1 8 1"


def _convert(tmp_path, latency: dict) -> dict:
    """The bench's own conversion of InferenceX's aggregate to bench_output.json, run on an aggregate with this
    latency block."""
    body = re.search(
        r"python3 - \"\$AGG_JSON\" \"\$BENCH_OUTPUT\" <<'PYEOF'\n(.*?)\nPYEOF", BENCH.read_text(), re.S
    ).group(1)
    script, agg, out = tmp_path / "convert.py", tmp_path / "agg.json", tmp_path / "bench_output.json"
    script.write_text(body)
    agg.write_text(
        json.dumps(
            {
                "request_metrics": {
                    "latency": latency,
                    "throughput": {"per_gpu": {"output_tput_tps": 10.0, "total_tput_tps": 900.0}},
                }
            }
        )
    )
    subprocess.run([sys.executable, str(script), str(agg), str(out)], check=True, capture_output=True, text=True)
    return json.loads(out.read_text())


def test_the_decode_only_interactivity_is_written_under_its_blocks_name(tmp_path):
    """A campaign whose objective is the replay's decode-only interactivity had no key to name: the bench left the
    aggregate's `intvty` block out, so a kit patched the bench to write it. It is written as `intvty_p50` and
    `intvty_p90`, the block's own name, and the host's end-to-end axis keeps its own."""
    out = _convert(
        tmp_path,
        {
            "tpot": {"p90": 0.0125},
            "intvty": {"p50": 110.5, "p90": 80.0},
            "e2e_norm_intvty": {"p50": 60.25, "p90": 41.5},
        },
    )
    assert (out["intvty_p50"], out["intvty_p90"]) == (110.5, 80.0)
    assert (out["e2e_norm_intvty_p50"], out["e2e_norm_intvty_p90"]) == (60.25, 41.5)
    assert out["p90_tpot_s"] == 0.0125
    # Never under the name a host's axis is asked by (arbor/objective.py NAMES).
    assert not {"p50_interactivity", "p90_interactivity"} & set(out)

    # An aggregate without the block (an older client), or with a figure that is no rate, writes no such key.
    for latency in (
        {"tpot": {"p90": 0.0125}},
        {"intvty": None},
        {"intvty": {"p50": 0, "p90": True}},
        {"intvty": {"p50": "110.5"}},
    ):
        out = _convert(tmp_path, latency)
        assert not {"intvty_p50", "intvty_p90"} & set(out), latency
    # Something there that is no block (a number, a list, text): the row is written as before, without the keys.
    for odd in (80.0, [110.5, 80.0], "80.0"):
        out = _convert(tmp_path, {"tpot": {"p90": 0.0125}, "intvty": odd})
        assert out["status"] == "ok" and out["p90_tpot_s"] == 0.0125, odd
        assert not {"intvty_p50", "intvty_p90"} & set(out), odd


def test_gpu_count_is_the_config_s_else_the_sizes_product_and_is_said(tmp_path):
    """InferenceX's aggregation stops without GPU_COUNT ("Missing required environment variable: GPU_COUNT"), after a
    whole replay (seen on a GPU run): a config that sets it wins; else it is TP x PP_SIZE x PCP_SIZE x DP_SIZE,
    said on stderr. A size that is not a whole number above 0 stops the bench here, before the replay."""
    text = BENCH.read_text()
    end = "export GPU_COUNT\n"
    block = text[text.index('export TP="${TP:-8}"') : text.index(end) + len(end)]
    script = tmp_path / "count.sh"
    script.write_text("set -euo pipefail\n" + block + 'echo "$GPU_COUNT"\n')

    def count(**env) -> tuple[int, str, str]:
        out = subprocess.run(
            ["bash", str(script)],
            env={"PATH": "/usr/bin:/bin", "CONCURRENCY": "4", **env},
            capture_output=True,
            text=True,
        )
        return out.returncode, out.stdout.strip(), out.stderr

    said = "[bench_agentx] GPU_COUNT not set: TP x PP_SIZE x PCP_SIZE x DP_SIZE = 4 x 1 x 1 x 2 = 8\n"
    assert count(TP="4", DP_SIZE="2") == (0, "8", said)
    assert count(TP="2", PP_SIZE="2", PCP_SIZE="2")[1] == "8", "pipeline and prefill-context stages are cards too"
    assert count(TP="4", DCP_SIZE="4")[1] == "4", "decode context parallel runs inside the TP cards"
    assert count(TP="1")[1] == "1" and count()[1] == "8", "TP alone; TP's own default"
    assert count(TP="4", DP_SIZE="2", GPU_COUNT="6") == (0, "6", ""), "a config that sets it wins, unsaid"
    for bad in ({"GPU_COUNT": "0"}, {"GPU_COUNT": "eight"}, {"DP_SIZE": "0"}, {"TP": "4.5"}, {"PP_SIZE": "08"}):
        rc, out, err = count(**bad)
        ((name, value),) = bad.items()
        assert rc == 1 and out == "" and f"[bench_agentx] ERROR: {name} is '{value}'" in err, bad
