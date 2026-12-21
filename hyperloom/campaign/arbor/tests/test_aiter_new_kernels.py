# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""dossier:directions' aiter_new_kernels.py: what upstream AITER has that the image's AITER lacks, by file contents,
for the op families of a campaign's spec (.claude/skills/dossier/directions/scripts/)."""

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / ".claude/skills/dossier/directions/scripts/aiter_new_kernels.py"

SPEC = {
    "model": ["kimi", "kimi-k3"],
    "arch": {"ours": ["gfx950", "mi355"], "other": ["gfx942", "gfx90a"]},
    "kernels": {
        "mla-decode": {"terms": ["mla decode", "qseqlen"], "fits": ["96 heads"]},
        "collectives": {"terms": ["custom all-reduce", "reduce-scatter"]},
        "moe-fp4": ["mxfp4 moe", "a4w4"],
    },
}


def _module():
    spec = importlib.util.spec_from_file_location("aiter_new_kernels", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_blob_ids_are_gits_and_the_manifest_maps_the_installed_layout(tmp_path):
    m = _module()
    site = tmp_path / "site"
    (site / "aiter/ops/__pycache__").mkdir(parents=True)
    (site / "aiter/ops/mla.py").write_text("def mla(): pass\n")
    (site / "aiter/ops/__pycache__/mla.cpython-312.pyc").write_bytes(b"\0")
    (site / "aiter/jit").mkdir()
    (site / "aiter/jit/module_mla.so").write_bytes(b"\0")
    (site / "aiter_meta/hsa/gfx950/mla").mkdir(parents=True)
    (site / "aiter_meta/hsa/gfx950/mla/mla_a8w8_qseqlen4.co").write_bytes(b"\x7fELF")
    out = m.manifest(str(site))["files"]
    assert sorted(out) == ["aiter/ops/mla.py", "hsa/gfx950/mla/mla_a8w8_qseqlen4.co"]
    git = subprocess.run(["git", "hash-object", str(site / "aiter/ops/mla.py")], capture_output=True, text=True)
    assert out["aiter/ops/mla.py"] == git.stdout.strip()


def test_terms_match_subjects_and_kernel_file_names():
    m = _module()
    assert m._pattern("qseqlen").search("hsa/gfx950/mla/mla_a8w8_qh64_qseqlen4_gqaratio16.co")
    assert m._pattern("mla decode").search("aiter/ops/mla_decode_v4.py")
    assert m._pattern("kimi-k3").search("tune gemm_a16w16 for kimik3/glm5 model shapes")
    assert not m._pattern("mi350").search("fill mi350p gemm padding buckets")
    # The subject's arch wins over a file under another arch's folder.
    assert m._arch(["aiter/ops/triton/gfx950/sparse_mla.py"], "[gfx942] read the cache in fnuz", SPEC) == "other"
    assert m._arch(["hsa/gfx950/mla/x.co"], "fix(mla): rebuild the split kernel", SPEC) == "ours"
    assert m._arch(["aiter/ops/mla.py"], "MLA cleanup", SPEC) == "none"


def test_rows_keep_commits_the_image_lacks_on_our_families():
    m = _module()
    upstream = {
        "hsa/gfx950/mla/mla_qseqlen8.co": "n1",
        "aiter/ops/mla.py": "u2",
        "aiter/ops/rope.py": "u3",
        "aiter/configs/kimik3_a4w4_tuned_fmoe.csv": "u4",
        "aiter/ops/sampler.py": "u5",
    }
    image = {
        "aiter/ops/mla.py": "i2",
        "aiter/ops/rope.py": "u3",
        "aiter/configs/kimik3_a4w4_tuned_fmoe.csv": "i4",
        "aiter/ops/sampler.py": "i5",
    }
    status = m.compare(upstream, image)
    assert status == {
        "hsa/gfx950/mla/mla_qseqlen8.co": "new",
        "aiter/ops/mla.py": "changed",
        "aiter/ops/rope.py": "same",
        "aiter/configs/kimik3_a4w4_tuned_fmoe.csv": "changed",
        "aiter/ops/sampler.py": "changed",
    }
    commits = [
        {
            "sha": "a" * 40,
            "date": "2026-11-16",
            "subject": "[ASM] gfx950 MLA decode at qseqlen 8 (#100)",
            "files": [("A", "hsa/gfx950/mla/mla_qseqlen8.co"), ("M", "aiter/ops/mla.py")],
        },
        {
            "sha": "b" * 40,
            "date": "2026-11-17",
            "subject": "Add Kimi-K3 gfx950 a4w4 fused-MoE rows (#101)",
            "files": [("M", "aiter/configs/kimik3_a4w4_tuned_fmoe.csv")],
        },
        {
            "sha": "c" * 40,
            "date": "2026-11-15",
            "subject": "RoPE cleanup (#102)",
            "files": [("M", "aiter/ops/rope.py")],
        },
        {
            "sha": "d" * 40,
            "date": "2026-11-14",
            "subject": "Faster sampler (#103)",
            "files": [("M", "aiter/ops/sampler.py")],
        },
    ]
    kept, unmatched = m.rows(commits, status, SPEC)
    # The image already has the RoPE file: that commit is not listed. The sampler matches no family.
    assert [r["sha"] for r in kept] == ["b" * 10, "a" * 10]
    assert kept[0]["model"] and kept[0]["families"] == ["moe-fp4"] and kept[0]["arch"] == "ours"
    assert kept[1]["families"] == ["mla-decode"] and (kept[1]["new"], kept[1]["changed"]) == (1, 1)
    assert kept[1]["pr"] == "https://github.com/ROCm/aiter/pull/100"
    assert unmatched == {"aiter": 1}
    # --families narrows and orders what is matched.
    narrow, _ = m.rows(commits, status, SPEC, ["mla-decode"])
    assert [r["families"] for r in narrow] == [[], ["mla-decode"]]


def test_report_and_unexplained_changes():
    m = _module()
    status = {"aiter/ops/mla.py": "changed", "aiter/ops/rope.py": "changed", "hsa/gfx950/mla/x_qseqlen4.co": "new"}
    commits = [
        {
            "sha": "e" * 40,
            "date": "2026-11-16",
            "subject": "MLA decode qseqlen 4 kernel (#7)",
            "files": [("A", "hsa/gfx950/mla/x_qseqlen4.co")],
        }
    ]
    kept, unmatched = m.rows(commits, status, SPEC)
    # mla.py changed with no commit in the window: an older change or the image's own patch; rope is no family's.
    odd = m.unexplained(commits, status, SPEC)
    assert odd == []
    status["aiter/ops/mla_decode.py"] = "changed"
    assert m.unexplained(commits, status, SPEC) == ["aiter/ops/mla_decode.py"]
    meta = {
        "files": 3,
        "site_packages": "/site",
        "written": "2026-11-18",
        "ref": "main",
        "head": "abc (2026-11-19)",
        "since": "2026-11-06",
    }
    text = m.report(m.Findings(kept, unmatched, ["aiter/ops/mla_decode.py"]), status, meta, 10, list(SPEC["kernels"]))
    assert "| aiter/ | 0 | 3 | 0 |" in text and "| hsa/ | 1 | 0 | 0 |" in text
    assert "## mla-decode (1 commits)" in text and "[eeeeeeeeee](https://github.com/ROCm/aiter/pull/7)" in text
    assert "## collectives (0 commits)" in text
    assert "## Differs, no commit since 2026-11-06 (1 files on our families)" in text
