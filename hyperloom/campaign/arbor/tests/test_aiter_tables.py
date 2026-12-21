# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A tuned AITER table a change serves has AITER's own columns."""

from __future__ import annotations

from arbor.execute.workspace import HOST
from arbor.measure import aiter_tables

SHIPPED_FMOE = (
    "cu_num,token,model_dim,inter_dim,expert,topk,act_type,dtype,q_dtype_a,q_dtype_w,q_type,use_g1u1,"
    "doweight_stage1,block_m,ksplit,us1,kernelName1,err1,us2,kernelName2,err2,us,run_1stage,tflops,bw,_tag"
)


def test_a_table_without_the_tag_column_is_named():
    shipped = {"AITER_CONFIG_FMOE": SHIPPED_FMOE.split(",")}
    ours = [c for c in SHIPPED_FMOE.split(",") if c != "_tag"]
    assert aiter_tables.compare(shipped, {"AITER_CONFIG_FMOE": {"/w/fmoe.csv": ours}}) == [
        "AITER_CONFIG_FMOE: /w/fmoe.csv lacks AITER's columns _tag (the shipped tuned_fmoe.csv has them)"
    ]


def test_a_full_table_and_one_lacking_only_filled_columns_pass():
    shipped = {"AITER_CONFIG_FMOE": SHIPPED_FMOE.split(",")}
    full = SHIPPED_FMOE.split(",")
    no_filled = [c for c in full if c not in ("ksplit", "run_1stage")]
    tables = {"AITER_CONFIG_FMOE": {"/w/a.csv": full, "/w/b.csv": ["gfx", *no_filled]}}
    assert aiter_tables.compare(shipped, tables) == []


def test_a_table_that_cannot_be_read_is_named():
    assert aiter_tables.compare({}, {"AITER_CONFIG_FMOE": {"/w/gone.csv": None}}) == [
        "AITER_CONFIG_FMOE: /w/gone.csv cannot be read"
    ]


def test_read_where_the_server_runs(tmp_path, monkeypatch):
    package = tmp_path / "site" / "aiter"
    (package / "configs").mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "configs" / "tuned_fmoe.csv").write_text(SHIPPED_FMOE + "\n")
    ours = tmp_path / "work" / "fmoe.csv"
    ours.parent.mkdir()
    ours.write_text(SHIPPED_FMOE.replace(",_tag", "") + "\n")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "site"))
    env = {"AITER_CONFIG_FMOE": "fmoe.csv", "VLLM_ROCM_USE_AITER": "1"}
    found = aiter_tables.problems(HOST, env, workdir=str(ours.parent))
    assert found == ["AITER_CONFIG_FMOE: fmoe.csv lacks AITER's columns _tag (the shipped tuned_fmoe.csv has them)"]
    assert aiter_tables.problems(HOST, {"VLLM_ROCM_USE_AITER": "1"}) == []  # no override: nothing to check


def test_no_aiter_where_the_server_runs_checks_nothing(tmp_path, monkeypatch):
    import subprocess

    import pytest

    if subprocess.run(["python3", "-c", "import aiter"], capture_output=True).returncode == 0:
        pytest.skip("AITER is installed here")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    assert aiter_tables.problems(HOST, {"AITER_CONFIG_FMOE": "/nowhere.csv"}) == []


def test_aiters_own_tables_are_not_the_changes():
    shipped = {"AITER_CONFIG_FMOE": SHIPPED_FMOE.split(",")}
    no_tag = [c for c in SHIPPED_FMOE.split(",") if c != "_tag"]
    tables = {"AITER_CONFIG_FMOE": {"/aiter/configs/model_configs/glm.csv": no_tag, "/w/ours.csv": no_tag}}
    assert aiter_tables.compare(shipped, tables, stock=["/aiter/configs/model_configs/glm.csv"]) == [
        "AITER_CONFIG_FMOE: /w/ours.csv lacks AITER's columns _tag (the shipped tuned_fmoe.csv has them)"
    ]


def _site_with_aiter(tmp_path):
    package = tmp_path / "site" / "aiter"
    (package / "configs" / "model_configs").mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "configs" / "tuned_fmoe.csv").write_text(SHIPPED_FMOE + "\n")
    stock = package / "configs" / "model_configs" / "glm_tuned_fmoe.csv"
    stock.write_text(SHIPPED_FMOE.replace(",_tag", "") + "\n")  # AITER's own lack _tag too
    ours = tmp_path / "work" / "fmoe.csv"
    ours.parent.mkdir()
    ours.write_text(SHIPPED_FMOE.replace(",_tag", "") + "\n")
    return package, stock, ours


def test_a_stock_table_in_a_git_checkout_of_aiter_is_skipped_until_it_is_edited(tmp_path, monkeypatch):
    import subprocess

    package, stock, ours = _site_with_aiter(tmp_path)
    for args in (
        ["init", "-q"],
        ["add", "-A"],
        ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "aiter"],
    ):
        subprocess.run(["git", "-C", str(package), *args], check=True, capture_output=True)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "site"))
    env = {"AITER_CONFIG_FMOE": f"{stock}:{ours}"}
    assert aiter_tables.problems(HOST, env) == [
        f"AITER_CONFIG_FMOE: {ours} lacks AITER's columns _tag (the shipped tuned_fmoe.csv has them)"
    ]
    stock.write_text(stock.read_text() + "1,2\n")  # edited in place: the change's now
    assert len(aiter_tables.problems(HOST, env)) == 2


def test_a_stock_table_of_an_installed_wheel_is_skipped_by_its_record(tmp_path, monkeypatch):
    import base64
    import hashlib

    package, stock, ours = _site_with_aiter(tmp_path)
    info = tmp_path / "site" / "aiter-1.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: aiter\nVersion: 1.0\n")

    def row(path):
        digest = base64.urlsafe_b64encode(hashlib.sha256(path.read_bytes()).digest()).rstrip(b"=").decode()
        return f"{path.relative_to(tmp_path / 'site').as_posix()},sha256={digest},{path.stat().st_size}"

    (info / "RECORD").write_text(
        "\n".join([row(package / "__init__.py"), row(stock), "aiter-1.0.dist-info/RECORD,,"]) + "\n"
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "site"))
    env = {"AITER_CONFIG_FMOE": f"{stock}:{ours}"}
    assert aiter_tables.problems(HOST, env) == [
        f"AITER_CONFIG_FMOE: {ours} lacks AITER's columns _tag (the shipped tuned_fmoe.csv has them)"
    ]
    stock.write_text(stock.read_text() + "1,2\n")
    assert len(aiter_tables.problems(HOST, env)) == 2


def test_a_shipped_table_an_iteration_edited_and_committed_is_the_changes(tmp_path, monkeypatch):
    """The harness commits AITER's tree with each iteration (arbor/execute/trees.py), so an edited shipped table was
    tracked and clean at HEAD when checked, and skipped. Its base is the campaign's baseline of the tree."""
    import json
    import subprocess

    from arbor.execute import trees
    from arbor.policy import claude_loop

    package, stock, ours = _site_with_aiter(tmp_path)
    for args in (
        ["init", "-q"],
        ["add", "-A"],
        ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "aiter"],
    ):
        subprocess.run(["git", "-C", str(package), *args], check=True, capture_output=True)
    ws = tmp_path / "vllm"
    (ws / "arbor").mkdir(parents=True)
    env = {"AITER_CONFIG_FMOE": f"{stock}:{ours}"}
    (ws / "arbor" / "config.json").write_text(json.dumps({"server_env": env}))
    for args in (["init", "-q"], ["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "base"]):
        subprocess.run(["git", "-C", str(ws), *args], check=True, capture_output=True)
    session = tmp_path / "session"
    session.mkdir()
    config = {
        "docker_container": HOST,
        "workspace_root": str(ws),
        "editable_packages": [{"name": "aiter", "path": str(package)}],
    }
    trees.ensure(HOST, config, session)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "site"))
    bases = trees.baselines(session)
    assert len(aiter_tables.problems(HOST, env, bases=bases)) == 1  # only ours, before any edit

    # An iteration edits the shipped table in place; the harness commits the workspace and AITER's tree.
    stock.write_text(stock.read_text() + "256,1\n")
    subprocess.run(
        [
            "git",
            "-C",
            str(ws),
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@t",
            "commit",
            "-q",
            "--allow-empty",
            "-m",
            "iter-3: retune glm",
        ],
        check=True,
        capture_output=True,
    )
    iter_dir = session / "iter_3"
    iter_dir.mkdir()
    trees.commit(HOST, [str(package)], "iter-3: retune glm", iter_dir)
    assert len(aiter_tables.problems(HOST, env)) == 1  # against HEAD: skipped, as before
    assert len(aiter_tables.problems(HOST, env, bases=bases)) == 2  # against the base: the change's
    found = claude_loop._aiter_table_problems(HOST, str(ws), session, iter_dir)
    assert any(str(stock) in p for p in found)  # the tree's CSV commit triggers it
