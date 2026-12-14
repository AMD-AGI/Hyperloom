# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``hyperloom optimize`` from the command line to the engine's exit, on a stand-in engine.

The stand-in engine and the run's environment are fixtures of ``tests/conftest.py`` (``stand_in``, ``served``,
``environ``); the stand-in stands where the engine's checkout does (``HYPERLOOM_ENGINE_ROOT``), so the front door
runs it exactly as it runs the engine.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from hyperloom.frontdoor import bench, config, engine, flags, launch, optimize, session, tree
from hyperloom.frontdoor.card import Card

from frontdoor_run import argv as _argv
from frontdoor_run import session_of as _session

ROOT = Path(__file__).resolve().parent.parent
CARD = Card(label="testcard", gfx="gfx950", memory_mib=1000, count=8)


def _git(tree_, *args):
    return subprocess.run(["git", "-C", str(tree_), *args], capture_output=True, text=True, check=True).stdout


def test_a_run_makes_the_session_starts_the_engine_on_its_config_and_exits_0(tmp_path, served, environ, capfd):
    assert optimize.main(_argv(served, "--tp", "2", "--conc", "8", "--gpu-type", "MI355X", "--no-research-scout")) == 0
    session_dir = _session(tmp_path)
    out = capfd.readouterr().out

    manifest = json.loads((session_dir / "manifest.json").read_text())
    assert manifest["schema"] == session.MANIFEST_SCHEMA and manifest["session_id"] == session_dir.name
    assert (manifest["model"], manifest["framework"], manifest["gpu_type"]) == ("/models/my-model", "vllm", "mi355x")
    assert manifest["campaign"]["tp"] == 2 and manifest["campaign"]["conc"] == 8
    assert manifest["recorded"] == {"gpu_type": "mi355x"} and manifest["noted"] == ["--no-research-scout"]
    assert len(manifest["starts"]) == 1 and manifest["engine"]["root"] == environ[engine.ENV_ROOT]

    written = json.loads((session_dir / "engine_config.json").read_text())
    seen = json.loads((session_dir / "engine" / "seen-1.json").read_text())
    assert seen["config"] == written
    assert seen["argv"] == ["launch", "--config", str(session_dir / "engine_config.json")]
    assert seen["ARBOR_ROOT"] == environ[engine.ENV_ROOT]
    assert written["session_root"] == str(session_dir / "engine")
    assert written["dossier"] == str(session_dir / "dossier")  # in the session, never in the engine's checkout
    assert written["workspace_root"] == str(served.resolve())
    assert (written["tp"], written["gpu_ids"], written["concurrency"], written["num_prompts"]) == (2, [0, 1], 8, 40)
    assert stat.S_IMODE((session_dir / "engine_config.json").stat().st_mode) == 0o600

    log = (session_dir / "optimizer_runs" / "engine-001.log").read_text()
    assert "stand-in engine: started" in log and "stand-in engine: ended" in log
    assert "stand-in engine: started" in out and "the campaign ended: finished" in out
    assert "--no-research-scout: taken" in out

    # The deliverables are written from what the engine left: here, only the record of its end.
    for name in ("session_breakdown.json", "reports/final.json", "reports/final.md", "current_setting.sh"):
        assert (session_dir / name).is_file() and f"wrote {session_dir / name}" in out
    breakdown = json.loads((session_dir / "session_breakdown.json").read_text())
    assert (
        breakdown["outcome"]["status"] == "completed" and breakdown["outcome"]["baseline"]["output_throughput"] is None
    )
    assert breakdown["metadata"]["session"]["user_data_path"] == environ[session.ENV_WORKSPACE]
    assert (
        (session_dir / "current_setting.sh")
        .read_text()
        .endswith("vllm serve $MODEL --base-flag 1 --max-num-seqs 256\n")
    )


def test_the_launch_line_is_1x_s_and_the_file_has_the_same_keys(tmp_path, served, environ, capfd):
    info = tmp_path / "out" / "launch.json"
    assert optimize.main(_argv(served, "--launch-info-file", str(info))) == 0
    session_dir = _session(tmp_path)
    (line,) = [text for text in capfd.readouterr().out.splitlines() if text.startswith("HYPERLOOM_LAUNCH ")]
    pairs = dict(word.split("=", 1) for word in shlex.split(line)[1:])
    assert list(pairs) == [
        "event",
        "pid",
        "session_dir",
        "session_id",
        "run_log",
        "manifest",
        "gpu_type",
        "framework",
        "model",
    ]
    assert pairs["event"] == "launch" and pairs["pid"] == str(os.getpid())
    assert pairs["session_dir"] == str(session_dir) and pairs["session_id"] == session_dir.name
    assert pairs["manifest"] == str(session_dir / "manifest.json")
    assert pairs["run_log"] == str(session_dir / "optimizer_runs" / "engine-001.log")
    assert (pairs["gpu_type"], pairs["framework"], pairs["model"]) == ("testcard", "vllm", "/models/my-model")
    document = json.loads(info.read_text())
    assert {key: str(value) for key, value in document.items()} == pairs


@pytest.mark.parametrize(
    "code,outcome,expected",
    [
        ("0", "finished", 0),
        ("0", "none", 1),  # it said nothing of its end
        ("0", "resumable", 1),
        ("2", "refused", 2),
        ("73", "none", 3),  # another process holds the session
        ("70", "broken", 1),
        ("75", "handed_off", 75),  # handed over at this job's hand-off time: 2.0's own code
        ("76", "paused", 1),
        ("1", "none", 1),
        ("-15", "none", 1),
    ],
)
def test_the_exit_code_keeps_1x_s_meanings(tmp_path, served, environ, monkeypatch, capfd, code, outcome, expected):
    monkeypatch.setenv("STAND_IN_CODE", code)
    monkeypatch.setenv("STAND_IN_OUTCOME", outcome)
    assert optimize.main(_argv(served)) == expected
    out = capfd.readouterr().out
    assert ("to carry it on: hyperloom optimize --resume-from" in out) == (expected == 1)


def test_a_tree_that_is_no_repository_is_made_one_without_what_a_build_makes(tmp_path, served, environ, capfd):
    assert optimize.main(_argv(served)) == 0
    assert _git(served, "ls-files").split() == ["__init__.py"]
    assert _git(served, "log", "--format=%s|%an|%ae").strip() == f"{tree.FIRST_COMMIT}|Hyperloom|hyperloom@localhost"
    assert _git(served, "status", "--porcelain") == ""
    seen = json.loads((_session(tmp_path) / "engine" / "seen-1.json").read_text())
    assert seen["git"]["GIT_AUTHOR_NAME"] == "Hyperloom" and seen["git"]["GIT_COMMITTER_EMAIL"] == "hyperloom@localhost"
    assert "was not a git repository" in capfd.readouterr().out


def test_a_clean_tree_that_is_a_repository_is_left_as_it_is_and_git_s_own_identity_stands(
    tmp_path, served, environ, capfd
):
    subprocess.run(["git", "-C", str(served), "init", "-q"], check=True)
    for key, value in (("user.name", "A Person"), ("user.email", "person@example.com")):
        subprocess.run(["git", "-C", str(served), "config", key, value], check=True)
    for step in (("add", "-A"), ("commit", "-q", "-m", "the framework")):
        subprocess.run(["git", "-C", str(served), *step], check=True)
    head = tree.head(served)
    assert optimize.main(_argv(served)) == 0
    assert tree.head(served) == head
    seen = json.loads((_session(tmp_path) / "engine" / "seen-1.json").read_text())
    assert not any(name.startswith(("GIT_AUTHOR", "GIT_COMMITTER")) for name in seen["git"])
    out = capfd.readouterr().out
    assert "was not a git repository" not in out and "uncommitted" not in out


def test_a_repository_with_uncommitted_changes_gets_one_commit_of_them_before_the_campaign(
    tmp_path, served, environ, capfd
):
    """A framework installed from a checkout that its image changed: the campaign begins on a commit of the tree as
    it stands, so that its first kept change does not take those changes in, nor a revert take them away."""
    tree.make_repository(served, dict(os.environ))
    first = tree.head(served)
    (served / "__init__.py").write_text("# the framework, as the image changed it\n")
    (served / "added.py").write_text("x = 1\n")
    (served / "added.so").write_text("built")  # what a build writes stays out
    assert optimize.main(_argv(served)) == 0
    out = capfd.readouterr().out
    assert f"{served} held 2 uncommitted path(s): committed them ({tree.head(served)[:12]})" in out
    assert "still uncommitted" not in out
    assert _git(served, "log", "--format=%s|%P", "-1").strip() == f"{tree.STOOD_COMMIT}|{first}"
    assert sorted(_git(served, "ls-files").split()) == ["__init__.py", "added.py"] and tree.uncommitted(served) == 0
    # The session begins on that commit: a sweep or a reading of the launch it began with is made on this tree.
    assert json.loads((_session(tmp_path) / "manifest.json").read_text())["tree_commit"] == tree.head(served)


def test_a_repository_with_no_commit_gets_its_first_one_under_git_s_own_identity(tmp_path, served, environ):
    subprocess.run(["git", "-C", str(served), "init", "-q"], check=True)
    for key, value in (("user.name", "A Person"), ("user.email", "person@example.com")):
        subprocess.run(["git", "-C", str(served), "config", key, value], check=True)
    assert optimize.main(_argv(served)) == 0
    assert _git(served, "log", "--format=%s|%an").strip() == f"{tree.STOOD_COMMIT}|A Person"
    assert _git(served, "ls-files").split() == ["__init__.py"]


def test_a_tree_whose_changes_cannot_be_committed_is_refused_and_leaves_no_session(tmp_path, served, environ, capfd):
    tree.make_repository(served, dict(os.environ))
    (served / "added.py").write_text("x = 1\n")
    (served / ".git" / "index.lock").write_text("")  # another git holds the index
    assert optimize.main(_argv(served)) == 2
    assert f"cannot commit {served} as it stands" in capfd.readouterr().err
    assert not (tmp_path / "workspace").exists()


def test_without_a_path_the_tree_is_the_installed_package_or_the_repository_it_is_in(tmp_path, monkeypatch):
    site = tmp_path / "site"
    (site / "fwk_plain").mkdir(parents=True)
    (site / "fwk_plain" / "__init__.py").write_text("")
    checkout = tmp_path / "checkout"
    (checkout / "fwk_source").mkdir(parents=True)
    (checkout / "fwk_source" / "__init__.py").write_text("")
    subprocess.run(["git", "-C", str(checkout), "init", "-q"], check=True)
    monkeypatch.syspath_prepend(str(site))
    monkeypatch.syspath_prepend(str(checkout))
    assert tree.find("fwk_plain", None) == (site / "fwk_plain").resolve()
    assert tree.find("fwk_source", None) == checkout.resolve()
    assert tree.find("fwk_source", str(site)) == site.resolve()
    with pytest.raises(optimize.Refused, match="is not installed in this Python"):
        tree.find("fwk_that_is_nowhere", None)


def test_a_refused_run_makes_nothing_and_exits_2(tmp_path, served, environ, capfd):
    cases = [
        (_argv(served, "--quantize", "int8"), "--quantize is refused"),
        (["--framework", "vllm", "--framework-path", str(served), "--server-args", "--x 1"], "needs the model"),
        (_argv(tmp_path / "nowhere"), "is not a directory"),
        (_argv(served, "--session-dir", "relative/dir"), "not an absolute path"),
        (_argv(served, "--session-dir", str(tmp_path / "elsewhere")), "not a directory below $USER_DATA_PATH"),
        (_argv(served, "--resume-from", str(tmp_path / "no-session")), "holds no session"),
    ]
    for argv, said in cases:
        assert optimize.main(argv) == 2, argv
        captured = capfd.readouterr()
        assert said in captured.err and "HYPERLOOM_LAUNCH" not in captured.out
    assert not (tmp_path / "workspace").exists()
    assert not (served / ".git").exists()


@pytest.mark.skipif(os.geteuid() == 0, reason="root can write anywhere")
def test_a_tree_this_account_cannot_change_is_refused_before_a_session_is_made(tmp_path, served, environ, capfd):
    """As a framework installed by root into the image's site-packages is, for the account that runs the campaign."""
    served.chmod(0o555)
    try:
        assert optimize.main(_argv(served)) == 2
    finally:
        served.chmod(0o755)
    captured = capfd.readouterr()
    assert "is not writable by this account" in captured.err and "--framework-path" in captured.err
    assert "HYPERLOOM_LAUNCH" not in captured.out
    assert not (tmp_path / "workspace").exists() and not (served / ".git").exists()


def test_a_tree_that_cannot_be_made_a_repository_leaves_no_session(tmp_path, served, environ, monkeypatch, capfd):
    def fails(tree_, environ_=None):
        raise optimize.Refused(f"cannot make {tree_} a git repository: no")

    monkeypatch.setattr(tree, "make_repository", fails)
    assert optimize.main(_argv(served)) == 2
    assert "cannot make" in capfd.readouterr().err
    assert not (tmp_path / "workspace").exists()


def test_a_run_no_base_launch_resolves_for_makes_nothing(tmp_path, served, environ, suite, capfd):
    suite.state["fail"] = "no source serves the query"
    assert optimize.main(_argv(served)) == 2
    captured = capfd.readouterr()
    assert (
        "no base launch could be resolved for this run:" in captured.err
        and "no source serves the query" in captured.err
    )
    assert not (tmp_path / "workspace").exists() and not (served / ".git").exists()


def test_the_card_gives_the_label_when_the_command_line_gives_none(tmp_path, served, environ, suite, capfd):
    assert optimize.main(_argv(served)) == 0
    session_dir = _session(tmp_path)
    assert json.loads((session_dir / "manifest.json").read_text())["gpu_type"] == "testcard"
    assert suite.queries[-1]["board"] == "testcard" and suite.queries[-1]["gfx"] == "gfx950"
    kept = json.loads((session_dir / "base_launch.json").read_text())
    assert kept["schema"] == launch.SCHEMA and kept["source"] == {"kind": "default_table"}
    assert json.loads((session_dir / "manifest.json").read_text())["launch"]["kind"] == "default_table"


def test_the_bench_of_record_is_the_suite_s_and_the_engine_is_given_its_command(
    tmp_path, served, environ, monkeypatch, capfd
):
    cache = tmp_path / "workspace" / "runtime" / "tool-cache"
    cache.mkdir(parents=True)
    (cache / "staging_manifest.json").write_text("{}")
    monkeypatch.delenv(bench.ENV_BENCH)
    assert (
        optimize.main(_argv(served, "--tp", "2", "--conc", "8", "--session-dir", str(tmp_path / "workspace" / "one")))
        == 0
    )
    session_dir = tmp_path / "workspace" / "one"

    round_config = json.loads((session_dir / "suite_round.yaml").read_text())
    assert round_config["lifecycle"] == {"mode": "external", "pid_dir": None}
    assert round_config["server"]["base"] == {
        "path": str(session_dir / "base_launch.json"),
        "digest": "sha256:" + "0" * 64,
    }
    assert round_config["server"]["gpus"] == [0, 1] and round_config["fixed"]["num_prompts"] == 40
    assert round_config["paths"]["tool_cache"] == str(cache)

    seen = json.loads((session_dir / "engine" / "seen-1.json").read_text())["config"]
    assert seen["component"]["bench_command"].endswith(
        f"--config {session_dir / 'suite_round.yaml'} --port {{port}} --out {{out}}"
    )
    assert seen["component"]["bench_read"]["file"] == "bench.json" and seen["num_prompts"] == 40
    manifest = json.loads((session_dir / "manifest.json").read_text())
    assert manifest["bench"]["by"] == "inference_suite" and manifest["bench"]["tool_cache"] == str(cache)
    assert "the engine's own bench" not in capfd.readouterr().out


def test_with_nothing_staged_the_run_is_refused_and_makes_nothing(tmp_path, served, environ, monkeypatch, capfd):
    monkeypatch.delenv(bench.ENV_BENCH)
    assert optimize.main(_argv(served)) == 2
    err = capfd.readouterr().err
    assert (
        "none are staged" in err
        and "python -m inference_suite stage --tool-cache" in err
        and "HYPERLOOM_BENCH=engine" in err
    )
    assert not (tmp_path / "workspace").exists() and not (served / ".git").exists()


def test_the_engine_s_own_bench_is_said_in_the_manifest_and_on_the_terminal(tmp_path, served, environ, capfd):
    assert optimize.main(_argv(served)) == 0
    session_dir = _session(tmp_path)
    assert json.loads((session_dir / "manifest.json").read_text())["bench"] == {"by": "engine"}
    assert "component" not in json.loads((session_dir / "engine_config.json").read_text())
    assert not (session_dir / "suite_round.yaml").exists()
    assert "the engine's own bench measures this campaign, not inference_suite" in capfd.readouterr().out


def test_without_an_engine_the_run_is_refused(tmp_path, served, environ, monkeypatch, capfd):
    monkeypatch.setenv(engine.ENV_ROOT, str(tmp_path / "not-an-engine"))
    assert optimize.main(_argv(served)) == 2
    assert "is not the engine's checkout" in capfd.readouterr().err


def test_session_dir_names_the_session_and_a_second_run_there_is_refused(tmp_path, served, environ, capfd):
    target = tmp_path / "workspace" / "chosen" / "one"
    assert optimize.main(_argv(served, "--session-dir", str(target))) == 0
    assert (target / "manifest.json").is_file() and (target / "engine" / "exit.json").is_file()
    assert optimize.main(_argv(served, "--session-dir", str(target))) == 2
    assert "already holds a session" in capfd.readouterr().err


def test_a_frozen_base_launch_is_kept_in_the_session(tmp_path, served, environ):
    record = tmp_path / "frozen.json"
    record.write_text(
        json.dumps({"schema": launch.SCHEMA, "framework": "vllm", "args": ["--max-num-seqs", "64", "--port", "1"]})
    )
    argv = [
        "--model",
        "/models/my-model",
        "--framework",
        "vllm",
        "--framework-path",
        str(served),
        "--reference-script",
        str(record),
    ]
    assert optimize.main(argv) == 0
    session_dir = _session(tmp_path)
    assert json.loads((session_dir / "base_launch.json").read_text()) == json.loads(record.read_text())
    assert json.loads((session_dir / "engine_config.json").read_text())["server_flags"] == "--max-num-seqs 64"
    assert json.loads((session_dir / "manifest.json").read_text())["launch"] == {
        "from": "base_launch.json",
        "kind": "frozen",
        "tp": 1,
    }


def test_a_resume_starts_the_engine_again_on_the_same_session(tmp_path, served, environ, monkeypatch, capfd):
    monkeypatch.setenv("STAND_IN_CODE", "1")
    monkeypatch.setenv("STAND_IN_OUTCOME", "none")
    assert optimize.main(_argv(served, "--conc", "8", "--extra-env", "HF_TOKEN=s3kr1t-value")) == 1
    session_dir = _session(tmp_path)
    before = (session_dir / "engine_config.json").read_text()
    assert "s3kr1t-value" not in (session_dir / "manifest.json").read_text()

    monkeypatch.setenv("STAND_IN_CODE", "0")
    monkeypatch.setenv("STAND_IN_OUTCOME", "finished")
    assert optimize.main(["--resume-from", str(session_dir), "--conc", "16"]) == 2
    assert "--conc differs from the session's (8)" in capfd.readouterr().err
    assert (
        optimize.main(["--resume-from", str(session_dir), "--conc", "8", "--extra-env", "HF_TOKEN=s3kr1t-value"]) == 0
    )

    assert (session_dir / "engine_config.json").read_text() == before
    assert json.loads((session_dir / "engine" / "seen-2.json").read_text())["starts"] == 2
    assert (session_dir / "optimizer_runs" / "engine-002.log").is_file()
    assert len(json.loads((session_dir / "manifest.json").read_text())["starts"]) == 2
    assert len(list((tmp_path / "workspace" / "my-model").iterdir())) == 1


def test_a_directory_that_is_not_a_2_0_session_is_not_resumed(tmp_path, environ, capfd):
    one_x = tmp_path / "workspace" / "m" / "old"
    one_x.mkdir(parents=True)
    (one_x / "manifest.json").write_text(json.dumps({"session_id": "old", "model": "/m"}))
    assert optimize.main(["--resume-from", str(one_x)]) == 2
    assert "is not a Hyperloom 2.0 session" in capfd.readouterr().err


def test_the_config_for_a_campaign(tmp_path, suite):
    campaign = flags.campaign(
        flags.parse(["-m", "/models/Qwen3", "--gpu-type", "testcard", "--tp", "4", "--conc", "32", "--isl", "512", "--osl", "128", "--max-hours", "1.5",
                     "--target-tput", "2000", "--server-args", "--x 1", "--extra-env", "A=1", "--no-kernel",
                     "--claude-model", "the-model"], {}),
        {},
    )  # fmt: skip
    built = config.build(
        campaign, launch.resolve(campaign, {}, card=CARD), session_dir=tmp_path / "s", engine_root=tmp_path / "e",
        workspace=tmp_path / "w", environ={"PORT": "8123"},
    )  # fmt: skip
    assert built == {
        "pack": "serving",
        "identity": "hyperloom:Qwen3:sglang:tp4:c32",
        "goal": "Raise Qwen3's output throughput at C32 (512 in, 128 out) on sglang at TP4.",
        "docker_container": "@host",
        "framework": "sglang",
        "model_path": "/models/Qwen3",
        "model_name": "Qwen3",
        "tp": 4,
        "gpu_ids": [0, 1, 2, 3],
        "workspace_root": str(tmp_path / "w"),
        "session_root": str(tmp_path / "s" / "engine"),
        "dossier": str(tmp_path / "s" / "dossier"),
        "server_flags": "--base-flag 1 --tp-size 4 --x 1",
        "server_env": {"BASE": "1", "A": "1", "ISL": "512", "OSL": "128", "NUM_GPUS": "4"},
        "concurrency": 32,
        "num_prompts": 320,
        "isl": 512,
        "osl": 128,
        "bench_script": str(tmp_path / "e" / "packs" / "serving" / "validator" / "bench.sh"),
        "correctness_script": str(tmp_path / "e" / "packs" / "serving" / "validator" / "correctness.sh"),
        "time_budget_minutes": 90,
        "review_gate": False,
        "kb": False,
        "port": 8123,
        "target": 500.0,
        "agent_model": "the-model",
        "policy": {"kernel_lane": "off"},
    }
    plain = flags.campaign(flags.parse(["-m", "/m", "--gpu-type", "testcard"], {}), {})
    built = config.build(
        plain,
        launch.resolve(plain, {}, card=CARD),
        session_dir=tmp_path,
        engine_root=tmp_path,
        workspace=tmp_path,
        environ={},
    )
    assert not {"port", "target", "agent_model", "policy"} & set(built)
    assert built["time_budget_minutes"] == 120


def test_a_start_keeps_no_extra_env_value():
    kept = session.start(["--extra-env", "HF_TOKEN=abc", "--extra-env=A=b=c", "--conc", "8"])["argv"]
    assert kept == ["--extra-env", "HF_TOKEN=...", "--extra-env=A=...", "--conc", "8"]


def test_the_engine_is_found_beside_the_package_or_by_its_variable(tmp_path, stand_in):
    assert engine.root({engine.ENV_ROOT: str(stand_in)}) == stand_in.resolve()
    beside = ROOT / "arbor"
    if (beside / "arbor" / "__main__.py").is_file():
        assert engine.root({}) == beside


def _the_engine() -> Path | None:
    """The real engine's checkout, when this machine has one and a Python that can run it."""
    given = os.environ.get("HYPERLOOM_TEST_ENGINE_ROOT", "").strip()
    for root in (Path(given) if given else None, ROOT / "arbor"):
        if root is not None and (root / "arbor" / "__main__.py").is_file():
            return root
    return None


@pytest.mark.skipif(
    _the_engine() is None, reason="no engine checkout here (HYPERLOOM_TEST_ENGINE_ROOT, or the submodule)"
)
@pytest.mark.parametrize("framework", ["vllm", "sglang"])
def test_the_engine_s_own_check_accepts_the_config(tmp_path, served, environ, monkeypatch, framework):
    """The config the front door writes is one the engine's ``launch --check`` takes, which needs no GPU."""
    real = _the_engine()
    assert real is not None
    pytest.importorskip("yaml", reason="the engine needs pyyaml")
    monkeypatch.setenv(engine.ENV_ROOT, str(real))
    model = tmp_path / "models" / "my-model"
    model.mkdir(parents=True)
    campaign = flags.campaign(
        flags.parse(
            ["-m", str(model), "--gpu-type", "testcard", "--framework", framework, "--framework-path", str(served)], {}
        ),
        {},
    )
    base = launch.resolve(campaign, {}, card=CARD)
    tree.make_repository(served, dict(os.environ))
    session_dir = tmp_path / "workspace" / "s"
    session.create(session_dir, base)
    path = config.write(
        config.build(
            campaign,
            base,
            session_dir=session_dir,
            engine_root=real,
            workspace=served,
            environ={},
            bench=bench.component(session_dir / "suite_round.yaml"),  # the engine takes the front door's bench command
        ),  # fmt: skip
        session_dir,
    )
    done = subprocess.run(
        engine.command(path, check=True),
        env=engine.environment(real, dict(os.environ)),
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr


def test_python_m_runs_the_command_end_to_end(tmp_path, served, environ):
    """In a process of its own nothing stands in for the suite, so the base launch is given frozen."""
    record = tmp_path / "frozen.json"
    record.write_text(json.dumps({"schema": launch.SCHEMA, "framework": "vllm", "args": ["--max-num-seqs", "64"]}))
    done = subprocess.run(
        [sys.executable, "-m", "hyperloom", "optimize", *_argv(served, "--reference-script", str(record), "--gpu-type", "x")],
        cwd=ROOT, env={**os.environ, **environ}, capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    assert "HYPERLOOM_LAUNCH event=launch" in done.stdout and "stand-in engine: ended" in done.stdout


@pytest.mark.parametrize(
    "extra,batch",
    [
        ([], None),
        (["--extra-env", "VLLM_USE_RUST_FRONTEND=1"], "1"),
        (["--extra-env", "VLLM_USE_RUST_FRONTEND=true"], "1"),
        (["--extra-env", "VLLM_USE_RUST_FRONTEND=0"], None),
        (["--extra-env", "VLLM_USE_RUST_FRONTEND=1", "--extra-env", "GSM8K_BATCH=8"], "8"),
    ],
)
def test_a_launch_on_vllm_s_rust_frontend_gets_an_accuracy_check_of_one_prompt_a_request(tmp_path, suite, extra, batch):
    """That frontend refuses a request that carries several prompts, and the engine's check sends several: every change
    of a campaign would end unjudged. What the command line says of the check's batch stands."""
    campaign = flags.campaign(
        flags.parse(["-m", "/models/m", "--gpu-type", "testcard", "--framework", "vllm", *extra], {}), {}
    )
    base = launch.resolve(campaign, {}, card=CARD)
    built = config.build(
        campaign, base, session_dir=tmp_path / "s", engine_root=tmp_path / "e", workspace=tmp_path / "w", environ={}
    )
    assert built["server_env"].get("GSM8K_BATCH") == batch
    assert config.one_prompt_a_request(base.env) is (batch == "1")


def test_the_run_says_when_it_sets_the_check_to_one_prompt_a_request(tmp_path, served, environ, capfd):
    assert optimize.main(_argv(served, "--extra-env", "VLLM_USE_RUST_FRONTEND=1")) == 0
    assert "the accuracy check sends one a request (GSM8K_BATCH=1)" in capfd.readouterr().out
    seen = json.loads((_session(tmp_path) / "engine" / "seen-1.json").read_text())["config"]
    assert seen["server_env"]["GSM8K_BATCH"] == "1" and seen["server_env"]["VLLM_USE_RUST_FRONTEND"] == "1"


def test_a_campaign_shares_nothing_unless_its_environment_names_a_knowledge_base(
    tmp_path, served, environ, monkeypatch, capfd
):
    """Whatever the engine's own default is, the config says it: off, or on for a run that names where to share."""
    assert optimize.main(_argv(served)) == 0
    seen = json.loads((_session(tmp_path) / "engine" / "seen-1.json").read_text())["config"]
    assert seen["kb"] is False and "shared with" not in capfd.readouterr().out
    assert config.shares({}) is False and config.shares({"HYPERLOOM_GLOBAL_KB_URL": " "}) is False

    monkeypatch.setenv("HYPERLOOM_GLOBAL_KB_URL", "https://kb.example/")
    other = tmp_path / "workspace" / "shared"
    assert optimize.main(_argv(served, "--session-dir", str(other))) == 0
    assert json.loads((other / "engine" / "seen-1.json").read_text())["config"]["kb"] is True
    out = capfd.readouterr().out
    assert "$HYPERLOOM_GLOBAL_KB_URL is set: this campaign's records are shared" in out and "kb.example" not in out


def test_a_campaign_whose_agent_has_no_credential_is_refused_before_anything_is_made(
    tmp_path, served, environ, monkeypatch, capfd
):
    for name in (
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "CLAUDE_CODE_OAUTH_TOKEN",
        "CLAUDE_CODE_USE_BEDROCK",
        "CLAUDE_CODE_USE_VERTEX",
    ):
        monkeypatch.delenv(name, raising=False)
    assert optimize.main(_argv(served)) == 2
    assert "names no credential the campaign's agent can use: set ANTHROPIC_API_KEY" in capfd.readouterr().err
    assert not (tmp_path / "workspace").exists() and not (served / ".git").exists()


def test_a_gateway_s_header_goes_to_the_engine_with_its_credential_written_out_and_into_no_record(
    tmp_path, served, environ, monkeypatch
):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "the-key-of-this-test")
    monkeypatch.setenv("ANTHROPIC_CUSTOM_HEADERS", "Subscription-Key: ${ANTHROPIC_API_KEY}")
    env = engine.environment(tmp_path, dict(os.environ))
    assert env["ANTHROPIC_CUSTOM_HEADERS"] == "Subscription-Key: the-key-of-this-test"
    assert os.environ["ANTHROPIC_CUSTOM_HEADERS"].endswith("${ANTHROPIC_API_KEY}")  # this process's own is as it was
    # A header may repeat the key: it is a secret by its name, kept from a measured round and from the manifest.
    assert flags.is_secret("ANTHROPIC_CUSTOM_HEADERS") and flags.is_secret("OPENAI_CUSTOM_HEADERS")
    assert flags.is_secret("ANTHROPIC_BASE_URL") and not flags.is_secret("VLLM_ROCM_USE_AITER")
    assert "ANTHROPIC_CUSTOM_HEADERS" not in bench.inherited(dict(os.environ))
    assert flags.masked("ANTHROPIC_CUSTOM_HEADERS", "x: the-key") == {
        "sha256": flags.masked("A_KEY", "x: the-key")["sha256"]
    }
    assert optimize.main(_argv(served, "--extra-env", "OPENAI_CUSTOM_HEADERS=x: the-key-of-this-test")) == 0
    assert "the-key-of-this-test" not in (_session(tmp_path) / "manifest.json").read_text()


def test_what_a_run_starts_finds_the_commands_of_the_python_that_runs_it(tmp_path, served, environ, monkeypatch):
    """An environment's Python started by its full path, with no activation: the server's command and the eval's
    are beside it, and neither is on the command path."""
    from hyperloom.frontdoor import pathenv

    here = str(Path(sys.executable).parent)
    assert pathenv.with_this_python("/usr/bin:/bin", "/opt/env/bin/python") == "/opt/env/bin:/usr/bin:/bin"
    assert pathenv.with_this_python("/opt/env/bin:/usr/bin", "/opt/env/bin/python") == "/opt/env/bin:/usr/bin"
    assert pathenv.with_this_python("", "/opt/env/bin/python") == "/opt/env/bin"

    # The engine, and through it the server and the scripts it runs.
    monkeypatch.setenv("PATH", os.pathsep.join(part for part in os.environ["PATH"].split(os.pathsep) if part != here))
    assert engine.environment(tmp_path, dict(os.environ))["PATH"].split(os.pathsep)[0] == here
    assert optimize.main(_argv(served)) == 0
    seen = json.loads((_session(tmp_path) / "engine" / "seen-1.json").read_text())
    assert seen["path_first"] == here

    # A round of the suite that starts its own server: a reading, a sweep, an accuracy check.
    started = {}

    def run(argv, env=None, **_):
        started.update(argv=argv, env=env)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(bench.subprocess, "run", run)
    assert bench.run_round(tmp_path / "round.yaml", tmp_path / "run", tmp_path / "round.log", {"PATH": "/usr/bin"}) == 0
    assert started["env"]["PATH"] == os.pathsep.join([here, "/usr/bin"]) and started["argv"][0] == sys.executable


def test_the_agent_s_model_defaults_to_the_variable_1x_read(tmp_path, served, environ, monkeypatch):
    monkeypatch.setenv("CLAUDE_MODEL", "the-model-of-the-environment")
    assert (
        flags.campaign(flags.parse(["-m", "/m"], {}), dict(os.environ)).claude_model == "the-model-of-the-environment"
    )
    assert (
        flags.campaign(flags.parse(["-m", "/m", "--claude-model", "mine"], {}), dict(os.environ)).claude_model == "mine"
    )
    assert optimize.main(_argv(served)) == 0
    assert (
        json.loads((_session(tmp_path) / "engine_config.json").read_text())["agent_model"]
        == "the-model-of-the-environment"
    )


# -- the concurrency sweep after a campaign ------------------------------------------------------------------------------


@pytest.fixture
def swept(monkeypatch):
    """Stands in for the sweep: records each call, writes a summary as the sweep does, and ends as the test asks."""
    from hyperloom.frontdoor import api, sweep
    from hyperloom.workflow import after, fixed

    calls: list[dict] = []
    held = {"exit_code": 0, "status": "succeeded"}

    def fake(session_dir, *, concs=(), environ=None, **_):
        calls.append({"session_dir": Path(session_dir), "concs": list(concs)})
        document = {
            "schema_version": "2.1", "status": held["status"], "concs": [64, *concs],
            "comparison": [{"conc": 64, "baseline_value": 1000.0, "optimized_value": 1250.0, "speedup": 1.25, "delta_pct": 25.0}],
            "summary": {"metric": "output_throughput", "successful_pairs": 1, "best_conc": 64, "best_speedup": 1.25},
        }  # fmt: skip
        report = Path(session_dir) / "reports" / "conc_sweep_summary.json"
        report.write_text(json.dumps(document))
        return sweep.Sweep(exit_code=held["exit_code"], status=held["status"], report=report, document=document)

    def one_step(session_dir, concs=()):
        raise optimize.Refused("this stand-in is the whole sweep")

    monkeypatch.setattr(sweep, "sweep", fake)
    monkeypatch.setattr(api, "sweep", fake)  # what a flow's job calls
    # The flow lists a sweep as steps of its own, each a job, and as one step where it cannot list them: the
    # stand-in is that one step.
    monkeypatch.setattr(api, "sweep_steps", one_step)
    monkeypatch.setattr(after, "SPAWN", fixed.inline)  # the step runs here, where this stand-in is
    return SimpleNamespace(calls=calls, held=held)


def test_a_finished_campaign_is_swept_when_it_is_asked_to_and_its_reports_say_so(
    tmp_path, served, environ, swept, capfd
):
    assert optimize.main(_argv(served)) == 0
    assert swept.calls == []  # not by default
    assert json.loads((_session(tmp_path) / "manifest.json").read_text())["conc_sweep"] == {"asked": False, "concs": []}
    shutil.rmtree(tmp_path / "workspace")
    shutil.rmtree(served / ".git")

    assert optimize.main(_argv(served, "--conc-sweep-concs", "16,128")) == 0  # the list asks for the sweep
    session_dir = _session(tmp_path)
    assert swept.calls == [{"session_dir": session_dir, "concs": [16, 128]}]
    out = capfd.readouterr().out
    assert "the campaign has finished: sweeping" in out and "the concurrency sweep ended: succeeded" in out
    final = json.loads((session_dir / "reports" / "final.json").read_text())
    assert final["conc_sweep_summary"] == {
        "report_path": "reports/conc_sweep_summary.json", "status": "succeeded",
        "summary": {"metric": "output_throughput", "successful_pairs": 1, "best_conc": 64, "best_speedup": 1.25},
    }  # fmt: skip
    assert "conc_sweep_curve_png" not in final  # no curve was drawn
    # The sweep's pair at the campaign's own concurrency is the gain measured again.
    assert final["cumulative_gain_validated"] == 25.0
    breakdown = json.loads((session_dir / "session_breakdown.json").read_text())
    assert breakdown["conc_sweep_summary"] == json.loads(
        (session_dir / "reports" / "conc_sweep_summary.json").read_text()
    )
    assert breakdown["outcome"]["validation"]["validated_total_gain_pct"] == 25.0
    report = (session_dir / "reports" / "final.md").read_text()
    assert "## Across concurrencies" in report and "| 64 | 1,000.0 | 1,250.0 | +25.0% |" in report
    assert "Measured again as a pair, the launch the campaign began with and then the one it kept: +25.0%." in report
    manifest = json.loads((session_dir / "manifest.json").read_text())
    assert manifest["conc_sweep"] == {"asked": True, "concs": [16, 128], "state": "ended"}


def test_a_campaign_that_did_not_finish_is_not_swept_and_a_sweep_takes_nothing_from_one_that_did(
    tmp_path, served, environ, swept, monkeypatch
):
    monkeypatch.setenv("STAND_IN_CODE", "1")
    monkeypatch.setenv("STAND_IN_OUTCOME", "none")
    assert optimize.main(_argv(served, "--enable-conc-sweep")) == 1 and swept.calls == []
    monkeypatch.setenv("STAND_IN_CODE", "0")
    monkeypatch.setenv("STAND_IN_OUTCOME", "finished")
    swept.held.update(exit_code=1, status="failed")
    assert optimize.main(["--resume-from", str(_session(tmp_path))]) == 0 and len(swept.calls) == 1  # the session asked
    assert (
        optimize.main(["--resume-from", str(_session(tmp_path)), "--no-enable-conc-sweep"]) == 0
        and len(swept.calls) == 1
    )
    assert (
        optimize.main(_argv(served, "--no-enable-conc-sweep", "--conc-sweep-concs", "4")) == 2
    )  # the two against each other


def test_a_sweep_that_is_handed_over_is_carried_on_by_the_next_job_without_the_engine(
    tmp_path, served, environ, swept, capfd
):
    swept.held.update(exit_code=75, status="partial")
    assert optimize.main(_argv(served, "--enable-conc-sweep")) == 75
    session_dir = _session(tmp_path)
    assert json.loads((session_dir / "manifest.json").read_text())["conc_sweep"]["state"] == "handed over"
    assert "the next job carries it on with: hyperloom optimize --resume-from" in capfd.readouterr().out

    swept.held.update(exit_code=0, status="succeeded")
    assert optimize.main(["--resume-from", str(session_dir)]) == 0
    assert (
        len(swept.calls) == 2 and not (session_dir / "engine" / "seen-2.json").exists()
    )  # the engine was not started again
    assert "the campaign finished in an earlier job: carrying its concurrency sweep on" in capfd.readouterr().out
    assert json.loads((session_dir / "manifest.json").read_text())["conc_sweep"]["state"] == "ended"


@pytest.mark.parametrize(("code", "said"), [(4, "another call drives it"), (7, "it was stopped before a step ended")])
def test_a_flow_that_did_not_end_and_was_not_handed_over_leaves_the_campaigns_own_exit_code(
    tmp_path, served, environ, swept, capfd, monkeypatch, code, said
):
    """Another call drives the same run, or a signal stopped it before a step: a next job would meet the same, so
    the command does not exit 75. The step is left for a later resume, which carries it on without the engine."""
    from hyperloom.workflow import after

    real = after.after
    monkeypatch.setattr(
        after, "after", lambda session_dir, listed, **_: after.Followed(exit_code=code, run_dir=tmp_path)
    )
    assert optimize.main(_argv(served, "--enable-conc-sweep")) == 0
    session_dir = _session(tmp_path)
    assert swept.calls == []
    assert json.loads((session_dir / "manifest.json").read_text())["conc_sweep"]["state"] == "not ended"
    out = capfd.readouterr().out
    assert f"what follows the campaign did not end here: {said}" in out and "handed over, not ended" not in out

    monkeypatch.setattr(after, "after", real)
    assert optimize.main(["--resume-from", str(session_dir)]) == 0
    assert len(swept.calls) == 1 and not (session_dir / "engine" / "seen-2.json").exists()
    assert json.loads((session_dir / "manifest.json").read_text())["conc_sweep"]["state"] == "ended"


def test_the_stand_in_engine_can_keep_a_launch(tmp_path, served, environ, monkeypatch):
    """For the tests of what reads a kept launch: a reading, a sweep, the reports."""
    monkeypatch.setenv("STAND_IN_KEPT", "--kept-flag 1")
    assert optimize.main(_argv(served)) == 0
    kept = json.loads((_session(tmp_path) / "engine" / "workspace_config.json").read_text())["workspace_config"]
    assert kept["server_flags"].endswith("--max-num-seqs 256 --kept-flag 1")


def _component(tmp_path) -> dict:
    return json.loads((_session(tmp_path) / "engine_config.json").read_text()).get("component") or {}


def test_a_tree_with_a_history_of_its_own_gives_the_engine_the_commit_the_campaign_begins_on(
    tmp_path, served, environ, capfd
):
    """A framework installed from a checkout: the engine would measure every patch, checkpoint and revert against
    the checkout's first commit, which is the framework's whole history."""
    tree.make_repository(served, dict(os.environ))
    (served / "later.py").write_text("x = 1\n")
    for step in (("add", "-A"), ("commit", "-q", "-m", "the framework's own later commit")):
        subprocess.run(["git", "-C", str(served), *step], check=True, env={**os.environ, **tree.IDENTITY})
    (served / "__init__.py").write_text("# the framework, as the image changed it\n")
    assert optimize.main(_argv(served)) == 0
    begins = tree.head(served)  # the commit of what was uncommitted, on top of the history
    assert begins != tree.first_commit(served) and _component(tmp_path)["root"] == begins
    assert json.loads((_session(tmp_path) / "manifest.json").read_text())["tree_commit"] == begins
    assert f"measured against the commit it begins on ({begins[:12]})" in capfd.readouterr().out


def test_a_tree_the_front_door_made_a_repository_needs_no_root(tmp_path, served, environ, capfd):
    assert optimize.main(_argv(served)) == 0
    assert "root" not in _component(tmp_path) and tree.head(served) == tree.first_commit(served)
    assert "has a history of its own" not in capfd.readouterr().out


def test_a_second_campaign_on_a_tree_a_first_one_committed_in_begins_where_it_stands(tmp_path, served, environ):
    assert optimize.main(_argv(served)) == 0
    (served / "kept.py").write_text("# what the first campaign kept\n")
    for step in (("add", "-A"), ("commit", "-q", "-m", "iter-1: kept")):
        subprocess.run(["git", "-C", str(served), *step], check=True, env={**os.environ, **tree.IDENTITY})
    shutil.rmtree(tmp_path / "workspace")
    assert optimize.main(_argv(served)) == 0
    assert _component(tmp_path)["root"] == tree.head(served) != tree.first_commit(served)


def test_a_resume_on_a_repository_that_does_not_hold_the_campaign_s_start_is_refused(tmp_path, served, environ, capfd):
    """Another container of an image whose framework is a checkout: a repository, and not the campaign's."""
    tree.make_repository(served, dict(os.environ))
    assert optimize.main(_argv(served)) == 0
    session_dir = _session(tmp_path)
    shutil.rmtree(served / ".git")
    subprocess.run(["git", "-C", str(served), "init", "-q"], check=True)
    for step in (("add", "-A"), ("commit", "-q", "-m", "another container's checkout")):
        subprocess.run(["git", "-C", str(served), *step], check=True, env={**os.environ, **tree.IDENTITY})
    assert optimize.main(["--resume-from", str(session_dir)]) == 2
    said = capfd.readouterr().err
    assert "the repository here does not hold it: this is another tree than the campaign's" in said
    assert not (session_dir / "engine" / "seen-2.json").exists()


def test_a_target_given_as_a_gain_goes_to_the_engine_as_a_share_of_its_own_baseline(tmp_path, served, environ, capfd):
    assert optimize.main(_argv(served, "--target-gain", "15")) == 0
    session_dir = _session(tmp_path)
    assert json.loads((session_dir / "engine_config.json").read_text())["target"] == {"gain_pct": 15.0}
    assert json.loads((session_dir / "manifest.json").read_text())["campaign"]["target_gain"] == 15.0
    breakdown = json.loads((session_dir / "session_breakdown.json").read_text())
    assert breakdown["metadata"]["task_config"]["objective"]["target_gain_pct"] == 15.0
    # A resume keeps the campaign's target: another one is another campaign.
    assert optimize.main(["--resume-from", str(session_dir), "--target-gain", "30"]) == 2
    assert "--target-gain differs from the session's (15.0)" in capfd.readouterr().err
    assert optimize.main(["--resume-from", str(session_dir), "--target-gain", "15"]) == 0


def test_a_campaign_that_measured_nothing_fails_the_command_and_the_reports_say_failed(
    tmp_path, served, environ, monkeypatch, capfd
):
    """An engine that ends in its own way with no baseline counted: every measurement failed (a bench that cannot
    start, an eval that is not found). It has nothing to deliver, and a launcher must not take exit 0 for a result."""
    monkeypatch.setenv("STAND_IN_NOTHING", "1")
    assert optimize.main(_argv(served, "--enable-conc-sweep")) == 1
    out = capfd.readouterr().out
    assert "the campaign measured nothing: its baseline was not counted: the campaign has no result to deliver" in out
    assert "the campaign has finished: sweeping" not in out  # nothing to sweep either
    session_dir = _session(tmp_path)
    final = json.loads((session_dir / "reports" / "final.json").read_text())
    assert final["status"] == "failed" and final["baseline_tput"] is None
    assert json.loads((session_dir / "session_breakdown.json").read_text())["close"]["status"] == "failed"
    report = (session_dir / "reports" / "final.md").read_text()
    assert "**It has no result to deliver: the campaign measured nothing: its baseline was not counted.**" in report


def test_a_session_with_no_engine_record_says_nothing_of_what_was_measured(tmp_path, served, environ):
    assert optimize.main(_argv(served)) == 0  # the stand-in leaves no session record: no proof of anything
    assert json.loads((_session(tmp_path) / "reports" / "final.json").read_text())["status"] == "completed"


# -- how many rounds of its plan a campaign works ----------------------------------------------------------------------

STOPPED_AT_ITS_ROUNDS = (
    "map-stop: map round 1 closed every direction (2 KEEPs over 9 iterations), "
    "and the campaign runs 1 map round (`map_max_rounds`)\n"
)


def _rounds(session_dir) -> tuple[object, object]:
    """The engine's policy for the campaign's rounds, and what the manifest keeps of it."""
    config = json.loads((session_dir / "engine_config.json").read_text())
    return (config.get("policy") or {}).get("map_max_rounds"), json.loads((session_dir / "manifest.json").read_text())[
        "rounds"
    ]


def test_a_campaign_works_one_round_of_its_plan_unless_the_command_line_says_otherwise(tmp_path, served, environ):
    assert optimize.main(_argv(served)) == 0
    assert _rounds(_session(tmp_path)) == (1, {"max": 1})
    shutil.rmtree(tmp_path / "workspace")
    shutil.rmtree(served / ".git")

    assert optimize.main(_argv(served, "--max-rounds", "0")) == 0  # no limit: round after round
    assert _rounds(_session(tmp_path)) == (0, {"max": 0})
    with pytest.raises(SystemExit):
        flags.parse(_argv(served, "--max-rounds", "-1"))


def test_a_campaign_that_ended_at_its_rounds_goes_on_only_when_a_resume_allows_another(
    tmp_path, served, environ, capfd
):
    assert optimize.main(_argv(served)) == 0
    session_dir = _session(tmp_path)
    stop = session_dir / "engine" / "STOP"
    stop.write_text(STOPPED_AT_ITS_ROUNDS)  # as the engine leaves it when the rounds are worked through

    assert optimize.main(["--resume-from", str(session_dir)]) == 0  # the same number: the stop stands
    assert stop.exists() and _rounds(session_dir) == (1, {"max": 1})
    assert "worked its rounds through and ended there (--max-rounds 1)" in capfd.readouterr().out

    assert optimize.main(["--resume-from", str(session_dir), "--max-rounds", "3"]) == 0
    assert not stop.exists() and _rounds(session_dir) == (3, {"max": 3})
    assert "it plans again and goes on (--max-rounds 3)" in capfd.readouterr().out

    assert optimize.main(["--resume-from", str(session_dir)]) == 0  # a later resume keeps the session's number
    assert _rounds(session_dir) == (3, {"max": 3})


def test_a_stop_that_is_not_the_rounds_is_never_taken_away(tmp_path, served, environ):
    assert optimize.main(_argv(served)) == 0
    session_dir = _session(tmp_path)
    stop = session_dir / "engine" / "STOP"
    stop.write_text("map-stop: map rounds 1 and 2 both ended without a KEEP\n")
    assert optimize.main(["--resume-from", str(session_dir), "--max-rounds", "0"]) == 0
    assert stop.exists() and _rounds(session_dir) == (0, {"max": 0})


# -- a campaign that keeps to settings ---------------------------------------------------------------------------------


def test_no_source_changes_keeps_the_campaign_to_settings_and_runs_no_kernel_work(tmp_path, served, environ, capfd):
    assert optimize.main(_argv(served, "--no-source-changes")) == 0
    session_dir = _session(tmp_path)
    config = json.loads((session_dir / "engine_config.json").read_text())
    assert config["space"] == {"levels": ["config"]}  # the engine holds the campaign to its flags and environment
    assert config["policy"] == {"kernel_lane": "off", "map_max_rounds": 1}
    assert json.loads((session_dir / "manifest.json").read_text())["campaign"]["no_source_changes"] is True

    # The flag says which campaign the session is: given again it is the same one, and a session without it is not.
    assert optimize.main(["--resume-from", str(session_dir), "--no-source-changes"]) == 0
    shutil.rmtree(tmp_path / "workspace")
    shutil.rmtree(served / ".git")
    assert optimize.main(_argv(served)) == 0
    assert "space" not in json.loads((_session(tmp_path) / "engine_config.json").read_text())
    capfd.readouterr()
    assert optimize.main(["--resume-from", str(_session(tmp_path)), "--no-source-changes"]) == 2
    assert "--no-source-changes differs from the session's" in capfd.readouterr().err


def test_leaving_kernels_alone_keeps_the_campaigns_number_of_rounds(tmp_path, served, environ):
    assert optimize.main(_argv(served, "--no-kernel", "--max-rounds", "2")) == 0
    config = json.loads((_session(tmp_path) / "engine_config.json").read_text())
    assert config["policy"] == {"kernel_lane": "off", "map_max_rounds": 2} and "space" not in config


def test_no_source_changes_is_refused_with_an_engine_that_does_not_hold_a_campaign_to_its_settings(
    tmp_path, served, environ, stand_in, capfd
):
    (stand_in / "arbor" / "directions.py").unlink()  # an engine from before it held a campaign to them
    assert optimize.main(_argv(served, "--no-source-changes")) == 2
    assert "--no-source-changes needs an engine that holds a campaign to its settings" in capfd.readouterr().err
    assert not (tmp_path / "workspace").exists() or not list((tmp_path / "workspace").rglob("manifest.json"))
    assert optimize.main(_argv(served)) == 0  # a campaign that does not ask runs on it as before
