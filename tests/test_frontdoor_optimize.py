# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``hyperloom optimize`` from the command line to the engine's exit, on a stand-in engine.

The stand-in is a directory with a package named as the engine's, whose ``launch`` records what it was given, writes
what the test asks of its end, and exits with the code the test asks. It stands where the engine's checkout does
(``HYPERLOOM_ENGINE_ROOT``), so the front door runs it exactly as it runs the engine.
"""

from __future__ import annotations

import json
import os
import shlex
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from hyperloom.frontdoor import bench, config, engine, flags, launch, optimize, session, tree
from hyperloom.frontdoor.card import Card

ROOT = Path(__file__).resolve().parent.parent
CARD = Card(label="testcard", gfx="gfx950", memory_mib=1000, count=8)

STAND_IN = '''
import json, os, sys
from pathlib import Path

argv = sys.argv[1:]
assert argv[0] == "launch" and argv[1] == "--config", argv
config = json.loads(Path(argv[2]).read_text())
session = Path(config["session_root"])
session.mkdir(parents=True, exist_ok=True)
seen = {"argv": argv, "config": config, "ARBOR_ROOT": os.environ.get("ARBOR_ROOT"),
        "git": {k: v for k, v in os.environ.items() if k.startswith("GIT_")},
        "starts": len(list(session.glob("seen-*.json"))) + 1}
(session / f"seen-{seen['starts']}.json").write_text(json.dumps(seen))
print("stand-in engine: started", flush=True)
outcome = os.environ.get("STAND_IN_OUTCOME", "finished")
if outcome != "none":
    (session / "exit.json").write_text(json.dumps({"schema": "arbor.exit/1", "outcome": outcome, "reason": "test"}))
print("stand-in engine: ended", file=sys.stderr, flush=True)
sys.exit(int(os.environ.get("STAND_IN_CODE", "0")))
'''


@pytest.fixture
def stand_in(tmp_path):
    root = tmp_path / "engine"
    (root / "arbor").mkdir(parents=True)
    (root / "arbor" / "__init__.py").write_text("")
    (root / "arbor" / "__main__.py").write_text(STAND_IN)
    return root


@pytest.fixture
def served(tmp_path):
    """A framework's tree that is no git repository, as an installed package is."""
    served = tmp_path / "site-packages" / "vllm"
    (served / "__pycache__").mkdir(parents=True)
    (served / "__init__.py").write_text("# the framework\n")
    (served / "__pycache__" / "x.pyc").write_text("compiled")
    (served / "native.so").write_text("built")
    return served


@pytest.fixture
def environ(tmp_path, stand_in, suite, monkeypatch):
    """The environment of a run: the stand-in as the engine, a stand-in for the suite's resolve, a workspace, and a
    git with no identity of its own."""
    home = tmp_path / "home"
    home.mkdir()
    values = {
        engine.ENV_ROOT: str(stand_in),
        session.ENV_WORKSPACE: str(tmp_path / "workspace"),
        # Nothing is staged in a test's workspace: the engine's own bench, unless a test stages a tool cache.
        bench.ENV_BENCH: bench.ENGINE,
        "HOME": str(home),
        "GIT_CONFIG_GLOBAL": str(home / "gitconfig"),
        "GIT_CONFIG_NOSYSTEM": "1",
    }
    for name in ("STAND_IN_CODE", "STAND_IN_OUTCOME", "HYPERLOOM_TOOL_CACHE", "MODEL_PATH", "FRAMEWORK", "GPU_TYPE", "PORT",
                 "INFERENCE_OPTIMIZER_AGENT_BACKEND", "GIT_AUTHOR_NAME", "GIT_AUTHOR_EMAIL", "GIT_COMMITTER_NAME",
                 "GIT_COMMITTER_EMAIL", "PYTHONPATH"):  # fmt: skip
        monkeypatch.delenv(name, raising=False)
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    return values


def _argv(served, *more):
    return ["--model", "/models/my-model", "--framework", "vllm", "--framework-path", str(served),
            "--server-args", "--max-num-seqs 256", *more]  # fmt: skip


def _session(tmp_path) -> Path:
    (found,) = (tmp_path / "workspace" / "my-model").iterdir()
    return found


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
    assert breakdown["outcome"]["status"] == "completed" and breakdown["outcome"]["baseline"]["output_throughput"] is None
    assert breakdown["metadata"]["session"]["user_data_path"] == environ[session.ENV_WORKSPACE]
    assert (session_dir / "current_setting.sh").read_text().endswith("vllm serve $MODEL --base-flag 1 --max-num-seqs 256\n")


def test_the_launch_line_is_1x_s_and_the_file_has_the_same_keys(tmp_path, served, environ, capfd):
    info = tmp_path / "out" / "launch.json"
    assert optimize.main(_argv(served, "--launch-info-file", str(info))) == 0
    session_dir = _session(tmp_path)
    (line,) = [text for text in capfd.readouterr().out.splitlines() if text.startswith("HYPERLOOM_LAUNCH ")]
    pairs = dict(word.split("=", 1) for word in shlex.split(line)[1:])
    assert list(pairs) == ["event", "pid", "session_dir", "session_id", "run_log", "manifest", "gpu_type", "framework", "model"]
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
        ("75", "handed_over", 1),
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


def test_a_tree_that_is_a_repository_is_left_as_it_is_and_git_s_own_identity_stands(tmp_path, served, environ, capfd):
    subprocess.run(["git", "-C", str(served), "init", "-q"], check=True)
    for key, value in (("user.name", "A Person"), ("user.email", "person@example.com")):
        subprocess.run(["git", "-C", str(served), "config", key, value], check=True)
    assert optimize.main(_argv(served)) == 0
    assert subprocess.run(["git", "-C", str(served), "rev-parse", "HEAD"], capture_output=True, check=False).returncode != 0
    seen = json.loads((_session(tmp_path) / "engine" / "seen-1.json").read_text())
    assert not any(name.startswith(("GIT_AUTHOR", "GIT_COMMITTER")) for name in seen["git"])
    assert "was not a git repository" not in capfd.readouterr().out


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
    assert "no base launch could be resolved for this run:" in captured.err and "no source serves the query" in captured.err
    assert not (tmp_path / "workspace").exists() and not (served / ".git").exists()


def test_the_card_gives_the_label_when_the_command_line_gives_none(tmp_path, served, environ, suite, capfd):
    assert optimize.main(_argv(served)) == 0
    session_dir = _session(tmp_path)
    assert json.loads((session_dir / "manifest.json").read_text())["gpu_type"] == "testcard"
    assert suite.queries[-1]["board"] == "testcard" and suite.queries[-1]["gfx"] == "gfx950"
    kept = json.loads((session_dir / "base_launch.json").read_text())
    assert kept["schema"] == launch.SCHEMA and kept["source"] == {"kind": "default_table"}
    assert json.loads((session_dir / "manifest.json").read_text())["launch"]["kind"] == "default_table"


def test_the_bench_of_record_is_the_suite_s_and_the_engine_is_given_its_command(tmp_path, served, environ, monkeypatch, capfd):
    cache = tmp_path / "workspace" / "runtime" / "tool-cache"
    cache.mkdir(parents=True)
    (cache / "staging_manifest.json").write_text("{}")
    monkeypatch.delenv(bench.ENV_BENCH)
    assert optimize.main(_argv(served, "--tp", "2", "--conc", "8", "--session-dir", str(tmp_path / "workspace" / "one"))) == 0
    session_dir = tmp_path / "workspace" / "one"

    round_config = json.loads((session_dir / "suite_round.yaml").read_text())
    assert round_config["lifecycle"] == {"mode": "external", "pid_dir": None}
    assert round_config["server"]["base"] == {"path": str(session_dir / "base_launch.json"), "digest": "sha256:" + "0" * 64}
    assert round_config["server"]["gpus"] == [0, 1] and round_config["fixed"]["num_prompts"] == 40
    assert round_config["paths"]["tool_cache"] == str(cache)

    seen = json.loads((session_dir / "engine" / "seen-1.json").read_text())["config"]
    assert seen["component"]["bench_command"].endswith(f"--config {session_dir / 'suite_round.yaml'} --port {{port}} --out {{out}}")
    assert seen["component"]["bench_read"]["file"] == "bench.json" and seen["num_prompts"] == 40
    manifest = json.loads((session_dir / "manifest.json").read_text())
    assert manifest["bench"]["by"] == "inference_suite" and manifest["bench"]["tool_cache"] == str(cache)
    assert "the engine's own bench" not in capfd.readouterr().out


def test_with_nothing_staged_the_run_is_refused_and_makes_nothing(tmp_path, served, environ, monkeypatch, capfd):
    monkeypatch.delenv(bench.ENV_BENCH)
    assert optimize.main(_argv(served)) == 2
    err = capfd.readouterr().err
    assert "none are staged" in err and "python -m inference_suite stage --tool-cache" in err and "HYPERLOOM_BENCH=engine" in err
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
    record.write_text(json.dumps({"schema": launch.SCHEMA, "framework": "vllm", "args": ["--max-num-seqs", "64", "--port", "1"]}))
    argv = ["--model", "/models/my-model", "--framework", "vllm", "--framework-path", str(served), "--reference-script", str(record)]
    assert optimize.main(argv) == 0
    session_dir = _session(tmp_path)
    assert json.loads((session_dir / "base_launch.json").read_text()) == json.loads(record.read_text())
    assert json.loads((session_dir / "engine_config.json").read_text())["server_flags"] == "--max-num-seqs 64"
    assert json.loads((session_dir / "manifest.json").read_text())["launch"] == {"from": "base_launch.json", "kind": "frozen", "tp": 1}


def test_a_resume_starts_the_engine_again_on_the_same_session(tmp_path, served, environ, monkeypatch, capfd):
    monkeypatch.setenv("STAND_IN_CODE", "1")
    monkeypatch.setenv("STAND_IN_OUTCOME", "none")
    assert optimize.main(_argv(served, "--conc", "8", "--extra-env", "HF_TOKEN=abc")) == 1
    session_dir = _session(tmp_path)
    before = (session_dir / "engine_config.json").read_text()
    assert "abc" not in (session_dir / "manifest.json").read_text()

    monkeypatch.setenv("STAND_IN_CODE", "0")
    monkeypatch.setenv("STAND_IN_OUTCOME", "finished")
    assert optimize.main(["--resume-from", str(session_dir), "--conc", "16"]) == 2
    assert "--conc differs from the session's (8)" in capfd.readouterr().err
    assert optimize.main(["--resume-from", str(session_dir), "--conc", "8", "--extra-env", "HF_TOKEN=abc"]) == 0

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
        "server_flags": "--base-flag 1 --tp 4 --x 1",
        "server_env": {"BASE": "1", "A": "1", "ISL": "512", "OSL": "128", "NUM_GPUS": "4"},
        "concurrency": 32,
        "num_prompts": 320,
        "isl": 512,
        "osl": 128,
        "bench_script": str(tmp_path / "e" / "packs" / "serving" / "validator" / "bench.sh"),
        "correctness_script": str(tmp_path / "e" / "packs" / "serving" / "validator" / "correctness.sh"),
        "time_budget_minutes": 90,
        "review_gate": False,
        "port": 8123,
        "target": 500.0,
        "agent_model": "the-model",
        "policy": {"kernel_lane": "off"},
    }
    plain = flags.campaign(flags.parse(["-m", "/m", "--gpu-type", "testcard"], {}), {})
    built = config.build(plain, launch.resolve(plain, {}, card=CARD), session_dir=tmp_path, engine_root=tmp_path, workspace=tmp_path, environ={})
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


@pytest.mark.skipif(_the_engine() is None, reason="no engine checkout here (HYPERLOOM_TEST_ENGINE_ROOT, or the submodule)")
@pytest.mark.parametrize("framework", ["vllm", "sglang"])
def test_the_engine_s_own_check_accepts_the_config(tmp_path, served, environ, monkeypatch, framework):  # noqa: PLR0913
    """The config the front door writes is one the engine's ``launch --check`` takes, which needs no GPU."""
    real = _the_engine()
    assert real is not None
    pytest.importorskip("yaml", reason="the engine needs pyyaml")
    monkeypatch.setenv(engine.ENV_ROOT, str(real))
    model = tmp_path / "models" / "my-model"
    model.mkdir(parents=True)
    campaign = flags.campaign(
        flags.parse(["-m", str(model), "--gpu-type", "testcard", "--framework", framework, "--framework-path", str(served)], {}), {}
    )
    base = launch.resolve(campaign, {}, card=CARD)
    tree.make_repository(served, dict(os.environ))
    session_dir = tmp_path / "workspace" / "s"
    session.create(session_dir, base)
    path = config.write(
        config.build(
            campaign, base, session_dir=session_dir, engine_root=real, workspace=served, environ={},
            bench=bench.component(session_dir / "suite_round.yaml"),  # the engine takes the front door's bench command
        ),  # fmt: skip
        session_dir,
    )
    done = subprocess.run(
        engine.command(path, check=True), env=engine.environment(real, dict(os.environ)), capture_output=True, text=True, check=False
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
