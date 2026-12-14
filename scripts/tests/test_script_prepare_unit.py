# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""`hyperloom script prepare` without a model: the parts that need no torch.

The end-to-end tests in ``test_script_workload.py`` skip without torch, which only
the ``script-harness`` CI job installs. Everything here is argument handling, config
layout and refusals, so it runs in the main matrix too.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from script_workload import script_workload as sw


def _args(tmp_path: Path, **overrides):
    source = tmp_path / "src"
    source.mkdir(exist_ok=True)
    script = overrides.pop("script", None) or source / "model_run.py"
    if not script.exists():
        script.write_text("print('hello')\n")
    argv = [
        "prepare",
        "--workspace",
        str(tmp_path / "ws"),
        "--script",
        str(script),
        "--cwd",
        str(source),
        "--python",
        sys.executable,
        "--error-limit",
        "0.01",
    ]
    for flag, value in overrides.items():
        argv += [f"--{flag.replace('_', '-')}", str(value)]
    args = sw._parser().parse_args(argv[1:])
    args.module = args.module or f"{args.script.stem}_opt"
    args.python = sw._interpreter(args.python)
    return args


# --- tolerance ------------------------------------------------------------------------


def test_a_fixed_limit_and_a_calibrated_one_are_different_shapes(tmp_path):
    fixed = sw._tolerance(_args(tmp_path))
    assert fixed == {"limit": 0.01}

    calibrated = _args(tmp_path)
    calibrated.error_limit = None
    calibrated.calibrate_autocast = "bfloat16"
    assert sw._tolerance(calibrated) == {"autocast": "bfloat16", "headroom": 1.15, "floor": 1e-4}


def test_the_summary_names_the_units_of_the_limits(tmp_path):
    report = {"calls": 2, "rel_l2_limits": [0.01, 0.01]}
    assert sw._recorded_summary(report, _args(tmp_path)) == "Recorded 2 calls; error limits [0.01, 0.01] (relative L2)"

    scored = _args(tmp_path, scorer=tmp_path / "scorer.py")
    assert sw._recorded_summary(report, scored).endswith("(in the units of scorer.py)")

    calibrated = _args(tmp_path)
    calibrated.error_limit, calibrated.calibrate_autocast = None, "float16"
    assert sw._recorded_summary(report, calibrated).endswith("(relative L2, calibrated from float16 autocast)")


def test_rel_l2_is_the_old_spelling_of_error_limit():
    """Kept so a command line written against the original flag still runs."""
    base = ["--workspace", "w", "--script", "s.py"]
    assert sw._parser().parse_args([*base, "--rel-l2", "0.5"]).error_limit == 0.5
    assert sw._parser().parse_args([*base, "--error-limit", "0.5"]).error_limit == 0.5


def test_a_limit_and_a_calibration_cannot_both_be_given():
    with pytest.raises(SystemExit):
        sw._parser().parse_args(
            ["--workspace", "w", "--script", "s.py", "--error-limit", "0.1", "--calibrate-autocast", "bfloat16"]
        )


# --- the frozen benchmark directory ---------------------------------------------------


def test_prepare_freezes_the_scorer_and_records_its_digest(tmp_path):
    scorer = tmp_path / "my_scorer.py"
    scorer.write_text("def score(candidate, reference):\n    return 0.0\n")
    benchmark = tmp_path / "bench"
    benchmark.mkdir()

    digest = sw._copy_scorer(benchmark, scorer)

    assert digest == hashlib.sha256(scorer.read_bytes()).hexdigest()
    assert (benchmark / "scorer.py").read_bytes() == scorer.read_bytes()


def test_no_scorer_records_no_digest(tmp_path):
    benchmark = tmp_path / "bench"
    benchmark.mkdir()

    assert sw._copy_scorer(benchmark, None) is None
    assert not (benchmark / "scorer.py").exists()


def test_the_benchmark_directory_carries_the_scope_config_and_entrypoint(tmp_path):
    args = _args(tmp_path)
    benchmark, module_file = tmp_path / "bench", tmp_path / "ws" / "optimization" / "model_run_opt.py"

    sw._write_benchmark(benchmark, module_file, args)

    config = json.loads((benchmark / "script_workload.json").read_text())
    assert config["script"] == str(args.script.resolve())
    assert config["script_sha256"] == hashlib.sha256(args.script.read_bytes()).hexdigest()
    assert config["tolerance"] == {"limit": 0.01}
    assert config["scorer_sha256"] is None
    assert config["file"] == str(module_file)

    entrypoint = benchmark / "benchmark.sh"
    assert entrypoint.stat().st_mode & 0o111, "the entrypoint must be executable"
    assert "harness.py" in entrypoint.read_text()
    # A test's sandbox lacks the launch shell's TMPDIR, which ROCm then fails on.
    assert "export TMPDIR=/tmp" in entrypoint.read_text()
    # The name carries no architecture, so the launcher resolves it through the single-.sh
    # fallback -- which returns nothing at all once a second one is there.
    assert list(benchmark.glob("*.sh")) == [entrypoint]


# --- a calibrated limit that fell to the floor ---------------------------------------


def test_a_calibrated_limit_at_the_floor_is_refused(tmp_path):
    """Calibrating against a dtype the model already runs under measures no error, so the limit
    is the floor alone. The identity module passes that, and every real candidate would not."""
    args = _args(tmp_path)
    args.error_limit, args.calibrate_autocast = None, "bfloat16"

    with pytest.raises(SystemExit, match=r"measured no error.*--error-limit, or --scorer"):
        sw._refuse_collapsed_calibration([3e-3, args.floor], args)


def test_prepare_discards_a_workspace_whose_calibrated_limit_fell_to_the_floor(tmp_path, monkeypatch):
    args = _args(tmp_path)
    args.error_limit, args.calibrate_autocast = None, "bfloat16"
    monkeypatch.setattr(sw, "_record", lambda benchmark, args: {"calls": 1, "rel_l2_limits": [args.floor]})
    monkeypatch.setattr(sw, "_self_check", lambda benchmark, args: [0.0])

    with pytest.raises(SystemExit, match="measured no error"):
        sw.prepare(args)

    assert not (args.workspace / "benchmark").exists()


def test_a_calibrated_limit_above_the_floor_and_a_fixed_limit_are_accepted(tmp_path):
    calibrated = _args(tmp_path)
    calibrated.error_limit, calibrated.calibrate_autocast = None, "bfloat16"
    sw._refuse_collapsed_calibration([3e-3, 2e-3], calibrated)

    fixed = _args(tmp_path)
    sw._refuse_collapsed_calibration([fixed.floor], fixed)


# --- refusals before anything is written ----------------------------------------------


def test_preparing_an_existing_workspace_is_refused(tmp_path):
    args = _args(tmp_path)
    (args.workspace / "benchmark").mkdir(parents=True)

    with pytest.raises(SystemExit, match="already prepared"):
        sw.prepare(args)


@pytest.mark.parametrize("bad", ["not an identifier", "1nvalid", "model-run"])
def test_a_module_name_that_is_not_an_identifier_is_refused(tmp_path, bad):
    with pytest.raises(SystemExit, match="must be Python identifiers"):
        sw.main(
            [
                "prepare",
                "--workspace",
                str(tmp_path / "ws"),
                "--script",
                str(tmp_path / "s.py"),
                "--error-limit",
                "0.1",
                "--module",
                bad,
            ]
        )


def test_an_empty_module_name_falls_back_to_the_script_s_own(tmp_path):
    """``--module ''`` is not a refusal: the name is derived from the script instead."""
    script = tmp_path / "model_run.py"
    script.write_text("x = 1\n")
    args = sw._parser().parse_args(
        ["--workspace", str(tmp_path / "ws"), "--script", str(script), "--error-limit", "0.1", "--module", ""]
    )
    assert (args.module or f"{args.script.stem}_opt") == "model_run_opt"


def test_fewer_timed_passes_than_held_out_inputs_is_refused(tmp_path):
    script = tmp_path / "s.py"
    script.write_text("x = 1\n")
    with pytest.raises(SystemExit, match="--timed-passes must be at least --held-out"):
        sw.main(
            [
                "prepare",
                "--workspace",
                str(tmp_path / "ws"),
                "--script",
                str(script),
                "--error-limit",
                "0.1",
                "--held-out",
                "8",
                "--timed-passes",
                "2",
            ]
        )


def test_a_held_out_of_zero_is_refused(tmp_path):
    script = tmp_path / "s.py"
    script.write_text("x = 1\n")
    with pytest.raises(SystemExit, match="--held-out must be at least 1"):
        sw.main(
            [
                "prepare",
                "--workspace",
                str(tmp_path / "ws"),
                "--script",
                str(script),
                "--error-limit",
                "0.1",
                "--held-out",
                "0",
            ]
        )


def test_a_command_that_is_neither_prepare_nor_check_prints_usage(capsys):
    assert sw.main(["measure"]) == 2
    assert "usage: script_workload.py {prepare,check,result}" in capsys.readouterr().err


# --- partial-workspace cleanup --------------------------------------------------------


def test_a_failed_prepare_keeps_the_recording_log_and_removes_the_rest(tmp_path, capsys):
    workspace = tmp_path / "ws"
    benchmark = workspace / "benchmark"
    benchmark.mkdir(parents=True)
    (workspace / "optimization").mkdir()
    (benchmark / "record_stderr.log").write_text("ImportError: no module named lerobot\n")

    sw._discard_partial_workspace(workspace)

    assert not benchmark.exists() and not (workspace / "optimization").exists()
    kept = workspace / "record_stderr.log"
    assert "lerobot" in kept.read_text(), "the script's own error is what the operator needs"
    assert "record_stderr.log" in capsys.readouterr().err


# --- hyperloom script check -----------------------------------------------------------


def _prepared(tmp_path: Path) -> Path:
    """A workspace shaped like one prepare produced, without running the model."""
    workspace = tmp_path / "ws"
    workspace.mkdir()
    args = _args(tmp_path)
    module_file = workspace / "optimization" / "model_run_opt.py"
    sw._init_module(module_file.parent, module_file, args)
    sw._write_benchmark(workspace / "benchmark", module_file, args)
    return workspace


def test_check_passes_a_freshly_prepared_workspace(tmp_path, capsys):
    assert sw.check(_prepared(tmp_path)) == 0
    assert "ready to launch" in capsys.readouterr().out


def test_check_refuses_a_directory_that_was_never_prepared(tmp_path, capsys):
    (tmp_path / "ws").mkdir()

    assert sw.check(tmp_path / "ws") == 1
    assert "not a prepared workspace" in capsys.readouterr().err


def test_check_names_a_moved_script_and_its_recorded_key(tmp_path, capsys):
    """The failure a moved workspace otherwise shows as a bare 'No such file or directory'."""
    workspace = _prepared(tmp_path)
    (tmp_path / "src" / "model_run.py").unlink()

    assert sw.check(workspace) == 1
    err = capsys.readouterr().err
    assert "the model script is missing" in err and "model_run.py" in err


def test_check_reports_every_problem_in_one_run(tmp_path, capsys):
    """One run has to name them all: fixing one at a time costs a round trip each."""
    workspace = _prepared(tmp_path)
    (tmp_path / "src" / "model_run.py").unlink()
    (workspace / "benchmark" / "benchmark.sh").unlink()

    assert sw.check(workspace) == 1
    err = capsys.readouterr().err
    assert "the model script is missing" in err
    assert "no .sh entrypoint" in err
    assert "2 problem(s)" in err


def test_check_catches_a_script_edited_after_prepare_recorded_it(tmp_path, capsys):
    workspace = _prepared(tmp_path)
    (tmp_path / "src" / "model_run.py").write_text("print('edited')\n")

    assert sw.check(workspace) == 1
    assert "changed since prepare recorded it" in capsys.readouterr().err


def test_check_refuses_a_second_nameless_entrypoint(tmp_path, capsys):
    """Two .sh files with no board in either name resolve to nothing at launch."""
    workspace = _prepared(tmp_path)
    (workspace / "benchmark" / "other.sh").write_text("#!/bin/sh\n")

    assert sw.check(workspace) == 1
    assert "none names a board" in capsys.readouterr().err


def test_check_accepts_a_board_named_entrypoint_beside_the_prepared_one(tmp_path):
    """custom_<gpu-type>.sh is the name the launcher prefers, so it still resolves."""
    workspace = _prepared(tmp_path)
    (workspace / "benchmark" / "custom_mi355x.sh").write_text("#!/bin/sh\n")

    assert sw.check(workspace) == 0


def test_check_refuses_a_module_outside_the_workspace(tmp_path, capsys):
    workspace = _prepared(tmp_path)
    stray = tmp_path / "elsewhere" / "model_run_opt.py"
    stray.parent.mkdir()
    stray.write_text("def apply(model):\n    return model\n")
    config_path = workspace / "benchmark" / "script_workload.json"
    config = json.loads(config_path.read_text())
    config["file"] = str(stray)
    config_path.write_text(json.dumps(config))

    assert sw.check(workspace) == 1
    assert "outside this workspace" in capsys.readouterr().err


def test_check_is_reachable_as_a_subcommand(tmp_path):
    assert sw.main(["check", "--workspace", str(_prepared(tmp_path))]) == 0


def test_check_names_a_checkout_a_session_would_refuse(tmp_path, capsys):
    workspace = _prepared(tmp_path)
    checkout = workspace / "optimization"
    subprocess.run(["git", "-C", str(checkout), "remote", "remove", "origin"], check=True)
    (checkout / "model_run_opt.py").write_text("def apply(model):\n    return model.half()\n")

    assert sw.check(workspace) == 1
    err = capsys.readouterr().err
    assert "has no git remote" in err and "uncommitted changes" in err


def test_a_host_without_bubblewrap_is_warned_that_specialists_run_unconfined(capsys, monkeypatch):
    monkeypatch.setattr(sw.shutil, "which", lambda name: None)

    sw._warn_without_bubblewrap()

    assert "unconfined" in capsys.readouterr().err


# --- what a session is given ----------------------------------------------------------


def _git(root: Path, *arguments: str) -> str:
    return subprocess.run(["git", "-C", str(root), *arguments], check=True, capture_output=True, text=True).stdout


def test_the_checkout_holds_the_module_alone_and_names_itself_as_its_remote(tmp_path):
    """A session can change what its checkout tracks, so the module is all it tracks."""
    args = _args(tmp_path)
    root = tmp_path / "ws" / "optimization"
    root.parent.mkdir()

    sw._init_module(root, root / "model_run_opt.py", args)

    assert _git(root, "ls-files").split() == ["model_run_opt.py"]
    assert _git(root, "status", "--porcelain").strip() == ""
    assert _git(root, "remote", "get-url", "origin").strip() == root.as_uri()


def test_the_specialists_copy_of_the_script_is_a_checkout_of_its_own(tmp_path):
    """--reference takes a git checkout, and the benchmark directory is not shown to specialists."""
    args = _args(tmp_path)
    copy = tmp_path / "ws" / "script"
    copy.parent.mkdir()

    sw._copy_script(copy, args)

    assert _git(copy, "ls-files").split() == ["model_run.py"]
    assert (copy / "model_run.py").read_text() == args.script.read_text()


def test_the_launch_script_names_the_three_directories_and_what_the_script_reads(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()

    launch = sw._write_launch(workspace, sys.executable, (tmp_path / "user", tmp_path / "venv"))

    text = launch.read_text()
    assert f"--framework-path {workspace / 'optimization'}" in text
    assert f"--benchmark-scripts-dir {workspace / 'benchmark'}" in text
    assert f"--reference script={workspace / 'script'}" in text
    assert f"--extra-env SCRIPT_WORKLOAD_READS={tmp_path / 'user'}:{tmp_path / 'venv'}" in text
    assert f"export PATH={Path(sys.executable).parent}:" in text, "a test is shown the interpreter first on PATH"
    assert text.rstrip().endswith('"$@"'), "the operator's own options of run follow"
    assert launch.stat().st_mode & 0o111
    assert subprocess.run(["bash", "-n", str(launch)], check=False).returncode == 0


# --- the module a session chose -------------------------------------------------------

_PATCH = """diff --git a/model_run_opt.py b/model_run_opt.py
--- a/model_run_opt.py
+++ b/model_run_opt.py
@@ -4,2 +4,2 @@
 def apply(model):
-    return model
+    return model.half()
"""


def _session(tmp_path: Path, patch: str = _PATCH, chosen: bool = True) -> Path:
    """A session directory holding what `result` reads: the report, the recipe's commit and the patch."""
    session = tmp_path / "session"
    (session / "MB-blobs").mkdir(parents=True)
    (session / "MB-reports").mkdir()
    digest = hashlib.sha256(patch.encode()).hexdigest()
    (session / "MB-blobs" / digest).write_text(patch)
    work = tmp_path / "recipes"
    work.mkdir()
    recipe = {
        "components": [{"component": "custom", "patches": [{"path": f"patch/custom/{digest}.patch", "sha256": digest}]}]
    }
    (work / "recipe.json").write_text(json.dumps(recipe))
    sw._commit_only_file(work, "recipe.json", "recipe")
    subprocess.run(["git", "clone", "-q", "--bare", str(work), str(session / "MB-repo")], check=True)
    final = {"chosen": {"commit": _git(work, "rev-parse", "HEAD").strip()}} if chosen else None
    (session / "MB-reports" / "MB-report.json").write_text(json.dumps({"final": final}))
    return session


def test_result_writes_the_module_with_the_chosen_recipe_s_patches_applied(tmp_path, capsys):
    workspace = _prepared(tmp_path)

    assert sw.main(["result", "--workspace", str(workspace), "--session", str(_session(tmp_path))]) == 0

    assert "return model.half()" in (workspace / "result" / "model_run_opt.py").read_text()
    # The prepared checkout is what the next session starts from, so it is left as it was.
    assert "return model\n" in (workspace / "optimization" / "model_run_opt.py").read_text()
    assert "1 change(s) applied" in capsys.readouterr().out


def test_result_refuses_a_session_that_chose_nothing(tmp_path):
    workspace = _prepared(tmp_path)

    with pytest.raises(SystemExit, match="chose no commit"):
        sw.result(workspace, _session(tmp_path, chosen=False), None)


def test_result_refuses_a_patch_that_is_not_the_one_the_recipe_names(tmp_path):
    workspace, session = _prepared(tmp_path), _session(tmp_path)
    blob = next((session / "MB-blobs").iterdir())
    blob.write_text(_PATCH.replace("half", "double"))

    with pytest.raises(SystemExit, match="is not the patch"):
        sw.result(workspace, session, None)
