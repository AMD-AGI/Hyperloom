# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Prepare a ``--framework custom`` workspace that optimizes an existing model script unchanged.

The script imports ``<module>.<function>`` and passes its model through it once. The
workspace holds three directories a session is given: a checkout whose only file is that
module, so it is all a session can change; a benchmark directory whose harness records
references from the identity module, then measures every candidate at that boundary (see
``harness.py``, beside this file); and a copy of the script for the specialists to read.
``result`` writes the module a finished session chose.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile

_HARNESS = "harness.py"
_CONFIG = "script_workload.json"
_LAUNCH = "launch.sh"
_SCORER = "scorer.py"
# What a prepared workspace holds: the scripts directory, the checkout a session may change,
# and the copy of the script its specialists read.
_BENCHMARK, _OPTIMIZATION, _SCRIPT_COPY = "benchmark", "optimization", "script"
# The pin that names what the script reads to a session, which shows each path to its tests.
_READS_PIN = "SCRIPT_WORKLOAD_READS"
_GIT_IDENTITY = ("-c", "user.name=hyperloom", "-c", "user.email=hyperloom@local")
_IDENTITY = '''"""Optimizations for {script}; the identity until Hyperloom accepts a change."""


def {function}(model):
    return model
'''


def _tolerance(args: argparse.Namespace) -> dict:
    if args.error_limit is not None:
        return {"limit": args.error_limit}
    return {"autocast": args.calibrate_autocast, "headroom": args.headroom, "floor": args.floor}


def _copy_scorer(benchmark: Path, scorer: Path | None) -> str | None:
    """Freeze the operator's scorer beside the harness; return its digest, or None."""
    if scorer is None:
        return None
    body = scorer.resolve().read_bytes()
    (benchmark / _SCORER).write_bytes(body)
    return hashlib.sha256(body).hexdigest()


def _write_benchmark(benchmark: Path, module_file: Path, args: argparse.Namespace) -> None:
    benchmark.mkdir()
    shutil.copy2(Path(__file__).resolve().parent / _HARNESS, benchmark / _HARNESS)
    script = args.script.resolve()
    config = {
        "script": str(script),
        "script_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
        "arguments": args.arguments,
        "cwd": str(args.cwd.resolve()),
        "python": args.python,
        "module": args.module,
        "function": args.function,
        "method": args.method,
        "record_calls": args.record_calls,
        "held_out": args.held_out,
        "warmup_s": args.warmup_s,
        "warmup_passes": 3,
        "timed_passes": args.timed_passes,
        "tolerance": _tolerance(args),
        "scorer_sha256": _copy_scorer(benchmark, args.scorer),
        # The sole editable file; harness.py reads this key to find the candidate.
        "file": str(module_file),
    }
    (benchmark / _CONFIG).write_text(json.dumps(config, indent=2) + "\n")
    # Not custom_<arch>.sh: prepare runs the model once and never learns the board, so any
    # architecture in the name would be a guess. The launcher's documented fallback takes the
    # directory's only .sh, and a prepared benchmark directory holds exactly this one.
    entrypoint = benchmark / "benchmark.sh"
    entrypoint.write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        "# A test's sandbox has /tmp alone for scratch, and ROCm fails when TMPDIR names a path it lacks.\n"
        '[ -d "${TMPDIR:-}" ] && [ -w "${TMPDIR:-}" ] || export TMPDIR=/tmp\n'
        f'exec {shlex.quote(args.python)} -B "$(dirname "$0")/{_HARNESS}" measure\n'
    )
    entrypoint.chmod(0o755)


def _commit_only_file(root: Path, name: str, message: str) -> None:
    """Make ``root`` a git checkout whose one commit holds the file ``name``."""
    git = ["git", "-C", str(root), *_GIT_IDENTITY]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", name], check=True)
    subprocess.run([*git, "commit", "-qm", message], check=True)


def _init_module(root: Path, module_file: Path, args: argparse.Namespace) -> None:
    root.mkdir()
    module_file.write_text(_IDENTITY.format(script=args.script.name, function=args.function))
    _commit_only_file(root, module_file.name, "Identity optimization module")
    # A session records its checkout's remote and commit as where the code came from and
    # refuses a checkout without one; it fetches nothing, so the checkout names itself.
    subprocess.run(["git", "-C", str(root), "remote", "add", "origin", root.as_uri()], check=True)


def _copy_script(copy: Path, args: argparse.Namespace) -> None:
    """Give the specialists the script to read: they see neither it nor the benchmark directory."""
    copy.mkdir()
    shutil.copy2(args.script.resolve(), copy / args.script.name)
    _commit_only_file(copy, args.script.name, "The model script, for reference")


def _record(benchmark: Path, args: argparse.Namespace) -> dict:
    command = [args.python, "-B", str(benchmark / _HARNESS), "record"]
    result = subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True)
    return json.loads(result.stdout.splitlines()[-1])


# Enough to expose an argument that mutates between passes; the self-check reads the
# accuracy gate, not a settled latency, so the configured count would only cost time.
_SELF_CHECK_PASSES = 2


def _self_check_passes(held_out: int) -> int:
    """Timed passes for the self-check.

    Every held-out variant needs a timed pass of its own to hide in, so a count below
    ``--held-out`` leaves the harness sampling more positions than exist. ``main`` enforces
    that for the configured count, and this override has to honour it too.
    """
    return max(_SELF_CHECK_PASSES, held_out)


def _self_check(benchmark: Path, args: argparse.Namespace) -> list[float]:
    """Measure the identity module, and return the error it could not avoid.

    The identity module changes nothing, so whatever error it still shows against its own
    references is the model's own reproducibility. A limit at or below that cannot tell a
    correct candidate from a broken one, which the gate decides by failing this run.
    """
    passes = _self_check_passes(args.held_out)
    with tempfile.TemporaryDirectory(prefix="script-workload-check-") as tmp:
        command = [args.python, "-B", str(benchmark / _HARNESS), "measure", "--timed-passes", str(passes)]
        # Output is captured rather than left in ``tmp``: the harness names a log inside it
        # when it fails, and this block deletes that directory on the way out.
        result = subprocess.run(command, env={**os.environ, "RESULT_DIR": tmp}, capture_output=True, text=True)
        if result.returncode != 0:
            raise SystemExit(
                "The identity module could not be measured, so this workspace cannot grade "
                f"a candidate:\n{(result.stderr or result.stdout).strip()}"
            )
        payload = json.loads((Path(tmp) / "inferencex_result.json").read_text())
    gate = payload["quality_gate"]
    failed = [case for case in gate["cases"] if not case["passed"]]
    for case in failed:
        if case["case"] in _ADVISORY_CASES:
            print(f"warning: {_advisory_line(case)}", file=sys.stderr)
    refusing = [case for case in failed if case["case"] not in _ADVISORY_CASES]
    if refusing:
        raise SystemExit(_self_check_failure(benchmark, refusing))
    return [case["error"] for case in gate["cases"] if case.get("error") is not None]


# Gate cases the self-check reports without refusing. ``timed_fraction`` is at its noisiest
# over the two passes run here and the campaign measures it over far more, so a low reading
# now says nothing about the campaign. Every other case is binding: the gate ANDs all of them
# into ``passed`` for every later measurement, so a case the identity module cannot satisfy is
# one no candidate can satisfy either.
_ADVISORY_CASES = ("timing_consistent",)


def _advisory_line(case: dict) -> str:
    """One line for a gate case the self-check reports but does not refuse."""
    return (
        f"only {case['timed_fraction']:.2f} of the timed window was accounted for over the "
        "self-check's few passes; the campaign measures this over far more"
    )


def _case_line(case: dict) -> str:
    """One line describing a gate case the identity module failed."""
    if case["case"] == "output_buffer_reuse":
        return "  output_buffer_reuse: the model returned the same storage on a later call"
    error = "no comparable output" if case.get("error") is None else case["error"]
    return f"  {case['case']}: error {error} against a limit of {case.get('error_max')}"


def _self_check_failure(benchmark: Path, failed: list[dict]) -> str:
    """Explain a workspace whose own identity module cannot satisfy the gate.

    Refusing here rather than warning is what keeps the failure cheap. The gate ANDs every
    case into ``passed``, so a case the identity module fails is one the baseline and every
    candidate will fail too -- the campaign would run to its budget and keep nothing.
    """
    names = {case["case"] for case in failed}
    lines = [
        "The identity module did not satisfy the quality gate, so this workspace cannot grade",
        "a candidate: every baseline and candidate measurement would fail the same check.",
        "Failing checks:",
    ]
    lines += [_case_line(case) for case in failed]
    opaque = json.loads((benchmark / "reference" / "arguments.json").read_text())
    if opaque:
        lines += ["", "Recorded arguments the harness stores by reference, which later calls then mutate:"]
        lines += [f"  {entry}" for entry in opaque]
    if "output_buffer_reuse" in names:
        lines += [
            "",
            "The model writes each result into a buffer it reuses, so a captured output changes",
            "under the comparison. Return a clone from the entry point, or point --function at a",
            "wrapper that clones, and record again.",
        ]
    if names - {"output_buffer_reuse"}:
        lines += [
            "",
            "Either the model is not reproducible to the limit you asked for -- raise --error-limit",
            "above the error above, or use --scorer with a metric that tolerates it -- or a recorded",
            "argument carries state that cannot be replayed.",
        ]
    return "\n".join(lines)


def _discard_partial_workspace(workspace: Path) -> None:
    """Remove what a failed prepare created so it can run again, keeping the script's recording logs."""
    benchmark = workspace / _BENCHMARK
    logs = sorted(benchmark.glob("record_*.log"))
    for log in logs:
        shutil.move(log, workspace / log.name)
    for made in (workspace / _OPTIMIZATION, workspace / _SCRIPT_COPY, benchmark):
        shutil.rmtree(made, ignore_errors=True)
    if logs:
        kept = ", ".join(log.name for log in logs)
        print(f"The script's output while recording is kept in {workspace}: {kept}", file=sys.stderr)


def _recorded_summary(report: dict, args: argparse.Namespace) -> str:
    """The line printed once the references are recorded; it names the units, which a scorer changes."""
    units = f"in the units of {args.scorer.name}" if args.scorer else "relative L2"
    calibrated = f", calibrated from {args.calibrate_autocast} autocast" if args.calibrate_autocast else ""
    return f"Recorded {report['calls']} calls; error limits {report['rel_l2_limits']} ({units}{calibrated})"


def _refuse_collapsed_calibration(limits: list[float], args: argparse.Namespace) -> None:
    """Refuse a calibrated limit that fell to the floor, which no real change can meet.

    The calibration measures what the autocast dtype costs the model. A model that already
    runs under that dtype, or whose weights already have that precision, loses nothing, so
    the limit is the floor alone. The identity module reproduces itself exactly and would
    pass the self-check, and the campaign would then refuse every candidate.
    """
    if args.calibrate_autocast and any(limit <= args.floor for limit in limits):
        raise SystemExit(
            f"--calibrate-autocast {args.calibrate_autocast} measured no error on this model: it already "
            f"runs under that dtype, or its weights already have that precision. The limit fell to the "
            f"floor ({args.floor:g}), which no real change can meet. Pass --error-limit, or --scorer "
            "with a task metric, instead."
        )


def prepare(args: argparse.Namespace) -> Path:
    """Create the workspace and record the references; refuse to touch an existing one."""
    workspace = args.workspace.resolve()
    root, benchmark = workspace / _OPTIMIZATION, workspace / _BENCHMARK
    if root.exists() or benchmark.exists():
        raise SystemExit(f"{workspace} is already prepared; references are recorded once")
    workspace.mkdir(parents=True, exist_ok=True)
    module_file = root / f"{args.module}.py"
    prepared = False
    try:
        _init_module(root, module_file, args)
        _copy_script(workspace / _SCRIPT_COPY, args)
        _write_benchmark(benchmark, module_file, args)
        report = _record(benchmark, args)
        _refuse_collapsed_calibration(report["rel_l2_limits"], args)
        observed = _self_check(benchmark, args)
        prepared = True
    finally:
        if not prepared:
            _discard_partial_workspace(workspace)
    print(_recorded_summary(report, args))
    if observed:
        print(
            f"Identity module reproduces its references to {max(observed):.3g}, against a limit of {min(report['rel_l2_limits']):.3g}"
        )
    _warn_without_bubblewrap()
    _print_launch(_write_launch(workspace, args.python, _readable_paths(args)), module_file)
    return workspace


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="script_workload.py prepare", description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--script", type=Path, required=True, help="the unchanged model script")
    parser.add_argument("--module", help="optimization module the script imports (default: <script>_opt)")
    parser.add_argument("--function", default="apply", help="function the script passes its model through")
    parser.add_argument("--method", default="__call__", help="method of the returned object that runs the model")
    parser.add_argument("--python", default=sys.executable, help="interpreter of the model's environment")
    parser.add_argument("--cwd", type=Path, default=Path.cwd(), help="directory the script is run from")
    parser.add_argument(
        "--scorer",
        type=Path,
        help="your own accuracy measure: a Python file defining score(candidate, reference), "
        "and optionally capture(output). Without it, outputs are compared by relative L2",
    )
    parser.add_argument("--record-calls", type=int, default=4, help="calls of the model recorded as references")
    parser.add_argument("--held-out", type=int, default=4, help="hidden perturbed inputs per recorded call")
    parser.add_argument("--timed-passes", type=int, default=100)
    parser.add_argument("--warmup-s", type=float, default=5.0)
    tolerance = parser.add_mutually_exclusive_group(required=True)
    tolerance.add_argument(
        "--error-limit",
        "--rel-l2",
        dest="error_limit",
        type=float,
        help="fixed error limit per call, in the scorer's units (relative L2 unless --scorer is given)",
    )
    tolerance.add_argument(
        "--calibrate-autocast",
        choices=("bfloat16", "float16"),
        help="limit = the error this autocast dtype costs the unmodified model, x headroom; "
        "measured in the scorer's units, so it reads as 'allow as much error as bfloat16 costs'",
    )
    parser.add_argument("--headroom", type=float, default=1.15)
    parser.add_argument("--floor", type=float, default=1e-4, help="smallest calibrated limit")
    parser.add_argument("arguments", nargs=argparse.REMAINDER, help="-- followed by the script's own arguments")
    return parser


def _readable_paths(args: argparse.Namespace) -> tuple[Path, ...]:
    """What a test's sandbox must show the script besides its interpreter: its directory and its working directory."""
    return tuple(dict.fromkeys((args.script.resolve().parent, args.cwd.resolve())))


def _warn_without_bubblewrap() -> None:
    """A session without bubblewrap runs its specialists unconfined, where they can read the references."""
    if shutil.which("bwrap") is None:
        print(
            "warning: bubblewrap (bwrap) is not on PATH. A session on this host runs its specialists "
            "unconfined, so they could read the references in the benchmark directory.",
            file=sys.stderr,
        )


_LAUNCH_SCRIPT = """#!/usr/bin/env bash
# Starts a session on this workspace; add --model and your other options of `hyperloom run`.
set -euo pipefail
# A new session of an operator's checkout is refused unless its image is named, so name the
# model environment by the packages it holds.
if [ -z "${{HYPERLOOM_ACTIVE_IMAGE_REF:-}}" ] && [ -z "${{HYPERLOOM_ACTIVE_IMAGE_DIGEST:-}}" ]; then
  export HYPERLOOM_ACTIVE_IMAGE_REF=script-workload/model-environment
  HYPERLOOM_ACTIVE_IMAGE_DIGEST="sha256:$({python} -c {packages} | sha256sum | cut -d' ' -f1)"
  export HYPERLOOM_ACTIVE_IMAGE_DIGEST
fi
hyperloom="$(command -v hyperloom)"
# A test's sandbox shows the interpreter first on PATH with what it imports, so the model's goes first.
export PATH={python_bin}:"$PATH"
exec "$hyperloom" run --workload scriptable --framework custom \\
  --framework-path {checkout} \\
  --benchmark-scripts-dir {benchmark} \\
  --reference script={script} \\
  --extra-env {reads} \\
  "$@"
"""


_PACKAGES = (
    "import importlib.metadata as m, sys; "
    "print(sys.version, sorted({f'{d.metadata[\"Name\"]}=={d.version}' for d in m.distributions()}))"
)


def _write_launch(workspace: Path, python: str, readable: tuple[Path, ...]) -> Path:
    """Write the command that starts a session on this workspace.

    The checkout is all a session can change, the benchmark directory is shown to its tests and
    not to its specialists, and the pin names what the script reads so each test is shown it.
    The interpreter is not named there: a session refuses one kept under a home's hidden entries,
    as uv's are, and shows the one first on PATH without being asked.
    """
    reads = f"{_READS_PIN}={os.pathsep.join(str(path) for path in readable)}"
    launch = workspace / _LAUNCH
    launch.write_text(
        _LAUNCH_SCRIPT.format(
            checkout=shlex.quote(str(workspace / _OPTIMIZATION)),
            benchmark=shlex.quote(str(workspace / _BENCHMARK)),
            script=shlex.quote(str(workspace / _SCRIPT_COPY)),
            reads=shlex.quote(reads),
            python=shlex.quote(python),
            python_bin=shlex.quote(str(Path(python).parent)),
            packages=shlex.quote(_PACKAGES),
        )
    )
    launch.chmod(0o755)
    return launch


def _print_launch(launch: Path, module_file: Path) -> None:
    print("\nStart a session with:")
    print(f"  {launch} --model <model> <your other options of hyperloom run>")
    print(f"\nThe session can change {module_file.name} alone; `result` writes the one it chose.")


def _interpreter(python: str) -> str:
    """Absolute, unresolved: a venv's bin/python must keep naming the venv."""
    return os.path.abspath(shutil.which(python) or python)


# What a prepared workspace pins by absolute path, and how to name each one to an operator.
_RECORDED_PATHS = (
    ("script", "the model script"),
    ("cwd", "the script's working directory"),
    ("python", "the model environment's interpreter"),
)


def _check_recorded_paths(workload: dict) -> list[str]:
    """Report every pinned path that is gone, and a script that changed under its digest."""
    problems = []
    for key, what in _RECORDED_PATHS:
        recorded = workload.get(key)
        if not recorded:
            problems.append(f"{_CONFIG} records no {key}")
        elif not Path(recorded).exists():
            problems.append(f"{what} is missing: {recorded} (recorded as {key} in {_CONFIG})")
    script = Path(workload.get("script") or "")
    digest = workload.get("script_sha256")
    if script.is_file() and digest and hashlib.sha256(script.read_bytes()).hexdigest() != digest:
        problems.append(f"the model script changed since prepare recorded it: {script}")
    return problems


def _check_entrypoint(benchmark: Path) -> list[str]:
    """The launcher takes custom_<gpu-type>.sh, else the directory's only .sh -- so one of those must hold."""
    scripts = sorted(path.name for path in benchmark.glob("*.sh") if path.is_file())
    if not scripts:
        return [f"{benchmark} holds no .sh entrypoint"]
    if len(scripts) > 1 and not any(name.startswith("custom_") for name in scripts):
        return [
            f"{benchmark} holds {len(scripts)} .sh files ({', '.join(scripts)}) and none names a board, so none resolves"
        ]
    return []


def _check_scope(workload: dict, workspace: Path) -> list[str]:
    """The declared module must still be the editable file prepare put in the workspace."""
    declared = workload.get("file")
    if not declared:
        return [f"{_CONFIG} records no optimization module"]
    candidate = Path(declared)
    if not candidate.is_absolute() or candidate.suffix != ".py":
        return [f"the optimization module path is invalid: {candidate}"]
    if candidate.is_symlink() or not candidate.is_file():
        return [f"the optimization module must be a regular file: {candidate}"]
    if candidate.parent != workspace / _OPTIMIZATION:
        return [f"the optimization module is outside this workspace: {candidate}"]
    return []


def _check_checkout(root: Path) -> list[str]:
    """A session refuses a checkout that is not a clean git checkout with a remote."""

    def git(*arguments: str) -> str:
        done = subprocess.run(["git", "-C", str(root), *arguments], capture_output=True, text=True)
        return done.stdout.strip() if done.returncode == 0 else ""

    if not root.is_dir() or Path(git("rev-parse", "--show-toplevel") or "/nonexistent").resolve() != root.resolve():
        return [f"{root} is not the top of a git checkout"]
    problems = []
    if not git("remote"):
        problems.append(f"{root} has no git remote, which a session records as where the module came from")
    if git("status", "--porcelain", "--untracked-files=no"):
        problems.append(f"{root} has uncommitted changes; a session measures what its HEAD holds, so commit them")
    return problems


def check(workspace: Path) -> int:
    """Report every problem with a prepared workspace at once, so one run names them all."""
    benchmark = workspace.resolve() / _BENCHMARK
    config = benchmark / _CONFIG
    try:
        workload = json.loads(config.read_text())
    except (OSError, ValueError) as exc:
        print(f"{workspace} is not a prepared workspace: {exc}", file=sys.stderr)
        return 1
    problems = [
        *_check_recorded_paths(workload),
        *_check_entrypoint(benchmark),
        *_check_scope(workload, workspace.resolve()),
        *_check_checkout(workspace.resolve() / _OPTIMIZATION),
    ]
    _warn_without_bubblewrap()
    for problem in problems:
        print(f"  {problem}", file=sys.stderr)
    if problems:
        print(f"{len(problems)} problem(s) in {workspace}", file=sys.stderr)
        return 1
    print(f"{workspace} is ready to launch")
    return 0


def _session_git(session: Path, *arguments: str) -> str:
    done = subprocess.run(
        ["git", f"--git-dir={session / 'MB-repo'}", *arguments], capture_output=True, text=True, check=False
    )
    if done.returncode != 0:
        raise SystemExit(f"{session} does not hold what its report names: {done.stderr.strip()}")
    return done.stdout


def _chosen_recipe(session: Path) -> tuple[str, dict]:
    """The commit a finished session chose and the recipe it holds."""
    report = session / "MB-reports" / "MB-report.json"
    try:
        final = json.loads(report.read_text()).get("final")
    except (OSError, ValueError) as exc:
        raise SystemExit(f"{session} holds no session report, so it has not finished: {exc}") from exc
    chosen = (final or {}).get("chosen")
    if not chosen:
        raise SystemExit(f"{session} chose no commit; {report} says how it ended")
    return chosen["commit"], json.loads(_session_git(session, "show", f"{chosen['commit']}:recipe.json"))


def _apply_patches(session: Path, patches: list[dict], tree: Path) -> None:
    """Apply a recipe's patches, in order, to ``tree``; each is stored in the session under its sha256."""
    for patch in patches:
        blob = session / "MB-blobs" / patch["sha256"]
        if hashlib.sha256(blob.read_bytes()).hexdigest() != patch["sha256"]:
            raise SystemExit(f"{blob} is not the patch the session's recipe names")
        done = subprocess.run(["git", "-C", str(tree), "apply", str(blob)], capture_output=True, text=True)
        if done.returncode != 0:
            raise SystemExit(f"{blob} does not apply to the prepared module: {done.stderr.strip()}")


def result(workspace: Path, session: Path, out: Path | None) -> int:
    """Write the module a finished session chose, and name what else its recipe sets."""
    workspace, session = workspace.resolve(), session.resolve()
    workload = json.loads((workspace / _BENCHMARK / _CONFIG).read_text())
    name = f"{workload['module']}.py"
    commit, recipe = _chosen_recipe(session)
    patches = [patch for part in recipe.get("components", []) for patch in part.get("patches", [])]
    out = out or workspace / "result" / name
    with tempfile.TemporaryDirectory(prefix="script-workload-result-") as tmp:
        tree = Path(tmp) / "tree"
        subprocess.run(["git", "clone", "-q", str(workspace / _OPTIMIZATION), str(tree)], check=True)
        _apply_patches(session, patches, tree)
        extra = sorted(str(path.relative_to(tree)) for path in tree.rglob("*.py") if path.name != name)
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(tree / name, out)
    print(f"{out}: the module of commit {commit}, with {len(patches)} change(s) applied")
    if extra:
        print(f"warning: the session also added {', '.join(extra)}, which {name} may import", file=sys.stderr)
    launch = {key: value for key, value in (recipe.get("launch") or {}).items() if value}
    if launch:
        print(
            f"The session measured it with these launch settings, which the module does not carry:\n{json.dumps(launch, indent=2)}"
        )
    return 0


def _result_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="script_workload.py result", description=result.__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--session", type=Path, required=True, help="the finished session's directory")
    parser.add_argument("--out", type=Path, help="where to write the module (default: <workspace>/result/)")
    return parser


def _check_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="script_workload.py check", description=check.__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["check"]:
        return check(_check_parser().parse_args(argv[1:]).workspace)
    if argv[:1] == ["result"]:
        chosen = _result_parser().parse_args(argv[1:])
        return result(chosen.workspace, chosen.session, chosen.out)
    if argv[:1] != ["prepare"]:
        print("usage: script_workload.py {prepare,check,result} [--help] ...", file=sys.stderr)
        return 2
    args = _parser().parse_args(argv[1:])
    if args.arguments[:1] == ["--"]:
        args.arguments = args.arguments[1:]
    args.module = args.module or f"{args.script.stem}_opt"
    if not (args.module.isidentifier() and args.function.isidentifier()):
        raise SystemExit("--module and --function must be Python identifiers")
    if args.held_out < 1:
        raise SystemExit("--held-out must be at least 1; scoring takes the worst of its held-out variants")
    if args.timed_passes < args.held_out:
        raise SystemExit("--timed-passes must be at least --held-out")
    args.python = _interpreter(args.python)
    print(prepare(args))
    return 0


if __name__ == "__main__":
    sys.exit(main())
