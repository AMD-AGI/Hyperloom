# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Prepare a ``--framework custom`` workspace that optimizes an existing model script unchanged.

The script imports ``<module>.<function>`` and passes its model through it once. The
workspace holds that module as the only editable file, and a benchmark directory whose
harness records references from the identity module, then measures every candidate at
that boundary (see ``harness.py``, beside this file).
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
_LAUNCH_ARGS = "launch.args"
_SCORER = "scorer.py"
# The two directories a prepared workspace holds.
_BENCHMARK, _OPTIMIZATION = "benchmark", "optimization"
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
        f'#!/usr/bin/env bash\nset -euo pipefail\nexec {shlex.quote(args.python)} -B "$(dirname "$0")/{_HARNESS}" measure\n'
    )
    entrypoint.chmod(0o755)


def _init_module(root: Path, module_file: Path, args: argparse.Namespace) -> None:
    root.mkdir()
    module_file.write_text(_IDENTITY.format(script=args.script.name, function=args.function))
    git = ["git", "-C", str(root), "-c", "user.name=hyperloom", "-c", "user.email=hyperloom@local"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", module_file.name], check=True)
    subprocess.run([*git, "commit", "-qm", "Identity optimization module"], check=True)


def _check_import_order(order: dict, args: argparse.Namespace) -> None:
    """Refuse a script whose import of the module comes too late for its settings; warn on a risky one."""
    statement = f"`from {args.module} import {args.function}`"
    torch_site = f" (torch is first imported at {order['torch_site']})" if order["torch_site"] else ""
    late = [*(["the GPU was initialized"] if order["gpu_initialized"] else []), *order["compiler_imported"]]
    if late:
        raise SystemExit(
            f"{args.script.name} imports {args.module} at {order['module_site']}, after {' and '.join(late)}. "
            f"Runtime settings Hyperloom accepts would not take effect when you deploy the result. "
            f"Move {statement} above `import torch`{torch_site}."
        )
    if order["torch_imported"]:
        print(
            f"warning: {args.script.name} imports {args.module} at {order['module_site']}, after torch{torch_site}. "
            f"The settings checked so far still apply there, but {statement} above `import torch` is safer.",
            file=sys.stderr,
        )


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
    shutil.rmtree(workspace / _OPTIMIZATION, ignore_errors=True)
    shutil.rmtree(benchmark, ignore_errors=True)
    if logs:
        kept = ", ".join(log.name for log in logs)
        print(f"The script's output while recording is kept in {workspace}: {kept}", file=sys.stderr)


def _recorded_summary(report: dict, args: argparse.Namespace) -> str:
    """The line printed once the references are recorded; it names the units, which a scorer changes."""
    units = f"in the units of {args.scorer.name}" if args.scorer else "relative L2"
    calibrated = f", calibrated from {args.calibrate_autocast} autocast" if args.calibrate_autocast else ""
    return f"Recorded {report['calls']} calls; error limits {report['rel_l2_limits']} ({units}{calibrated})"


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
        _write_benchmark(benchmark, module_file, args)
        report = _record(benchmark, args)
        _check_import_order(report["import_order"], args)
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
    readable = _readable_paths(args)
    _warn_if_leaks_home(readable)
    _print_launch_flags(_write_launch_args(workspace, module_file, readable), module_file)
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


# Inlined from hyperloom.common.interpreter_roots.foreign_interpreter_roots, which this
# standalone tool cannot import: what a *foreign* venv's interpreter needs readable, found
# statically from pyvenv.cfg rather than by running that interpreter.
_SYSTEM_ROOTS = ("/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32", "/etc", "/opt")


def _within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def _interpreter_roots(python: Path) -> tuple[Path, ...]:
    """The venv an interpreter lives in, and the distribution behind it if that venv is a symlink farm."""
    prefix = python.parent.parent
    config = prefix / "pyvenv.cfg"
    if not config.is_file():
        return ()
    home = ""
    for line in config.read_text(encoding="utf-8", errors="replace").splitlines():
        key, _, value = line.partition("=")
        if key.strip() == "home":
            home = value.strip()
            break
    if not home:
        return (prefix,)
    support = Path(home).parent
    if _within(support, prefix) or any(_within(support, Path(root)) for root in _SYSTEM_ROOTS):
        return (prefix,)
    resolved = support.resolve()
    return (prefix, support) if resolved == support else (prefix, support, resolved)


def _readable_paths(args: argparse.Namespace) -> tuple[Path, ...]:
    """What a sandboxed campaign must read: the script, its working directory, its interpreter's roots."""
    paths = (args.script.resolve().parent, args.cwd.resolve(), *_interpreter_roots(Path(args.python)))
    return tuple(dict.fromkeys(paths))


def _warn_if_leaks_home(paths: tuple[Path, ...], home: Path | None = None) -> None:
    """Loud, not silent: a readable path at or above $HOME downgrades the sandbox's own credential mask.

    The campaign still needs the path, so this warns instead of dropping it -- an operator who ran
    prepare from $HOME, or passed it as --cwd, should see why before the grant ships.
    """
    home = (home or Path.home()).resolve()
    for path in paths:
        resolved = path.resolve()
        if _within(home, resolved):
            where = "is $HOME" if resolved == home else f"is an ancestor of $HOME ({home})"
            print(
                f"warning: the readable path {path} {where}; this weakens the sandbox's home-directory "
                "credential mask. Run prepare from a project directory, or pass --cwd explicitly.",
                file=sys.stderr,
            )


def _write_launch_args(workspace: Path, module_file: Path, readable: tuple[Path, ...]) -> Path:
    """Write the launch flags where ``hyperloom optimize @<file>`` can read them.

    One argument per line, which is the format argparse expands. Passing the file is the
    operator's own act, so nothing about this workspace changes Hyperloom's behaviour by
    being present -- it only saves retyping the paths this layout requires.
    """
    lines = ["--allowed-write-path", str(module_file)]
    for path in readable:
        lines += ["--extra-read-path", str(path)]
    destination = workspace / _LAUNCH_ARGS
    destination.write_text("\n".join(lines) + "\n")
    return destination


def _print_launch_flags(launch_args: Path, module_file: Path) -> None:
    print("\nLaunch this campaign with:")
    print(f"  hyperloom optimize @{launch_args} <your other options>")
    print(f"\nThat file confines agent writes to {module_file} and grants the reads the script needs.")
    print("Hyperloom is unconstrained without it.")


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
    ]
    for problem in problems:
        print(f"  {problem}", file=sys.stderr)
    if problems:
        print(f"{len(problems)} problem(s) in {workspace}", file=sys.stderr)
        return 1
    print(f"{workspace} is ready to launch")
    return 0


def _check_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="script_workload.py check", description=check.__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["check"]:
        return check(_check_parser().parse_args(argv[1:]).workspace)
    if argv[:1] != ["prepare"]:
        print("usage: script_workload.py {prepare,check} [--help] ...", file=sys.stderr)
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
