# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Hyperloom as Arbor's launcher for a training campaign: Hyperloom holds the node and measures, Arbor searches.

``python -m hyperloom_multibranch.training.arbor`` runs one campaign in a session directory:

1. **The node.** It allocates the rgpu session (or adopts the one the session holds) and warms its container with one
   throughput and one loss run, whose results are discarded.
2. **The workspace.** It lays the checkout out as one git repository (:func:`flatten_checkout`): Primus and the
   framework and Primus-Turbo trees beside it, every file each one tracks, committed as the root. Arbor edits and
   commits in it; the runner measures it as it is.
3. **The root.** It measures the root once for everyone (:func:`measure_root`): :data:`SCREENS` throughput runs, whose
   mean is Arbor's baseline and whose spread sets the bar as the training rule does, and :data:`REFERENCE_RUNS`
   loss-parity runs, the baseline every candidate's check is held to. It profiles the root for the agent
   (:func:`~.profile.profile_report`).
4. **The campaign.** It writes Arbor's config (component mode, the campaign owning its KEEPs, the backend's directions
   as its plan, the backend's facts and rules as directives, the root's baseline and bar) and runs
   ``python3 -m arbor run`` in the Arbor checkout until it ends, the runner (:mod:`.runner`) as the command the pack's
   validators call. Arbor's deadline leaves the final check its time (:func:`arbor_seconds`).
5. **The final check.** It measures the root and the kept tree :data:`FINAL_RUNS` times each, interleaved, and the kept
   tree's loss once more, and writes ``final.json`` (with what Arbor's agents spent) and ``final.patch``.
6. **The release.** It gives the node back, whatever happened before.

The launcher runs in a session of its own, its output in ``<session>/launcher.log`` (``--foreground`` keeps it
attached): a campaign outlives the shell that started it.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from hyperloom_multibranch.rulegate.inferencex import DispersionThreshold
from hyperloom_multibranch.rulegate.training import TrainingBaseline, training_bar_pct
from hyperloom_multibranch.training.backends import TrainingBackend, training_backend
from hyperloom_multibranch.training.executor import LOSS, PERF, PROFILE, TRACE_FILES, RunFailed, loss_curve
from hyperloom_multibranch.training.planner import TrainingJob
from hyperloom_multibranch.training.profile import profile_report
from hyperloom_multibranch.training.runner import (
    BENCH_DIR,
    LAUNCH_FILE,
    REFERENCE_FILE,
    Runner,
    RunnerConfig,
    check,
    perf,
    transport_of,
)

logger = logging.getLogger(__name__)

SCREENS = 3
REFERENCE_RUNS = 3
FINAL_RUNS = 3
#: Beside the final check's measured runs, for its startup and the node's release.
FINAL_MARGIN_SECONDS = 600
#: What the root's measurement says (:func:`measure_root`), kept beside the reference so a resumed campaign reuses it.
ROOT_FILE = "root.json"
#: Where Arbor records its agents' spend in its session (Arbor's ``arbor/spend.py``).
SPEND_FILE = "spend.jsonl"
#: A new round starts only with this much of Arbor's time left, and the campaign runs at most this many.
MIN_ROUND_SECONDS = 3600
MAX_ROUNDS = 4
#: The pack the campaign runs (Arbor's ``packs/primus-training``).
PACK = "primus-training"
#: The seconds the bench and the correctness check may take: a first build of changed Turbo sources and two runs.
VALIDATOR_SECONDS = 7200
#: The paths the workspace's repository never tracks: the bench script's copy, rgpu's project file, the launcher
#: scripts a run writes.
_UNTRACKED = (BENCH_DIR + "/", ".rgpu.yaml", ".hyperloom-launch/")


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


def flatten_checkout(checkout: Path, dest: Path, nested: Sequence[str]) -> str:
    """Lay ``checkout`` out in ``dest`` as one git repository: the files its own repository tracks and those each of
    the ``nested`` repositories (paths inside it, such as ``third_party/Megatron-LM``) tracks, its ``.rgpu.yaml`` beside
    them untracked, and an empty launch file; returns the root commit."""

    roots = [(checkout, "")] + [(checkout / path, path.rstrip("/") + "/") for path in nested]
    dest.mkdir(parents=True)
    for root, prefix in roots:
        listed = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z", "--stage"], check=True, capture_output=True
        ).stdout.split(b"\0")
        for entry in filter(None, listed):
            mode, _, path = entry.decode().partition("\t")
            # A gitlink is a nested repository's place in its parent: its files come from that repository.
            if mode.startswith("160000") or not (root / path).is_file():
                continue
            target = dest / prefix / path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / path, target)
    if (checkout / ".rgpu.yaml").is_file():
        shutil.copy2(checkout / ".rgpu.yaml", dest / ".rgpu.yaml")
    (dest / LAUNCH_FILE).parent.mkdir(parents=True, exist_ok=True)
    (dest / LAUNCH_FILE).write_text(json.dumps({"overrides": "", "envs": {}}, indent=1) + "\n")
    _git(dest, "init", "-q")
    (dest / ".git" / "info" / "exclude").write_text("\n".join(_UNTRACKED) + "\n")
    _git(dest, "add", "-A")
    _git(dest, "-c", "user.name=hyperloom", "-c", "user.email=hyperloom@localhost", "commit", "-q", "-m", "root")
    return _git(dest, "rev-parse", "HEAD")


def plan_of(backend: TrainingBackend) -> list[dict[str, Any]]:
    """The backend's directions as Arbor's plan: one increment per direction, in the backend's order, its title the
    direction's name and its description why."""

    plan = []
    for rank, direction in enumerate(backend.directions, start=1):
        title, _, why = direction.partition(": ")
        slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
        plan.append({"id": f"m-{slug}", "kind": "increment", "title": title, "why": why, "rank": rank})
    return plan


def directives_of(backend: TrainingBackend) -> list[str]:
    """The host's rules and the framework's facts, as lines every agent reads."""

    return [
        f"Host rule: the framework is Primus running {backend.name}. Where the code lies: {backend.sources}.",
        f"Host rule: how a change is measured. {backend.measures}.",
        "Host rule: these settings define what a step trains and are pinned (an override of one is refused): "
        + ", ".join(sorted(backend.pinned))
        + ".",
        "Host rule: these paths define the workload and are protected (an edit to one is refused): "
        + ", ".join(backend.protected_paths)
        + ".",
        *(
            [
                "Host rule: these environment variables are pinned (setting one is refused): "
                + ", ".join(sorted(backend.pinned_envs))
                + "."
            ]
            if backend.pinned_envs
            else []
        ),
        "Host rule: a change to "
        + ", ".join(backend.kernel_sources)
        + " must add or change a test_*.py under third_party/Primus-Turbo/tests/ that runs the changed kernels, forward"
        " and backward, at this recipe's shapes; the check runs it before the loss run.",
        f"Host rule: the framework overrides go in {LAUNCH_FILE}, as `{backend.overrides_example}` would be written"
        " there: the overrides string and the envs object.",
    ]


def arbor_config(
    *,
    workspace: Path,
    session: Path,
    root: str,
    seconds: int,
    backend: TrainingBackend,
    validators: Path,
    profile: Path | None,
    goal: str,
    root_measure: dict[str, Any],
    notes: Path | None = None,
    directives: Sequence[str] = (),
) -> dict[str, Any]:
    """Arbor's campaign config: a host's run of the training pack on this host, the campaign owning its KEEPs, its
    baseline and bar the root's measurement (``root_measure``), so Arbor measures the root no more."""

    component: dict[str, Any] = {
        "host": "hyperloom-training",
        "seconds": seconds,
        "keeps": "campaign",
        "review": "host",
        "root": root,
        "plan": plan_of(backend),
    }
    if profile is not None:
        component["profile"] = str(profile)
    if notes is not None:
        component["notes"] = str(notes)
    return {
        "pack": PACK,
        "identity": f"training:{goal}",
        "goal": goal,
        "mode": "component",
        "component": component,
        "docker_container": "@host",
        "workspace_root": str(workspace),
        "session_root": str(session),
        "bench_script": str(validators / "bench.sh"),
        "correctness_script": str(validators / "correctness.sh"),
        "bench_timeout": VALIDATOR_SECONDS,
        "baseline_record": {"mean": root_measure["mean"], "runs": root_measure["runs"]},
        "opt_objective": {"metric": "tokens_per_sec_per_gpu", "direction": "max", "bar_pct": root_measure["bar_pct"]},
        "keep_checks": False,
        "round_ab": False,
        "review_gate": False,
        "directives": [*directives_of(backend), *directives],
    }


class Campaign:
    """One campaign's session directory and what it holds."""

    def __init__(self, session: Path) -> None:
        self.session = session
        self.workspace = session / "workspace"
        self.arbor_session = session / "arbor"
        self.runner_config = session / "runner.json"
        self.reference = session / REFERENCE_FILE
        self.root = session / ROOT_FILE
        self.runs = session / "runs"


def _screens(runner: Runner, tree: Path, out: Path) -> tuple[list[float], list[float], list[dict[str, Any]]]:
    """:data:`SCREENS` throughput runs of ``tree``: their tokens/s/GPU, their lengths and their summaries."""

    runs: list[float] = []
    seconds: list[float] = []
    summaries = []
    for n in range(1, SCREENS + 1):
        started = time.time()
        summary = perf(runner, tree, out / f"perf{n}", None)
        if summary["status"] != "ok":
            raise RuntimeError(f"throughput run {n} of {tree} failed: {summary.get('error')}")
        seconds.append(time.time() - started)
        runs.append(float(summary["tokens_per_sec_per_gpu"]))
        summaries.append(summary)
    return runs, seconds, summaries


def _baseline(runs: list[float]) -> dict[str, Any]:
    """The baseline and bar of throughput ``runs``, read as the training rule reads its baselines
    (:class:`DispersionThreshold`, :func:`training_bar_pct`)."""

    threshold = DispersionThreshold(tuple(runs))
    return {"runs": runs, "mean": statistics.fmean(threshold.kept), "bar_pct": training_bar_pct(threshold)}


def measure_root(runner: Runner, tree: Path, out: Path) -> tuple[TrainingBaseline, dict[str, Any]]:
    """The root, measured once for the campaign: :data:`SCREENS` throughput runs and :data:`REFERENCE_RUNS` loss runs.
    Returns the reference a check is held to and what the throughput says: the runs, their mean and the bar
    (:func:`_baseline`), how long a run of each mode took, and for a proxy, the root's estimated peak at the target."""

    runs, perf_seconds, summaries = _screens(runner, tree, out)
    batch = summaries[-1].get("global_batch")
    peaks = [summary["target_peak_gb"] for summary in summaries if "target_peak_gb" in summary]
    curves = []
    loss_seconds: list[float] = []
    for n in range(1, REFERENCE_RUNS + 1):
        started = time.time()
        curves.append(loss_curve(runner.run(tree, LOSS, TrainingJob(()), out / f"loss{n}")))
        loss_seconds.append(time.time() - started)
    perf_seconds_median = statistics.median(perf_seconds)
    steps = (summaries[-1].get("step_ms_median") or 0.0) / 1000 * (summaries[-1].get("train_iters") or 0)
    measured = {
        **_baseline(runs),
        "perf_seconds": perf_seconds_median,
        "loss_seconds": statistics.median(loss_seconds),
        # A run's startup: what its steady steps do not account for (launch, initialization, the first steps' compiles).
        "startup_seconds": max(0.0, perf_seconds_median - steps),
        **({"target_peak_gb": max(peaks)} if peaks else {}),
    }
    return TrainingBaseline.of_runs(curves, batch), measured


def arbor_seconds(budget_seconds: float, elapsed: float, root_measure: dict[str, Any]) -> int:
    """Arbor's share of the campaign's budget: what is left after the setup (``elapsed``), less the final check's time,
    :data:`FINAL_RUNS` throughput runs each of the root and the kept tree and one loss run, at the root's run lengths,
    and :data:`FINAL_MARGIN_SECONDS`. Raises ``ValueError`` when nothing is left."""

    final = 2 * FINAL_RUNS * root_measure["perf_seconds"] + root_measure["loss_seconds"] + FINAL_MARGIN_SECONDS
    seconds = int(budget_seconds - elapsed - final)
    if seconds <= 0:
        raise ValueError(
            f"the budget leaves Arbor no time: {elapsed / 3600:.1f} h of setup and {final / 3600:.1f} h of final check "
            f"in {budget_seconds / 3600:.1f} h"
        )
    return seconds


def plan_exhausted(arbor_session: Path) -> tuple[bool, int]:
    """Whether Arbor ended because every direction of its plan was closed (its exit record's ``done`` with the map
    exhausted), and how many KEEPs the run made."""

    try:
        record = json.loads((arbor_session / "exit.json").read_text())
    except (OSError, ValueError):
        return False, 0
    exhausted = record.get("reason") == "done" and bool((record.get("map") or {}).get("exhausted"))
    return exhausted, int(record.get("keeps") or 0)


def round_notes(arbor_sessions: Sequence[Path]) -> str:
    """What the earlier rounds found, for the next round's agent: each KEEP it booked, and its ledger's dead ends,
    open unknowns and assumptions (Arbor's ``ledger.jsonl``)."""

    kept, dead, open_ = [], [], []
    for session in arbor_sessions:
        try:
            lessons = json.loads((session / "session.json").read_text()).get("lessons", [])
        except (OSError, ValueError):
            lessons = []
        kept += [f"- {row.get('change', '')} ({row.get('metric')})" for row in lessons if row.get("decision") == "KEEP"]
        ledger = session / "ledger.jsonl"
        for line in ledger.read_text().splitlines() if ledger.is_file() else ():
            entry = json.loads(line)
            said = f"- {entry.get('claim', '')}" + (
                f" (revisit if: {entry['revisit_if']})" if entry.get("revisit_if") else ""
            )
            if entry.get("type") == "DEAD_END":
                dead.append(said)
            elif entry.get("type") in ("UNKNOWN", "ASSUMPTION") and entry.get("status") != "closed":
                open_.append(said)
    return "\n".join(
        [
            "# What earlier rounds of this campaign found",
            "",
            "The tree you start from already holds every change below; the directions are dealt again because the "
            "profile moved. Do not redo a kept change or a dead end unless its revisit condition now holds.",
            "",
            "## Kept",
            *(kept or ["- nothing"]),
            "",
            "## Dead ends",
            *(dead or ["- none"]),
            "",
            "## Open unknowns and assumptions",
            *(open_ or ["- none"]),
            "",
        ]
    )


def arbor_spend(arbor_session: Path) -> float:
    """What Arbor's agents spent in the session, in USD (its ``spend.jsonl``)."""

    path = arbor_session / SPEND_FILE
    if not path.is_file():
        return 0.0
    return sum(float(json.loads(line).get("usd") or 0.0) for line in path.read_text().splitlines() if line.strip())


def _profile(runner: Runner, tree: Path, out: Path, gpu_type: str) -> Path | None:
    """The root's profile report for the agent; None when the profile run or its analysis failed (the campaign runs
    without it)."""

    try:
        runner.run(tree, PROFILE, TrainingJob(()), out)
    except RunFailed as failed:
        logger.warning("the root's profile run failed (%s): the campaign runs without the host's profile", failed)
        return None
    kept = out / PROFILE
    trace = next((kept / name for name in TRACE_FILES if (kept / name).is_file()), None)
    if trace is None:
        logger.warning("the root's profile run left no trace under %s", kept)
        return None
    report = profile_report(trace, kept / "tracelens", gpu_type)
    path = kept / "profile.md"
    path.write_text(report.render())
    return path


def _final(runner: Runner, campaign: Campaign, root: str, reference: TrainingBaseline) -> dict[str, Any]:
    """The kept tree against the root: :data:`FINAL_RUNS` throughput runs of each, interleaved on the same node, and
    the kept tree's check."""

    root_tree = campaign.session / "root-tree"
    if not root_tree.exists():
        _git(campaign.workspace, "worktree", "add", "-q", "--detach", str(root_tree), root)
        if (campaign.workspace / ".rgpu.yaml").is_file():
            shutil.copy2(campaign.workspace / ".rgpu.yaml", root_tree / ".rgpu.yaml")
    readings: dict[str, list[float]] = {"root": [], "kept": []}
    out = campaign.runs / "final"
    for n in range(1, FINAL_RUNS + 1):
        for name, tree in (("root", root_tree), ("kept", campaign.workspace)):
            summary = perf(runner, tree, out / f"{name}{n}", reference)
            if summary["status"] == "ok":
                readings[name].append(float(summary["tokens_per_sec_per_gpu"]))
    checked = check(runner, campaign.workspace, out / "check", reference)
    means = {name: statistics.fmean(values) if values else None for name, values in readings.items()}
    root_mean, kept_mean = means["root"], means["kept"]
    gain = 100.0 * (kept_mean / root_mean - 1.0) if root_mean and kept_mean else None
    patch = _git(campaign.workspace, "diff", root, "HEAD", "--", ".", ":(exclude)arbor")
    (campaign.session / "final.patch").write_text(patch + "\n" if patch else "")
    return {
        "readings": readings,
        "means": means,
        "gain_pct": gain,
        "check": checked,
        "kept": _git(campaign.workspace, "rev-parse", "HEAD"),
    }


def run_campaign(options: argparse.Namespace) -> int:
    backend = training_backend(options.framework)
    campaign = Campaign(options.session.resolve())
    campaign.session.mkdir(parents=True, exist_ok=True)
    if not campaign.workspace.exists():
        root = flatten_checkout(options.checkout.resolve(), campaign.workspace, options.nested)
    else:
        root = _git(campaign.workspace, "rev-list", "--max-parents=0", "HEAD")
    config = RunnerConfig(
        framework=options.framework,
        cluster=options.rgpu_cluster,
        record=str(campaign.session / "rgpu_session"),
        owner=f"hyperloom-arbor-{campaign.session.name}",
        bench=str(options.bench.resolve()),
        root=root,
        account=options.rgpu_account,
        hours=options.rgpu_hours,
        envs=dict(env.split("=", 1) for env in options.env),
        memory_gb=options.memory_gb,
    )
    config.dump(campaign.runner_config)
    transport = transport_of(config, campaign.session)
    runner = Runner(config, transport, campaign.session)
    started = time.time()
    try:
        transport.start()
        if not campaign.root.exists():
            for mode in (PERF, LOSS):
                # A cold container compiles and tunes its kernels in its first runs of each mode: discarded.
                try:
                    runner.run(campaign.workspace, mode, TrainingJob((), {"HL_ITERS": "10"}), campaign.runs / "warmup")
                except RunFailed as failed:
                    logger.warning("the %s warm-up run failed: %s", mode, failed)
            reference, measured = measure_root(runner, campaign.workspace, campaign.runs / "root")
            campaign.reference.write_text(json.dumps(reference.to_document(), indent=1) + "\n")
            campaign.root.write_text(json.dumps(measured, indent=1) + "\n")
        reference = TrainingBaseline.from_document(json.loads(campaign.reference.read_text()))
        root_measure = json.loads(campaign.root.read_text())
        if "target_peak_gb" in root_measure:
            # From here on a candidate's estimated peak at the target is held to the root's (runner.perf).
            config = dataclasses.replace(config, root_target_gb=root_measure["target_peak_gb"])
            config.dump(campaign.runner_config)
            runner = Runner(config, transport, campaign.session)
        profile = campaign.runs / PROFILE / PROFILE / "profile.md"
        if not profile.is_file():
            profile = _profile(runner, campaign.workspace, campaign.runs / PROFILE, options.gpu_type)
        arbor_root = options.arbor.resolve()
        command = f"{sys.executable} -m hyperloom_multibranch.training.runner --config {campaign.runner_config}"
        env = {
            **os.environ,
            "ARBOR_TRAINING_RUN": command,
            "ARBOR_ROOT": str(arbor_root),
            "ARBOR_SETTINGS": "/dev/null",
        }
        sessions: list[Path] = []
        baseline, notes, codes = root_measure, None, []
        for number in range(1, MAX_ROUNDS + 1):
            session = campaign.arbor_session if number == 1 else campaign.session / f"arbor-r{number}"
            sessions.append(session)
            cfg = arbor_config(
                workspace=campaign.workspace,
                session=session,
                root=_git(campaign.workspace, "rev-parse", "HEAD"),
                seconds=arbor_seconds(options.hours * 3600, time.time() - started, root_measure),
                backend=backend,
                validators=arbor_root / "packs" / PACK / "validator",
                profile=profile,
                goal=options.goal,
                root_measure=baseline,
                notes=notes,
                directives=options.directive,
            )
            cfg_path = campaign.session / ("arbor.json" if number == 1 else f"arbor-r{number}.json")
            cfg_path.write_text(json.dumps(cfg, indent=1) + "\n")
            with open(campaign.session / "arbor.log", "ab") as log:
                ended = subprocess.run(
                    [sys.executable, "-m", "arbor", "run", "--config", str(cfg_path)],
                    cwd=arbor_root,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            codes.append(ended.returncode)
            logger.info("arbor round %s ended with exit code %s", number, ended.returncode)
            exhausted, keeps = plan_exhausted(session)
            if not exhausted or not keeps or number == MAX_ROUNDS:
                break
            try:
                left = arbor_seconds(options.hours * 3600, time.time() - started, root_measure)
            except ValueError:
                break
            if left < MIN_ROUND_SECONDS:
                break
            # The plan ran out with time left: the next round starts from the kept tree, measured and profiled anew,
            # with what this one found as its notes.
            out = campaign.runs / f"round{number + 1}"
            runs, _, _ = _screens(runner, campaign.workspace, out / "screens")
            baseline = {**root_measure, **_baseline(runs)}
            profile = _profile(runner, campaign.workspace, out / PROFILE, options.gpu_type) or profile
            notes = campaign.session / f"notes-r{number + 1}.md"
            notes.write_text(round_notes(sessions))
            logger.info(
                "arbor round %s closed its plan with %s KEEPs: round %s starts from %s",
                number,
                keeps,
                number + 1,
                baseline["mean"],
            )
        final = _final(runner, campaign, root, reference)
        final["arbor_exits"] = codes
        final["rounds"] = len(sessions)
        final["llm_usd"] = sum(arbor_spend(session) for session in sessions)
        final["hours"] = (time.time() - started) / 3600
        (campaign.session / "final.json").write_text(json.dumps(final, indent=1) + "\n")
        print(json.dumps(final))
        return 0
    finally:
        transport.close()


def detach(log: Path) -> bool:
    """Run the rest of this process in a session of its own, its output appended to ``log`` and its id in
    ``launcher.pid`` beside it; the caller's process says where and returns False, the detached one returns True."""

    log.parent.mkdir(parents=True, exist_ok=True)
    if os.fork():
        print(json.dumps({"log": str(log), "pid_file": str(log.with_name("launcher.pid"))}))
        return False
    os.setsid()
    if os.fork():
        os._exit(0)
    log.with_name("launcher.pid").write_text(f"{os.getpid()}\n")
    with open(os.devnull) as null:
        os.dup2(null.fileno(), 0)
    with open(log, "ab") as out:
        os.dup2(out.fileno(), 1)
        os.dup2(out.fileno(), 2)
    return True


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m hyperloom_multibranch.training.arbor", description=__doc__)
    parser.add_argument("--session", type=Path, required=True, help="the campaign's session directory")
    parser.add_argument("--checkout", type=Path, required=True, help="the Primus checkout, laid out as the backend's")
    parser.add_argument("--nested", nargs="*", default=["third_party/Megatron-LM", "third_party/Primus-Turbo"])
    parser.add_argument("--framework", default="primus", choices=("primus", "primus_maxtext"))
    parser.add_argument("--bench", type=Path, required=True, help="the bench script's directory (an example's)")
    parser.add_argument("--arbor", type=Path, required=True, help="the Arbor checkout")
    parser.add_argument("--rgpu-cluster", default="", help="the cluster; empty: this machine")
    parser.add_argument("--rgpu-account", default="")
    parser.add_argument("--rgpu-hours", type=float, default=None, help="the allocation's length; default the cluster's")
    parser.add_argument("--gpu-type", default="MI325X")
    parser.add_argument(
        "--hours", type=float, default=6.0, help="the campaign's whole budget, setup and final included"
    )
    parser.add_argument("--goal", default="training throughput")
    parser.add_argument("--env", action="append", default=[], help="NAME=VALUE every run is given (HL_CONFIG, ...)")
    parser.add_argument(
        "--memory-gb",
        type=float,
        default=0.0,
        help="for a proxy of a larger target (HL_SCALE_ARGS, HL_TARGET_NODES): the target GPU's memory, which a "
        "candidate's estimated peak there is held to",
    )
    parser.add_argument("--directive", action="append", default=[], help="a host rule every agent reads")
    parser.add_argument("--foreground", action="store_true", help="stay attached to this shell")
    options = parser.parse_args(argv)
    if not options.foreground and not detach(options.session.resolve() / "launcher.log"):
        return 0
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return run_campaign(options)


if __name__ == "__main__":
    sys.exit(main())
