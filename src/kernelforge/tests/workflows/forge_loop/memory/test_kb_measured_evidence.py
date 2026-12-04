"""KB integrity: rank on measured evidence and write measurements back."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from kernelforge.config import Config
from kernelforge.workflows.forge_loop.memory import knowledge_integration as integration
from kernelforge.workflows.forge_loop.memory import kb_warmstart as warmstart
from kernelforge.knowledge.kb_store import writer as sink
from kernelforge.config import KnowledgeConfig
from kernelforge.knowledge.kb_store.config import knowledge_config_from_runtime
from kernelforge.knowledge.kb_store.record_store import (
    LocalRewriteRecords,
    RewriteCandidate,
    RewriteRecordError,
)

from kernelforge.knowledge.kb_store.identity.run import LoopKernel
from kernelforge.workflows.forge_loop.memory.kb_warmstart import WarmStartHarness

PRODUCER_KERNEL_PATH = Path("packages/src/aiter_meta/ops/triton/deterministic_kernel.py")
CONSUMER_KERNEL_PATH = Path("src/aiter/ops/triton/deterministic_kernel.py")

PRISTINE_SOURCE = """\
import triton

BLOCK_SIZE = 32

@triton.jit
def deterministic_kernel(x):
    return x
"""

#: The revision whose claim survives measurement (10.0 / 5.0 == 2.0x).
HONEST_SOURCE = PRISTINE_SOURCE.replace("BLOCK_SIZE = 32", "BLOCK_SIZE = 64")
#: The revision whose claim collapses under measurement (10.0 / 8.0 == 1.25x).
INFLATED_SOURCE = PRISTINE_SOURCE.replace("BLOCK_SIZE = 32", "BLOCK_SIZE = 128")

#: Two further revisions, used only to fill a candidate field past the bound.
WIDE_SOURCE = PRISTINE_SOURCE.replace("BLOCK_SIZE = 32", "BLOCK_SIZE = 256")
WIDEST_SOURCE = PRISTINE_SOURCE.replace("BLOCK_SIZE = 32", "BLOCK_SIZE = 512")

#: A revision published after the field was already measured (10.0 / 4.0 == 2.5x).
BEST_SOURCE = PRISTINE_SOURCE.replace("BLOCK_SIZE = 32", "BLOCK_SIZE = 16")

#: The revision that wins the per-case mean and loses the suite (see
#: ``_DRIVER_CASE_MS``).
LOPSIDED_SOURCE = PRISTINE_SOURCE.replace("BLOCK_SIZE = 32", "BLOCK_SIZE = 8")

#: The revision that is slower than pristine (10.0 / 12.5 == 0.8x), so it misses
#: the keep threshold outright instead of losing on the suite total.
SLOWER_SOURCE = PRISTINE_SOURCE.replace("BLOCK_SIZE = 32", "BLOCK_SIZE = 1024")

#: Per-case wall clock the two-case driver double reports for each revision. The lopsided revision speeds one cheap
#: case up fourfold and lets the expensive case slip to 0.8x, which averages to 2.4x while the suite total rises from
#: 101.0 ms to 125.25 ms.
_DRIVER_CASE_MS = {
    "BLOCK_SIZE = 8": {"case-cheap": 0.25, "case-expensive": 125.0},
    "BLOCK_SIZE = 4": {"case-cheap": 0.5, "case-expensive": 50.0},
    "BLOCK_SIZE = 32": {"case-cheap": 1.0, "case-expensive": 100.0},
}

#: Wall clock the driver double reports for each revision of the kernel.
_DRIVER_MS = {
    "BLOCK_SIZE = 16": 4.0,
    "BLOCK_SIZE = 512": 6.0,
    "BLOCK_SIZE = 256": 7.0,
    "BLOCK_SIZE = 128": 8.0,
    "BLOCK_SIZE = 64": 5.0,
    "BLOCK_SIZE = 32": 10.0,
    "BLOCK_SIZE = 1024": 12.5,
}

SUMMARY = {
    "category": "elementwise",
    "strategy": "widen the deterministic block",
    "recipe": "Raise BLOCK_SIZE.",
    "lessons": "Wider blocks are not always faster.",
}

#: No framework version is observable here, and one word says so: ``unspecified``
#: was one of the several spellings this dimension used to carry for that.
CANONICAL_ID = "kernel:forge-loop:deterministic:aiter:unknown:triton:mi355x"

#: Set per test by the autouse fixture; producer and consumer share one store.
_KNOWLEDGE_ROOT: Path | None = None


def _run_config() -> Config:
    knowledge = KnowledgeConfig.from_env({}, mode="local", local_root=_KNOWLEDGE_ROOT)
    return Config.from_env(
        workspace=str(_KNOWLEDGE_ROOT),
        gpu_target="gfx950",
        gpu_type="mi355x",
        knowledge_config=knowledge,
        agent_precheck=False,
    )


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _initialize_workspace(root: Path, name: str, kernel_path: Path) -> tuple[Path, Path, str]:
    workspace = root / name
    workspace.mkdir()
    _git(workspace, "init", "-b", "main")
    _git(workspace, "config", "user.email", "kb-evidence@example.com")
    _git(workspace, "config", "user.name", "KB Evidence")
    kernel = workspace / kernel_path
    kernel.parent.mkdir(parents=True)
    kernel.write_text(PRISTINE_SOURCE)
    _git(workspace, "add", ".")
    _git(workspace, "commit", "-m", "pristine")
    return workspace, kernel, _git(workspace, "rev-parse", "HEAD")


def _publish_candidate(
    root: Path,
    name: str,
    *,
    optimized_source: str,
    claimed_speedup: float,
) -> dict:
    """Record one producer solution that claims ``claimed_speedup``."""
    workspace, kernel, base = _initialize_workspace(root, name, PRODUCER_KERNEL_PATH)
    kernel.write_text(optimized_source)
    _git(workspace, "add", ".")
    _git(workspace, "commit", "-m", "optimize deterministic kernel")
    patch = subprocess.run(
        ["git", "diff", base, "HEAD"],
        cwd=workspace,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert patch
    status = sink.write_run_experience(
        config=_run_config(),
        kernel=sink.LoopKernel(
            kernel_path=str(kernel), kernel_backend="triton", kernel_source=optimized_source, workspace=str(workspace)
        ),
        outcome=sink.RunOutcome(
            experiment_id=f"producer-{name}",
            gpu_target="gfx950",
            baseline_wall_ms=10.0,
            best_wall_ms=10.0 / claimed_speedup,
            cumulative_diff=patch,
            digest="deterministic producer result",
            mean_case_speedup=claimed_speedup,
        ),
        summary_override=SUMMARY,
    )
    assert status["written"] is True
    assert status["kernel"] == CANONICAL_ID
    return status


def _install_driver_doubles(monkeypatch: pytest.MonkeyPatch, kernel: Path) -> list[float]:
    """Drive correctness and benchmark results from the patched kernel source."""
    measured: list[float] = []

    def benchmark(_driver: str, *_args, **_kwargs) -> dict:
        source = kernel.read_text()
        wall_ms = next(value for marker, value in _DRIVER_MS.items() if marker in source)
        measured.append(wall_ms)
        return {
            "success": True,
            "median_ms": wall_ms,
            "case_times": {"case-1": wall_ms},
        }

    def correctness(_driver: str, _snr_threshold: float) -> bool:
        return "BLOCK_SIZE" in kernel.read_text()

    monkeypatch.setattr(warmstart, "_bench_once", benchmark)
    monkeypatch.setattr(warmstart, "_correctness_once", correctness)
    return measured


def _install_suite_driver_doubles(
    monkeypatch: pytest.MonkeyPatch,
    kernel: Path,
) -> list[float]:
    """Report a two-case suite whose total can disagree with its case mean."""
    measured: list[float] = []

    def benchmark(_driver: str, *_args, **_kwargs) -> dict:
        source = kernel.read_text()
        case_times = next(times for marker, times in _DRIVER_CASE_MS.items() if marker in source)
        total_ms = sum(case_times.values())
        measured.append(total_ms)
        return {
            "success": True,
            "median_ms": total_ms,
            "case_times": dict(case_times),
        }

    def correctness(_driver: str, _snr_threshold: float) -> bool:
        return "BLOCK_SIZE" in kernel.read_text()

    monkeypatch.setattr(warmstart, "_bench_once", benchmark)
    monkeypatch.setattr(warmstart, "_correctness_once", correctness)
    return measured


class _StubClock:
    """A scripted stand-in for the ``time`` module warm start reads.

    ``experience_integration`` consults it only to open and to check the search deadline, so a fixed sequence of
    readings decides exactly which candidate the budget expires on. The last reading is held once the script runs out.
    """

    def __init__(self, readings: list[float]) -> None:
        self._readings = list(readings)

    def monotonic(self) -> float:
        return self._readings.pop(0) if len(self._readings) > 1 else self._readings[0]


def _warm_start(workspace: Path, kernel: Path) -> dict:
    return warmstart.kb_warmstart(
        config=_run_config(),
        kernel=LoopKernel(kernel_path=str(kernel), kernel_backend="triton", workspace=str(workspace)),
        harness=WarmStartHarness(driver="unused-driver.py"),
    )


def _records() -> LocalRewriteRecords:
    return LocalRewriteRecords(knowledge_config_from_runtime(_run_config()).rewrite_root)


def _stored(canonical_id: str = CANONICAL_ID) -> dict[str, RewriteCandidate]:
    """Every recorded candidate for one identity, keyed by session id."""
    return {candidate.session_id: candidate for candidate in _records().candidates(canonical_id, limit=50)}


def _session_id(status: dict) -> str:
    return str(status["session_id"])


def _index_status(workspace: Path, rank: int) -> str:
    line = next(
        line
        for line in (workspace / "forge_experiments" / "kb_references" / "index.md").read_text().splitlines()
        if line.startswith(f"- Rank {rank}:")
    )
    return line.split("status `", 1)[1].rstrip("`")


@pytest.fixture(autouse=True)
def knowledge_root(tmp_path_factory):
    """One empty on-disk store per test, so runs never inherit each other."""
    global _KNOWLEDGE_ROOT
    _KNOWLEDGE_ROOT = tmp_path_factory.mktemp("kb-evidence")
    yield _KNOWLEDGE_ROOT
    _KNOWLEDGE_ROOT = None


def test_local_measured_write_back_fails_loudly_for_an_unknown_session():
    with pytest.raises(RewriteRecordError, match="candidate knowledge"):
        _records().record_measured_speedup(CANONICAL_ID, "never-recorded", 2.0)


def test_warm_start_ranks_a_corrected_record_on_its_measured_value(
    monkeypatch,
    tmp_path,
):
    """The second run must start from the verified winner, at rank 1 and once."""
    _publish_candidate(
        tmp_path,
        "producer-inflated",
        optimized_source=INFLATED_SOURCE,
        claimed_speedup=3.0,
    )
    honest = _publish_candidate(
        tmp_path,
        "producer-honest",
        optimized_source=HONEST_SOURCE,
        claimed_speedup=2.0,
    )
    first_consumer, first_kernel, _first_base = _initialize_workspace(tmp_path, "consumer-first", CONSUMER_KERNEL_PATH)
    _install_driver_doubles(monkeypatch, first_kernel)
    _warm_start(first_consumer, first_kernel)

    second_consumer, second_kernel, _second_base = _initialize_workspace(
        tmp_path, "consumer-second", CONSUMER_KERNEL_PATH
    )
    measured = _install_driver_doubles(monkeypatch, second_kernel)
    warm = _warm_start(second_consumer, second_kernel)

    assert warm["applied"] is True
    assert warm["applied_rank"] == 1
    assert warm["solution_slug"] == honest["solution"]
    assert warm["mean_case_speedup"] == 2.0
    assert measured == [10.0] * 3 + [5.0] * 3
    assert _index_status(second_consumer, 2) == "not_attempted_after_apply"


def test_warm_start_evaluates_a_later_record_that_outclaims_the_leader(
    monkeypatch,
    tmp_path,
):
    """A measured leader must not freeze out records published after it."""
    _publish_candidate(
        tmp_path,
        "producer-honest",
        optimized_source=HONEST_SOURCE,
        claimed_speedup=2.0,
    )
    first_consumer, first_kernel, _first_base = _initialize_workspace(tmp_path, "consumer-first", CONSUMER_KERNEL_PATH)
    _install_driver_doubles(monkeypatch, first_kernel)
    _warm_start(first_consumer, first_kernel)

    best = _publish_candidate(
        tmp_path,
        "producer-best",
        optimized_source=BEST_SOURCE,
        claimed_speedup=2.5,
    )

    second_consumer, second_kernel, _second_base = _initialize_workspace(
        tmp_path, "consumer-second", CONSUMER_KERNEL_PATH
    )
    measured = _install_driver_doubles(monkeypatch, second_kernel)
    warm = _warm_start(second_consumer, second_kernel)

    assert warm["applied"] is True
    assert warm["applied_rank"] == 2
    assert warm["solution_slug"] == best["solution"]
    assert warm["mean_case_speedup"] == 2.5
    assert measured == [10.0] * 3 + [5.0] * 3 + [4.0] * 3


def test_warm_start_does_not_pay_to_measure_a_port_that_lost_badly(
    monkeypatch,
    tmp_path,
):
    """A claim far under the source baseline is not worth a driver trial.

    Records like these exist because a correct port is banked whatever it measured, which is what lets a losing
    operator carry its progress forward. Reading them back is fine; starting a run from one is not.
    """
    _publish_candidate(
        tmp_path,
        "producer-crawling",
        optimized_source=SLOWER_SOURCE,
        claimed_speedup=0.1,
    )
    _publish_candidate(
        tmp_path,
        "producer-limping",
        optimized_source=INFLATED_SOURCE,
        claimed_speedup=0.2,
    )
    consumer, kernel, base = _initialize_workspace(tmp_path, "consumer", CONSUMER_KERNEL_PATH)
    pristine = kernel.read_text()
    measured = _install_driver_doubles(monkeypatch, kernel)

    warm = _warm_start(consumer, kernel)

    # Not a warm start with nothing adopted -- no warm start at all, and the
    # author is not asked to read a port that lost by two orders of magnitude.
    assert warm == {
        "candidate": False,
        "read_reason": "hit",
        "read_error": "",
    }
    assert not (consumer / "forge_experiments" / "kb_references" / "index.md").exists()
    # Nothing was built, so nothing was timed and the workspace is untouched for
    # the agent that follows.
    assert measured == []
    assert kernel.read_text() == pristine
    assert _git(consumer, "rev-parse", "HEAD") == base


def _publish_four_ranked_candidates(tmp_path: Path) -> None:
    """A field of four whose claims all collapse under measurement.

    None is confirmed, so the search never exits early on a reproduced claim and whatever stops it is the bound
    under test.
    """
    for name, source, claim in (
        ("widest", WIDEST_SOURCE, 10.0),
        ("wide", WIDE_SOURCE, 9.0),
        ("inflated", INFLATED_SOURCE, 8.0),
        ("honest", HONEST_SOURCE, 7.0),
    ):
        _publish_candidate(
            tmp_path,
            f"producer-{name}",
            optimized_source=source,
            claimed_speedup=claim,
        )


def test_warm_start_closes_the_field_when_the_search_budget_is_spent(
    monkeypatch,
    tmp_path,
):
    """Wall time is what bounds this search; the candidate count cannot.

    One trial is a compile plus a correctness suite plus a benchmark, minutes on the heaviest kernels, so a
    well-populated identity would spend hours before the agent's first edit. On expiry the best already measured is
    adopted: the search is cut short, not abandoned.
    """
    _publish_four_ranked_candidates(tmp_path)
    monkeypatch.setenv("FORGE_KB_WARMSTART_BUDGET_SEC", "60")
    # Opens the search at t=0 and expires it on the third candidate. Letting real time decide would make the
    # assertions below depend on how fast the machine running them happens to be.
    monkeypatch.setattr(warmstart, "time", _StubClock([0.0, 0.0, 0.0, 61.0]))
    consumer, kernel, _base = _initialize_workspace(tmp_path, "consumer", CONSUMER_KERNEL_PATH)
    measured = _install_driver_doubles(monkeypatch, kernel)

    warm = _warm_start(consumer, kernel)

    # All four were read and shown to the author -- reading is cheap -- but only the two the budget paid for were
    # built and benchmarked.
    assert warm["num_references"] == 4
    assert len(warm["measured_writebacks"]) == 2
    assert measured == [10.0] * 3 + [6.0] * 3 + [7.0] * 3
    assert warm["applied"] is True
    assert warm["applied_rank"] == 1
    assert warm["mean_case_speedup"] == pytest.approx(10.0 / 6.0)
    assert _index_status(consumer, 2) == "rejected:outperformed_by_rank_1"
    # Recorded as unreached rather than as rejected: nothing was learned about either one, and a later run must not
    # read this as a verdict.
    assert _index_status(consumer, 3) == "not_attempted_search_budget"
    assert _index_status(consumer, 4) == "not_attempted_search_budget"
    assert kernel.read_text() == WIDEST_SOURCE
    assert _git(consumer, "status", "--porcelain=v1", "--untracked-files=no") == ""


def test_warm_start_writes_back_a_candidate_that_missed_the_keep_threshold(
    monkeypatch,
    tmp_path,
):
    """A candidate can be measured and rejected without an aggregate regression."""
    slower = _publish_candidate(
        tmp_path,
        "producer-slower",
        optimized_source=SLOWER_SOURCE,
        claimed_speedup=2.0,
    )
    consumer, kernel, base = _initialize_workspace(tmp_path, "consumer", CONSUMER_KERNEL_PATH)
    measured = _install_driver_doubles(monkeypatch, kernel)

    warm = _warm_start(consumer, kernel)

    assert warm["applied"] is False
    assert warm["reference_reason"] == "performance_failed"
    assert _index_status(consumer, 1) == ("rejected:performance_failed (measured 0.800000x recorded)")
    [writeback] = warm["measured_writebacks"]
    assert writeback["rank"] == 1
    assert writeback["solution_slug"] == slower["solution"]
    # The published figure is now the mean of the measurements rather than their minimum, so it carries the mean's
    # rounding rather than a sample's exact value.
    assert writeback["measured_mean_case_speedup"] == pytest.approx(0.8)
    assert writeback["recorded"] is True
    assert writeback["reason"] == ""
    assert _stored()[_session_id(slower)].speedup == 2.0
    assert _stored()[_session_id(slower)].measured_speedup == pytest.approx(0.8)
    # Measured once, then restored: the run starts from pristine.
    assert measured == [10.0] * 3 + [12.5] * 3
    assert warm["keep_baseline_ms"] == 10.0
    assert warm["mean_case_speedup"] == 1.0
    assert kernel.read_text() == PRISTINE_SOURCE
    assert _git(consumer, "rev-parse", "HEAD") == base
    assert _git(consumer, "status", "--porcelain=v1", "--untracked-files=no") == ""


def test_warm_start_reports_a_rejected_candidate_write_back_the_store_refused(
    monkeypatch,
    tmp_path,
):
    """A refusal has to be as visible for a rejected candidate as an adopted one."""
    lopsided = _publish_candidate(
        tmp_path,
        "producer-lopsided",
        optimized_source=LOPSIDED_SOURCE,
        claimed_speedup=3.0,
    )
    consumer, kernel, _base = _initialize_workspace(tmp_path, "consumer", CONSUMER_KERNEL_PATH)
    _install_suite_driver_doubles(monkeypatch, kernel)

    def refuse(*_args, **_kwargs):
        raise RewriteRecordError("store rejected the amendment")

    monkeypatch.setattr(LocalRewriteRecords, "record_measured_speedup", refuse)
    warm = _warm_start(consumer, kernel)

    assert warm["applied"] is False
    assert warm["measured_writebacks"] == [
        {
            "rank": 1,
            "solution_slug": lopsided["solution"],
            "measured_mean_case_speedup": 2.4,
            "recorded": False,
            "reason": "RewriteRecordError: store rejected the amendment",
        },
    ]
    assert integration.kb_read_status(warm)["measured_writeback_failures"] == [
        "RewriteRecordError: store rejected the amendment"
    ]
    assert _index_status(consumer, 1) == ("rejected:aggregate_regression (measured 2.400000x write-back refused)")
    assert _stored()[_session_id(lopsided)].measured_speedup is None
    assert kernel.read_text() == PRISTINE_SOURCE
    assert _git(consumer, "status", "--porcelain=v1", "--untracked-files=no") == ""
