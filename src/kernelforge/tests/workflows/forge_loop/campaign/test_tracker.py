"""Tests for experiment tracker."""

import json
import multiprocessing
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

from kernelforge.workflows.forge_loop.campaign.schema import CampaignSegment
from kernelforge.workflows.forge_loop.campaign.experiment import ExperimentTracker

from kernelforge.tests.workflows.forge_loop._experiment_records import persisted_experiments
from kernelforge.tests.conftest import SRC_ROOT


def _count_iterations_worker(
    experiments_dir,
    experiment_id,
    count,
    ready_queue,
    start_event,
):
    tracker = ExperimentTracker(experiments_dir)
    save = tracker._save

    def delayed_save(experiment):
        time.sleep(0.01)
        save(experiment)

    tracker._save = delayed_save
    ready_queue.put(True)
    start_event.wait()
    for _ in range(count):
        tracker.count_iteration(experiment_id)


def _create_segment_worker(
    experiments_dir,
    campaign_id,
    segment_index,
    parent_experiment_id,
    ready_queue,
    start_event,
    result_queue,
):
    tracker = ExperimentTracker(experiments_dir)
    save = tracker._save

    def delayed_save(experiment):
        if experiment.segment_index == segment_index:
            time.sleep(0.05)
        save(experiment)

    tracker._save = delayed_save
    ready_queue.put(True)
    start_event.wait()
    segment = tracker.create_segment(
        CampaignSegment(
            campaign_id=campaign_id, segment_index=segment_index, parent_experiment_id=parent_experiment_id
        ),
    )
    result_queue.put(segment.experiment_id)


def test_create_experiment():
    with tempfile.TemporaryDirectory() as tmpdir:
        tracker = ExperimentTracker(tmpdir)
        exp = tracker.create(baseline_wall_ms=2.0)
        assert exp.experiment_id
        assert tracker.get(exp.experiment_id).baseline_wall_ms == 2.0
        assert (Path(tmpdir) / f"{exp.experiment_id}.json").exists()


def test_create_experiment_with_caller_owned_id():
    with tempfile.TemporaryDirectory() as tmpdir:
        tracker = ExperimentTracker(tmpdir)

        exp = tracker.create(experiment_id="hyperloom")

        assert exp.experiment_id == "hyperloom"
        assert (Path(tmpdir) / "hyperloom.json").exists()


def test_set_checkpoint_persists_best_commit():
    with tempfile.TemporaryDirectory() as tmpdir:
        tracker = ExperimentTracker(tmpdir)
        exp = tracker.create(experiment_id="hyperloom")
        checkpoint = {
            "state": "best_committed",
            "best_commit": "abc123",
            "best_ms": 0.9,
        }

        tracker.set_checkpoint(exp.experiment_id, checkpoint)

        assert tracker.get(exp.experiment_id).checkpoint == checkpoint


def test_create_experiment_rejects_path_like_id():
    with tempfile.TemporaryDirectory() as tmpdir:
        tracker = ExperimentTracker(tmpdir)

        with pytest.raises(ValueError):
            tracker.create(experiment_id="../escape")


def test_count_iteration():
    with tempfile.TemporaryDirectory() as tmpdir:
        tracker = ExperimentTracker(tmpdir)
        exp = tracker.create()

        tracker.count_iteration(exp.experiment_id)
        tracker.count_iteration(exp.experiment_id)

        assert tracker.get(exp.experiment_id).iteration_count == 2


def test_create_segment_persists_directly_in_experiments_root(tmp_path):
    tracker = ExperimentTracker(tmp_path)

    segment = tracker.create_segment(CampaignSegment(campaign_id="campaign-1", segment_index=1))

    assert segment.campaign_id == "campaign-1"
    assert segment.segment_index == 1
    assert segment.parent_experiment_id == ""
    assert segment.status == "running"
    assert segment.started_at
    assert (tmp_path / f"{segment.experiment_id}.json").is_file()
    assert list(tmp_path.glob("*.json")) == [tmp_path / f"{segment.experiment_id}.json"]


def test_create_child_segment_links_parent_and_interrupts_abandoned_run(tmp_path):
    tracker = ExperimentTracker(tmp_path)
    parent = tracker.create_segment(CampaignSegment(campaign_id="campaign-1", segment_index=1))

    child = tracker.create_segment(
        CampaignSegment(campaign_id="campaign-1", segment_index=2, parent_experiment_id=parent.experiment_id),
    )

    reloaded_parent = tracker.get(parent.experiment_id)
    assert reloaded_parent.status == "interrupted"
    assert child.parent_experiment_id == parent.experiment_id
    assert child.segment_index == 2
    assert child.status == "running"


def test_create_segment_crash_retry_reuses_persisted_child(tmp_path):
    tracker = ExperimentTracker(tmp_path)
    parent = tracker.create_segment(CampaignSegment(campaign_id="campaign-1", segment_index=1))
    child = tracker.create_segment(
        CampaignSegment(campaign_id="campaign-1", segment_index=2, parent_experiment_id=parent.experiment_id),
    )
    (tmp_path / "unrelated.json").write_text("{not valid json")

    retried = tracker.create_segment(
        CampaignSegment(campaign_id="campaign-1", segment_index=2, parent_experiment_id=parent.experiment_id),
    )

    assert retried.experiment_id == child.experiment_id
    assert tracker.get(parent.experiment_id).status == "interrupted"
    matching_segments = [
        experiment
        for experiment in persisted_experiments(tracker.dir)
        if experiment.campaign_id == "campaign-1" and experiment.segment_index == 2
    ]
    assert [experiment.experiment_id for experiment in matching_segments] == [child.experiment_id]


def test_create_segment_retry_rejects_parent_mismatch(tmp_path):
    tracker = ExperimentTracker(tmp_path)
    parent = tracker.create_segment(CampaignSegment(campaign_id="campaign-1", segment_index=1))
    child = tracker.create_segment(
        CampaignSegment(campaign_id="campaign-1", segment_index=2, parent_experiment_id=parent.experiment_id)
    )

    with pytest.raises(ValueError, match="parent_experiment_id mismatch"):
        tracker.create_segment(
            CampaignSegment(campaign_id="campaign-1", segment_index=2, parent_experiment_id="different-parent")
        )

    matching_segments = [
        experiment
        for experiment in persisted_experiments(tracker.dir)
        if experiment.campaign_id == "campaign-1" and experiment.segment_index == 2
    ]
    assert [experiment.experiment_id for experiment in matching_segments] == [child.experiment_id]


def test_create_child_segment_rejects_broken_lineage(tmp_path):
    tracker = ExperimentTracker(tmp_path)
    parent = tracker.create_segment(CampaignSegment(campaign_id="campaign-1", segment_index=1))

    with pytest.raises(ValueError, match="campaign mismatch"):
        tracker.create_segment(
            CampaignSegment(campaign_id="campaign-2", segment_index=2, parent_experiment_id=parent.experiment_id)
        )

    with pytest.raises(ValueError, match="segment index"):
        tracker.create_segment(
            CampaignSegment(campaign_id="campaign-1", segment_index=3, parent_experiment_id=parent.experiment_id)
        )


def test_mark_complete_is_idempotent(tmp_path):
    tracker = ExperimentTracker(tmp_path)
    exp = tracker.create()

    first = tracker.mark_complete(exp.experiment_id)
    second = tracker.mark_complete(exp.experiment_id)

    assert first.status == "completed"
    assert second.status == "completed"


def test_mark_interrupted_is_idempotent_and_does_not_overwrite_completion(tmp_path):
    tracker = ExperimentTracker(tmp_path)
    exp = tracker.create()

    first = tracker._mark_interrupted_locked(tracker.get(exp.experiment_id))
    second = tracker._mark_interrupted_locked(tracker.get(exp.experiment_id))
    assert first.status == "interrupted"
    assert second.status == "interrupted"

    completed = tracker.create()
    tracker.mark_complete(completed.experiment_id)
    tracker._mark_interrupted_locked(tracker.get(completed.experiment_id))
    assert tracker.get(completed.experiment_id).status == "completed"


def test_experiment_save_is_atomic(tmp_path, monkeypatch):
    tracker = ExperimentTracker(tmp_path)
    exp = tracker.create()

    def fail_replace(src, dst):
        raise OSError("simulated replace failure")

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(OSError, match="simulated replace failure"):
        tracker.set_baseline(exp.experiment_id, 1.25)

    assert tracker.get(exp.experiment_id).baseline_wall_ms is None
    assert list(tmp_path.glob(".experiment.*.tmp")) == []


def test_concurrent_processes_preserve_all_counted_iterations(tmp_path):
    tracker = ExperimentTracker(tmp_path)
    exp = tracker.create()
    process_count = 4
    iterations_per_process = 8
    context = multiprocessing.get_context("spawn")
    ready_queue = context.Queue()
    start_event = context.Event()
    processes = [
        context.Process(
            target=_count_iterations_worker,
            args=(
                tmp_path,
                exp.experiment_id,
                iterations_per_process,
                ready_queue,
                start_event,
            ),
        )
        for _ in range(process_count)
    ]

    for process in processes:
        process.start()
    for _ in processes:
        ready_queue.get(timeout=10)
    start_event.set()
    for process in processes:
        process.join(timeout=15)
        assert process.exitcode == 0

    assert tracker.get(exp.experiment_id).iteration_count == process_count * iterations_per_process


def test_concurrent_processes_create_one_campaign_segment(tmp_path):
    tracker = ExperimentTracker(tmp_path)
    parent = tracker.create_segment(CampaignSegment(campaign_id="campaign-1", segment_index=1))
    process_count = 4
    context = multiprocessing.get_context("spawn")
    ready_queue = context.Queue()
    start_event = context.Event()
    result_queue = context.Queue()
    processes = [
        context.Process(
            target=_create_segment_worker,
            args=(
                tmp_path,
                "campaign-1",
                2,
                parent.experiment_id,
                ready_queue,
                start_event,
                result_queue,
            ),
        )
        for _ in range(process_count)
    ]

    for process in processes:
        process.start()
    for _ in processes:
        ready_queue.get(timeout=10)
    start_event.set()
    for process in processes:
        process.join(timeout=15)
        assert process.exitcode == 0

    experiment_ids = [result_queue.get(timeout=5) for _ in processes]
    assert len(set(experiment_ids)) == 1
    matching_segments = [
        experiment
        for experiment in persisted_experiments(tracker.dir)
        if experiment.campaign_id == "campaign-1" and experiment.segment_index == 2
    ]
    assert [experiment.experiment_id for experiment in matching_segments] == [experiment_ids[0]]


def test_concurrent_subprocess_updates_preserve_fields(tmp_path):
    tracker = ExperimentTracker(tmp_path)
    exp = tracker.create_segment(CampaignSegment(campaign_id="campaign-1", segment_index=1))
    gate = tmp_path / "start"
    script = """
import sys
import time
from pathlib import Path

from kernelforge.workflows.forge_loop.campaign.schema import CampaignSegment
from kernelforge.workflows.forge_loop.campaign.experiment import ExperimentTracker

experiments_dir, experiment_id, operation, ready_path, gate_path = sys.argv[1:]
tracker = ExperimentTracker(experiments_dir)
save = tracker._save

def delayed_save(experiment):
    time.sleep(0.1)
    save(experiment)

tracker._save = delayed_save

Path(ready_path).touch()
gate = Path(gate_path)
while not gate.exists():
    time.sleep(0.001)

if operation == "usage":
    tracker.set_llm_usage(experiment_id, {"input_tokens": 17})
elif operation == "kb":
    tracker.set_kb_experience(experiment_id, {"read": "hit"})
elif operation == "baseline":
    tracker.set_baseline(experiment_id, 1.25)
elif operation == "complete":
    tracker.mark_complete(experiment_id)
elif operation == "segment":
    tracker.create_segment(
        CampaignSegment(campaign_id="campaign-1", segment_index=2, parent_experiment_id=experiment_id)
    )
else:
    raise AssertionError(f"unknown operation: {operation}")
"""
    operations = ["usage", "kb", "baseline", "complete", "complete", "complete", "segment"]
    env = os.environ.copy()
    src_dir = SRC_ROOT
    env["PYTHONPATH"] = os.pathsep.join(path for path in (str(src_dir), env.get("PYTHONPATH", "")) if path)
    ready_paths = [tmp_path / f"ready-{index}" for index in range(len(operations))]
    processes = [
        subprocess.Popen(
            [
                sys.executable,
                "-c",
                script,
                str(tmp_path),
                exp.experiment_id,
                operation,
                str(ready_paths[index]),
                str(gate),
            ],
            cwd=tmp_path,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for index, operation in enumerate(operations)
    ]

    deadline = time.monotonic() + 10
    while not all(path.exists() for path in ready_paths):
        exited = [process for process in processes if process.poll() is not None]
        if exited:
            stdout, stderr = exited[0].communicate()
            pytest.fail(f"subprocess exited before synchronization:\n{stdout}\n{stderr}")
        if time.monotonic() >= deadline:
            pytest.fail("subprocesses did not reach the synchronization point")
        time.sleep(0.01)
    gate.touch()

    for process in processes:
        stdout, stderr = process.communicate(timeout=15)
        assert process.returncode == 0, f"{stdout}\n{stderr}"

    loaded = tracker.get(exp.experiment_id)
    assert loaded.llm_usage == {"input_tokens": 17}
    assert loaded.kb_experience == {"read": "hit"}
    assert loaded.baseline_wall_ms == 1.25
    assert loaded.status in {"completed", "interrupted"}


def test_create_segment_rejects_an_unusable_campaign_or_index(tmp_path):
    tracker = ExperimentTracker(tmp_path)

    with pytest.raises(ValueError, match="campaign_id is required"):
        tracker.create_segment(CampaignSegment(campaign_id="   ", segment_index=1))

    with pytest.raises(ValueError, match="segment index must be at least 1"):
        tracker.create_segment(CampaignSegment(campaign_id="campaign-1", segment_index=0))

    with pytest.raises(ValueError, match="must be 1 when no parent"):
        tracker.create_segment(CampaignSegment(campaign_id="campaign-1", segment_index=2))

    # A rejected request must leave no half-created segment behind.
    assert list(tmp_path.glob("*.json")) == []


def test_segment_lookup_ignores_unreadable_and_non_experiment_json(tmp_path):
    tracker = ExperimentTracker(tmp_path)
    (tmp_path / "corrupt.json").write_text("{not valid json")
    (tmp_path / "not_an_experiment.json").write_text(json.dumps([{"campaign_id": "campaign-1", "segment_index": 1}]))

    segment = tracker.create_segment(CampaignSegment(campaign_id="campaign-1", segment_index=1))

    # A stray file that merely looks like a match must not be adopted as one.
    assert segment.campaign_id == "campaign-1"
    assert segment.segment_index == 1
    assert (tmp_path / f"{segment.experiment_id}.json").is_file()


def test_set_checkpoint_ignores_an_empty_payload(tmp_path):
    tracker = ExperimentTracker(tmp_path)
    exp = tracker.create(experiment_id="hyperloom")
    checkpoint = {"state": "best_committed", "best_commit": "abc123"}
    tracker.set_checkpoint(exp.experiment_id, checkpoint)

    tracker.set_checkpoint(exp.experiment_id, {})

    # An empty payload must not erase the recovery anchor an owner reads back.
    assert tracker.get(exp.experiment_id).checkpoint == checkpoint
