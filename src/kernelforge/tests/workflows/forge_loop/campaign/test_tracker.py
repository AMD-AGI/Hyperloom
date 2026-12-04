"""Tests for experiment tracker."""

import json
import tempfile

import pytest

from kernelforge.workflows.forge_loop.campaign.schema import CampaignSegment, ExperimentSubject
from kernelforge.workflows.forge_loop.campaign.experiment import ExperimentTracker

from kernelforge.tests.workflows.forge_loop._experiment_records import persisted_experiments


def test_create_experiment_rejects_path_like_id():
    with tempfile.TemporaryDirectory() as tmpdir:
        tracker = ExperimentTracker(tmpdir)

        with pytest.raises(ValueError):
            tracker.create(ExperimentSubject(task_id="test"), experiment_id="../escape")


def test_log_iteration():
    with tempfile.TemporaryDirectory() as tmpdir:
        tracker = ExperimentTracker(tmpdir)
        exp = tracker.create(ExperimentSubject(task_id="test", backend="ck"))

        it = tracker.log_iteration(
            exp.experiment_id,
            config={"BLOCK_M": 128, "BLOCK_N": 128},
            snr_db=35.0,
            wall_ms=1.5,
            vgpr=240,
            decision="Try BLOCK_K=128",
        )
        assert it.iteration_id == 1
        assert it.snr_db == 35.0

        # Log another iteration
        it2 = tracker.log_iteration(
            exp.experiment_id,
            config={"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 128},
            snr_db=34.5,
            wall_ms=1.2,
            decision="Improved. Try num_stages=3",
        )
        assert it2.iteration_id == 2

        # Verify persistence
        loaded = tracker.get(exp.experiment_id)
        assert len(loaded.iterations) == 2
        assert loaded.iterations[1].wall_ms == 1.2


def test_create_child_segment_links_parent_and_interrupts_abandoned_run(tmp_path):
    tracker = ExperimentTracker(tmp_path)
    parent = tracker.create_segment(
        CampaignSegment(campaign_id="campaign-1", segment_index=1), ExperimentSubject(task_id="gemm")
    )

    child = tracker.create_segment(
        CampaignSegment(campaign_id="campaign-1", segment_index=2, parent_experiment_id=parent.experiment_id),
        ExperimentSubject(task_id="gemm"),
    )

    reloaded_parent = tracker.get(parent.experiment_id)
    assert reloaded_parent.status == "interrupted"
    assert reloaded_parent.ended_at
    assert child.parent_experiment_id == parent.experiment_id
    assert child.segment_index == 2
    assert child.status == "running"


def test_create_segment_crash_retry_reuses_persisted_child(tmp_path):
    tracker = ExperimentTracker(tmp_path)
    parent = tracker.create_segment(
        CampaignSegment(campaign_id="campaign-1", segment_index=1), ExperimentSubject(task_id="gemm")
    )
    child = tracker.create_segment(
        CampaignSegment(campaign_id="campaign-1", segment_index=2, parent_experiment_id=parent.experiment_id),
        ExperimentSubject(task_id="gemm"),
    )
    parent_ended_at = tracker.get(parent.experiment_id).ended_at
    (tmp_path / "unrelated.json").write_text("{not valid json")

    retried = tracker.create_segment(
        CampaignSegment(campaign_id="campaign-1", segment_index=2, parent_experiment_id=parent.experiment_id),
        ExperimentSubject(task_id="gemm"),
    )

    assert retried.experiment_id == child.experiment_id
    assert tracker.get(parent.experiment_id).ended_at == parent_ended_at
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


def test_mark_complete_is_idempotent_and_fires_callbacks_once(tmp_path):
    tracker = ExperimentTracker(tmp_path)
    completed = []
    tracker.on_complete(lambda exp: completed.append(exp.experiment_id))
    exp = tracker.create(ExperimentSubject(task_id="gemm"))

    first = tracker.mark_complete(exp.experiment_id)
    second = tracker.mark_complete(exp.experiment_id)

    assert first.status == "completed"
    assert first.ended_at
    assert second.ended_at == first.ended_at
    assert completed == [exp.experiment_id]


def test_mark_interrupted_is_idempotent_and_does_not_overwrite_completion(tmp_path):
    tracker = ExperimentTracker(tmp_path)
    exp = tracker.create(ExperimentSubject(task_id="gemm"))

    first = tracker._mark_interrupted_locked(tracker.get(exp.experiment_id))
    second = tracker._mark_interrupted_locked(tracker.get(exp.experiment_id))
    assert first.status == "interrupted"
    assert second.ended_at == first.ended_at

    completed = tracker.create(ExperimentSubject(task_id="completed"))
    tracker.mark_complete(completed.experiment_id)
    tracker._mark_interrupted_locked(tracker.get(completed.experiment_id))
    assert tracker.get(completed.experiment_id).status == "completed"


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
    exp = tracker.create(ExperimentSubject(task_id="test"), experiment_id="hyperloom")
    checkpoint = {"state": "best_committed", "best_commit": "abc123"}
    tracker.set_checkpoint(exp.experiment_id, checkpoint)

    tracker.set_checkpoint(exp.experiment_id, {})

    # An empty payload must not erase the recovery anchor an owner reads back.
    assert tracker.get(exp.experiment_id).checkpoint == checkpoint
