"""Coverage completion tests for the experiment tracker and schema."""

from __future__ import annotations

import json


from kernelforge.workflows.forge_loop.campaign.schema import Experiment
from kernelforge.workflows.forge_loop.campaign.experiment import ExperimentTracker


# ─── ExperimentTracker ───


def test_set_llm_usage_and_kb_experience(tmp_path):
    tracker = ExperimentTracker(tmp_path)
    exp = tracker.create()
    # Empty payloads are no-ops.
    tracker.set_llm_usage(exp.experiment_id, {})
    tracker.set_kb_experience(exp.experiment_id, {})
    assert tracker.get(exp.experiment_id).llm_usage == {}

    tracker.set_llm_usage(exp.experiment_id, {"input_tokens": 5})
    tracker.set_kb_experience(exp.experiment_id, {"selected": "sol_a"})
    loaded = tracker.get(exp.experiment_id)
    assert loaded.llm_usage == {"input_tokens": 5}
    assert loaded.kb_experience == {"selected": "sol_a"}


def test_set_baseline_precedence(tmp_path):
    tracker = ExperimentTracker(tmp_path)
    exp = tracker.create()
    tracker.set_baseline(exp.experiment_id, 2.0)
    assert tracker.get(exp.experiment_id).baseline_wall_ms == 2.0
    # Existing baseline is not overwritten.
    tracker.set_baseline(exp.experiment_id, 9.0)
    assert tracker.get(exp.experiment_id).baseline_wall_ms == 2.0


def test_get_missing_raises(tmp_path):
    import pytest

    tracker = ExperimentTracker(tmp_path)
    with pytest.raises(FileNotFoundError):
        tracker.get("does_not_exist")


def test_experiment_to_from_dict_roundtrip():
    exp = Experiment(experiment_id="e", baseline_wall_ms=2.0, iteration_count=1)
    d = exp.to_dict()
    json.dumps(d)
    restored = Experiment.from_dict({**d, "unknown_field": 1})
    assert restored == exp
