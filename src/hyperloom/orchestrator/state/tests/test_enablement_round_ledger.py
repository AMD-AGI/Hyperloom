# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The invariants ``EnablementRound`` keeps over its own stack records."""

from __future__ import annotations

from hyperloom.orchestrator.state.shared_state import EnablementRound


def _row(seq, task, *, outcome="applied", digest="d"):
    return {
        "seq": seq,
        "round_task_id": task,
        "cmd_digest": digest,
        "outcome": outcome,
        "round_disposition": "unreported",
        "at_accepted_round": False,
        "present_at_final_launch": False,
        "replayed_at_final_launch": False,
    }


def test_kept_rounds_project_deduped_patches_and_last_wins_artifacts():
    rnd = EnablementRound()
    rnd.push_kept_round(
        task_id="r1",
        patches=["1.patch"],
        artifacts=[{"target": "/t/a.py", "source": "r1-a"}, {"target": "/t/b.py", "source": "r1-b"}],
    )
    rnd.push_kept_round(
        task_id="r2", patches=["1.patch", "2.patch"], artifacts=[{"target": "/t/a.py", "source": "r2-a"}]
    )

    assert [r["task_id"] for r in rnd.kept_rounds] == ["r1", "r2"]
    assert rnd.kept_patches == ["1.patch", "2.patch"]
    assert {a["target"]: a["source"] for a in rnd.kept_artifacts} == {"/t/a.py": "r2-a", "/t/b.py": "r1-b"}


def test_setup_commands_stack_once_each_in_the_order_they_ran():
    rnd = EnablementRound(setup_commands=["pip install a"])
    rnd.stack_setup_commands(["pip install b", "pip install a", "pip install b"])
    assert rnd.setup_commands == ["pip install a", "pip install b"]


def test_a_keep_replaces_observations_and_keeps_an_unobservable_tristate():
    rnd = EnablementRound(environment_closure={"distributions": {"a": "1"}}, build_extensions_not_carried=[])
    rnd.record_keep({"enablement_build_extensions_not_carried": None})
    assert rnd.environment_closure == {}
    assert rnd.build_extensions_not_carried is None
    assert rnd.levers_without_readers == []


def test_the_setup_ledger_only_grows():
    rnd = EnablementRound(setup_executions=[_row(3, "r1")])
    rnd.append_setup_execution(_row(4, "r1"))
    assert [r["seq"] for r in rnd.setup_executions] == [3, 4]
    assert rnd.last_execution_seq() == 4
    assert EnablementRound().last_execution_seq() == 0


def test_the_accepted_round_takes_presence_from_an_earlier_one():
    rnd = EnablementRound(setup_executions=[_row(1, "r1", digest="foo"), _row(2, "r2", digest="foo")])
    rnd.mark_setup_round("r1", "kept", accepted=True)
    rnd.mark_setup_round("r2", "kept", accepted=True)
    first, second = rnd.setup_executions
    assert (first["at_accepted_round"], first["present_at_final_launch"]) == (False, False)
    assert (second["at_accepted_round"], second["present_at_final_launch"]) == (True, True)
    assert first["replayed_at_final_launch"] is True


def test_a_discarded_round_keeps_its_rows_off_the_final_launch():
    rnd = EnablementRound(setup_executions=[_row(1, "r1")])
    rnd.mark_setup_round("r1", "reverted", accepted=False)
    (row,) = rnd.setup_executions
    assert row["round_disposition"] == "reverted"
    assert row["present_at_final_launch"] is False


def test_a_round_with_no_task_id_claims_no_ledger_rows():
    rnd = EnablementRound(setup_executions=[_row(1, "r1")])
    rnd.mark_setup_round("r1", "kept", accepted=True)
    rnd.mark_setup_round("", "kept", accepted=True)
    (row,) = rnd.setup_executions
    assert row["round_disposition"] == "kept"
    assert row["present_at_final_launch"] is True


def test_the_baseline_is_recorded_once_and_never_after_a_setup_ran():
    en = EnablementRound()
    assert en.record_closure_baseline({"interpreter": "/p", "distributions": {"a": "1"}})
    assert not en.record_closure_baseline({"interpreter": "/p", "distributions": {"a": "2"}})
    assert en.environment_closure_baseline["distributions"] == {"a": "1"}

    late = EnablementRound(setup_executions=[{"seq": 1}])
    assert not late.record_closure_baseline({"interpreter": "/p", "distributions": {"a": "1"}})
