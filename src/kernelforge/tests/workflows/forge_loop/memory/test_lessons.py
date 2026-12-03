"""Unit tests for the per-iteration lesson documents."""

from __future__ import annotations

import asyncio


from kernelforge.config.resources import resource_path
from kernelforge.workflows.forge_loop.memory.lessons import (
    CLAIM_DISPROVED,
    NO_FEASIBILITY_CLAIM,
    UNDISPROVEN_CLAIM,
    LessonScope,
    LessonStore,
    OutcomeMeasurement,
    SessionEnd,
    SessionObservations,
    build_fallback_document,
    build_summary_prompt,
    format_outcome_line,
    format_scope_line,
    parse_disproof_marker,
    parse_scope_line,
    scan_constant_values,
    scope_conflicts,
    summarize_iteration,
)


def _store(tmp_path, **kwargs) -> LessonStore:
    return LessonStore(str(tmp_path), **kwargs)


# ── store round-trip ──────────────────────────────────────────────────────────


def test_write_ignores_empty_text(tmp_path):
    store = _store(tmp_path)
    written = store.write(1, "   \n  ")
    assert written is None
    assert store.existing_iterations() == []


def test_read_missing_iteration_is_empty(tmp_path):
    assert _store(tmp_path).read(42) == ""


# ── the loop's machine-written half ───────────────────────────────────────────


def test_append_outcome_without_a_narrative_still_records(tmp_path):
    """A failed summarizer must not lose the objective verdict."""
    store = _store(tmp_path)
    appended = store.append_outcome(9, "OUTCOME: CRASH | session ended: turn_cap")
    assert appended
    assert store.read(9).strip() == "OUTCOME: CRASH | session ended: turn_cap"


def test_append_outcome_ignores_empty_line(tmp_path):
    store = _store(tmp_path)
    appended = store.append_outcome(1, "  ")
    assert appended is False


def test_format_outcome_line_includes_available_measurements():
    line = format_outcome_line(
        decision="REVERT_PERF",
        measurement=OutcomeMeasurement(wall_ms=1.2340, best_wall_ms=1.1980, snr_db=42.25),
        session=SessionEnd("turn_cap"),
    )
    assert line == ("OUTCOME: REVERT_PERF | wall 1.2340 ms vs best 1.1980 ms | snr 42.2 dB | session ended: turn_cap")


# ── prompt rendering ──────────────────────────────────────────────────────────


def test_render_is_empty_before_any_lesson(tmp_path):
    assert _store(tmp_path).render_for_prompt() == ""


def test_render_keeps_one_document_even_when_over_budget(tmp_path):
    """Never return a window with no lesson in it at all."""
    store = _store(tmp_path, recent=3, max_prompt_chars=10)
    for iteration in (1, 2):
        store.write(iteration, f"headline {iteration}\n" + "y" * 500)

    rendered = store.render_for_prompt()
    assert "headline 2" in rendered


# ── summarizer prompt ─────────────────────────────────────────────────────────


def test_prompt_flags_a_cut_off_session(tmp_path):
    prompt = build_summary_prompt(iteration=5, end_reason="turn_cap")
    assert "cut off" in prompt
    assert "turn_cap" in prompt


# ── summarize_iteration ───────────────────────────────────────────────────────


def test_summarize_ignores_an_empty_reply(tmp_path):
    store = _store(tmp_path)

    async def empty(prompt: str) -> str:
        return "   \n "

    outcome = asyncio.run(
        summarize_iteration(
            iteration=2,
            end_reason="",
            summarizer=empty,
        )
    )
    assert not outcome
    assert "no text" in outcome.reason
    assert store.existing_iterations() == []


# ── machine-written fallback ──────────────────────────────────────────────────


def test_fallback_document_carries_the_gate_rejections():
    doc = build_fallback_document(
        SessionObservations(
            diff_summary="softmax_kernel.py | 12 +++---",
            findings=(
                "Your change is NOT finished: the kernel fails correctness.\ndetail\n"
                "---\n"
                "The kernel is CORRECT but NOT faster than the current best.\nmore"
            ),
        ),
        SessionEnd("block_budget_exhausted"),
    )

    assert doc.splitlines()[0].startswith("(no agent summary)")
    assert "2 gate rejection(s)" in doc.splitlines()[0]
    assert "softmax_kernel.py | 12 +++---" in doc
    assert "fails correctness" in doc
    assert "NOT faster" in doc
    assert "block_budget_exhausted" in doc
    # It must not pass itself off as the agent's own account.
    assert "no account of" in doc


def test_fallback_document_is_empty_when_nothing_was_observed():
    assert (
        build_fallback_document(
            SessionObservations(diff_summary="", findings=""),
            SessionEnd("turn_cap"),
        )
        == ""
    )


# ── the scope a result was measured under ─────────────────────────────────────

_SPLIT_K = LessonScope(
    cases=("decode-t1",),
    held_fixed=(("BLOCK_N", "16"), ("num_warps", "8")),
    lane_restricted=True,
)


def test_a_held_fixed_constant_that_no_longer_exists_reopens_the_negative():
    reasons = scope_conflicts(
        _SPLIT_K,
        current_cases=("decode-t1",),
        kernel_source="num_warps = 8\n",
    )
    assert reasons == ("BLOCK_N is not assigned in the kernel source checked (pinned at 16 when this was measured)",)


def test_a_scope_with_nothing_recorded_cannot_close_anything():
    reasons = scope_conflicts(
        LessonScope(),
        current_cases=("decode-t1",),
        kernel_source="",
    )
    assert reasons == (
        "the cases it was measured on were not recorded",
        "the constants it was measured under were not recorded",
    )


def test_no_scope_yields_no_conflicts_of_its_own():
    """An unscoped document is handled by the renderer, not by this check."""
    assert scope_conflicts(None, current_cases=("decode-t1",)) == ()


# ── the scope in the store and in the prompt ──────────────────────────────────


def test_render_keeps_an_unscoped_legacy_document_and_says_it_is_unscoped(tmp_path):
    store = _store(tmp_path)
    store.write(1, "SPLIT-K IS A MEASURED DEAD END -- do not re-try")

    rendered = store.render_for_prompt(current_cases=("decode-t1",))
    assert "MEASURED DEAD END" in rendered
    assert "VALIDITY: UNSCOPED" in rendered
    assert "closes nothing on its own" in rendered


# ── reading a constant out of a real kernel ───────────────────────────────────

_EXAMPLES = resource_path("examples")
_MXFP8_KERNEL = _EXAMPLES / "triton2flydsl-mxfp8-grouped-gemm" / "mxfp8_grouped_gemm.py"
_SOFTMAX_KERNEL = _EXAMPLES / "triton-softmax-forge-loop" / "softmax_kernel.py"


def test_a_constexpr_parameter_is_not_an_assignment_of_the_constant():
    """`BLOCK_N: tl.constexpr` and `BLOCK_N=block_n` say nothing about a pin."""
    source = _MXFP8_KERNEL.read_text()
    assert "BLOCK_N: tl.constexpr" in source  # the annotation is there
    assert "BLOCK_N=block_n" in source  # so is the call-site keyword

    assert scan_constant_values(source, ["BLOCK_N"]) == {"BLOCK_N": ()}


def test_a_call_site_keyword_is_not_an_assignment_of_the_constant():
    source = _SOFTMAX_KERNEL.read_text()
    assert "num_warps=num_warps" in source  # the call-site keyword

    assert scan_constant_values(source, ["num_warps"]) == {"num_warps": ("1",)}


def test_an_annotated_assignment_records_the_value_not_the_annotation():
    """A bare declaration binds no value, but it is not an absent name either."""
    found = scan_constant_values("BLOCK_N: int = 16\nSPLIT_K: int\n", ["BLOCK_N", "SPLIT_K"])
    assert found == {"BLOCK_N": ("16",), "SPLIT_K": ()}


# ── a document with nothing negative in it has nothing to re-open ─────────────


# ── one case id must not swallow another ──────────────────────────────────────


# ── what the document itself says about its negatives ─────────────────────────


# ── a premise that could only be checked in part ──────────────────────────────


# ── a launch keyword is where a Triton constant is actually pinned ────────────


def test_an_autotune_config_entry_is_a_pin():
    source = "CONFIGS = [triton.Config({'BLOCK_N': 64}, num_warps=8)]\n"
    assert scan_constant_values(source, ["BLOCK_N", "num_warps"]) == {
        "BLOCK_N": ("64",),
        "num_warps": ("8",),
    }


def test_a_keyword_forwarding_a_local_is_a_value_that_was_not_checked():
    """`BLOCK_N=block_n` says the name is live and says nothing about its value."""
    assert scan_constant_values("kernel(BLOCK_N=block_n)\n", ["BLOCK_N"]) == {"BLOCK_N": ()}
    reasons = scope_conflicts(
        LessonScope(
            cases=("decode-t1",),
            held_fixed=(("BLOCK_N", "128"),),
            carries_negative=True,
        ),
        current_cases=("decode-t1",),
        kernel_source="kernel(BLOCK_N=block_n)\n",
    )
    assert reasons == (
        "BLOCK_N was not checked: the source names it but binds no literal to "
        "it (pinned at 128 when this was measured)",
    )


def test_a_walrus_binding_is_a_binding():
    assert scan_constant_values("if (BLOCK_N := 16):\n    pass\n", ["BLOCK_N"]) == {"BLOCK_N": ("16",)}


# ── one right-hand side is not every name's value ─────────────────────────────


def test_a_tuple_unpacking_pairs_each_name_with_its_own_element():
    assert scan_constant_values("BLOCK_M, BLOCK_N = 64, 32\n", ["BLOCK_M", "BLOCK_N"]) == {
        "BLOCK_M": ("64",),
        "BLOCK_N": ("32",),
    }
    assert (
        scope_conflicts(
            LessonScope(
                cases=("decode-t1",),
                held_fixed=(("BLOCK_N", "32"),),
                carries_negative=True,
            ),
            current_cases=("decode-t1",),
            kernel_source="BLOCK_M, BLOCK_N = 64, 32\n",
        )
        == ()
    )


def test_an_unpairable_tuple_target_records_no_value_rather_than_a_wrong_one():
    """ "is now (64, 32)" is a false statement; "not checked" is a true one."""
    assert scan_constant_values("BLOCK_M, BLOCK_N = shape()\n", ["BLOCK_N"]) == {"BLOCK_N": ()}
    assert scan_constant_values("BLOCK_M, *rest = 64, 32, 16\n", ["BLOCK_M"]) == {"BLOCK_M": ()}


# ── the same number written two ways is the same pin ──────────────────────────


def test_a_pin_recorded_as_an_int_matches_a_float_of_the_same_value():
    assert (
        scope_conflicts(
            LessonScope(
                cases=("decode-t1",),
                held_fixed=(("BLOCK_N", "16"),),
                carries_negative=True,
            ),
            current_cases=("decode-t1",),
            kernel_source="BLOCK_N = 16.0\n",
        )
        == ()
    )


def test_a_long_value_is_marked_where_it_was_cut():
    """A truncated expression must not reach a prompt looking complete."""
    long_value = " + ".join(str(n) for n in range(40))
    found = scan_constant_values(f"BLOCK_N = {long_value}\n", ["BLOCK_N"])
    assert found["BLOCK_N"][0].endswith(" ...")


def test_scanning_for_no_names_still_reports_an_unparsable_source():
    """ "Nothing was asked" and "nothing could be read" are different answers."""
    assert scan_constant_values("def broken(:\n", []) is None
    assert scan_constant_values("BLOCK_N = 16\n", []) == {}


# ── a "cannot" must carry the experiment that would have falsified it ─────────

_UNREACHABLE = LessonScope(
    cases=("decode-t1",),
    held_fixed=(("BLOCK_N", "16"),),
    carries_negative=True,
    disproof=UNDISPROVEN_CLAIM,
)


def test_every_disproof_state_round_trips():
    """Five different facts, and none of them may become another in transit."""
    for answer in (
        None,
        NO_FEASIBILITY_CLAIM,
        UNDISPROVEN_CLAIM,
        "one probe",
        CLAIM_DISPROVED + "the ISA screen assembled it",
    ):
        scope = LessonScope(cases=("decode-t1",), disproof=answer)
        assert parse_scope_line(format_scope_line(scope)) == scope


def test_a_disproof_with_no_evidence_behind_it_reopens_instead():
    """Nothing to repeat is nothing to stand on, whichever way it came out."""
    scope = LessonScope(cases=("decode-t1",), disproof=CLAIM_DISPROVED)
    assert parse_scope_line(format_scope_line(scope)).disproof == UNDISPROVEN_CLAIM


def test_a_claim_its_own_experiment_refuted_does_not_keep_suppressing(tmp_path):
    """The inversion: a summarizer reporting its own premise FALSE."""
    store = _store(tmp_path)
    store.write(
        1,
        "the only real fix is a transposing LDS read; THIS BUILD CANNOT REACH IT\n"
        "DISPROOF: falsified — an ISA screen shows gfx950 assembles "
        "ds_read_b64_tr_b16",
    )
    document = store.read(1)
    store.append_scope(
        1,
        LessonScope(
            cases=("decode-t1",),
            held_fixed=(("BLOCK_N", "16"),),
            carries_negative=True,
            disproof=parse_disproof_marker(document),
        ),
    )

    rendered = store.render_for_prompt(current_cases=("decode-t1",), kernel_source="BLOCK_N = 16\n")
    assert "VALIDITY: IN SCOPE" not in rendered
    assert "VALIDITY: RE-OPEN (feasibility claim disproved)" in rendered
    assert "feasibility claim disproved by an ISA screen" in rendered
    assert "feasibility claim tested by" not in rendered
    assert "re-enter it" in rendered


def test_an_undisproven_claim_out_of_scope_reports_both_reasons(tmp_path):
    store = _store(tmp_path)
    store.write(1, "split-K CANNOT be reached from this template")
    store.append_scope(1, _UNREACHABLE)

    rendered = store.render_for_prompt(current_cases=("decode-t1", "decode-t64"), kernel_source="BLOCK_N = 64\n")
    assert "VALIDITY: RE-OPENABLE (undisproven feasibility claim)" in rendered
    assert "not measured on decode-t64" in rendered
    assert "BLOCK_N is now 64" in rendered


def test_a_long_named_experiment_is_marked_where_it_was_cut():
    line = format_scope_line(LessonScope(disproof="probe " * 60))
    assert line.endswith(" ...")


# ── what the document itself says it ran against its own "cannot" ─────────────


def test_the_disproof_marker_reads_four_states():
    assert (
        parse_disproof_marker(
            "the template CANNOT emit it\nDISPROOF: tested — a build-only screen rejected the instruction"
        )
        == "a build-only screen rejected the instruction"
    )
    assert (
        parse_disproof_marker("DISPROOF: untested — one dir() over the installed emitter would settle it")
        == UNDISPROVEN_CLAIM
    )
    assert parse_disproof_marker("widened the tile\nDISPROOF: none") == NO_FEASIBILITY_CLAIM
    assert parse_disproof_marker("widened the tile; 1.2x") is None
    assert parse_disproof_marker("DISPROOF:") is None


# ── what the summarizer is asked for ──────────────────────────────────────────
