"""The final report's degraded-mode section."""

from __future__ import annotations


def test_report_renders_degraded_mode_section():
    from hyperloom.orchestrator.actions.executors import report
    from hyperloom.orchestrator.state.shared_state import SharedState

    state = SharedState(session_id="s", model_name="kimi", model_path="/m/kimi")
    state.degraded_mode = True
    state.model_warnings = [
        {
            "kind": "multimodal_text_fallback",
            "model_name": "kimi",
            "architecture": "KimiK25ForConditionalGeneration",
            "model_type": "kimi_k25",
            "signal": "multimodal config key 'vision_config'",
            "detail": "DEGRADED MODE: ...",
        }
    ]
    summary = report._build_summary_dict(state, {}, [])
    assert summary["degraded_mode"] is True
    assert len(summary["model_warnings"]) == 1

    md = report._format_md(summary)
    assert "Degraded mode" in md
    assert "text path only" in md
    assert "KimiK25ForConditionalGeneration" in md


def test_report_no_degraded_section_when_clean():
    from hyperloom.orchestrator.actions.executors import report
    from hyperloom.orchestrator.state.shared_state import SharedState

    state = SharedState(session_id="s", model_name="llama", model_path="/m/llama")
    summary = report._build_summary_dict(state, {}, [])
    assert summary["degraded_mode"] is False
    md = report._format_md(summary)
    assert "## Degraded mode" not in md
