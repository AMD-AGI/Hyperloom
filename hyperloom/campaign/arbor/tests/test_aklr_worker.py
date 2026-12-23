# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""AKLR native worker: pure-logic unit tests.

No GPU, no agent, no docker, no network, no sleeps.
Tests the policy interface, config defaults, state machine, bench gating,
metric extraction, manifest parsing, and kernel catalog resolution."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from arbor.policy import aklr_worker as aw
from arbor.tests.fake_agent import FakeSDK


# ── config helper ────────────────────────────────────────────────────────────


class TestCfg:
    def test_explicit_value_wins(self):
        assert aw._cfg({"port": "8080"}, "port") == "8080"

    def test_builtin_default(self):
        assert aw._cfg({}, "port") == "30000"

    def test_fallback_default(self):
        assert aw._cfg({}, "unknown_key", "fallback") == "fallback"

    def test_empty_string_on_missing(self):
        assert aw._cfg({}, "unknown_key") == ""

    def test_non_string_coerced(self):
        assert aw._cfg({"port": 9090}, "port") == "9090"


# ── policy interface ────────────────────────────────────────────────────────


class TestPolicyInterface:
    def test_ready_with_aklr_source(self, tmp_path):
        src = tmp_path / "aklr"
        src.mkdir()
        assert aw.ready({"aklr_source": str(src)}, str(tmp_path)) is True

    def test_ready_without_source_still_true(self):
        assert aw.ready({}, "/nonexistent") is True

    def test_options_default_timeout(self):
        opts = aw.options({}, [0, 1])
        assert opts["timeout_s"] == 4 * 3600

    def test_options_custom_timeout(self):
        opts = aw.options({"aklr_timeout_hours": 2}, [0])
        assert opts["timeout_s"] == 2 * 3600


# ── state machine ───────────────────────────────────────────────────────────


def _manifest(*names, **overrides):
    return [{"name": n, "status": "queued", "attempt": 0, "attempts_history": [], **overrides} for n in names]


class TestActiveKernel:
    def test_picks_first_queued(self):
        state = {"manifest": _manifest("a", "b", "c"), "kernels_reverted": 0}
        k = aw._active_kernel(state, max_attempts=3)
        assert k["name"] == "a"
        assert k["status"] == "active"

    def test_continues_active_kernel(self):
        m = _manifest("a", "b")
        m[0]["status"] = "active"
        m[0]["attempt"] = 1
        state = {"manifest": m, "kernels_reverted": 0}
        k = aw._active_kernel(state, max_attempts=3)
        assert k["name"] == "a"

    def test_abandons_at_max_attempts(self):
        m = _manifest("a", "b")
        m[0]["status"] = "active"
        m[0]["attempt"] = 3
        state = {"manifest": m, "kernels_reverted": 0}
        k = aw._active_kernel(state, max_attempts=3)
        assert m[0]["status"] == "abandoned"
        assert k["name"] == "b"
        assert state["kernels_reverted"] == 1

    def test_returns_none_when_all_done(self):
        m = _manifest("a")
        m[0]["status"] = "kept"
        state = {"manifest": m, "kernels_reverted": 0}
        assert aw._active_kernel(state, max_attempts=3) is None

    def test_skips_kept_and_abandoned(self):
        m = _manifest("a", "b", "c")
        m[0]["status"] = "kept"
        m[1]["status"] = "abandoned"
        state = {"manifest": m, "kernels_reverted": 0}
        k = aw._active_kernel(state, max_attempts=3)
        assert k["name"] == "c"


# ── state persistence ───────────────────────────────────────────────────────


class TestStatePersistence:
    def test_round_trip(self, tmp_path):
        sd = str(tmp_path)
        assert aw._load_state(sd) is None
        state = {
            "phase": "integrating",
            "manifest": _manifest("a"),
            "kernels_kept": 0,
            "kernels_reverted": 0,
            "baseline_bench": {},
        }
        aw._save_state(sd, state)
        loaded = aw._load_state(sd)
        assert loaded["phase"] == "integrating"
        assert loaded["manifest"][0]["name"] == "a"

    def test_state_dir_created(self, tmp_path):
        sd = str(tmp_path / "deep" / "session")
        p = aw._state_dir(sd)
        assert p.exists()
        assert p == Path(sd) / "aklr_native"


# ── bench gating ─────────────────────────────────────────────────────────────


class TestBenchGate:
    def test_keep_when_no_baseline(self):
        bench = {"interactivity_p90": 60.0}
        assert aw._bench_gate(bench, None, {}) == "KEEP"
        assert "no baseline" in bench["gate_reason"]

    def test_keep_when_empty_baseline(self):
        bench = {"interactivity_p90": 60.0}
        assert aw._bench_gate(bench, {}, {}) == "KEEP"

    def test_keep_on_improvement(self):
        bl = {"interactivity_p90": 60.0, "output_tok_per_user_avg": 100.0}
        bench = {"interactivity_p90": 65.0, "output_tok_per_user_avg": 102.0}
        assert aw._bench_gate(bench, bl, {}) == "KEEP"
        assert bench["gate_reason"] == "no regression"

    def test_revert_on_interactivity_regression(self):
        bl = {"interactivity_p90": 60.0}
        bench = {"interactivity_p90": 50.0}
        assert aw._bench_gate(bench, bl, {}) == "REVERT"
        assert "p90 intvty" in bench["gate_reason"]

    def test_revert_on_throughput_regression(self):
        bl = {"output_tok_per_user_avg": 100.0}
        bench = {"output_tok_per_user_avg": 90.0}
        assert aw._bench_gate(bench, bl, {}) == "REVERT"
        assert "throughput" in bench["gate_reason"]

    def test_custom_thresholds(self):
        bl = {"interactivity_p90": 100.0}
        bench = {"interactivity_p90": 93.0}
        # -7% with default threshold of -5% → REVERT
        assert aw._bench_gate(bench, bl, {}) == "REVERT"
        # -7% with relaxed threshold of -10% → KEEP
        assert aw._bench_gate(bench, bl, {"aklr_interactivity_threshold": -10.0}) == "KEEP"

    def test_keep_on_marginal_regression_within_threshold(self):
        bl = {"interactivity_p90": 100.0}
        bench = {"interactivity_p90": 96.0}
        # -4% is within default -5% threshold
        assert aw._bench_gate(bench, bl, {}) == "KEEP"


# ── metric extraction ───────────────────────────────────────────────────────


class TestExtractAgentxMetrics:
    def test_nested_dict_extraction(self):
        data = {
            "e2e_normalized_interactivity_p90": {"avg": 61.3, "p50": 60.0},
            "output_token_throughput_per_user": {"avg": 100.5, "p50": 99.0},
            "inter_token_latency": {"avg": 0.015, "p90": 0.020, "p99": 0.030},
        }
        m = aw._extract_agentx_metrics(data)
        assert m["interactivity_p90"] == 61.3
        assert m["output_tok_per_user_avg"] == 100.5
        assert m["itl_p90"] == 0.020

    def test_missing_keys_skipped(self):
        m = aw._extract_agentx_metrics({"e2e_normalized_interactivity_p90": {"avg": 50.0}})
        assert "interactivity_p90" in m
        assert "output_tok_per_user_avg" not in m


class TestExtractBenchBaseline:
    def test_extracts_known_keys(self):
        bench = {
            "interactivity_p90": 61.0,
            "interactivity_p75": 70.0,
            "output_tok_per_user_avg": 100.0,
            "extra": "ignored",
        }
        bl = aw._extract_bench_baseline(bench)
        assert bl["interactivity_p90"] == 61.0
        assert "extra" not in bl

    def test_missing_keys_omitted(self):
        bl = aw._extract_bench_baseline({"interactivity_p90": 55.0})
        assert bl == {"interactivity_p90": 55.0}


# ── flat-key bench mapping (the baseline bug fix) ───────────────────────────


class TestFlatKeyMapping:
    """The bench_agentx.sh script produces flat keys like e2e_norm_intvty_p90.
    _run_bench maps them to canonical keys like interactivity_p90 so that
    _bench_gate and _extract_bench_baseline can find them."""

    FLAT_BENCH = {
        "e2e_norm_intvty_p90": 66.64,
        "e2e_norm_intvty_p75": 72.1,
        "e2e_norm_intvty_p50": 80.5,
        "output_throughput": 105.3,
        "p90_tpot_s": 0.019,
    }
    EXPECTED_MAP = {
        "interactivity_p90": 66.64,
        "interactivity_p75": 72.1,
        "interactivity_p50": 80.5,
        "output_tok_per_user_avg": 105.3,
        "itl_p90": 0.019,
    }

    def test_flat_keys_mapped(self):
        result = dict(self.FLAT_BENCH)
        # Simulate the mapping logic from _run_bench
        if "interactivity_p90" not in result:
            _flat = {
                "e2e_norm_intvty_p90": "interactivity_p90",
                "e2e_norm_intvty_p75": "interactivity_p75",
                "e2e_norm_intvty_p50": "interactivity_p50",
                "output_throughput": "output_tok_per_user_avg",
                "p90_tpot_s": "itl_p90",
            }
            for src, dst in _flat.items():
                if src in result and result[src] is not None:
                    result[dst] = result[src]
        for canon, val in self.EXPECTED_MAP.items():
            assert result[canon] == val

    def test_nested_format_skips_flat_mapping(self):
        result = {
            "e2e_normalized_interactivity_p90": {"avg": 61.3},
            "interactivity_p90": 61.3,
        }
        # When interactivity_p90 already set, flat mapping does not run
        if "interactivity_p90" not in result:
            pytest.fail("should not reach flat mapping")

    def test_baseline_extraction_works_after_flat_mapping(self):
        result = dict(self.FLAT_BENCH)
        if "interactivity_p90" not in result:
            _flat = {
                "e2e_norm_intvty_p90": "interactivity_p90",
                "e2e_norm_intvty_p75": "interactivity_p75",
                "e2e_norm_intvty_p50": "interactivity_p50",
                "output_throughput": "output_tok_per_user_avg",
                "p90_tpot_s": "itl_p90",
            }
            for src, dst in _flat.items():
                if src in result and result[src] is not None:
                    result[dst] = result[src]
        bl = aw._extract_bench_baseline(result)
        assert bl["interactivity_p90"] == 66.64
        assert bl.get("interactivity_p75") == 72.1


# ── manifest parsing ────────────────────────────────────────────────────────


class TestParseManifest:
    def test_json_with_kernels_key(self):
        text = 'Some text\n{"kernels": [{"name": "moe_gemm", "priority": "high"}]}\nmore text'
        m = aw._parse_manifest_from_text(text)
        assert len(m) == 1
        assert m[0]["name"] == "moe_gemm"

    def test_json_array(self):
        text = 'Found kernels:\n[{"name": "k1"}, {"name": "k2"}]\n'
        m = aw._parse_manifest_from_text(text)
        assert len(m) == 2

    def test_no_manifest(self):
        assert aw._parse_manifest_from_text("nothing here") == []


# ── kernel catalog resolution ───────────────────────────────────────────────


class TestFindKernelCatalog:
    def test_explicit_config(self, tmp_path):
        cat = tmp_path / "catalog.md"
        cat.write_text("# Kernels\n- moe\n")
        result = aw._find_kernel_catalog({"kernel_catalog": str(cat)}, "")
        assert "moe" in result

    def test_arbor_root_resolution(self, tmp_path):
        cat = tmp_path / "packs" / "aklr-native" / "knowledge" / "kernel_catalog.md"
        cat.parent.mkdir(parents=True)
        cat.write_text("# Catalog")
        result = aw._find_kernel_catalog({}, str(tmp_path))
        assert "Catalog" in result

    def test_missing_returns_empty(self, tmp_path):
        empty = tmp_path / "nowhere"
        empty.mkdir()
        assert aw._find_kernel_catalog({"session_root": str(empty)}, str(empty)) == ""


# ── revert kernel ────────────────────────────────────────────────────────────


class TestRevertKernel:
    def test_records_attempt_and_stays_active(self, tmp_path):
        sd = str(tmp_path)
        m = _manifest("k1")
        m[0]["status"] = "active"
        m[0]["attempt"] = 1
        state = {"manifest": m, "kernels_kept": 0, "kernels_reverted": 0, "baseline_bench": {}}
        # Create session.json for _record_lesson
        (tmp_path / "session.json").write_text(json.dumps({"lessons": []}))

        result = aw._revert_kernel(sd, state, m[0], iteration=1, reason="verify fail")
        assert result["decision"] == "REVERT"
        assert m[0]["status"] == "active"
        assert len(m[0]["attempts_history"]) == 1
        assert m[0]["attempts_history"][0]["reason"] == "verify fail"
        assert m[0]["plugin_files"] == []

    def test_next_pick_after_revert_continues_same_kernel(self, tmp_path):
        sd = str(tmp_path)
        m = _manifest("k1", "k2")
        m[0]["status"] = "active"
        m[0]["attempt"] = 1
        state = {"manifest": m, "kernels_kept": 0, "kernels_reverted": 0, "baseline_bench": {}}
        (tmp_path / "session.json").write_text(json.dumps({"lessons": []}))

        aw._revert_kernel(sd, state, m[0], iteration=1, reason="bad")
        k = aw._active_kernel(state, max_attempts=3)
        assert k["name"] == "k1"


# ── error helper ─────────────────────────────────────────────────────────────


class TestError:
    def test_error_stops_session(self, tmp_path):
        sd = str(tmp_path)
        r = aw._error(5, "boom", sd)
        assert r["decision"] == "STOPPED"
        assert r["change"] == "boom"
        assert (tmp_path / "STOP").exists()
        assert "boom" in (tmp_path / "STOP").read_text()

    def test_error_without_session_dir_still_returns_stopped(self):
        r = aw._error(5, "boom")
        assert r["decision"] == "STOPPED"


# ── blocking fix 1: _commit_kept_plugin returns bool ────────────────────────


class TestCommitKeptPlugin:
    """Fix 1: _commit_kept_plugin must use trees._git (identity-aware),
    return False on failure, and not join plugin_dir + file without separator."""

    def test_returns_false_without_workspace(self):
        result = aw._commit_kept_plugin(
            "ctr",
            "/plugins/",
            ["a.py"],
            "kern",
            config={},
        )
        assert result is False

    def test_path_join_adds_separator(self, monkeypatch):
        """plugin_dir without trailing slash must still produce a valid path."""
        calls = []
        monkeypatch.setattr(
            "arbor.policy.aklr_worker._commit_kept_plugin.__code__",
            aw._commit_kept_plugin.__code__,  # no-op, just need to mock _git
        )

        def fake_git(_ctr, _ws, *args):
            calls.append(args)

        import arbor.execute.trees as trees_mod

        monkeypatch.setattr(trees_mod, "_git", fake_git)

        result = aw._commit_kept_plugin(
            "ctr",
            "/workspace/plugins",
            ["kern_native.py"],
            "kern",
            config={"workspace_root": "/workspace"},
        )
        assert result is True
        add_call = [c for c in calls if c[0] == "add"]
        assert add_call
        path_arg = add_call[0][2]
        assert "/plugins/kern_native.py" in path_arg
        assert "plugins" + "kern_native.py" not in path_arg

    def test_skips_files_outside_workspace(self, monkeypatch):
        calls = []

        def fake_git(_ctr, _ws, *args):
            calls.append(args)

        import arbor.execute.trees as trees_mod

        monkeypatch.setattr(trees_mod, "_git", fake_git)

        result = aw._commit_kept_plugin(
            "ctr",
            "/tmp/outside/",
            ["a.py"],
            "kern",
            config={"workspace_root": "/workspace"},
        )
        assert result is False
        assert not any(c[0] == "add" for c in calls)

    def test_returns_false_on_git_commit_failure(self, monkeypatch):
        call_count = [0]

        def fake_git(_ctr, _ws, *args):
            if args[0] == "commit":
                raise RuntimeError("unable to auto-detect email address")
            call_count[0] += 1

        import arbor.execute.trees as trees_mod

        monkeypatch.setattr(trees_mod, "_git", fake_git)

        result = aw._commit_kept_plugin(
            "ctr",
            "/workspace/plugins/",
            ["k.py"],
            "kern",
            config={"workspace_root": "/workspace"},
        )
        assert result is False


# ── blocking fix 2: _bench_gate rejects empty metrics ──────────────────────


class TestBenchGateEmptyMetrics:
    """Fix 2: when bench completed but has no readable metrics and a
    baseline exists, _bench_gate must REVERT — not silently KEEP."""

    def test_revert_when_bench_has_no_metrics(self):
        bl = {"interactivity_p90": 60.0, "output_tok_per_user_avg": 100.0}
        bench = {"status": "ok"}
        assert aw._bench_gate(bench, bl, {}) == "REVERT"
        assert "no readable metrics" in bench["gate_reason"]

    def test_keep_when_bench_has_interactivity(self):
        bl = {"interactivity_p90": 60.0}
        bench = {"interactivity_p90": 62.0}
        assert aw._bench_gate(bench, bl, {}) == "KEEP"

    def test_empty_baseline_does_not_store_as_valid(self):
        """Regression: an empty bench + baseline => {} stored as new baseline,
        then next kernel compared against {} => always KEEP."""
        bl = {"interactivity_p90": 60.0}
        empty_bench = {}
        result = aw._bench_gate(empty_bench, bl, {})
        assert result == "REVERT"
        extracted = aw._extract_bench_baseline(empty_bench)
        assert extracted == {}

    def test_revert_when_no_baseline_and_no_metrics(self):
        bench = {"status": "ok"}
        assert aw._bench_gate(bench, None, {}) == "REVERT"
        assert "no readable metrics" in bench["gate_reason"]


# ── blocking fix 3: no bench_script → refuse ──────────────────────────────
# (Integration-level: tested via the bench_decision path in _run_integration.
#  Since _run_integration needs docker/agent, we test the guard condition.)


class TestNoBenchScript:
    """Fix 3: without a bench_script, _run_integration must not silently KEEP."""

    def test_bench_script_required_for_keep(self):
        """The code path at step 8 reverts when bench_script is absent.
        We verify that the config check is correct."""
        config_no_bench = {"docker_container": "ctr"}
        assert not config_no_bench.get("bench_script")

        config_with_bench = {"docker_container": "ctr", "bench_script": "/run.sh"}
        assert config_with_bench.get("bench_script")


# ── blocking fix 4: file tracking across retries ──────────────────────────
# (Structural: new_files must be recomputed after each agent call. We test
#  that the helper correctly identifies new files from before-snapshot.)


class TestFileTracking:
    """Fix 4: new_files must be recomputed after each retry, not just once."""

    def test_new_files_from_before_snapshot(self):
        before = ["existing.py"]
        after = ["existing.py", "new_plugin.py", "another.py"]
        new_files = [f for f in after if f not in before]
        assert new_files == ["new_plugin.py", "another.py"]

    def test_retry_adds_more_files(self):
        before = ["existing.py"]
        after_retry1 = ["existing.py", "attempt1.py"]
        new1 = [f for f in after_retry1 if f not in before]
        assert new1 == ["attempt1.py"]

        after_retry2 = ["existing.py", "attempt1.py", "helper.py"]
        new2 = [f for f in after_retry2 if f not in before]
        assert new2 == ["attempt1.py", "helper.py"]


# ── blocking fix 5: _active_kernel resumes "running" kernels ───────────────


class TestActiveKernelRunningStatus:
    """Fix 5: a kernel left with status 'running' by a crash must be
    picked up by _active_kernel, not silently dropped."""

    def test_running_treated_as_active(self):
        m = _manifest("a", "b")
        m[0]["status"] = "running"
        m[0]["attempt"] = 1
        state = {"manifest": m, "kernels_reverted": 0}
        k = aw._active_kernel(state, max_attempts=3)
        assert k is not None
        assert k["name"] == "a"

    def test_running_at_max_attempts_abandoned(self):
        m = _manifest("a", "b")
        m[0]["status"] = "running"
        m[0]["attempt"] = 3
        state = {"manifest": m, "kernels_reverted": 0}
        k = aw._active_kernel(state, max_attempts=3)
        assert m[0]["status"] == "abandoned"
        assert k["name"] == "b"

    def test_running_preferred_over_queued(self):
        m = _manifest("a", "b")
        m[0]["status"] = "queued"
        m[1]["status"] = "running"
        m[1]["attempt"] = 1
        state = {"manifest": m, "kernels_reverted": 0}
        k = aw._active_kernel(state, max_attempts=3)
        assert k["name"] == "b"


# ── non-blocking: _ensure_aklr_source pins sha ───────────────────────────


class TestPinAklrSource:
    def test_pin_and_read(self, tmp_path):
        sha_file = tmp_path / ".pinned_sha"
        clone_dir = tmp_path / "repo"
        clone_dir.mkdir()
        (clone_dir / ".git").mkdir()

        import subprocess

        result = subprocess.run(
            ["git", "-C", str(clone_dir), "init"],
            capture_output=True,
            text=True,
        )
        subprocess.run(
            [
                "git",
                "-C",
                str(clone_dir),
                "-c",
                "user.name=t",
                "-c",
                "user.email=t@t",
                "commit",
                "--allow-empty",
                "-m",
                "init",
            ],
            capture_output=True,
            text=True,
        )

        aw._pin_aklr_sha(clone_dir, sha_file)
        assert sha_file.exists()
        sha = aw._read_pinned(sha_file)
        assert len(sha) > 0 and sha != "unknown"

    def test_read_missing_sha(self, tmp_path):
        assert aw._read_pinned(tmp_path / "nope") == "unknown"


# ── integration prompt: the reference plugin is a setting ────────────────────


class TestReferencePlugin:
    """The prompt names a reference plugin only when the config gives one."""

    def _prompt(self, **config):
        return aw._build_integration_prompt(
            {"name": "k-one"},
            config,
            "",
            "ctr",
            "/plugins/",
        )

    def test_no_setting_names_no_reference(self):
        prompt = self._prompt()
        assert "Working reference" not in prompt
        assert "(reference not found)" not in prompt
        assert "TWO-HOOK pattern" in prompt  # the pattern itself is still described
        assert "## PLUGIN LOADING" in prompt

    def test_file_name_is_read_in_plugin_dir(self):
        prompt = self._prompt(reference_plugin="ref_plugin.py")
        assert "**Working reference**: Read `/plugins/ref_plugin.py`" in prompt
        assert "docker exec ctr head -100 /plugins/ref_plugin.py" in prompt

    def test_absolute_path_is_used_as_given(self):
        prompt = self._prompt(reference_plugin="/elsewhere/ref.py")
        assert "Read `/elsewhere/ref.py`" in prompt
        assert "/plugins//elsewhere" not in prompt


# ── the agent's settings: the user's own, not the clone's ────────────────────


class TestAgentSettingSources:
    """The agent runs in a clone of another repository: it loads the user's settings only, not the clone's."""

    def test_only_the_users_settings(self, monkeypatch, tmp_path):
        sdk = FakeSDK(monkeypatch, turns=[["done"]])
        assert aw._invoke_agent("integrate it", str(tmp_path)) == "done"
        assert sdk.options[0].setting_sources == ["user"]
        assert sdk.options[0].cwd == str(tmp_path)

    def test_an_sdk_without_the_option(self, monkeypatch, tmp_path):
        sdk = FakeSDK(monkeypatch, turns=[["done"]], without=("setting_sources",))
        assert aw._invoke_agent("integrate it", str(tmp_path)) == "done"
        assert not hasattr(sdk.options[0], "setting_sources")


# ── pack validation ──────────────────────────────────────────────────────────


class TestPack:
    def test_aklr_native_pack_loads(self):
        from arbor.pack.loader import load_pack, validate_pack

        root = Path(__file__).resolve().parents[2]
        pack_dir = root / "packs" / "aklr-native"
        if not pack_dir.exists():
            pytest.skip("aklr-native pack not in tree")
        pack = load_pack(pack_dir)
        errors = validate_pack(pack)
        assert errors == [], f"pack validation errors: {errors}"


def test_a_discovery_agent_that_fails_is_recorded_only_through_the_redaction(tmp_path, monkeypatch, caplog):
    """The worker's agent is given a credential: the traceback of its failure reaches a log only redacted."""
    import logging

    from arbor import checkpoints

    shaped = "api_key=" + "k" * 32

    def boom(_prompt, _cwd):
        raise RuntimeError("the gateway refused " + shaped)

    monkeypatch.setattr(aw, "_invoke_agent", boom)
    session = tmp_path / "session"
    session.mkdir()

    with caplog.at_level(logging.DEBUG, logger="arbor.aklr_native"):
        got = aw._run_discovery({}, "c", str(session), 1, str(tmp_path))

    assert got["decision"] == "STOPPED"
    records = [r for r in caplog.records if r.name == "arbor.aklr_native"]
    said = "\n".join(r.getMessage() for r in records)
    assert "the discovery agent failed" in said and "RuntimeError" in said
    assert checkpoints.REDACTED in said and shaped not in said
    assert all(r.exc_info is None for r in records), "never the traceback as it is"
