"""Tests for PR reference rendering, snapshotting and negative caching."""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone

import pytest

from kernelforge.knowledge.pr_knowledge.client import (
    PRContractError,
    PRTransportError,
)
from kernelforge.knowledge.pr_knowledge.references import (
    Snapshot,
    byte_len,
    clip_bytes,
    collect_references,
    commit_snapshot,
    entry_key,
    entry_to_reference,
    identify_repo_by_path,
    is_query_empty,
    load_snapshot,
    merge_references,
    refs_dir,
    render_entry,
    render_reference_set,
    save_snapshot,
    write_index,
    write_provenance,
)
from kernelforge.knowledge.pr_knowledge.search import PRLifecycle, PRReference, PRState
from kernelforge.knowledge.pr_knowledge.context import (
    PrReferenceQuery,
    PR_REPOS_EXPECTED,
    REASON_CONTRACT_ERROR,
    REASON_SKIPPED_DEADLINE,
)


def _ref(number: int = 1, **kwargs) -> PRReference:
    base = dict(
        repo="ROCm/FlyDSL",
        number=number,
        title=f"Optimize kernel {number}",
        hit_via=("file_path",),
        lifecycle=PRLifecycle(state=PRState.MERGED),
        worth_trying=0.6,
        components=("fused_moe", "gemm2"),
        mechanisms=("vectorize",),
        summary=f"Distilled summary {number}",
        head_sha=f"sha{number}",
        schema_version="1",
        n_files=3,
    )
    base.update(kwargs)
    return PRReference(**base)


def test_clip_bytes_leaves_short_text_alone():
    assert clip_bytes("short", 100) == "short"


def test_entry_budget_keeps_every_actionable_field():
    """Share the entry budget instead of deleting trailing fields."""
    reference = _ref(
        title="t" * 4000,
        summary="s" * 4000,
        risk_notes="r" * 4000,
        expected_gain="g" * 4000,
        components=tuple(f"component_{i}" for i in range(40)),
        mechanisms=tuple(f"mechanism_{i}" for i in range(40)),
    )

    entry = render_entry(reference)

    for field in (
        "title:",
        "summary:",
        "components:",
        "mechanisms:",
        "expected gain:",
        "risk:",
    ):
        assert field in entry


def test_undistilled_reference_is_flagged():
    entry = render_entry(_ref(distill_absent=True))

    assert "not distilled yet" in entry


def test_multi_source_hits_are_shown_joined():
    assert "via file_path+search" in render_entry(_ref(hit_via=("file_path", "search")))


def test_none_valued_optional_fields_do_not_crash_rendering():
    reference = PRReference(repo="r/x", number=1)

    entry = render_entry(reference)

    assert "r/x#1" in entry


def test_environment_overrides_the_total_budget(monkeypatch):
    monkeypatch.setenv("PR_KB_MAX_BYTES", "400")

    block = render_reference_set([_ref(n, summary="s" * 300) for n in range(1, 6)])

    assert byte_len(block) <= 400


def test_merge_is_monotonic_and_reports_only_new_entries():
    snapshot = Snapshot()
    first = merge_references(snapshot, [_ref(1), _ref(2)])
    snapshot.entries[entry_key(_ref(1))]["worth_trying"] = "SENTINEL"
    second = merge_references(snapshot, [_ref(1), _ref(3)])

    assert [ref.number for ref in first] == [1, 2]
    assert [ref.number for ref in second] == [3]
    assert snapshot.entries[entry_key(_ref(1))]["worth_trying"] == "SENTINEL"


def test_snapshot_with_wrong_shape_degrades(tmp_path):
    path = refs_dir(str(tmp_path))
    path.mkdir(parents=True, exist_ok=True)
    (path / "snapshot.json").write_text(json.dumps({"entries": "nope"}))

    assert load_snapshot(str(tmp_path)).entries == {}


def test_snapshot_from_a_non_dict_payload_is_rejected():
    with pytest.raises(ValueError, match="snapshot must be an object"):
        Snapshot.from_dict(["unexpected"])


def test_malformed_empty_record_is_ignored():
    snapshot = Snapshot()
    snapshot.empty_queries["k"] = {"empty_until": "not-a-date"}
    snapshot.empty_queries["k2"] = "not-a-dict"

    assert is_query_empty(snapshot, "k") is False
    assert is_query_empty(snapshot, "k2") is False


def test_naive_timestamp_is_treated_as_utc():
    snapshot = Snapshot()
    future = (datetime.now(timezone.utc) + timedelta(hours=2)).replace(tzinfo=None)
    snapshot.empty_queries["k"] = {"empty_until": future.isoformat()}

    assert is_query_empty(snapshot, "k") is True


def test_index_is_written_next_to_the_snapshot(tmp_path):
    snapshot = Snapshot()
    merge_references(snapshot, [_ref(1)])

    path = write_index(str(tmp_path), snapshot)

    assert path.name == "index.md"
    assert "ROCm/FlyDSL#1" in path.read_text()


class _StubClient:
    """Client double recording which candidate queries were actually issued."""

    def __init__(self, *, healthy=True, prs=None, by_file=None, by_query=None):
        self._healthy = healthy
        self._prs = prs or {}
        self.by_file = by_file or {}
        self.by_query = by_query or {}
        self.searched: list[str] = []
        self.path_queries: list[str] = []
        self.timeouts: list[float | None] = []

    def healthz(self, *, timeout_sec=None):
        self.timeouts.append(timeout_sec)
        return self._healthy

    def list_repos(self, *, timeout_sec=None):
        self.timeouts.append(timeout_sec)
        return [
            {"repo_name": name, "is_active": True}
            for name in (
                "ROCm/aiter",
                "ROCm/ATOM",
                "ROCm/FlyDSL",
                "ROCm/hip",
                "ROCm/vllm",
                "sgl-project/sglang",
                "triton-lang/triton",
                "vllm-project/vllm",
            )
        ]

    def pr_request(self, repo, number):
        return (f"/repos/{repo}/prs/{number}", None)

    def get_many(self, requests, *, budget_sec=None):
        from kernelforge.knowledge.pr_knowledge.client import FetchOutcome

        outcomes = []
        for path, params in requests:
            params = params or {}
            if "/prs/" in path:
                number = int(path.rsplit("/", 1)[-1])
                outcomes.append(FetchOutcome(path, payload=self._prs.get(number)))
                continue
            if params.get("file_path"):
                self.path_queries.append(params["file_path"])
                numbers = self.by_file.get(params["file_path"], [])
            else:
                self.searched.append(params.get("q", ""))
                numbers = self.by_query.get(params.get("q", ""), [])
            outcomes.append(FetchOutcome(path, payload={"items": [{"number": n} for n in numbers]}))
        return outcomes

    def list_recent_prs(self, repo, *, state="merged", limit=5, timeout_sec=None):
        self.timeouts.append(timeout_sec)
        return []


def _pr_payload(number: int, worth: float = 0.6) -> dict:
    return {
        "summary": {
            "title": f"PR {number}",
            "is_merged": True,
            "pr_updated_at": "2026-08-01T00:00:00Z",
        },
        "files": [{"path": "a.py"}],
        "distill": {
            "status": "ok",
            "worth_trying": worth,
            "components": ["fused_moe"],
            "summary": f"summary {number}",
            "head_sha": f"sha{number}",
            "schema_version": "1",
        },
    }


def test_unreachable_service_still_shows_the_cached_references(tmp_path):
    """A transient outage must not retract references mid-campaign."""
    warm = _StubClient(by_query={"moe": [1]}, prs={1: _pr_payload(1)})
    collect_references(
        workspace_dir=str(tmp_path), query=PrReferenceQuery(kernel_backend="aiter", operator_name="moe"), client=warm
    )

    result = collect_references(
        workspace_dir=str(tmp_path),
        query=PrReferenceQuery(kernel_backend="aiter", operator_name="moe"),
        client=_StubClient(healthy=False),
    )

    assert result.injected
    assert "ROCm/aiter#1" in result.prompt_context
    assert len(result.references) == result.stats["injected_entries"]
    assert result.reason == "service_unreachable"
    assert result.stats["degraded_reason"] == "service_unreachable"
    assert result.stats["http_calls"] == 0


def test_transport_failure_still_shows_the_cached_references(tmp_path):
    warm = _StubClient(by_query={"moe": [1]}, prs={1: _pr_payload(1)})
    collect_references(
        workspace_dir=str(tmp_path), query=PrReferenceQuery(kernel_backend="aiter", operator_name="moe"), client=warm
    )

    class _Unavailable(_StubClient):
        def list_repos(self, *, timeout_sec=None):
            raise PRTransportError("offline")

    result = collect_references(
        workspace_dir=str(tmp_path),
        query=PrReferenceQuery(kernel_backend="aiter", operator_name="moe"),
        client=_Unavailable(),
    )

    assert result.injected
    assert result.reason == "service_unreachable"
    assert result.stats["degraded_reason"] == "service_unreachable"


def test_a_deferred_snapshot_is_persisted_on_commit(tmp_path):
    client = _StubClient(by_query={"moe": [1]}, prs={1: _pr_payload(1)})
    result = collect_references(
        workspace_dir=str(tmp_path),
        query=PrReferenceQuery(kernel_backend="aiter", operator_name="moe"),
        client=client,
        persist=False,
    )

    commit_snapshot(str(tmp_path), result.pending_snapshot)

    directory = refs_dir(str(tmp_path))
    assert (directory / "snapshot.json").is_file()
    assert "ROCm/aiter#1" in (directory / "index.md").read_text()
    assert load_snapshot(str(tmp_path)).entries == result.pending_snapshot["entries"]


def test_committing_nothing_creates_nothing(tmp_path):
    """A degraded lookup leaves no snapshot to commit."""
    commit_snapshot(str(tmp_path), {})

    assert not refs_dir(str(tmp_path)).exists()


def test_snapshot_keeps_all_surfaced_references_beyond_top_k(tmp_path):
    """Persist fetched references that are not shown in the current top-k."""
    numbers = list(range(1, 9))
    client = _StubClient(
        by_query={"moe": numbers},
        prs={number: _pr_payload(number) for number in numbers},
    )

    result = collect_references(
        workspace_dir=str(tmp_path), query=PrReferenceQuery(kernel_backend="aiter", operator_name="moe"), client=client
    )

    assert len(result.references) == 5
    assert len(load_snapshot(str(tmp_path)).entries) == len(numbers)


def test_a_query_proven_empty_is_not_reissued(tmp_path):
    """The negative cache is what keeps refreshes from re-paying for misses."""
    client = _StubClient(by_query={})

    first = collect_references(
        workspace_dir=str(tmp_path), query=PrReferenceQuery(kernel_backend="aiter", operator_name="moe"), client=client
    )
    issued_first = list(client.searched)
    client.searched.clear()

    second = collect_references(
        workspace_dir=str(tmp_path), query=PrReferenceQuery(kernel_backend="aiter", operator_name="moe"), client=client
    )

    assert issued_first
    assert client.searched == []
    assert second.stats["skipped_cached_empty"] == len(issued_first)
    assert first.reason and second.reason == "no_candidate"


def test_service_outage_still_reinjects_what_was_already_shown(tmp_path):
    client = _StubClient(by_query={"moe": [1]}, prs={1: _pr_payload(1)})
    collect_references(
        workspace_dir=str(tmp_path), query=PrReferenceQuery(kernel_backend="aiter", operator_name="moe"), client=client
    )

    class _Broken(_StubClient):
        def get_many(self, requests, *, budget_sec=None):
            from kernelforge.knowledge.pr_knowledge.client import (
                FetchOutcome,
                PRTransportError,
            )

            return [FetchOutcome(path, error=PRTransportError("down")) for path, _ in requests]

    second = collect_references(
        workspace_dir=str(tmp_path),
        query=PrReferenceQuery(kernel_backend="aiter", operator_name="moe"),
        client=_Broken(),
    )

    assert second.injected
    assert "ROCm/aiter#1" in second.prompt_context
    assert second.stats["degraded_reason"] == "service_unreachable"


def test_snapshot_entry_round_trips_every_rendered_field(tmp_path):
    """Re-rendering from disk must not lose the distill prose."""
    lifecycle = PRLifecycle(
        state=PRState.MERGED,
        draft=False,
        merged_at="2026-08-02T00:00:00Z",
        base_ref="main",
    )
    reference = _ref(
        7,
        lifecycle=lifecycle,
        summary="detailed distill prose",
        risk_notes="watch occupancy",
        expected_gain="up",
        mechanisms=("vectorize", "prefetch"),
    )
    snapshot = Snapshot()
    merge_references(snapshot, [reference])
    save_snapshot(str(tmp_path), snapshot)

    restored = entry_to_reference(next(iter(load_snapshot(str(tmp_path)).entries.values())))

    assert restored.lifecycle == lifecycle
    assert restored.summary == "detailed distill prose"
    assert restored.risk_notes == "watch occupancy"
    assert restored.expected_gain == "up"
    assert restored.mechanisms == ("vectorize", "prefetch")


@pytest.mark.parametrize(
    ("recorded", "state", "label"),
    [
        pytest.param({}, None, "unknown", id="no-state-recorded"),
        pytest.param({"is_merged": True}, PRState.MERGED, "merged", id="older-entry-merged"),
        pytest.param({"is_merged": False}, None, "unknown", id="older-entry-unmerged"),
    ],
)
def test_a_cached_entry_without_state_keeps_only_an_unambiguous_merge(tmp_path, recorded, state, label):
    """Older entries hold only ``is_merged``, and a cached head is never refetched to correct them."""
    client = _StubClient(by_query={"moe": [1]}, prs={1: _pr_payload(1)})
    collect_references(
        workspace_dir=str(tmp_path), query=PrReferenceQuery(kernel_backend="aiter", operator_name="moe"), client=client
    )
    snapshot = load_snapshot(str(tmp_path))
    for entry in snapshot.entries.values():
        for name in ("state", "draft", "merged_at", "base_ref"):
            entry.pop(name)
        entry.update(recorded)
    save_snapshot(str(tmp_path), snapshot)

    result = collect_references(
        workspace_dir=str(tmp_path), query=PrReferenceQuery(kernel_backend="aiter", operator_name="moe"), client=client
    )

    assert result.references[0].lifecycle == PRLifecycle(state=state)
    assert f"- ROCm/aiter#1 ({label}, worth 0.60" in result.prompt_context
    assert f"| ROCm/aiter#1 | 0.60 | {label} |" in (refs_dir(str(tmp_path)) / "index.md").read_text()


def test_unusable_snapshot_entries_are_skipped_on_rebuild():
    assert entry_to_reference({"number": 1}) is None
    assert entry_to_reference({"repo": "r/x"}) is None
    assert entry_to_reference({"repo": "r/x", "number": "abc"}) is None
    assert entry_to_reference("junk") is None


class _PathIndexClient(_StubClient):
    """Serves ?file_path= lookups so only one repo owns a given path."""

    def __init__(self, owner_of: dict, **kwargs):
        super().__init__(**kwargs)
        self.owner_of = owner_of
        self.probed: list[str] = []

    def get_many(self, requests, *, budget_sec=None):
        from kernelforge.knowledge.pr_knowledge.client import FetchOutcome

        outcomes = []
        for path, params in requests:
            params = params or {}
            if params.get("file_path") and "/prs/" not in path:
                repo = path[len("/repos/") : -len("/prs")]
                self.probed.append(repo)
                owner = self.owner_of.get(params["file_path"])
                hit = repo in owner if isinstance(owner, set) else owner == repo
                outcomes.append(
                    FetchOutcome(
                        path,
                        payload={"items": [{"number": 1}]} if hit else None,
                    )
                )
                continue
            outcomes.append(super().get_many([(path, params)])[0])
        return outcomes


class _InvalidProbeClient(_PathIndexClient):
    def get_many(self, requests, *, budget_sec=None):
        from kernelforge.knowledge.pr_knowledge.client import FetchOutcome

        return [FetchOutcome(path, payload={"unexpected": True}) for path, _ in requests]


class _ContractProbeUnavailableDiscovery(_PathIndexClient):
    def get_many(self, requests, *, budget_sec=None):
        from kernelforge.knowledge.pr_knowledge.client import FetchOutcome

        if all((params or {}).get("limit") == 1 for _, params in requests):
            outcomes = []
            failed = False
            for path, _ in requests:
                repo = path[len("/repos/") : -len("/prs")]
                if repo == "ROCm/aiter":
                    outcomes.append(FetchOutcome(path, payload={"items": [{"number": 1}]}))
                elif not failed:
                    outcomes.append(FetchOutcome(path, error=PRContractError("bad payload")))
                    failed = True
                else:
                    outcomes.append(FetchOutcome(path, payload=None))
            return outcomes
        return [FetchOutcome(path, error=PRTransportError("offline")) for path, _ in requests]


def test_identify_needs_both_a_path_and_candidates():
    client = _PathIndexClient({})

    assert identify_repo_by_path(client, "", ("ROCm/aiter",)) == ("", 0, "")
    assert identify_repo_by_path(client, "a/b.cu", ()) == ("", 0, "")


def _fork_workspace(tmp_path):
    (tmp_path / "csrc").mkdir()
    (tmp_path / "csrc" / "k.cu").write_text("// kernel")
    return {
        "workspace_dir": str(tmp_path),
        "query": PrReferenceQuery(
            git_remote="https://github.com/carlushuang/aiter-k3.git",
            source_files=["csrc/k.cu"],
            operator_name="mha",
        ),
    }


def test_probe_contract_error_outranks_later_discovery_outage(tmp_path):
    options = _fork_workspace(tmp_path)
    payload = _pr_payload(1)
    payload["distill"]["components"] = ["mha"]
    collect_references(
        workspace_dir=options["workspace_dir"],
        query=PrReferenceQuery(kernel_backend="aiter", operator_name="mha"),
        client=_StubClient(by_query={"mha": [1]}, prs={1: payload}),
    )

    result = collect_references(
        client=_ContractProbeUnavailableDiscovery({}),
        **options,
    )

    assert result.injected
    assert result.stats["degraded_reason"] == REASON_CONTRACT_ERROR


def test_probe_contract_error_is_reported_without_starting_discovery(tmp_path):
    result = collect_references(
        client=_InvalidProbeClient({}),
        **_fork_workspace(tmp_path),
    )

    assert result.reason == REASON_CONTRACT_ERROR
    assert result.repo == ""
    assert result.stats["http_calls"] == len(PR_REPOS_EXPECTED)


def test_probe_requests_are_counted_as_http_calls(tmp_path):
    """Probing is real traffic."""
    client = _PathIndexClient({"csrc/k.cu": "ROCm/aiter"}, by_query={"mha": [1]}, prs={1: _pr_payload(1)})

    result = collect_references(client=client, **_fork_workspace(tmp_path))

    assert result.stats["http_calls"] >= len(PR_REPOS_EXPECTED)


def test_probe_requests_are_counted_when_identification_fails(tmp_path):
    """The degraded path spent those requests too."""
    client = _PathIndexClient({})

    result = collect_references(client=client, **_fork_workspace(tmp_path))

    assert result.reason == "repo_untracked"
    assert result.repo == ""
    assert result.stats["http_calls"] == len(PR_REPOS_EXPECTED)


class _BudgetRecordingClient(_PathIndexClient):
    """Records the budget each ``?file_path=`` batch was given."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.budgets: list[float | None] = []

    def get_many(self, requests, *, budget_sec=None):
        if any((params or {}).get("limit") == 1 for _, params in requests):
            self.budgets.append(budget_sec)
        return super().get_many(requests, budget_sec=budget_sec)


def test_a_budget_spent_before_probing_starts_no_probe(tmp_path):
    class _SlowListing(_BudgetRecordingClient):
        def list_repos(self, *, timeout_sec=None):
            time.sleep(0.1)
            return super().list_repos(timeout_sec=timeout_sec)

    client = _SlowListing({"csrc/k.cu": "ROCm/aiter"}, by_query={"mha": [1]}, prs={1: _pr_payload(1)})

    result = collect_references(client=client, budget_sec=0.05, **_fork_workspace(tmp_path))

    assert result.reason == REASON_SKIPPED_DEADLINE
    assert client.budgets == [], "probing must not start past the deadline"


def test_an_unset_budget_does_not_starve_probing(tmp_path):
    """Fall back to the configured default rather than to no deadline at all."""
    client = _BudgetRecordingClient({"csrc/k.cu": "ROCm/aiter"}, by_query={"mha": [1]}, prs={1: _pr_payload(1)})

    result = collect_references(client=client, **_fork_workspace(tmp_path))

    assert len(client.budgets) == 1
    assert 0 < client.budgets[0] <= 30.0
    assert result.repo == "ROCm/aiter"


def test_repo_drift_warns_but_does_not_block(tmp_path, caplog):
    """The tracked set is server-side config; drift is a warning, not a stop."""

    class _Drifted(_StubClient):
        def list_repos(self, *, timeout_sec=None):
            return [{"repo_name": "ROCm/aiter", "is_active": True}]

    client = _Drifted(by_query={"moe": [1]}, prs={1: _pr_payload(1)})

    with caplog.at_level("WARNING"):
        result = collect_references(
            workspace_dir=str(tmp_path),
            query=PrReferenceQuery(kernel_backend="aiter", operator_name="moe"),
            client=client,
        )

    assert result.injected
    assert any("drift" in record.message for record in caplog.records)


def test_provenance_is_a_sidecar_not_a_manifest_field(tmp_path):
    """Adding a key to the best manifest makes a resumed campaign raise."""
    path = write_provenance(str(tmp_path), {"winning_iteration": 7, "prs": [959]})

    assert path.name == "provenance.json"
    assert json.loads(path.read_text())["prs"] == [959]
