# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import hashlib
import json
from dataclasses import dataclass, field, replace
from pathlib import Path

from hyperloom.contracts.recipe import (
    ComponentPatches,
    KernelArtifact,
    KernelKind,
    LaunchConfig,
    PatchRef,
    Recipe,
    apply,
)
import pytest

from hyperloom_multibranch.specialist.agent_import import (
    ComponentStart,
    KeepStores,
    KeptChange,
    KeptChangeError,
    added_at,
    import_delta,
    read_kept_change,
    read_snapshot,
    with_tables,
)
from hyperloom_multibranch.specialist.agent_import import SourceIncrement
from hyperloom_multibranch.specialist.agent_manifest import ConfigSource
from hyperloom_multibranch.specialist.worktree import Upstream

SGLANG = "https://github.com/sgl-project/sglang"
PIN = "1" * 40
OWN = PatchRef("patch/sglang/" + "e" * 64 + ".patch", "e" * 64)
ROOT = Recipe(
    "sha256:" + "d" * 64,
    launch=LaunchConfig("--tp 1 --mem-fraction-static 0.8", {"SGLANG_A": "1"}),
    components=(ComponentPatches("sglang", SGLANG, PIN, (OWN,)),),
)


class Store:
    """Stores each patch under its sha256, as the experiment repository does."""

    def __init__(self) -> None:
        self.texts: dict[str, str] = {}

    async def __call__(self, component: str, text: str) -> PatchRef:
        sha256 = hashlib.sha256(text.encode()).hexdigest()
        self.texts[sha256] = text
        return PatchRef(f"patch/{component}/{sha256}.patch", sha256)


async def _no_table(env: str, table: str, rows_only: bool) -> KernelArtifact:
    raise AssertionError(f"no table was expected, got one for {env}")


async def _from_root(imported: tuple[PatchRef, ...], cumulative: str) -> str:
    """The increment over a head that imported nothing yet: the keep's whole patch."""
    assert imported == (), f"the head imported nothing, got {imported}"
    return cumulative


def _stores(store: "Store", table=_no_table, increment: SourceIncrement = _from_root) -> KeepStores:
    return KeepStores(store, table, increment)


def _kept(seq: int, patch: str, args: str = ROOT.launch.server_args, envs: dict[str, str] | None = None) -> KeptChange:
    return KeptChange(seq, patch, args, dict(ROOT.launch.envs) if envs is None else envs, summary=f"keep {seq}")


def _started(launch: LaunchConfig, seq: int = 1, patch: str = "", summary: str = "") -> KeptChange:
    return KeptChange(seq, patch, launch.server_args, dict(launch.envs), summary)


def test_a_keep_whose_config_the_source_cannot_read_is_refused_naming_the_file() -> None:
    source = ConfigSource("agent/config.json", "server_flags", "server_env")

    with pytest.raises(KeptChangeError, match="agent/config.json"):
        read_kept_change(_started(ROOT.launch, patch="diff\n"), {"server_flags": "--tp 1"}, source)


async def test_a_keep_of_a_component_new_on_the_head_names_the_upstream_its_package_was_built_from() -> None:
    bare = Recipe("sha256:" + "d" * 64, launch=ROOT.launch)
    upstream = Upstream(SGLANG, "2" * 40)

    imported = await import_delta(
        _kept(1, "diff A\n"), root=bare, head=bare, component="sglang", stores=_stores(Store())
    )
    assert imported is not None
    delta = added_at(imported, bare, upstream)

    [change] = delta.components
    assert (change.upstream_repo, change.upstream_ref) == (SGLANG, "2" * 40)
    [made] = apply(bare, delta).components
    assert (made.upstream_repo, made.upstream_ref) == (SGLANG, "2" * 40)


TABLE_ENV = "AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE"


def _artifact(text: str, target: str = "gemm_a8w8") -> KernelArtifact:
    sha256 = hashlib.sha256(text.encode()).hexdigest()
    load = {"load": {"via": "env_file", "env": TABLE_ENV}}
    return KernelArtifact(KernelKind.GEMM, target, f"kernel/gemm/{target}/{sha256}.csv", sha256, load)


def test_a_keep_carries_the_text_of_each_table_file_of_the_agent_s_own_as_it_was_at_the_keep(tmp_path: Path) -> None:
    owned = tmp_path / "worktree"
    (owned / "configs").mkdir(parents=True)
    table = owned / "configs" / "tuned.csv"
    table.write_text("M,N,K\n64,5120,5120\n", encoding="utf-8")
    (tmp_path / "elsewhere.csv").write_text("M,N,K\n", encoding="utf-8")
    envs = {
        TABLE_ENV: str(table),
        "AITER_CONFIG_GEMM_BF16": str(tmp_path / "elsewhere.csv"),
        "AITER_CONFIG_FMOE": "configs/tuned.csv",
        "SGLANG_TABLE": str(table),
    }

    kept = with_tables(_kept(1, "", envs=envs), (owned,))
    table.write_text("rewritten after the keep\n", encoding="utf-8")

    assert kept.tables == {str(table): "M,N,K\n64,5120,5120\n"}


async def _table(env: str, table: str, rows_only: bool) -> KernelArtifact:
    assert env == TABLE_ENV and rows_only
    return _artifact(table)


def _with_table(seq: int, path: str, table: str) -> KeptChange:
    kept = _kept(seq, "", envs={**ROOT.launch.envs, TABLE_ENV: path})
    return KeptChange(kept.seq, "", kept.server_args, kept.envs, kept.summary, {path: table})


async def test_a_later_table_replaces_the_imported_one_and_a_keep_without_it_drops_it() -> None:
    path, stores = "/w/tuned.csv", _stores(Store(), _table)
    imported = await import_delta(
        _with_table(1, path, "rows A\n"), root=ROOT, head=ROOT, component="sglang", stores=stores
    )
    assert imported is not None
    head = apply(ROOT, imported)

    replaced = await import_delta(
        _with_table(2, path, "rows A+B\n"), root=ROOT, head=head, component="sglang", stores=stores
    )
    dropped = await import_delta(_kept(3, ""), root=ROOT, head=head, component="sglang", stores=stores)
    same = await import_delta(_with_table(4, path, "rows A\n"), root=ROOT, head=head, component="sglang", stores=stores)

    assert replaced is not None and apply(head, replaced).kernels == (_artifact("rows A+B\n"),)
    assert dropped is not None and apply(head, dropped).kernels == ()
    assert same is None


def test_an_environment_string_that_is_not_name_value_words_is_refused_naming_the_file() -> None:
    source = ConfigSource("result.json", "flags", "env", "checkout", adds=True)

    with pytest.raises(KeptChangeError, match="result.json"):
        read_kept_change(_started(ROOT.launch), {"flags": "", "env": "--not-an-assignment"}, source)


def _listing(*paths: object) -> str:
    image = "/sgl-workspace/aiter/aiter/configs"
    defaults = [f"{image}/a8w8_blockscale_bpreshuffle_tuned_gemm.csv", f"{image}/model_configs/dsv3.csv"]
    return ":".join([*defaults, *map(str, paths)])


def test_tables_of_one_variable_under_other_headers_are_refused(tmp_path: Path) -> None:
    (tmp_path / "a.csv").write_text("M,N,K\n1,1,1\n", encoding="utf-8")
    (tmp_path / "b.csv").write_text("M,N,K,us\n1,1,1,2.0\n", encoding="utf-8")
    envs = {TABLE_ENV: _listing(tmp_path / "a.csv", tmp_path / "b.csv")}

    with pytest.raises(KeptChangeError, match="headers"):
        with_tables(_kept(1, "", envs=envs), (tmp_path,))


ROOT_COMMIT = "a" * 40


def _snapshot_keep(outbox: Path, value: str, copied: dict[str, bytes], digests: dict[str, str] | None = None) -> None:
    """Snapshot 1 of ``outbox`` as a component agent writes one whose ``TABLE_ENV`` is the pathsep list ``value``: each part in
    ``copied`` copied under ``tables/<VAR>/<k>-<basename>`` in list order, the other parts in its path only."""

    directory = outbox / "0001"
    (directory / "tables" / TABLE_ENV).mkdir(parents=True)
    files = []
    for k, part in enumerate(value.split(":")):
        if part not in copied:
            continue
        file = f"tables/{TABLE_ENV}/{k}-{Path(part).name}"
        (directory / file).write_bytes(copied[part])
        digest = (digests or {}).get(part, hashlib.sha256(copied[part]).hexdigest())
        files.append({"path": part, "file": file, "sha256": digest, "bytes": len(copied[part])})
    keep = {"number": 1, "previous": None, "root": ROOT_COMMIT, "parent": ROOT_COMMIT, "commit": "b" * 40,
            "change": "own rows", "tables": {TABLE_ENV: {"path": value, "files": files}}}  # fmt: skip
    (directory / "keep.json").write_text(json.dumps(keep), encoding="utf-8")
    (directory / "change.patch").write_text("", encoding="utf-8")
    config = {"server_flags": ROOT.launch.server_args, "server_env": {TABLE_ENV: value}}
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")


def _read(outbox: Path, copies: tuple[str, ...]) -> KeptChange:
    return read_snapshot(outbox, 1, ROOT_COMMIT, "".join, ComponentStart(ROOT.launch, {}, copies))


def _start_files(tmp_path: Path) -> tuple[list[Path], Path, Path]:
    """MB's private copies of the image's default tables, the start's rows and the agent's own rows, on disk."""

    agent = tmp_path / "agent"
    defaults = [agent / "start-tables" / TABLE_ENV / "a.csv", agent / "start-tables" / TABLE_ENV / "model" / "b.csv"]
    start, own = agent / "start-tables" / "files" / "rows.csv", agent / "workspace" / "own.csv"
    texts = ("M,N,K\n1,5120,5120\n", "M,N,K\n2,5120,5120\n", "M,N,K\n64,5120,5120\n", "M,N,K\n256,5120,5120\n")
    for path, text in zip((*defaults, start, own), texts, strict=True):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return defaults, start, own


def test_a_multi_part_value_whose_copy_does_not_match_its_sha256_or_is_missing_is_refused(tmp_path: Path) -> None:
    defaults, start, own = _start_files(tmp_path)
    value = ":".join(map(str, (*defaults, start, own)))
    copied = {str(path): path.read_bytes() for path in (*defaults, start, own)}
    _snapshot_keep(tmp_path / "bad", value, copied, digests={str(own): "0" * 64})
    _snapshot_keep(tmp_path / "missing", value, copied)
    (tmp_path / "missing" / "0001" / "tables" / TABLE_ENV / "3-own.csv").unlink()
    _snapshot_keep(tmp_path / "unlisted", value, {str(path): copied[str(path)] for path in (*defaults, own)})

    with pytest.raises(KeptChangeError, match="sha256"):
        _read(tmp_path / "bad", tuple(map(str, defaults)))
    with pytest.raises(KeptChangeError, match="cannot be read"):
        _read(tmp_path / "missing", tuple(map(str, defaults)))
    with pytest.raises(KeptChangeError, match=str(start)):
        _read(tmp_path / "unlisted", tuple(map(str, defaults)))


#: A framework variable and the server flag it needs off (agent_import.FLAG_CONFLICTS).
MONOKERNEL, REPLAYSSM = "SGLANG_ENABLE_QWEN4_MONOKERNEL", "--enable-linear-replayssm-spec"


#: The launch a round resolves from an InferenceX recipe, and the start commit's own arguments, which add to it.
RESOLVED_FLAGS = f"--tp 1 {REPLAYSSM} --mem-fraction-static 0.8 --disable-radix-cache"
OWN_LAUNCH = LaunchConfig("--chunked-prefill-size 4096")


def _resolved_snapshot(tmp_path: Path, flags: str, envs: dict[str, str]) -> KeptChange:
    """Snapshot 1 of an agent MB started on ``RESOLVED_FLAGS`` with ``OWN_LAUNCH`` added, run with ``flags``."""

    directory = tmp_path / "keeps" / "0001"
    directory.mkdir(parents=True)
    keep = {"number": 1, "previous": None, "root": ROOT_COMMIT, "parent": ROOT_COMMIT, "commit": "b" * 40,
            "change": "a resolved flag", "tables": {}}  # fmt: skip
    (directory / "keep.json").write_text(json.dumps(keep), encoding="utf-8")
    (directory / "change.patch").write_text("", encoding="utf-8")
    (directory / "config.json").write_text(json.dumps({"server_flags": flags, "server_env": envs}), encoding="utf-8")
    start = {"server_flags": f"{RESOLVED_FLAGS} {OWN_LAUNCH.server_args}", "server_env": {}}
    return read_snapshot(tmp_path / "keeps", 1, ROOT_COMMIT, "".join, ComponentStart(OWN_LAUNCH, start, ()))


def test_a_flag_of_the_resolved_launch_a_variable_needs_off_is_read_as_removed_and_named(tmp_path: Path) -> None:
    kept = _resolved_snapshot(tmp_path, f"{RESOLVED_FLAGS} {OWN_LAUNCH.server_args}", {MONOKERNEL: "1"})

    assert (kept.server_args, kept.removed) == (OWN_LAUNCH.server_args, (REPLAYSSM,))
    assert kept.disabled == {REPLAYSSM: f"{MONOKERNEL}=1"}


async def test_a_source_only_snapshot_keeps_the_evaluation_settings_the_recipe_sets(tmp_path: Path) -> None:
    # MB starts the agent with the recipe's GSM8K_MIN in its config; the snapshot runs with it too.
    launch = LaunchConfig(ROOT.launch.server_args, {**ROOT.launch.envs, "GSM8K_MIN": "0.8"})
    recipe = replace(ROOT, launch=launch)
    _snapshot_keep(tmp_path, "", {})
    config = {"server_flags": launch.server_args, "server_env": dict(launch.envs)}
    (tmp_path / "0001" / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (tmp_path / "0001" / "change.patch").write_text("diff\n", encoding="utf-8")

    kept = read_snapshot(tmp_path, 1, ROOT_COMMIT, "".join, ComponentStart(launch, config, ()))
    delta = await import_delta(kept, root=recipe, head=recipe, component="sglang", stores=_stores(Store()))

    assert delta is not None and delta.config.unset_envs == () and delta.config.envs == {}


def test_a_snapshot_whose_json_nests_too_deep_to_parse_is_refused(tmp_path: Path) -> None:
    _snapshot_keep(tmp_path, "", {})
    (tmp_path / "0001" / "config.json").write_text("[" * 200_000 + "]" * 200_000, encoding="utf-8")

    with pytest.raises(KeptChangeError, match="config.json"):
        _read(tmp_path, ())


def test_a_snapshot_listing_a_table_file_whose_path_is_no_string_is_refused(tmp_path: Path) -> None:
    defaults, start, own = _start_files(tmp_path)
    value = ":".join(map(str, (*defaults, own)))
    _snapshot_keep(tmp_path / "outbox", value, {str(path): path.read_bytes() for path in (*defaults, own)})
    keep_file = tmp_path / "outbox" / "0001" / "keep.json"
    keep = json.loads(keep_file.read_text(encoding="utf-8"))
    keep["tables"][TABLE_ENV]["files"][-1]["path"] = [str(own)]
    keep_file.write_text(json.dumps(keep), encoding="utf-8")

    with pytest.raises(KeptChangeError, match=TABLE_ENV):
        _read(tmp_path / "outbox", tuple(map(str, defaults)))


@dataclass(frozen=True)
class Keep:
    """One snapshot of :func:`_outbox`: the files its change sets (to :data:`GONE` to delete one), its launch, the
    tables it lists and what its ``keep.json`` says it retracts (``None``: no ``retracts``); a ``served`` one was made
    on the root after the commit of the keep before it was gone, its ``files`` the whole tree."""

    files: dict[str, str] = field(default_factory=dict)
    envs: dict[str, str] = field(default_factory=dict)
    flags: str = ""
    tables: dict[str, object] = field(default_factory=dict)
    retracts: object = None
    served: bool = False


GONE = "<deleted>"


def _outbox(tmp_path: Path, *keeps: Keep) -> Path:
    """Snapshots 1, 2, ... of an outbox, each made on the one before."""

    outbox = tmp_path / "keeps"
    for number, kept in enumerate(keeps, start=1):
        directory = outbox / f"{number:04d}"
        directory.mkdir(parents=True)
        keep = {"number": number, "previous": number - 1 or None, "root": ROOT_COMMIT,
                "parent": ROOT_COMMIT if number == 1 or kept.served else f"{number - 1}" * 40,
                "commit": f"{number}" * 40, "change": f"keep {number}", "tables": kept.tables}  # fmt: skip
        if kept.served:
            keep["notes"] = f"the commit of keep {number - 1} is gone; this change is against the root"
        if kept.retracts is not None:
            keep["retracts"] = kept.retracts
        (directory / "keep.json").write_text(json.dumps(keep), encoding="utf-8")
        patch = "".join(f"diff --git a/{name} b/{name}\n{text}\n" for name, text in kept.files.items())
        (directory / ("served.patch" if kept.served else "change.patch")).write_text(patch, encoding="utf-8")
        launch = {"server_flags": kept.flags, "server_env": kept.envs}
        (directory / "config.json").write_text(json.dumps(launch), encoding="utf-8")
    return outbox


def _applied(patches: list[str]) -> str:
    """What the patches of :func:`_outbox` make of the root, as one patch from it: each file as the last sets it."""
    files: dict[str, str] = {}
    for patch in patches:
        for section in patch.split("diff --git a/")[1:]:
            header, text = section.split("\n", 1)
            files[header.split(" b/", 1)[-1]] = text
    return "".join(f"diff --git a/{name} b/{name}\n{text}" for name, text in files.items() if text != f"{GONE}\n")


def _read_newest(outbox: Path) -> KeptChange:
    newest = max(int(directory.name) for directory in outbox.iterdir())
    return read_snapshot(outbox, newest, ROOT_COMMIT, _applied, ComponentStart(LaunchConfig(""), {}, ()))


FINDING = {"iteration": 7, "keep": 2, "finding": "iter7-agentx-283-selection-invalid"}
TOPK = Keep({"vllm/topk.py": "v1"}, {"TOPK": "1"}, "--kv-cache-dtype fp8", {"T": {"sha256": "1" * 64}})


@pytest.mark.parametrize(
    "retracts",
    [7, {"iteration": 7, "keep": 4}, {"iteration": "7", "keep": 4, "finding": "f"}, {**FINDING, "keep": True}],
)
def test_a_snapshot_whose_retraction_names_no_iteration_keep_and_finding_is_refused(
    tmp_path: Path, retracts: object
) -> None:
    outbox = _outbox(tmp_path, Keep({"vllm/topk.py": "v1"}, retracts=retracts))

    with pytest.raises(KeptChangeError, match="retracts"):
        _read_newest(outbox)


def test_a_retraction_of_a_keep_before_the_one_its_chain_restarts_from_is_out_of_scope(tmp_path: Path) -> None:
    outbox = _outbox(
        tmp_path,
        Keep({"vllm/a.py": "v1"}),
        Keep({"vllm/topk.py": "v1"}, {"TOPK": "1"}),
        Keep({"vllm/a.py": "v1"}, served=True),
        Keep({}, retracts=FINDING),
    )

    retraction = _read_newest(outbox).retracts

    assert retraction is not None and retraction.beyond == "keep 2 is not among the keeps it was made on"
