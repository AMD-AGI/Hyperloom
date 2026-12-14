# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
from collections.abc import Callable
from importlib import resources
from typing import Any

import pytest
from hyperloom.measure.tests.bundle_factory import (
    REQUEST_ID,
    STAGING,
    base_launch,
    point_document,
    point_yaml,
    spec_document,
    spec_json,
)
from jsonschema import Draft202012Validator

from hyperloom_common.amd_smi import NPM_STATES
from hyperloom_common.gpu_card import GpuCard
from hyperloom.common.gpu_partition import MODE_PARTITION_COUNTS
from hyperloom.common.gpu_power_settings import PERF_LEVELS, DeclaredPowerSettings
from hyperloom.launch.server_pins import ServerPins
from hyperloom.measure import spec as spec_module
from hyperloom.measure.declared_hardware import DeclaredHardware
from hyperloom.measure.docs import DocumentError
from hyperloom.measure.long_context.plan import LongContextPlan
from hyperloom.measure.spec import (
    MeasurementSpec,
    blob_input_path,
    canonical_for_fingerprint,
    fingerprint,
    spec_sha256,
)

VERSION = "1.1.3+gtest"


def _validator(name: str) -> Draft202012Validator:
    return Draft202012Validator(json.loads(resources.files("hyperloom.contracts").joinpath(name).read_text()))


VALIDATOR = _validator("measurement_spec.v2.schema.json")


def _fp(document: dict[str, Any], **kwargs: Any) -> str:
    return fingerprint(
        MeasurementSpec.from_document(document), hyperloom_version=kwargs.pop("version", VERSION), **kwargs
    )


def _edit(change: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
    document = copy.deepcopy(spec_document())
    change(document)
    return document


def _yaml(document: dict[str, Any], text: str) -> None:
    document["config"] = [point_document(text)]


def test_a_sheet_round_trips_through_bytes_and_keeps_its_hash() -> None:
    spec = MeasurementSpec.from_document(spec_document())
    again = MeasurementSpec.from_bytes(spec.to_bytes())
    assert again == spec and again.to_bytes() == spec.to_bytes()
    assert spec.sha256() == spec_sha256(spec.to_bytes()) == hashlib.sha256(spec.to_bytes()).hexdigest()


def test_the_sheet_hash_changes_with_any_changed_byte() -> None:
    base = MeasurementSpec.from_document(spec_document()).sha256()
    assert MeasurementSpec.from_document(_edit(lambda d: d.update(request_id="other"))).sha256() != base


def test_the_valid_sheet_passes_the_json_schema() -> None:
    assert list(VALIDATOR.iter_errors(spec_document())) == []


def _other_staging(document: dict[str, Any]) -> None:
    other = dataclasses.replace(STAGING, interpreter_version="3.12.16")
    document["tools"]["inference_suite"] = {"staging": other.sha256(), "normalised": other.to_document()}


NEGATIVES: dict[str, Callable[[dict[str, Any]], None]] = {
    "unknown top-level key": lambda d: d.update(surprise=1),
    "missing section": lambda d: d.pop("outputs"),
    "other schema version": lambda d: d.update(schema="hyperloom.measurement-spec/v3"),
    "unknown kind": lambda d: d.update(kind="bench"),
    "bool as gpu_count": lambda d: d["hardware"].update(gpu_count=True),
    "zero gpus": lambda d: d["hardware"].update(gpu_count=0),
    "zero power cap": lambda d: d["hardware"].update(power_cap_w=0),
    "power cap as text": lambda d: d["hardware"].update(power_cap_w="1400"),
    "partition mode with its memory mode": lambda d: d["hardware"].update(partition_mode="CPX/NPS4"),
    "unknown perf level": lambda d: d["hardware"].update(perf_level="turbo"),
    "zero sclk maximum": lambda d: d["hardware"].update(sclk_max_mhz=0),
    "fractional sclk maximum": lambda d: d["hardware"].update(sclk_max_mhz=2400.5),
    "unknown power management state": lambda d: d["hardware"].update(npm="on"),
    "zero node power limit": lambda d: d["hardware"].update(node_power_limit_w=0),
    "shared node permission as text": lambda d: d["hardware"].update(allow_shared_npm_node="yes"),
    "priority out of range": lambda d: d["meta"].update(priority=5),
    "confirm without retest_of": lambda d: d["meta"].update(purpose="confirm"),
    "bad image digest": lambda d: d["image"].update(digest="sha256:xyz"),
    "short commit": lambda d: d["tools"]["inferencex"].update(commit="abc"),
    "staging not a sha256": lambda d: d["tools"]["inference_suite"].update(staging="sha256:" + STAGING.sha256()),
    "staging without its normalised manifest": lambda d: d["tools"]["inference_suite"].pop("normalised"),
    "normalised manifest with a path": lambda d: d["tools"]["inference_suite"]["normalised"].update(path="/opt/x"),
    "normalised package without its wheel": lambda d: d["tools"]["inference_suite"]["normalised"]["packages"][0].pop(
        "wheel_sha256"
    ),
    "no base launch": lambda d: d["procedure"].pop("base_launch"),
    "absolute entry path": lambda d: d["environment"]["roots"][0]["entries"][0].update(path="/etc/x"),
    "dotdot entry path": lambda d: d["environment"]["roots"][0]["entries"][0].update(path="a/../b"),
    "upsert without blob": lambda d: d["environment"]["roots"][0]["entries"][0].pop("blob"),
    "delete with blob": lambda d: d["environment"]["roots"][0]["entries"][1].update(blob="sha256:" + "0" * 64),
    "bad mode": lambda d: d["environment"]["roots"][0]["entries"][0].update(mode="rw"),
    "bad env name": lambda d: d["process_env"].update({"A-B": "x"}),
    "platform variable outside the list": lambda d: d["platform_env"].update({"LD_PRELOAD": "x"}),
    "duplicate unset": lambda d: d.update(unset_envs=["A", "A"]),
    "bad attachment kind": lambda d: d["attachments"][0].update(kind="socket"),
    "bad attachment id": lambda d: d["attachments"][0].update(id="../x"),
    "absolute result_dir": lambda d: d["outputs"].update(result_dir="/tmp/out"),
    "zero measure rounds": lambda d: d["procedure"]["rounds"].update(measure=0),
    "unknown prep": lambda d: d["procedure"].update(prep="sweep"),
    "zero boot budget": lambda d: d["procedure"].update(boot_budget_sec=0),
    "boot budget not a number": lambda d: d["procedure"].update(boot_budget_sec="3600"),
    "accuracy kind without accuracy": lambda d: d.update(kind="accuracy"),
}


@pytest.mark.parametrize("name", sorted(NEGATIVES))
def test_a_sheet_that_breaks_the_contract_is_refused_by_the_reader_and_by_the_schema(name: str) -> None:
    document = _edit(NEGATIVES[name])
    with pytest.raises(DocumentError):
        MeasurementSpec.from_document(document)
    assert list(VALIDATOR.iter_errors(document)) != [], "the schema accepts what the reader refuses"


def test_a_config_whose_hash_does_not_match_its_text_is_refused() -> None:
    document = _edit(lambda d: d["config"][0].update(yaml=d["config"][0]["yaml"] + "# edited\n"))
    with pytest.raises(DocumentError, match="does not match the YAML text"):
        MeasurementSpec.from_document(document)


_KEY, _MANIFEST = "1" * 64, "2" * 64


def _built(d: dict[str, Any]) -> None:
    d["environment"]["roots"][0]["kind"] = "runtime"
    d["environment"]["builds"] = [
        {"root_id": d["environment"]["roots"][0]["id"], "key": _KEY, "manifest_sha256": _MANIFEST}
    ]


def test_a_runtime_root_names_its_ready_build_and_the_build_is_in_the_fingerprint() -> None:
    document = _edit(_built)
    spec = MeasurementSpec.from_document(document)

    assert [(b.key, b.manifest_sha256) for b in spec.environment.builds] == [(_KEY, _MANIFEST)]
    assert MeasurementSpec.from_bytes(spec.to_bytes()) == spec
    assert list(VALIDATOR.iter_errors(document)) == []
    other = _edit(lambda d: (_built(d), d["environment"]["builds"][0].update(manifest_sha256="3" * 64)))
    assert _fp(document) != _fp(other), "another manifest is another measurement"
    assert canonical_for_fingerprint(spec)["environment"]["builds"][0]["key"] == _KEY


def test_a_sheet_with_no_build_leaves_the_key_out_so_its_bytes_and_fingerprint_are_unchanged() -> None:
    spec = MeasurementSpec.from_document(spec_document())

    assert "builds" not in spec.to_document()["environment"]
    assert spec.to_document()["environment"] == spec_document()["environment"]


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (
            lambda d: (_built(d), d["environment"].pop("builds")),
            r"each runtime or executable root needs exactly one build, .* \(built roots \['sglang'\], builds \[\]\)",
        ),
        (lambda d: (_built(d), d["environment"]["builds"][0].update(root_id="nowhere")), "each build names a root"),
        (
            lambda d: (_built(d), d["environment"]["builds"].append(dict(d["environment"]["builds"][0]))),
            "each runtime or executable root needs exactly one build",
        ),
        (lambda d: (_built(d), d["environment"]["builds"][0].update(key="k")), "builds"),
        (lambda d: d["environment"].update(builds=[]), "an empty list"),
        (lambda d: (_built(d), d["environment"]["builds"][0].update(extra=1)), "extra"),
    ],
    ids=["runtime-root-without-build", "build-of-no-root", "two-builds", "bad-key", "empty", "unknown-field"],
)
def test_a_build_that_does_not_name_exactly_one_runtime_root_is_refused(change: Any, reason: str) -> None:
    document = _edit(change)

    with pytest.raises(DocumentError, match=reason):
        MeasurementSpec.from_document(document)


def _executable(d: dict[str, Any]) -> None:
    _built(d)
    d["environment"]["roots"][0].update(kind="executable", entries=[])


def test_an_executable_root_names_its_ready_build_and_lays_no_file() -> None:
    document = _edit(_executable)
    spec = MeasurementSpec.from_document(document)

    assert [(r.kind, r.entries) for r in spec.environment.roots] == [("executable", ())]
    assert MeasurementSpec.from_bytes(spec.to_bytes()) == spec
    assert list(VALIDATOR.iter_errors(document)) == []


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (
            lambda d: (_executable(d), d["environment"].pop("builds")),
            r"each runtime or executable root needs exactly one build, .* \(built roots \['sglang'\], builds \[\]\)",
        ),
        (
            lambda d: (
                _executable(d),
                d["environment"]["roots"][0]["entries"].append({"path": "x.py", "op": "delete"}),
            ),
            "an executable root lays no file over a package",
        ),
    ],
    ids=["without-build", "with-entries"],
)
def test_an_executable_root_without_its_build_or_with_files_is_refused(change: Any, reason: str) -> None:
    with pytest.raises(DocumentError, match=reason):
        MeasurementSpec.from_document(_edit(change))


def test_a_package_root_may_name_the_build_of_its_jit_modules() -> None:
    """aiter's package root names the CPU build of the modules its patch touches; which package may have
    one is the runner's to say."""
    document = _edit(lambda d: (_built(d), d["environment"]["roots"][0].update(kind="package")))

    spec = MeasurementSpec.from_document(document)

    assert [b.root_id for b in spec.environment.builds] == [spec.environment.roots[0].id]


def test_duplicate_json_keys_and_non_finite_numbers_are_refused() -> None:
    text = spec_json(spec_document()).decode()
    with pytest.raises(DocumentError, match="duplicate"):
        MeasurementSpec.from_bytes(text.replace('"kind": "test"', '"kind": "test", "kind": "profile"').encode())
    with pytest.raises(DocumentError, match="NaN"):
        MeasurementSpec.from_bytes(text.replace('"deadline_unix": 1790000000.0', '"deadline_unix": NaN').encode())
    with pytest.raises(DocumentError, match="not valid"):
        MeasurementSpec.from_bytes(b"\xff\xfe")
    with pytest.raises(DocumentError, match="top level"):
        MeasurementSpec.from_bytes(b"[]")


def test_the_fingerprint_is_sixteen_hex_digits_and_stable() -> None:
    first = _fp(spec_document())
    assert len(first) == 16 and int(first, 16) >= 0
    assert _fp(copy.deepcopy(spec_document())) == first


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.update(request_id="a-completely-different-id"),
        lambda d: d["meta"].update(purpose="confirm", retest_of="r0", branch_id="b9", priority=0, parent_commit="zz"),
        lambda d: d["procedure"].update(deadline_unix=1.0),
        lambda d: _yaml(d, d["config"][0]["yaml"].replace("/shared/u1/sess-a/pids", "/shared/u2/sess-b/pids")),
        lambda d: d["environment"].update(blob_root="/shared/u2/other/blobs"),
    ],
    ids=["request_id", "meta", "deadline", "yaml path field", "blob_root"],
)
def test_the_fingerprint_ignores_what_is_not_measurement_content(change) -> None:
    assert _fp(_edit(change)) == _fp(spec_document())


def test_a_sheet_naming_a_runtime_snapshot_is_refused_and_the_fingerprint_keeps_a_null_runtime() -> None:
    document = _edit(lambda d: d["environment"].update(runtime={"snapshot": "/s", "manifest_sha256": "66" * 32}))
    assert list(VALIDATOR.iter_errors(document)), "the schema allows only null"
    with pytest.raises(DocumentError, match="runtime: must be null"):
        MeasurementSpec.from_document(document)

    canonical = spec_module.canonical_for_fingerprint(MeasurementSpec.from_document(spec_document()))
    assert "runtime" in canonical["environment"] and canonical["environment"]["runtime"] is None


def test_a_sheet_naming_model_hashes_is_refused() -> None:
    document = _edit(lambda d: d["model_hashes"].update({"config.json": "bb" * 32}))
    assert list(VALIDATOR.iter_errors(document)), "the schema allows only an empty object"
    with pytest.raises(DocumentError, match="model_hashes: must be empty"):
        MeasurementSpec.from_document(document)

    assert MeasurementSpec.from_document(spec_document()).to_document()["model_hashes"] == {}


DECLARED = {
    "power_cap_w": 1400,
    "partition_mode": "SPX",
    "perf_level": "auto",
    "sclk_max_mhz": 2400,
    "npm": "enabled",
    "node_power_limit_w": 9000,
    "allow_shared_npm_node": True,
}


def test_a_sheet_carries_what_the_session_declares_its_cards_run_at() -> None:
    document = _edit(lambda d: d["hardware"].update(DECLARED))
    assert list(VALIDATOR.iter_errors(document)) == []

    spec = MeasurementSpec.from_document(document)

    power = DeclaredPowerSettings(
        power_cap_w=1400.0, perf_level="auto", sclk_max_mhz=2400, npm="enabled", node_power_limit_w=9000.0
    )
    assert spec.hardware.declared == DeclaredHardware(power, partition_mode="SPX", allow_shared_npm_node=True)
    written = spec.to_document()["hardware"]
    assert {key: written[key] for key in DECLARED} == DECLARED
    assert MeasurementSpec.from_bytes(spec.to_bytes()) == spec


def test_a_sheet_that_declares_nothing_writes_a_null_cap_and_mode_and_no_other_declaration() -> None:
    spec = MeasurementSpec.from_document(spec_document())

    assert spec.hardware.declared == DeclaredHardware()
    written = spec.to_document()["hardware"]
    assert set(written) == {"gpu_type", "gpu_count", "power_cap_w", "partition_mode", "card"}
    assert (written["power_cap_w"], written["partition_mode"]) == (None, None)


def test_the_schema_lists_the_levels_states_and_modes_the_reader_takes() -> None:
    hardware = VALIDATOR.schema["properties"]["hardware"]["properties"]

    assert tuple(hardware["perf_level"]["enum"]) == PERF_LEVELS
    assert tuple(hardware["npm"]["enum"]) == NPM_STATES
    assert tuple(hardware["partition_mode"]["enum"]) == (*MODE_PARTITION_COUNTS, None)


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d["hardware"].update(gpu_count=2),
        lambda d: d["hardware"].update(power_cap_w=750),
        lambda d: d["hardware"].update(partition_mode="CPX"),
        lambda d: d["image"].update(digest="sha256:" + "99" * 32),
        _other_staging,
        lambda d: d["process_env"].update(AITER_LOG_LEVEL="DEBUG"),
        lambda d: d["platform_env"].update(NCCL_IB_SL="4"),
        lambda d: d["unset_envs"].append("OTHER"),
        lambda d: d["procedure"]["rounds"].update(measure=4),
        lambda d: d["procedure"].update(accuracy=True),
        lambda d: d["environment"]["roots"][0]["entries"][0].update(blob="sha256:" + "88" * 32),
        lambda d: d["attachments"][0].update(manifest_sha256="aa" * 32),
        lambda d: _yaml(d, d["config"][0]["yaml"].replace("port: 8000", "port: 8001")),
    ],
    ids=[
        "gpu_count",
        "declared power cap",
        "declared partition mode",
        "image",
        "staging",
        "process_env",
        "platform_env",
        "unset_envs",
        "rounds",
        "accuracy",
        "overlay blob",
        "attachment hash",
        "yaml value",
    ],
)
def test_the_fingerprint_changes_with_measurement_content(change) -> None:
    assert _fp(_edit(change)) != _fp(spec_document())


def test_the_runner_version_is_part_of_the_fingerprint() -> None:
    assert _fp(spec_document(), version="1.1.4") != _fp(spec_document())
    with pytest.raises(DocumentError, match="version"):
        _fp(spec_document(), version="")


def test_the_canonical_form_keeps_blob_and_attachment_hashes_but_no_locations() -> None:
    canonical = canonical_for_fingerprint(MeasurementSpec.from_document(spec_document()))
    text = json.dumps(canonical)
    assert "blob_root" not in text and "snapshot" not in text and "sess-a" not in text
    assert "55" * 32 in text and "44" * 32 in text


#: YAML values the loader cannot load, or loads to a string UTF-8 cannot encode.
_UNLOADABLE = {
    "an-integer-past-the-digit-limit": "9" * 4301,
    "nesting-past-the-loader-stack": "[" * 20_000 + "]" * 20_000,
    "a-day-no-month-has": "2026-02-30",
    "a-lone-surrogate": '"\\ud800"',
}


def _anchor_chain(levels: int) -> str:
    """One line per level, each anchor a list of the one before: the last nests ``levels`` lists in a short text."""
    return "a0: &a0 [x]\n" + "".join(f"a{i}: &a{i} [*a{i - 1}]\n" for i in range(1, levels))


@pytest.mark.parametrize(
    ("text", "match"),
    [
        pytest.param("a: [unclosed\n", "not valid YAML", id="does-not-parse"),
        pytest.param("model: m\nwhen: 2026-01-01\n", "JSON cannot hold", id="json-cannot-hold-a-date"),
        pytest.param("model: m\nratio: .nan\n", "JSON cannot hold", id="json-cannot-hold-a-non-finite-float"),
        pytest.param("model: m\nseen: !!set {a: null}\n", "JSON cannot hold", id="json-cannot-hold-a-set"),
        *(pytest.param(f"model: {_UNLOADABLE[name]}\n", "spec.config.yaml", id=name) for name in sorted(_UNLOADABLE)),
        *(pytest.param(_anchor_chain(n), "levels deep", id=f"a-chain-of-{n}-anchors") for n in (600, 1000)),
    ],
)
def test_a_yaml_the_fingerprint_cannot_read_is_refused_when_fingerprinting(text: str, match: str) -> None:
    with pytest.raises(DocumentError, match=match):
        _fp(_edit(lambda d: _yaml(d, text)))


def test_a_config_whose_yaml_is_not_unicode_text_is_refused_by_the_reader() -> None:
    document = _edit(lambda d: d["config"][0].update(yaml="model: \ud800\n"))
    raw = json.dumps(document).encode()
    assert b"\\ud800" in raw, "the JSON text carries the lone surrogate as an escape"
    with pytest.raises(DocumentError, match=r"spec\.config\[0\]\.yaml"):
        MeasurementSpec.from_bytes(raw)
    with pytest.raises(DocumentError, match=r"spec\.config\[0\]\.yaml"):  # a sheet built in code, not read from JSON
        MeasurementSpec.from_document(document)


@pytest.mark.parametrize(
    ("first", "second", "match"),
    [
        *(
            pytest.param("", f"extra: {_UNLOADABLE[name]}\n", "spec.config.yaml", id=name)
            for name in sorted(_UNLOADABLE)
        ),
        # In both points, so comparing them goes all the way down.
        *(
            pytest.param(_anchor_chain(n), _anchor_chain(n), "levels deep", id=f"a-chain-of-{n}-anchors")
            for n in (600, 1000)
        ),
    ],
)
def test_a_sweep_point_the_reader_cannot_read_is_refused_by_the_reader(first: str, second: str, match: str) -> None:
    with pytest.raises(DocumentError, match=match):
        MeasurementSpec.from_document(_sweep(point_yaml(conc=4) + first, point_yaml(conc=8) + second))


_BOUND = spec_module._MAX_YAML_DEPTH


def _pair_chain(tag: str, first: str = "[x]") -> str:
    """A chain of ``!!omap`` or ``!!pairs`` links after ``first``, each a list of pairs: two levels per link. With the
    mapping at the top and ``first`` one list, it nests exactly as deep as the bound."""
    links = (_BOUND - 2) // 2
    return f"a0: &a0 {first}\n" + "".join(f"a{i}: &a{i} {tag} [{{k: *a{i - 1}}}]\n" for i in range(1, links + 1))


def _lists(levels: int) -> str:
    """Lists nested ``levels`` deep, written out, with no anchor."""
    return "k: " + "[" * levels + "x" + "]" * levels + "\n"


# The mapping at the top is a level too.
@pytest.mark.parametrize(
    "text",
    [_anchor_chain(_BOUND - 1), _pair_chain("!!omap"), _pair_chain("!!pairs"), _lists(_BOUND - 1)],
    ids=["a-chain-of-anchors", "a-chain-of-omap", "a-chain-of-pairs", "lists-written-out"],
)
def test_a_yaml_as_deep_as_the_bound_is_fingerprinted(text: str) -> None:
    assert _BOUND % 2 == 0, "the chains of pairs reach the bound exactly"
    _fp(_edit(lambda d: _yaml(d, text)))


@pytest.mark.parametrize(
    "text",
    [
        _anchor_chain(_BOUND),
        _anchor_chain(_BOUND - 1) + f"again: [*a{_BOUND - 2}]\n",
        "a: &a [x, *a]\n",
        _pair_chain("!!omap", first="[[x]]"),
        _pair_chain("!!pairs", first="[[x]]"),
        _lists(_BOUND),
    ],
    ids=[
        "a-longer-chain",
        "an-alias-a-level-deeper-than-where-its-anchor-was-measured",
        "an-anchor-in-its-own-value",
        "a-chain-of-omap-on-a-deeper-first-link",
        "a-chain-of-pairs-on-a-deeper-first-link",
        "lists-written-out",
    ],
)
def test_a_yaml_a_level_deeper_than_the_bound_is_refused(text: str) -> None:
    with pytest.raises(DocumentError, match="levels deep"):
        _fp(_edit(lambda d: _yaml(d, text)))


def _sweep(*points: str) -> dict[str, Any]:
    def change(d: dict[str, Any]) -> None:
        d["procedure"]["prep"] = "conc_sweep"
        d["config"] = [point_document(text) for text in points]

    return _edit(change)


def test_a_conc_sweep_arm_carries_one_point_per_level_that_differ_only_in_the_level() -> None:
    document = _sweep(point_yaml(conc=64), point_yaml(conc=32), point_yaml(conc=8))
    spec = MeasurementSpec.from_document(document)
    assert [p.yaml for p in spec.config] == [p["yaml"] for p in document["config"]]  # order is kept
    assert list(VALIDATOR.iter_errors(document)) == []
    assert _fp(document) != _fp(_sweep(point_yaml(conc=8), point_yaml(conc=32), point_yaml(conc=64)))


@pytest.mark.parametrize(
    ("document", "message", "schema_rejects"),
    [
        (lambda: _sweep(point_yaml(conc=4), point_yaml(conc=8, port=8001)), "more than the concurrency level", False),
        (lambda: _sweep(point_yaml(conc=4), point_yaml(conc=4)), "appears twice", False),
        (lambda: _sweep("model: a\n", "model: b\n"), "must contain a benchmark mapping", False),
        (_sweep, "at least one", True),
        (lambda: _edit(lambda d: d["config"].append(point_document(point_yaml(conc=8)))), "exactly one", True),
        (lambda: _edit(lambda d: d.update(config=[])), "exactly one", True),
    ],
    ids=[
        "server args differ",
        "duplicate point",
        "no benchmark block",
        "no point",
        "grid with two points",
        "grid with none",
    ],
)
def test_the_points_of_a_sheet_are_held_to_the_prep(document, message: str, schema_rejects: bool) -> None:
    doc = document()
    with pytest.raises(DocumentError, match=message):
        MeasurementSpec.from_document(doc)
    # Comparing YAML content is a rule only the reader states; counts the schema states as well.
    assert (list(VALIDATOR.iter_errors(doc)) != []) == schema_rejects


def test_a_blob_lives_at_in_blobs_under_its_bare_hex_hash() -> None:
    assert blob_input_path("sha256:" + "ab" * 32) == "/in/blobs/" + "ab" * 32
    for bad in ("ab" * 32, "sha256:xyz", "sha256:" + "AB" * 32, ""):
        with pytest.raises(DocumentError, match="not a blob reference"):
            blob_input_path(bad)


def test_the_request_id_in_the_sheet_is_the_one_given() -> None:
    assert MeasurementSpec.from_document(spec_document()).request_id == REQUEST_ID


@pytest.mark.parametrize("schema", ["hyperloom.measurement-spec/v1", "hyperloom.measurement-spec/v3"])
def test_a_sheet_of_another_version_is_refused_naming_the_one_the_reader_reads(schema: str) -> None:
    with pytest.raises(DocumentError, match="expected hyperloom.measurement-spec/v2"):
        MeasurementSpec.from_document(_edit(lambda d: d.update(schema=schema)))


def test_a_sheet_without_a_base_launch_is_refused_naming_both_schemas() -> None:
    with pytest.raises(DocumentError) as refused:
        MeasurementSpec.from_document(_edit(lambda d: d["procedure"].pop("base_launch")))

    assert "hyperloom.measurement-spec/v2" in str(refused.value) and "hyperloom-base-launch/1" in str(refused.value)


def test_a_staging_sha256_that_is_not_the_one_of_the_normalised_manifest_carried_is_refused() -> None:
    with pytest.raises(DocumentError, match="is not the sha256 of the normalised manifest it carries"):
        MeasurementSpec.from_document(_edit(lambda d: d["tools"]["inference_suite"].update(staging="d" * 64)))


def test_the_fingerprint_keeps_the_staging_sha256_and_not_the_normalised_manifest_it_stands_for() -> None:
    canonical = canonical_for_fingerprint(MeasurementSpec.from_document(spec_document()))

    assert canonical["tools"]["inference_suite"] == {"staging": STAGING.sha256()}


def test_a_sheet_carries_the_frozen_base_whole_and_names_the_staging() -> None:
    spec = MeasurementSpec.from_document(spec_document())

    assert spec.procedure.base_launch == base_launch()
    assert spec.tools.staging == STAGING
    assert MeasurementSpec.from_bytes(spec.to_bytes()).to_bytes() == spec.to_bytes()


def test_a_base_launch_whose_digest_does_not_match_its_content_is_refused() -> None:
    document = _edit(lambda d: d["procedure"]["base_launch"].update(args=["--edited"]))

    with pytest.raises(DocumentError, match="spec.procedure.base_launch"):
        MeasurementSpec.from_document(document)


@pytest.mark.parametrize(
    ("credential", "named"),
    [
        (lambda b: dataclasses.replace(b, env={**b.env, "HF_TOKEN": "hf_" + "q" * 34}), "env HF_TOKEN"),
        (lambda b: dataclasses.replace(b, args=(*b.args, "--api-key", "qqqqqqqq")), "arg "),
    ],
    ids=["env", "arg"],
)
def test_a_v2_sheet_whose_base_holds_a_credential_in_the_clear_is_refused_naming_where(credential, named) -> None:
    base = credential(base_launch()).to_document()

    with pytest.raises(DocumentError, match=f"unredacted credential in {named}") as refused:
        MeasurementSpec.from_document(_edit(lambda d: d["procedure"].update(base_launch=base)))

    assert "qqqq" not in str(refused.value)


def test_a_base_launch_over_64_kib_is_refused_when_the_sheet_is_written() -> None:
    def oversized(d: dict[str, Any]) -> None:
        d["procedure"]["base_launch"]["warnings"] = ["w" * spec_module.MAX_BASE_LAUNCH_BYTES]

    document = _edit(oversized)
    size = len(json.dumps(document["procedure"]["base_launch"], sort_keys=True, separators=(",", ":")).encode())

    with pytest.raises(DocumentError, match=rf"base_launch too large \({size} bytes > 65536\)"):
        MeasurementSpec.from_document(document)


def test_the_fingerprint_takes_the_base_by_its_digest() -> None:
    """When the base was resolved is not its identity; what its digest covers is."""
    resolved_later = dataclasses.replace(base_launch(), resolved_unix=1_800_000_000)
    other_args = dataclasses.replace(base_launch(), args=(*base_launch().args, "--disable-radix-cache"))

    def carrying(base: Any) -> dict[str, Any]:
        return _edit(lambda d: d["procedure"].update(base_launch=base.to_document()))

    assert _fp(carrying(resolved_later)) == _fp(spec_document())
    assert _fp(carrying(other_args)) != _fp(spec_document())
    canonical = canonical_for_fingerprint(MeasurementSpec.from_document(spec_document()))
    assert canonical["procedure"]["base_launch"] == base_launch().digest()


def test_a_sheet_that_gives_the_boot_a_budget_carries_it_and_the_schema_allows_it() -> None:
    document = _edit(lambda d: d["procedure"].update(boot_budget_sec=5400))

    spec = MeasurementSpec.from_document(document)

    assert spec.procedure.boot_budget_sec == 5400
    assert list(VALIDATOR.iter_errors(document)) == []
    assert MeasurementSpec.from_bytes(spec.to_bytes()) == spec


def test_a_sheet_carrying_the_sessions_server_pins_parses_them_and_they_are_part_of_its_identity() -> None:
    pins = {"args": ["--max-num-seqs", "128"], "unset": ["--max-model-len"]}
    document = _edit(lambda d: d["procedure"].update(server_pins=pins))

    spec = MeasurementSpec.from_document(document)

    assert spec.procedure.server_pins == ServerPins(("--max-num-seqs", "128"), ("--max-model-len",))
    assert list(VALIDATOR.iter_errors(document)) == []
    assert MeasurementSpec.from_bytes(spec.to_bytes()) == spec
    assert _fp(document) != _fp(spec_document())
    assert MeasurementSpec.from_document(spec_document()).procedure.server_pins == ServerPins()


def test_a_sheet_whose_server_pins_are_no_pins_document_is_refused_naming_where() -> None:
    document = _edit(lambda d: d["procedure"].update(server_pins={"args": "--max-num-seqs"}))

    with pytest.raises(DocumentError, match="spec.procedure.server_pins"):
        MeasurementSpec.from_document(document)


CARD = GpuCard("AMD Instinct MI355X", "75a3", "gfx950", 256, 294912, 8000.0, 2400)


def _with_card(**changes: Any) -> dict[str, Any]:
    return _edit(lambda d: d["hardware"].update(card={**dataclasses.asdict(CARD), **changes}))


def test_a_sheet_carries_the_session_s_card_as_its_reader_reads_it_and_the_schema_allows_it() -> None:
    document = _with_card()

    spec = MeasurementSpec.from_document(document)

    assert spec.hardware.card == CARD
    assert list(VALIDATOR.iter_errors(document)) == []
    assert MeasurementSpec.from_bytes(spec.to_bytes()) == spec


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"gfx": ""}, "gfx: expected a non-empty string"),
        ({"compute_units": 0}, "compute_units: must be at least 1"),
        ({"memory_mib": "294912"}, "memory_mib: expected an integer"),
        ({"engine_clock_mhz": 0}, "engine_clock_mhz: must be at least 1"),
        ({"memory_bandwidth_gbps": -1}, "memory_bandwidth_gbps: must be at least 0"),
        ({"name": None}, "name: expected a string"),
        ({"revision": "c1"}, "unknown key 'revision'"),
    ],
)
def test_a_card_that_breaks_its_contract_is_refused_by_the_reader_and_the_schema(change, message) -> None:
    document = _with_card(**change)

    with pytest.raises(DocumentError, match=message):
        MeasurementSpec.from_document(document)
    assert list(VALIDATOR.iter_errors(document)) != []


def _long_context(**changes: Any) -> dict[str, Any]:
    plan = {
        "prompt_set": "long-context-0123456789abcdef",
        "prompts_sha256": "a" * 64,
        "length": 131072,
        "max_new_tokens": 128,
        "concurrency": 4,
        "phase_cap_sec": 2400.0,
        "trigger": ["request long_context_check"],
    }
    return {**plan, **changes}


def test_a_sheet_that_asks_for_the_long_context_check_carries_the_plan_and_the_schema_allows_it() -> None:
    document = _edit(lambda d: d["procedure"].update(long_context=_long_context()))

    spec = MeasurementSpec.from_document(document)

    assert spec.procedure.long_context is not None and spec.procedure.long_context.length == 131072
    assert list(VALIDATOR.iter_errors(document)) == []
    assert MeasurementSpec.from_bytes(spec.to_bytes()) == spec


def test_a_sheet_that_asks_for_no_long_context_check_has_no_such_key_so_its_bytes_and_hash_are_unchanged() -> None:
    spec = MeasurementSpec.from_document(spec_document())

    assert spec.procedure.long_context is None and "long_context" not in spec.to_document()["procedure"]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"length": 10}, "must be at least 1024"),
        ({"max_new_tokens": 0}, "must be at least 1"),
        ({"concurrency": 0}, "must be at least 1"),
        ({"prompts_sha256": "nope"}, "does not match"),
        ({"prompt_set": "Bad Key"}, "does not match"),
        ({"phase_cap_sec": "slow"}, "expected a number"),
        ({"trigger": [""]}, "non-empty string"),
        ({"extra": 1}, "unknown key 'extra'"),
    ],
)
def test_a_long_context_plan_that_breaks_its_contract_is_refused_by_the_reader_and_the_schema(change, message) -> None:
    document = _edit(lambda d: d["procedure"].update(long_context=_long_context(**change)))

    with pytest.raises(DocumentError, match=message):
        MeasurementSpec.from_document(document)
    assert list(VALIDATOR.iter_errors(document)) != []


def test_a_max_new_tokens_beyond_what_the_headroom_covers_is_refused_by_the_schema_too() -> None:
    document = _edit(lambda d: d["procedure"].update(long_context=_long_context(max_new_tokens=129)))

    assert list(VALIDATOR.iter_errors(document)) != []
    with pytest.raises(DocumentError, match="max_new_tokens must be 1 to 128"):
        MeasurementSpec.from_document(document)


def test_the_fingerprint_changes_with_the_long_context_plan_because_the_measurement_then_is_another() -> None:
    base = _fp(spec_document())

    assert _fp(_edit(lambda d: d["procedure"].update(long_context=_long_context()))) != base


def test_a_plan_is_built_only_with_a_phase_cap_its_reader_accepts_so_what_it_writes_reads_back() -> None:
    def make(cap: float) -> LongContextPlan:
        return LongContextPlan("long-context-test", "a" * 64, 4096, phase_cap_sec=cap)

    with pytest.raises(DocumentError, match="phase_cap_sec"):
        make(0.5)
    plan = make(1.0)
    assert type(plan).parse(plan.to_document(), "plan") == plan
