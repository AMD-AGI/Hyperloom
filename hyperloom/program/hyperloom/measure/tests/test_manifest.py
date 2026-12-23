# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from collections.abc import Callable
from importlib import resources
from pathlib import Path
from typing import Any

import pytest
from hyperloom.measure.tests.bundle_factory import DEFAULT_FILES, manifest_document
from jsonschema import Draft202012Validator

from hyperloom.contracts.measurement import PhaseTiming
from hyperloom.contracts.power_settings import CardSettings, ObservedSettings
from hyperloom.measure import docs, signing
from hyperloom.measure.docs import DocumentError, parse_json_object
from hyperloom.measure.manifest import (
    CardOccupancyFacts,
    ResultManifest,
    RulePackFacts,
    encode_manifest,
    manifest_sha256,
)
from hyperloom.measure.phases import PhaseRecorder, manifest_document as phases_document
from hyperloom_common.checkout import import_roots


def _validator(name: str) -> Draft202012Validator:
    return Draft202012Validator(json.loads(resources.files("hyperloom.contracts").joinpath(name).read_text()))


VALIDATOR = _validator("measurement_result.v2.schema.json")
PUBLIC = signing.public_key_pem(signing.generate_private_key())
PACK_DIGEST = "sha256:" + "ab" * 32


def _document() -> dict[str, Any]:
    return manifest_document(DEFAULT_FILES, PUBLIC)


def _edit(change: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
    document = copy.deepcopy(_document())
    change(document)
    return document


def test_a_manifest_round_trips_and_passes_the_schema() -> None:
    document = _document()
    assert list(VALIDATOR.iter_errors(document)) == []
    manifest = ResultManifest.from_bytes(encode_manifest(document))
    assert manifest.request_id == document["request_id"] and manifest.total_size() == sum(
        map(len, DEFAULT_FILES.values())
    )


def test_a_manifest_names_the_staging_its_runner_ran() -> None:
    assert ResultManifest.from_document(_document()).runner.inference_suite_staging == "e" * 64
    with pytest.raises(DocumentError, match="inference_suite_staging"):
        ResultManifest.from_document(_edit(lambda d: d["runner"].pop("inference_suite_staging")))


@pytest.mark.parametrize("schema", ["hyperloom.measurement-result/v1", "hyperloom.measurement-result/v3"])
def test_a_manifest_of_another_version_is_refused_naming_the_one_the_reader_reads(schema: str) -> None:
    with pytest.raises(DocumentError, match="expected hyperloom.measurement-result/v2"):
        ResultManifest.from_document(_edit(lambda d: d.update(schema=schema)))


def test_a_manifest_states_the_rule_pack_its_runner_read_and_one_that_states_none_is_refused() -> None:
    stated = _edit(lambda d: d["runner"].update(rule_pack={"version": "2-test", "digest": PACK_DIGEST}))
    assert list(VALIDATOR.iter_errors(stated)) == []
    assert ResultManifest.from_document(stated).runner.rule_pack == RulePackFacts("2-test", PACK_DIGEST)
    for unstated in (
        _edit(lambda d: d["runner"].pop("rule_pack")),
        _edit(lambda d: d["runner"].update(rule_pack=None)),
    ):
        assert list(VALIDATOR.iter_errors(unstated)) != []
        with pytest.raises(DocumentError, match="rule_pack"):
            ResultManifest.from_document(unstated)


@pytest.mark.parametrize(
    ("stated", "expected"),
    [
        ({"state": "clean", "reason": None, "checks": 7}, CardOccupancyFacts("clean", None, 7)),
        ({"state": "clean", "checks": 3}, CardOccupancyFacts("clean", None, 3)),
        (
            {"state": "unknown", "reason": "no AMD GPU driver is loaded", "checks": 0},
            CardOccupancyFacts("unknown", "no AMD GPU driver is loaded", 0),
        ),
        (
            {"state": "foreign", "reason": "1 held the test's cards: pid 9 on card 0", "checks": 4},
            CardOccupancyFacts("foreign", "1 held the test's cards: pid 9 on card 0", 4),
        ),
        (
            {"state": "clean", "reason": None, "checks": 9, "method": "census+fdinfo"},
            CardOccupancyFacts("clean", None, 9, "census+fdinfo"),
        ),
        (
            {"state": "unknown", "reason": "no driver", "checks": 0, "method": None},
            CardOccupancyFacts("unknown", "no driver", 0),
        ),
        (
            {"state": "unobservable", "reason": "every GPU node is refused to this view", "checks": 0, "method": None},
            CardOccupancyFacts("unobservable", "every GPU node is refused to this view", 0),
        ),
    ],
)
def test_a_manifest_states_whether_its_cards_were_free_of_other_processes_and_why_not_when_it_could_not_say(
    stated: dict[str, Any], expected: CardOccupancyFacts
) -> None:
    document = _edit(lambda d: d["runner"].update(card_occupancy=stated))

    assert list(VALIDATOR.iter_errors(document)) == []
    assert ResultManifest.from_document(document).runner.card_occupancy == expected


def test_a_manifest_of_a_runner_with_no_card_states_no_occupancy() -> None:
    assert "card_occupancy" not in _document()["runner"]
    assert ResultManifest.from_document(_document()).runner.card_occupancy is None
    null = _edit(lambda d: d["runner"].update(card_occupancy=None))
    assert list(VALIDATOR.iter_errors(null)) == []
    assert ResultManifest.from_document(null).runner.card_occupancy is None


CARD = {"power_cap_w": 1400.0, "perf_level": "auto", "sclk_max_mhz": 2400.0, "partition_mode": "SPX"}


@pytest.mark.parametrize(
    ("stated", "expected"),
    [
        (
            {"observed": {"3": CARD, "0": CARD}, "node": {"npm": "disabled", "node_power_limit_w": 0.0}},
            ObservedSettings(
                (CardSettings(0, 1400.0, "auto", 2400.0, "SPX"), CardSettings(3, 1400.0, "auto", 2400.0, "SPX")),
                npm="disabled",
                node_power_limit_w=0.0,
            ),
        ),
        (
            {"observed": {"10": {**CARD, "power_cap_w": None}, "2": {}}, "node": None},
            ObservedSettings((CardSettings(2), CardSettings(10, None, "auto", 2400.0, "SPX"))),
        ),
        (
            {"observed": {}, "node": {"npm": "enabled", "node_power_limit_w": 8000}, "shared_npm_node": [5, 4]},
            ObservedSettings(npm="enabled", node_power_limit_w=8000, shared_npm_node=(4, 5)),
        ),
    ],
    ids=["cards and their node", "cards in index order, one unread", "a shared node and no card"],
)
def test_a_manifest_states_what_its_runner_s_cards_and_their_node_read_as_before_the_test(
    stated: dict[str, Any], expected: ObservedSettings
) -> None:
    document = _edit(lambda d: d["runner"].update(power_settings=stated))

    assert list(VALIDATOR.iter_errors(document)) == []
    assert ResultManifest.from_bytes(encode_manifest(document)).runner.power_settings == expected


def test_a_manifest_of_a_runner_that_read_none_of_its_cards_settings_states_none() -> None:
    assert "power_settings" not in _document()["runner"]
    assert ResultManifest.from_document(_document()).runner.power_settings is None
    null = _edit(lambda d: d["runner"].update(power_settings=None))
    assert list(VALIDATOR.iter_errors(null)) == []
    assert ResultManifest.from_document(null).runner.power_settings is None


def _timed(phases: list[dict[str, Any]]) -> dict[str, Any]:
    return _edit(lambda d: d["timing"].update(phases=phases))


def test_a_manifest_states_the_phases_its_runner_went_through_and_one_that_states_none_is_refused() -> None:
    recorder = PhaseRecorder(iter([10.0, 14.0, 20.0]).__next__)
    recorder.begin("sheet_wait")
    recorder.begin("server_boot", point=0)
    stated = _timed(phases_document(recorder.finish()))
    assert list(VALIDATOR.iter_errors(stated)) == []
    phases = ResultManifest.from_bytes(encode_manifest(stated)).timing.phases
    assert phases == (PhaseTiming("sheet_wait", 10.0, 4.0), PhaseTiming("server_boot", 14.0, 6.0, point=0))
    unstated = _edit(lambda d: d["timing"].pop("phases"))
    assert list(VALIDATOR.iter_errors(unstated)) != []
    with pytest.raises(DocumentError, match="phases"):
        ResultManifest.from_document(unstated)


PHASE = {"name": "warmup", "started_unix": 1.0, "seconds": 2.0, "point": 0}
BAD_PHASES = {
    "a phase of another shape": [{**PHASE, "extra": 1}],
    "a phase with no length": [{"name": "warmup", "started_unix": 1.0}],
    "a negative length": [{**PHASE, "seconds": -1.0}],
    "a name that is not a token": [{**PHASE, "name": "Server Boot"}],
    "a name with a line break": [{**PHASE, "name": "boot\nforged"}],
    "a negative point": [{**PHASE, "point": -1}],
    "phases that are not a list": {"warmup": 2.0},
    "a phase that lasts years": [{**PHASE, "seconds": 1e9}],
    "a phase that starts past the year 5000": [{**PHASE, "started_unix": 1e12}],
    "more phases than a test can have": [PHASE] * 4097,
}


def test_a_manifest_whose_phases_add_up_to_more_than_a_year_is_refused_by_the_reader() -> None:
    day = 24 * 3600
    document = _timed([{**PHASE, "seconds": 200.0 * day}, {**PHASE, "seconds": 200.0 * day}])

    with pytest.raises(DocumentError, match="add up to more than a year"):
        ResultManifest.from_document(document)


def test_a_manifest_that_states_its_phases_as_null_is_refused_by_the_reader_and_the_schema() -> None:
    document = _edit(lambda d: d["timing"].update(phases=None))

    assert list(VALIDATOR.iter_errors(document)) != []
    with pytest.raises(DocumentError, match="phases"):
        ResultManifest.from_document(document)


@pytest.mark.parametrize("name", sorted(BAD_PHASES))
def test_a_manifest_whose_phases_break_the_contract_is_refused_by_the_reader_and_the_schema(name: str) -> None:
    document = _timed(BAD_PHASES[name])  # type: ignore[arg-type]
    with pytest.raises(DocumentError):
        ResultManifest.from_document(document)
    assert list(VALIDATOR.iter_errors(document)) != [], "the schema accepts what the reader refuses"


def test_the_manifest_hash_is_the_hash_of_its_raw_bytes() -> None:
    raw = encode_manifest(_document())
    assert manifest_sha256(raw) == manifest_sha256(raw) != manifest_sha256(raw + b" ")


def test_the_encoding_is_canonical() -> None:
    document = _document()
    assert encode_manifest(document) == encode_manifest(dict(reversed(list(document.items()))))


NEGATIVES: dict[str, Callable[[dict[str, Any]], None]] = {
    "unknown key": lambda d: d.update(extra=1),
    "short spec fingerprint": lambda d: d.update(spec_fingerprint="abc"),
    "bad spec_sha256": lambda d: d.update(spec_sha256="zz"),
    "bad key fingerprint": lambda d: d["runner"].update(signing_key_fingerprint="sha256:abc"),
    "negative gpu id": lambda d: d["runner"].update(gpu_ids=[-1]),
    "bad failure class": lambda d: d["outcome"].update(failure_class="oops"),
    "failure class on a passing test": lambda d: d["outcome"].update(failure_class="infra", failure_reason="x"),
    "failed test with no class": lambda d: d["outcome"].update(returncode=1),
    "class without reason": lambda d: d["outcome"].update(returncode=1, failure_class="infra"),
    "negative size": lambda d: d["files"][0].update(size=-1),
    "duplicate file": lambda d: d["files"].append(copy.deepcopy(d["files"][0])),
    "file under a file": lambda d: d["files"].append({"path": "server.log/inner", "size": 0, "sha256": "0" * 64}),
    "absolute path": lambda d: d["files"][0].update(path="/abs"),
    "dotdot path": lambda d: d["files"][0].update(path="a/../../b"),
    "reserved name": lambda d: d["files"][0].update(path="manifest.sig"),
    "backslash path": lambda d: d["files"][0].update(path="a\\b"),
    "rule pack digest without its prefix": lambda d: d["runner"].update(
        rule_pack={"version": "1", "digest": "ab" * 32}
    ),
    "rule pack without a version": lambda d: d["runner"].update(rule_pack={"digest": PACK_DIGEST}),
    "rule pack with an unknown key": lambda d: d["runner"].update(
        rule_pack={"version": "1", "digest": PACK_DIGEST, "path": "/x"}
    ),
    "card occupancy that is another state": lambda d: d["runner"].update(
        card_occupancy={"state": "other", "reason": None, "checks": 1}
    ),
    "card occupancy foreign with no process named": lambda d: d["runner"].update(
        card_occupancy={"state": "foreign", "reason": None, "checks": 1}
    ),
    "card occupancy unknown with no reason": lambda d: d["runner"].update(
        card_occupancy={"state": "unknown", "reason": None, "checks": 0}
    ),
    "card occupancy unobservable with no reason": lambda d: d["runner"].update(
        card_occupancy={"state": "unobservable", "reason": None, "checks": 0}
    ),
    "card occupancy clean with a reason": lambda d: d["runner"].update(
        card_occupancy={"state": "clean", "reason": "all is well", "checks": 2}
    ),
    "card occupancy with a negative count of looks": lambda d: d["runner"].update(
        card_occupancy={"state": "clean", "reason": None, "checks": -1}
    ),
    "card occupancy with an unknown key": lambda d: d["runner"].update(
        card_occupancy={"state": "clean", "reason": None, "checks": 1, "holders": []}
    ),
    "power settings with an unknown key": lambda d: _read_as(d, {"observed": {}, "declared": {}}),
    "power settings that list no card": lambda d: _read_as(d, {"node": {"npm": "disabled"}}),
    "power settings whose cards are a list": lambda d: _read_as(d, {"observed": [CARD]}),
    "power settings keyed by a name": lambda d: _read_as(d, {"observed": {"gpu0": CARD}}),
    "power settings keyed by an index with a leading zero": lambda d: _read_as(d, {"observed": {"01": CARD}}),
    "power settings of a card with an unknown key": lambda d: _read_as(d, {"observed": {"0": {**CARD, "fan": 1}}}),
    "power settings with a negative power cap": lambda d: _read_as(d, {"observed": {"0": {"power_cap_w": -1}}}),
    "power settings with a power cap as text": lambda d: _read_as(d, {"observed": {"0": {"power_cap_w": "1400"}}}),
    "power settings with an empty perf level": lambda d: _read_as(d, {"observed": {"0": {"perf_level": ""}}}),
    "power settings with a padded partition mode": lambda d: _read_as(
        d, {"observed": {"0": {"partition_mode": "SPX "}}}
    ),
    "power settings of a node in no state": lambda d: _read_as(d, {"observed": {}, "node": {"npm": "on"}}),
    "power settings of a node with an unknown key": lambda d: _read_as(d, {"observed": {}, "node": {"threshold": 1}}),
    "power settings of a node as text": lambda d: _read_as(d, {"observed": {}, "node": "disabled"}),
    "power settings naming a shared card twice": lambda d: _read_as(d, {"observed": {}, "shared_npm_node": [2, 2]}),
    "power settings naming a negative shared card": lambda d: _read_as(d, {"observed": {}, "shared_npm_node": [-1]}),
}


def _read_as(document: dict[str, Any], power_settings: Any) -> None:
    """State ``power_settings`` as what the manifest's runner read."""
    document["runner"].update(power_settings=power_settings)


@pytest.mark.parametrize("name", sorted(NEGATIVES))
def test_a_manifest_that_breaks_the_contract_is_refused_by_the_reader_and_the_schema(name: str) -> None:
    document = _edit(NEGATIVES[name])
    with pytest.raises(DocumentError):
        ResultManifest.from_document(document)
    cross_field = {
        "failure class on a passing test",
        "failed test with no class",
        "class without reason",
        "file under a file",
        "duplicate file",
        "card occupancy unknown with no reason",
        "card occupancy unobservable with no reason",
        "card occupancy foreign with no process named",
        "card occupancy clean with a reason",
    }
    if name not in cross_field:
        assert list(VALIDATOR.iter_errors(document)) != [], "the schema accepts what the reader refuses"


def test_a_failed_test_may_carry_a_failure_class_and_a_timeout_counts_as_failed() -> None:
    def change(d: dict[str, Any]) -> None:
        d["outcome"].update(returncode=1, failure_class="candidate", failure_reason="import_error")

    ResultManifest.from_document(_edit(change))

    def timeout(d: dict[str, Any]) -> None:
        d["outcome"].update(timed_out=True, failure_class="unclear", failure_reason="timeout")

    ResultManifest.from_document(_edit(timeout))


def test_duplicate_keys_in_the_manifest_are_refused() -> None:
    raw = encode_manifest(_document()).decode().replace('"timed_out":false', '"timed_out":false,"timed_out":true')
    with pytest.raises(DocumentError, match="duplicate"):
        ResultManifest.from_bytes(raw.encode())


@pytest.mark.parametrize(
    "raw",
    [
        b'{"a":[1e999]}',
        b'{"a":{"b":-1e999}}',
        b'{"\\ud800":1}',
        b'{"a":["ok","\\udcff"]}',
        b'{"a":{"b":"x\\ud800y"}}',
    ],
    ids=["infinity-in-an-array", "minus-infinity-in-an-object", "a-key", "a-string-in-an-array", "a-string-value"],
)
def test_the_reader_refuses_a_number_or_string_no_document_holds_wherever_it_sits(raw: bytes) -> None:
    with pytest.raises(DocumentError):
        parse_json_object(raw, what="doc")


def test_the_reader_takes_an_escaped_surrogate_pair_as_the_one_character_it_spells() -> None:
    assert parse_json_object(b'{"a":["\\ud83d\\ude00"]}', what="doc") == {"a": ["\U0001f600"]}


@pytest.mark.parametrize(
    ("raw", "path"),
    [
        (b'{"\\ud800":{"\\udc00":1}}', "doc"),
        (b'{"a":{"\\ud800":["\\udc00"]}}', "doc.a"),
        (b'{"a":[{"b":"\\udfff"}]}', "doc.a[0].b"),
    ],
    ids=["a-key-below-a-key", "a-string-below-a-key", "a-string-below-an-index"],
)
def test_a_lone_surrogate_is_refused_with_a_path_that_holds_none(raw: bytes, path: str) -> None:
    with pytest.raises(DocumentError) as raised:
        parse_json_object(raw, what="doc")
    assert str(raised.value).startswith(f"{path}: "), "the path names where it sits, up to a key that holds one"
    str(raised.value).encode("utf-8")


#: Run in a child process, so the address-space limit binds that process alone: build a document of the given shape,
#: allow the process its present size and 64 MiB more, and read the document. Prints how the reading ended.
_READ_UNDER_A_MEMORY_LIMIT = """
import resource, sys

from hyperloom.measure.docs import DocumentError, parse_json_object

shape, leaf = sys.argv[1], sys.argv[2].encode()
if shape == "long-keys":  # 900 levels, each key 1000 bytes long: 0.9 MB
    raw = (b'{"' + b"k" * 1000 + b'":') * 900 + leaf + b"}" * 900
elif shape == "deep-and-wide":  # 200000 values in an array 500 levels down: 0.4 MB
    raw = b'{"kkkkkkkkkk":' * 500 + b"[" + b"0," * 200_000 + leaf + b"]" + b"}" * 500
else:  # that many levels: an interpreter whose parser goes this deep reads it, an older one refuses it
    raw = b'{"aaaaaaaaaa":' * int(shape) + leaf + b"}" * int(shape)
with open("/proc/self/status") as status:
    size = next(int(line.split()[1]) * 1024 for line in status if line.startswith("VmSize:"))
hard = resource.getrlimit(resource.RLIMIT_AS)[1]
soft = size + 64 * 1024**2
resource.setrlimit(resource.RLIMIT_AS, (soft if hard == resource.RLIM_INFINITY else min(soft, hard), hard))
try:
    parse_json_object(raw, what="doc")
except DocumentError as exc:
    print("surrogate" if "UTF-8" in str(exc) else "refused")
else:
    print("read")
"""


@pytest.mark.parametrize(
    ("shape", "leaf", "outcomes"),
    [
        ("long-keys", "0", {"read"}),
        ("long-keys", '"\\ud800"', {"surrogate"}),
        ("deep-and-wide", "0", {"read"}),
        ("deep-and-wide", '"\\ud800"', {"surrogate"}),
        ("8000", "0", {"read", "refused"}),
        ("30000", "0", {"read", "refused"}),
    ],
)
def test_a_deeply_nested_document_is_read_in_little_more_memory_than_its_size(
    shape: str, leaf: str, outcomes: set[str]
) -> None:
    roots = import_roots(Path(docs.__file__).resolve().parents[1])
    child = subprocess.run(
        [sys.executable, "-c", _READ_UNDER_A_MEMORY_LIMIT, shape, leaf],
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(map(str, roots))},
        check=False,
    )
    assert child.returncode == 0, child.stderr[-2000:]
    assert child.stdout.strip() in outcomes
