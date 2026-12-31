# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The key the runner gives each kind of compiled-code cache for a sheet, stated as literals, and the words it says.

A key is what every host and every release that shares a store must agree on: a sheet that gave a key yesterday gives the
same key today, or everything stored is never found again. Each sheet here is handed to the runner's own planning with
an environment that holds no path of this machine (the interpreter and the import path are named, not found), so the
keys are the same wherever the tests run: the image's aiter of ``test_run_jit``'s rig, its variables and its patches.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml

from hyperloom.measure.farm import Farm, FarmError
from hyperloom.measure.jit.builds import BuildLog
from hyperloom.measure.jit.session import JitCacheSession
from hyperloom.measure.runner import jit as runner_jit
from hyperloom.measure.runner.jit import JIT_CACHE_ENV, Surroundings
from hyperloom.measure.runner.service import RunnerFailure
from hyperloom.measure.runner.tests.test_run_jit import FLYDSL_LAUNCH, HASH_DIR, Rig, env, key, rig  # noqa: F401 - fixtures
from hyperloom.measure.spec import MeasurementSpec

PYTHON = "/opt/venv/bin/python3"
#: What the runner inherits: a build variable, an import path, a home (a location) and a variable the sheet unsets.
ENVIRON = {"ENABLE_CK": "1", "PYTHONPATH": "/opt/site", "HOME": "/root", "STALE_PIN": "1"}
NO_BUILDS = BuildLog({}, frozenset())
KINDS = ("triton", "flydsl", "aiter_jit", "aiter_cpp")
#: One file each kind's compiler makes, below the directory its variable names.
COMPILED = {
    "TRITON_CACHE_DIR": f"{HASH_DIR}/kernel.hsaco",
    "FLYDSL_RUNTIME_CACHE_DIR": FLYDSL_LAUNCH,
    "AITER_JIT_DIR": "module_gemm.so",
    "AITER_ROOT_DIR": "build/pa_x/lib.so",
}


def _planned(
    rig: Rig, name: str, *, envs=None, roots=None, farm=None, environ=None, second=None, **changes
) -> tuple[JitCacheSession | None, list[str]]:
    """What the runner plans for a sheet of the rig: the session, and the notes it left. ``second`` makes the sheet's
    point two, the second with those variables more."""
    run = rig.tmp_path / name
    run.mkdir()
    document = rig.sheet(
        run, envs={"HYPERLOOM_FRAMEWORK_PYTHON": PYTHON, **(envs or {})}, roots=roots(run) if roots else None, **changes
    )
    spec = MeasurementSpec.from_document(document)
    points = []
    for index, extra in enumerate(({},) if second is None else ({}, second)):
        point = yaml.safe_load(spec.config[0].yaml)
        point["benchmark"]["envs"].update(extra)
        points.append(run / f"point-{index}.yaml")
        points[-1].write_text(yaml.safe_dump(point), encoding="utf-8")
    notes: list[str] = []
    environment = {**ENVIRON, JIT_CACHE_ENV: str(rig.store.root), **(environ or {})}
    around = Surroundings(
        environment,
        run / "jit",
        run / "staging",
        lambda blob: (run / "in" / "blobs" / blob.removeprefix("sha256:")).read_bytes(),
        notes,
    )
    return runner_jit.jit_setup(spec, points, farm, None, around).session, notes


def _keys(rig: Rig, name: str, **sheet) -> dict[str, tuple[str | None, str | None]]:
    """For Triton, FlyDSL and the two aiter kinds (which share a key), the key the result names and the key what the
    test compiled is staged under."""
    session, _ = _planned(rig, name, **sheet)
    assert session is not None
    session.seed()
    for variable, directory in session.environment().items():
        path = Path(directory) / COMPILED[variable]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"compiled")
    session.collect()
    read = {kind.kind: kind.key for kind in session.report(NO_BUILDS).kinds}
    staged = rig.tmp_path / name / "staging"
    added = {path.name: json.loads((path / "manifest.json").read_text())["key"] for path in sorted(staged.iterdir())}
    assert list(read) == list(KINDS) and set(added) == set(KINDS)
    assert (read["aiter_cpp"], added["aiter_cpp"]) == (read["aiter_jit"], added["aiter_jit"])
    return {kind.removesuffix("_jit"): (read[kind], added[kind]) for kind in KINDS[:3]}


def _root(rig: Rig, import_name: str, path: str, data: bytes, **more):
    return lambda run: [{**rig.root(run, import_name, path, data), **more}]


def _deleting(rig: Rig, import_name: str, path: str):
    return lambda run: [{**rig.root(run, import_name, path, b""), "entries": [{"path": path, "op": "delete"}]}]


def _table(rig: Rig, name: str, content: str) -> str:
    table = rig.tmp_path / name
    table.write_text(content, encoding="utf-8")
    return str(table)


def _farm(rig: Rig) -> Farm:
    """A farm that rebuilds aiter and lays its meta directory, as the runner makes one for a patch to both."""
    site = rig.tmp_path / "farm" / "site"
    shutil.copytree(rig.bases / "aiter", site / "aiter")
    shutil.copytree(rig.bases / "csrc", site / "aiter_meta" / "csrc")
    (site / "aiter" / "jit" / "core.py").write_text('import os\nX = os.getenv("AITER_NEW_SWITCH")\n', encoding="utf-8")
    return Farm(site, ("aiter",), aiter_meta=site / "aiter_meta", meta_patched=True)


def test_the_keys_of_a_sheet_are_these_bytes(rig: Rig) -> None:
    sneaky = b"import os\nos.environ['ENABLE_CK'] = '0'\n"
    farm = _farm(rig)
    farmed = {"PYTHONPATH": f"{farm.site}:/opt/extra", "AITER_META_DIR": str(farm.aiter_meta), "AITER_NEW_SWITCH": "1"}
    one, two = _table(rig, "one.csv", "M,N,K\n1,2,3\n"), _table(rig, "two.csv", "M,N,K\n1,2,4\n")

    actual = {
        "baseline": _keys(rig, "baseline"),
        "a build variable": _keys(rig, "variable", envs={"ENABLE_CK": "0", "SGLANG_X": "1"}),
        "a flydsl variable": _keys(rig, "flydsl", envs={"SGLANG_AMD_MONO_K31_WIDE": "1", "ARCH": "gfx950"}),
        "a tuned table": _keys(rig, "table", envs={"AITER_CONFIG_GEMM_A8W8": one}),
        "two tuned tables": _keys(rig, "tables", envs={"AITER_CONFIG_GEMM_A8W8": f"{one}:{two}"}),
        "the runner's variables": _keys(rig, "inherited", environ={"ENABLE_CK": "0", "PYTHONPATH": "/elsewhere"}),
        "a process variable": _keys(rig, "process", process_env={"ENABLE_CK": "2", "AITER_LOG_LEVEL": "INFO"}),
        "an aiter patch": _keys(rig, "aiter", roots=_root(rig, "aiter", "ops/mha.py", b"X = 2\n")),
        "an aiter delete": _keys(rig, "aiter-delete", roots=_deleting(rig, "aiter", "ops/mha.py")),
        "a meta patch": _keys(
            rig, "meta", roots=_root(rig, "aiter_meta", "csrc/cpp_itfs/utils.py", b"X = 1\n", id="aiter.meta")
        ),
        "a framework patch": _keys(rig, "framework", roots=_root(rig, "sglang", "srt/a.py", b"x = 2\n")),
        "a framework delete": _keys(rig, "framework-delete", roots=_deleting(rig, "sglang", "srt/a.py")),
        "a patch that sets a build variable": _keys(rig, "sneaky", roots=_root(rig, "sglang", "srt/a.py", sneaky)),
        "a flydsl source patch": _keys(
            rig, "flydsl-source", roots=_root(rig, "sglang", "srt/monokernels/kimi.py", b"x = 2\n")
        ),
        "a second point": _keys(rig, "points", second={"SGLANG_AMD_MONO_K31_WIDE": "0", "ENABLE_CK": "0"}),
        "a farm": _keys(
            rig, "farmed", farm=farm, envs=farmed, roots=_root(rig, "aiter", "jit/core.py", b"import os\n")
        ),
    }

    assert actual == EXPECTED


def _shared(key: str) -> tuple[str, str]:
    """A kind whose test adds under the key it reads."""
    return key, key


TRITON = "ecadc02ac806e1829d7f3e82d13d40e9a890f7d11c9c27e718eb4494ace399af"
FLYDSL = "9fa593acb3eb5043ef582b08667fea0a427f79447761e0e45fb5234c61ce5b4d"
AITER = "be55c2d0d8e71ab9bf466be3581b45ed37aeeb98946503818835c152f2859907"
#: For each sheet and kind, the key the result names and the key what the test compiled is staged under.
EXPECTED = {
    "baseline": {
        "triton": _shared(TRITON),
        "flydsl": _shared(FLYDSL),
        "aiter": _shared(AITER),
    },
    "a build variable": {
        "triton": _shared(TRITON),
        "flydsl": _shared(FLYDSL),
        "aiter": _shared("3480a7cf8c370fb921599c243d6a7a27c3e81dddc2513ad4e692daa677a5b0d4"),
    },
    "a flydsl variable": {
        "triton": _shared(TRITON),
        "flydsl": _shared("5e472983b37946a893eca6661ef0b91482af412ad21ea08370c42b2d08943c10"),
        "aiter": _shared(AITER),
    },
    "a tuned table": {
        "triton": _shared(TRITON),
        "flydsl": _shared(FLYDSL),
        "aiter": _shared("4cd926de4d5e4f93723dbd519153c0a9b05e4c8d28425c667a9cdfe1f0a64b3b"),
    },
    "two tuned tables": {
        "triton": _shared(TRITON),
        "flydsl": _shared(FLYDSL),
        "aiter": _shared("19192014f745b247303f2dae188166ed45ecd6315086bc8edd3512329f8c1015"),
    },
    "the runner's variables": {
        "triton": _shared(TRITON),
        "flydsl": _shared(FLYDSL),
        "aiter": _shared("7075279de3f85d1a8494ee9c9ad9ff67c84303951022fc2cb03200659c3d26d5"),
    },
    "a process variable": {
        "triton": _shared(TRITON),
        "flydsl": _shared(FLYDSL),
        "aiter": _shared("8cc0866d48ba81ef4ee4f48d8aef051af06a0f22d9ea2f1778645afb1c28f202"),
    },
    "an aiter patch": {
        "triton": (TRITON, "5d1267be43c08108e3cac849ded16999e38d7f11f3d9a5ad4df1b140f1efa007"),
        "flydsl": (FLYDSL, "8ac7eba4bba25eb9830e7505f6fe7f4cfecfc5a3ca104a641081f5a95af93142"),
        "aiter": _shared("177231a4e3d61daeda1e2a846f10cf4525c97b797f36ee55ce2af3e0c8e33f2c"),
    },
    "an aiter delete": {
        "triton": (TRITON, "54c2e0a59fc6bd21730b296c63d2142c61b280d8d39d52a44b4dc459c8b28f20"),
        "flydsl": (FLYDSL, "36609601394d0f23e70fc39f03d30d239f374a54e0302b84199aa88d0d5253b5"),
        "aiter": _shared("83bf962fb724866ae1f0cf51cef57c98fb2b061ca42ca170fbda1548327af243"),
    },
    "a meta patch": {
        "triton": (TRITON, "bd723c55a9471aaa7eb7aacae2f37d898e323b796b7ea000dff9c5ee359952a6"),
        "flydsl": (FLYDSL, "8f642cb1ed067034ec1291446d02f160e24d4258c7adbb83f6228f5032ede016"),
        "aiter": _shared("456deab40ed0010c341dc94e21c24c932b1044fe5e7d7d4e5cd662ba082c3a19"),
    },
    "a framework patch": {
        "triton": (TRITON, "13c79d8496394e22fc37fe229a54c66dab53e733c2854104fd1a036f25c6b867"),
        "flydsl": (FLYDSL, "d17d677fb4c6465a7d6144a276e0728305ced3292d3d130ebac6840afd4521ce"),
        "aiter": (AITER, "f8305fc2092833c9b4c0b4e3a2be0e53609b6292cf03b9f827ceca403947eaa9"),
    },
    "a framework delete": {
        "triton": (TRITON, "f7aed8c5662dbf63fb0c3895f185d881056f69d3bacdf55b7943a09df5afed71"),
        "flydsl": (FLYDSL, "aa9c1570f83311f1a12ed85bd00bd65931ea7fd09eb1250c05caffb5b9600594"),
        "aiter": (AITER, "6366e646157d7d87c8aae77a0a51e6021a3effa449514feb068bca21e41a59b8"),
    },
    "a patch that sets a build variable": {
        "triton": (TRITON, "654108021761357b37439e16caebaea2e00c2fca229df71e771dc773e793dee7"),
        "flydsl": (FLYDSL, "6700c26e2f5da7a3c2151260006b6321f5917df742cc607165fe028560936ca2"),
        "aiter": _shared("ecaa8a172a1937b2448aa3356e0682c196f9cd87ad88bde4845ce54abf7c541d"),
    },
    "a flydsl source patch": {
        "triton": (TRITON, "0ee34409c06439fb149503d45d7fae66b65a012b1d46638deeaa32c2e3697f98"),
        "flydsl": (
            "3b1a157b949f1b91c57d239655ba873d6f2a62b58ffe523e546b6cefeb3a24b1",
            "6e7638aed8cc1ebb90659cf70721fca6a75eb1ddc64f8e3ab40f0fd5b6628c48",
        ),
        "aiter": (AITER, "3397226c09a90152b96b51680067672664ea677302966e685780f8b1d5c908d1"),
    },
    "a second point": {
        "triton": _shared(TRITON),
        "flydsl": _shared("53a1aae254e99b51835f23924b8f050ffb02caf4fc91cb11edcb04822d370d47"),
        "aiter": _shared(AITER),
    },
    "a farm": {
        "triton": (TRITON, "eae643a7eb1d39262274d738eaf1400bf7cb498ceed7e1ea64f2fa50defd76ab"),
        "flydsl": (FLYDSL, "efc40a953d5c176ac76503a7097f2dfd9a5ad32533296fbdb52a53bcfbb3512c"),
        "aiter": _shared("c658bfa5f113bdd0da2a3e91fde6100c6a5f82914aad5bca1ea01695d612f7a2"),
    },
}


def _notes(rig: Rig, name: str, **sheet) -> tuple[str, ...]:
    session, notes = _planned(rig, name, **sheet)
    assert session is not None and notes == []
    return session.report(NO_BUILDS).notes


def test_a_kind_that_is_not_used_says_why_in_these_words(rig: Rig, monkeypatch) -> None:
    assert _notes(rig, "rebuild", envs={"AITER_REBUILD": "1", "TRITON_CACHE_DIR": "/t"}) == (
        "jit cache: aiter_cpp is not used: AITER_REBUILD is set, so the test rebuilds what the cache would give",
        "jit cache: aiter_jit is not used: AITER_REBUILD is set, so the test rebuilds what the cache would give",
        "jit cache: triton is not used: the sheet sets TRITON_CACHE_DIR itself",
    )
    (rig.bases / "aiter" / "jit" / "optCompilerConfig.json").write_text("{ not json", encoding="utf-8")
    unreadable = (
        "the module config of aiter cannot be read (JSONDecodeError), so which modules the patch or the tables touch "
        "is not known"
    )
    assert _notes(rig, "config", envs={"AITER_CONFIG_GEMM_A8W8": _table(rig, "table.csv", "M,N,K\n")}) == (
        f"jit cache: aiter_cpp is not used: {unreadable}",
        f"jit cache: aiter_jit is not used: {unreadable}",
    )
    assert _notes(rig, "config-untouched") == (), "with nothing that could touch a module the config is not needed"
    shutil.rmtree(rig.bases / "aiter" / "jit")
    shutil.rmtree(rig.bases / "csrc")
    assert _notes(rig, "no-build-path", envs={"FLYDSL_RUNTIME_CACHE_DIR": "/f", "AITER_ROOT_DIR": "/r"}) == (
        "jit cache: aiter_cpp is not used: the sheet sets AITER_ROOT_DIR itself",
        "jit cache: aiter_jit is not used: no aiter build path was found in the package",
        "jit cache: flydsl is not used: the sheet sets FLYDSL_RUNTIME_CACHE_DIR itself",
    )

    def no_aiter(import_name: str, python: str, cwd: Path) -> Path:
        raise FarmError(f"{python} cannot import {import_name}")

    monkeypatch.setattr(runner_jit, "locate_package", no_aiter)
    assert _notes(rig, "no-aiter") == (
        "jit cache: aiter_cpp is not used: aiter cannot be imported by the server's interpreter",
        "jit cache: aiter_jit is not used: aiter cannot be imported by the server's interpreter",
    )


def test_a_test_that_carries_a_directory_reads_every_kind_and_says_why_it_adds_to_none(rig: Rig) -> None:
    notes = _notes(rig, "attached", attachments=[rig.directory_attachment(rig.tmp_path)])

    assert notes == tuple(
        f"jit cache: {kind} is read only in this test: the test carries patched code that the key of {whose} does "
        "not cover"
        for kind, whose in (
            ("triton", "Triton's cache"),
            ("flydsl", "FlyDSL's cache"),
            ("aiter_jit", "aiter's caches"),
            ("aiter_cpp", "aiter's caches"),
        )
    )


def test_a_runner_that_does_not_know_its_card_uses_no_cache_and_says_so(rig: Rig) -> None:
    hardware = {**rig.sheet(rig.tmp_path)["hardware"], "card": None}

    session, notes = _planned(rig, "no-card", hardware=hardware)

    assert session is None
    assert notes == ["jit cache: the GPU architecture is not known, so the compiled-code cache is not used"]
    session, notes = _planned(rig, "no-cache", environ={JIT_CACHE_ENV: " "})
    assert (session, notes) == (None, []), "no cache is no note"


@pytest.mark.parametrize(
    ("sheet", "why"),
    [
        ({"environ": {JIT_CACHE_ENV: ""}}, "HYPERLOOM_JIT_CACHE is not set"),
        ({"hardware": None}, "the GPU architecture is not known"),
        ({"envs": {"AITER_JIT_DIR": "/j"}}, "the sheet sets AITER_JIT_DIR itself"),
    ],
    ids=["no-cache", "no-card", "its-own-directory"],
)
def test_a_patch_to_aiters_sources_that_cannot_be_given_a_jit_directory_is_refused_in_these_words(
    rig: Rig, sheet: dict, why: str
) -> None:
    if "hardware" in sheet:
        sheet = {"hardware": {**rig.sheet(rig.tmp_path)["hardware"], "card": None}}
    roots = _root(rig, "aiter_meta", "csrc/cpp_itfs/utils.py", b"X = 1\n", id="aiter.meta")

    with pytest.raises(RunnerFailure) as refused:
        _planned(rig, "refused", roots=roots, **sheet)

    assert refused.value.error_class == "preflight_mismatch"
    assert str(refused.value) == (
        "the patch changes aiter's csrc or hsa, which is measured only by building the modules it touches in the "
        f"test's own aiter JIT directory, and this runner cannot give one: {why}"
    )
