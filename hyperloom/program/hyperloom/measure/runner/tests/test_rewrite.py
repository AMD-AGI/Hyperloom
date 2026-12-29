# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import pytest
import yaml

from hyperloom.measure.farm import Farm
from hyperloom.measure.runner.rewrite import Placement, rewrite_config

SHEET = """
benchmark:
  framework: sglang
  inferencex_path: /session/InferenceX
  server_lifecycle: {enabled: true, pid_dir: /session/pids}
  envs:
    TP: 1
    ROCR_VISIBLE_DEVICES: "6,7"
    HIP_VISIBLE_DEVICES: "6,7"
    PYTHONPATH: /rt/site
    AITER_CONFIG: ${HL_ATTACH:aiter}
"""


AGENTX_SHEET = """
benchmark:
  framework: sglang
  agentx: {enabled: true, mode: canonical, launch_overrides: {version: 1, env: {SGLANG_X: "1", PYTHONPATH: /rt/site}}}
  envs:
    TP: 1
"""


def _rewrite(tmp_path, farm=None, visible="0,1", sheet=SHEET, path=None, quality_reference=None, staged=True):
    out = tmp_path / "point.yaml"
    rewrite_config(
        sheet,
        out,
        Placement(
            placed={"aiter": tmp_path / "attach" / "aiter"},
            pid_dir=tmp_path / "pids",
            inferencex_path=tmp_path / "ix" if staged else None,
            visible_devices=visible,
            farm=farm,
            inherited={},
            path=path,
            quality_reference=quality_reference,
        ),
    )
    return yaml.safe_load(out.read_text())["benchmark"]


SCRIPTABLE_SHEET = """
benchmark:
  framework: xdit
  envs:
    TP: 1
    HYPERLOOM_QUALITY_REF: ""
    HYPERLOOM_QUALITY_REF_WRITE: quality_ref/reference.png
"""


def test_a_quality_reference_a_point_establishes_is_written_into_the_sandboxs_output(tmp_path):
    reference = tmp_path / "out" / "files" / "quality_ref" / "reference.png"
    envs = _rewrite(tmp_path, sheet=SCRIPTABLE_SHEET, quality_reference=reference)["envs"]
    assert envs["HYPERLOOM_QUALITY_REF_WRITE"] == str(reference)
    assert envs["HYPERLOOM_QUALITY_REF"] == ""


def test_a_point_that_writes_no_quality_reference_is_left_writing_none(tmp_path):
    envs = _rewrite(tmp_path, quality_reference=tmp_path / "reference.png")["envs"]
    assert "HYPERLOOM_QUALITY_REF_WRITE" not in envs


HOST_PATH_SHEET = """
benchmark:
  framework: sglang
  envs:
    TP: 1
    PATH: /root/.local/bin:/usr/local/bin:/usr/bin
"""


@pytest.mark.parametrize(
    ("sheet", "path", "expected"),
    [
        # A sheet rendered on the application host carried the host's PATH, so the hosted server started with
        # /usr/bin/python3, which has no sglang; the image's interpreter is first on the sandbox's own PATH.
        (HOST_PATH_SHEET, "/opt/venv/bin:/usr/bin", "/opt/venv/bin:/usr/bin"),
        (SHEET, "/opt/venv/bin:/usr/bin", None),
        (HOST_PATH_SHEET, None, "/root/.local/bin:/usr/local/bin:/usr/bin"),
    ],
    ids=[
        "the_sandboxes_not_the_hosts_that_rendered_the_sheet",
        "a_sheet_that_names_no_path_is_given_none",
        "without_the_sandboxes_path_the_sheets_stays",
    ],
)
def test_the_servers_path_is_the_sandboxes_and_else_the_sheets(tmp_path, sheet, path, expected):
    assert _rewrite(tmp_path, sheet=sheet, path=path)["envs"].get("PATH") == expected


def test_the_yaml_is_made_this_sandboxes(tmp_path):
    bench = _rewrite(tmp_path)

    assert bench["envs"]["ROCR_VISIBLE_DEVICES"] == "0,1"
    assert "HIP_VISIBLE_DEVICES" not in bench["envs"]
    assert bench["envs"]["AITER_CONFIG"] == f"{tmp_path}/attach/aiter"
    assert bench["server_lifecycle"]["pid_dir"] == f"{tmp_path}/pids"
    assert bench["inferencex_path"] == f"{tmp_path}/ix"
    assert bench["envs"]["PYTHONPATH"] == "/rt/site"
    assert not list(tmp_path.glob("*.mask*"))


def test_a_sandbox_that_runs_no_staging_names_no_inferencex_and_drops_the_one_the_sheet_names(tmp_path):
    assert "inferencex_path" not in _rewrite(tmp_path, staged=False)


def test_the_rebuilt_framework_goes_first_on_an_agentx_servers_path_not_in_the_benchmark_envs(tmp_path):
    (tmp_path / "farm" / "site").mkdir(parents=True)

    bench = _rewrite(tmp_path, farm=Farm(tmp_path / "farm" / "site", ("sglang",)), sheet=AGENTX_SHEET)

    launch = bench["agentx"]["launch_overrides"]
    assert launch["env"]["PYTHONPATH"] == f"{tmp_path}/farm/site:/rt/site" and launch["env"]["SGLANG_X"] == "1"
    assert "PYTHONPATH" not in bench["envs"]


def test_a_rebuilt_aiter_is_told_the_images_meta_directory_in_the_benchmark_envs(tmp_path):
    farm = Farm(tmp_path / "farm" / "site", ("aiter",), aiter_meta=tmp_path / "image" / "aiter_meta")

    bench = _rewrite(tmp_path, farm=farm)

    assert bench["envs"]["AITER_META_DIR"] == f"{tmp_path}/image/aiter_meta"
    assert bench["envs"]["PYTHONPATH"] == f"{tmp_path}/farm/site:/rt/site"


def test_a_rebuilt_aiter_is_told_the_images_meta_directory_in_an_agentx_launch_not_the_benchmark_envs(tmp_path):
    (tmp_path / "farm" / "site").mkdir(parents=True)
    farm = Farm(tmp_path / "farm" / "site", ("aiter",), aiter_meta=tmp_path / "image" / "aiter_meta")

    bench = _rewrite(tmp_path, farm=farm, sheet=AGENTX_SHEET)

    launch = bench["agentx"]["launch_overrides"]
    assert launch["env"]["AITER_META_DIR"] == f"{tmp_path}/image/aiter_meta" and launch["env"]["SGLANG_X"] == "1"
    assert "AITER_META_DIR" not in bench["envs"]


def test_a_meta_directory_the_sheet_names_is_the_servers_not_the_images(tmp_path):
    farm = Farm(tmp_path / "farm" / "site", ("aiter",), aiter_meta=tmp_path / "image" / "aiter_meta")

    bench = _rewrite(tmp_path, farm=farm, sheet=SHEET + "    AITER_META_DIR: /patched/meta\n")

    assert bench["envs"]["AITER_META_DIR"] == "/patched/meta"


def test_a_farm_without_aiter_and_a_sandbox_without_a_farm_put_no_meta_directory_in_the_environment(tmp_path):
    (tmp_path / "farm" / "site").mkdir(parents=True)

    for farm, sheet in ((Farm(tmp_path / "farm" / "site", ("sglang",)), SHEET), (None, SHEET)):
        assert "AITER_META_DIR" not in _rewrite(tmp_path, farm=farm, sheet=sheet)["envs"]
    agentx = _rewrite(tmp_path, farm=Farm(tmp_path / "farm" / "site", ("sglang",)), sheet=AGENTX_SHEET)
    assert "AITER_META_DIR" not in agentx["agentx"]["launch_overrides"]["env"]
