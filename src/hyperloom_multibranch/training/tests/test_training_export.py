# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import json

import pytest

from hyperloom_multibranch.scheduling.layout import SessionLayout
from hyperloom_multibranch.training.export import chosen_commit


def test_the_exported_commit_is_the_one_final_chose_and_a_session_without_one_is_refused(tmp_path):
    layout = SessionLayout(tmp_path)
    layout.report.parent.mkdir(parents=True, exist_ok=True)
    layout.report.write_text(json.dumps({"final": {"chosen": {"commit": "28f554ac", "branch": "integration"}}}))
    assert chosen_commit(layout) == "28f554ac"
    layout.report.write_text(json.dumps({"final": {}}))
    with pytest.raises(ValueError, match="chose no commit in FINAL"):
        chosen_commit(layout)
