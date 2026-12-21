# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The config's ``keep_checks`` (arbor.host 2.56): the two checks a host's run makes on every KEEP, each on unless
the config turns it off, and neither in a standalone run."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from arbor import component
from arbor.lifecycle import makeup
from arbor.measure import accuracy
from arbor.pack import render
from arbor.pack.loader import load_campaign, validate_campaign
from arbor.tests.test_component_mode import _world

HOSTED = {"mode": "component", "component": {"host": "h", "seconds": 3600}}
OWNED = {"mode": "component", "component": {"host": "h", "seconds": 3600, "keeps": "campaign"}}
BOTH, NEITHER = {"short_prompts": True, "accuracy": True}, {"short_prompts": False, "accuracy": False}


@pytest.mark.parametrize("config, runs", [
    ({}, NEITHER), ({"keep_checks": {"accuracy": True}}, NEITHER),                 # standalone makes neither
    (HOSTED, BOTH), (OWNED, BOTH),                                               # on, whoever owns the KEEPs
    ({**OWNED, "keep_checks": False}, NEITHER),
    ({**OWNED, "keep_checks": {"short_prompts": False}}, {"short_prompts": False, "accuracy": True}),
    ({**HOSTED, "keep_checks": {"accuracy": False}}, {"short_prompts": True, "accuracy": False}),
    ({**HOSTED, "keep_checks": {"accuracy": True}}, BOTH),
    ({**HOSTED, "keep_checks": "off"}, BOTH),                                    # refused at the start; turns nothing off
])
def test_which_checks_a_run_makes(config, runs):
    assert component.keep_checks(config) == runs
    assert component.keep_checks(SimpleNamespace(config=config)) == runs


def test_a_value_that_does_not_read_refuses_the_start_in_either_mode(tmp_path):
    cfg, root, _, _ = _world(tmp_path)
    c = load_campaign(cfg, root)
    for good in (False, {}, {"short_prompts": False}, {"accuracy": False, "short_prompts": True}):
        c.config["keep_checks"] = good
        assert validate_campaign(c) == [], good
    for bad, said in (("off", "'off'"), (True, "True"), ({"gsm8k": False}, "keep_checks.gsm8k is not a check"),
                      ({"accuracy": "no"}, "keep_checks.accuracy is true or false")):
        c.config["keep_checks"] = bad
        found = validate_campaign(c)
        assert len(found) == 1 and said in found[0], (bad, found)
    assert component.keep_checks_errors({"keep_checks": "off"}), "standalone too: a wrong value is wrong there"


def test_the_full_set_on_every_keep_follows_it(monkeypatch):
    monkeypatch.setattr(accuracy, "gsm8k_workload", lambda config, policy: (True, ""))
    assert accuracy.every_keep(HOSTED, None) and accuracy.every_keep(OWNED, None)
    assert not accuracy.every_keep({**OWNED, "keep_checks": {"accuracy": False}}, None)
    assert not accuracy.every_keep({**OWNED, "keep_checks": False}, None)
    assert accuracy.every_keep({**OWNED, "keep_checks": {"short_prompts": False}}, None)
    assert not accuracy.every_keep({}, None), "a standalone run, as before"


def test_the_agent_is_told_what_this_run_holds_a_keep_to():
    policy = SimpleNamespace(accuracy_tolerance=0.02)
    assert "the host imports what you keep" in render._render_accuracy_gate(policy, HOSTED)
    owned = render._render_accuracy_gate(policy, OWNED)
    assert "Every KEEP is held to it, whatever it changed." in owned and "the host imports" not in owned
    off = render._render_accuracy_gate(policy, {**OWNED, "keep_checks": {"accuracy": False}})
    assert "very KEEP is held" not in off
    assert "very KEEP is held" not in render._render_accuracy_gate(policy, {})


def test_the_loop_asks_the_key_at_both_of_the_short_prompt_checks_sites(loop_files):
    text = "\n".join(loop_files.values())        # every file of the loop's package: each site lives in a part
    assert text.count('component.keep_checks(campaign.config)["short_prompts"]') == 1, "the check at a KEEP"
    assert text.count('component.keep_checks(config)["short_prompts"]') == 1, "its probe at every iteration"


def test_the_makeup_says_which_checks_run():
    pack = SimpleNamespace(objective={}, policy={})
    gates = makeup._gates(SimpleNamespace(pack=pack, config={**OWNED, "keep_checks": {"short_prompts": False}}), None)
    assert gates["keep_checks"] == {"short_prompts": False, "accuracy": True} and gates["keeps"] == "campaign"
    assert "keep_checks" in makeup.FIELDS["gates"]
