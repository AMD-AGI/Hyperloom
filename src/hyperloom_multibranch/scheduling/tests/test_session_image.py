# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A launcher's image no longer names an environment an enablement installed packages into."""

from __future__ import annotations

import dataclasses

import pytest

from hyperloom.measure.pins import IMAGE_DIGEST_VAR, IMAGE_REF_VAR, ActiveImage
from hyperloom.measure.stack_identity import STACK_REF_PREFIX
from hyperloom_multibranch.enablement.tests.rig import base_launch
from hyperloom_multibranch.scheduling.peers import PeersUnavailable
from hyperloom_multibranch.scheduling.session_image import require_image_names_environment

DECLARED = ActiveImage("registry.test/sglang:rocm7.2", "sha256:" + "a" * 64)
STACK = ActiveImage(f"{STACK_REF_PREFIX}sglang-0.5.9", "sha256:" + "b" * 64)


def test_a_declared_image_under_a_base_measured_after_an_in_place_install_is_refused() -> None:
    handed_over = dataclasses.replace(base_launch(), unexpressed=("environment_closure", "patch"))

    with pytest.raises(PeersUnavailable) as refused:
        require_image_names_environment(DECLARED, handed_over)

    said = str(refused.value)
    assert IMAGE_REF_VAR in said and IMAGE_DIGEST_VAR in said and "rebuild.sh" in said


@pytest.mark.parametrize(
    ("image", "unexpressed"),
    [(STACK, ("environment_closure",)), (DECLARED, ("patch", "setup_commands")), (DECLARED, ())],
)
def test_a_stack_or_a_base_without_an_in_place_install_starts(image: ActiveImage, unexpressed: tuple[str, ...]) -> None:
    require_image_names_environment(image, dataclasses.replace(base_launch(), unexpressed=unexpressed))
