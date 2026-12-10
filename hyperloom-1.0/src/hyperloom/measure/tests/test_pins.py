"""Tests for the active image."""

from __future__ import annotations

import pytest

from hyperloom.measure import stack_identity
from hyperloom.measure.pins import ActiveImage, ImagePinError, ImageSource, active_image, pin_session_image
from hyperloom.measure.stack_identity import StackIdentity, StackProbeError

DIGEST = "sha256:" + "b" * 64


def test_active_image_from_environment() -> None:
    image = active_image({"HYPERLOOM_ACTIVE_IMAGE_REF": "reg/img:tag", "HYPERLOOM_ACTIVE_IMAGE_DIGEST": DIGEST})
    assert (image.ref, image.digest) == ("reg/img:tag", DIGEST)


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({}, "HYPERLOOM_ACTIVE_IMAGE_REF, HYPERLOOM_ACTIVE_IMAGE_DIGEST not set"),
        ({"HYPERLOOM_ACTIVE_IMAGE_REF": "r"}, "HYPERLOOM_ACTIVE_IMAGE_DIGEST not set"),
        ({"HYPERLOOM_ACTIVE_IMAGE_REF": "r", "HYPERLOOM_ACTIVE_IMAGE_DIGEST": "sha256:" + "0" * 64}, "not a real"),
        ({"HYPERLOOM_ACTIVE_IMAGE_REF": "r", "HYPERLOOM_ACTIVE_IMAGE_DIGEST": "sha256:abc"}, "not a real"),
        ({"HYPERLOOM_ACTIVE_IMAGE_REF": "r", "HYPERLOOM_ACTIVE_IMAGE_DIGEST": "b" * 64}, "not a real"),
    ],
)
def test_active_image_refuses_missing_or_fake(env: dict[str, str], message: str) -> None:
    with pytest.raises(ImagePinError, match=message):
        active_image(env)


STACK = StackIdentity("vllm", "0.9.0", {"python": "3.12.3", "vllm.version": "0.9.0"})


def _identified(framework: str) -> StackIdentity:
    assert framework == "vllm"
    return STACK


def test_a_session_whose_launcher_names_no_image_runs_on_its_stack_named_in_both_variables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(stack_identity, "stack_identity", _identified)
    environ: dict[str, str] = {}

    pinned = pin_session_image("vllm", environ)

    assert pinned.stack == STACK and pinned.image.source is ImageSource.STACK
    assert environ == {"HYPERLOOM_ACTIVE_IMAGE_REF": STACK.ref, "HYPERLOOM_ACTIVE_IMAGE_DIGEST": STACK.digest}
    assert active_image(environ) == pinned.image


def test_a_named_image_wins_over_the_stack_and_half_a_name_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stack_identity, "stack_identity", _identified)
    named = {"HYPERLOOM_ACTIVE_IMAGE_REF": "reg/img:tag", "HYPERLOOM_ACTIVE_IMAGE_DIGEST": DIGEST}

    pinned = pin_session_image("vllm", dict(named))
    assert (pinned.image, pinned.stack) == (ActiveImage("reg/img:tag", DIGEST), None)
    assert pinned.image.source is ImageSource.DECLARED
    for name in named:
        with pytest.raises(ImagePinError, match="not set"):
            pin_session_image("vllm", {name: named[name]})


def test_a_stack_that_cannot_be_identified_refuses_naming_both_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    def unidentified(framework: str) -> StackIdentity:
        raise StackProbeError("no hipcc is on PATH")

    monkeypatch.setattr(stack_identity, "stack_identity", unidentified)
    environ: dict[str, str] = {}

    with pytest.raises(ImagePinError, match="REF and HYPERLOOM_ACTIVE_IMAGE_DIGEST are not set .*no hipcc is on PATH"):
        pin_session_image("vllm", environ)
    assert environ == {}
