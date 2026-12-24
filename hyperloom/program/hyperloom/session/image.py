# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The image a session measured on this machine's cards runs on, pinned once as the command starts.

:func:`pin_local_image` pins it (:func:`~hyperloom.measure.pins.pin_session_image`): the image the launcher names, or,
when it names none, the identity of this machine's software stack, which every later reader of the image then reads
from the environment and every recipe of the session carries as its base image. The command line calls it for the
commands that measure on this machine's cards.

A new session on a stack records the stack's facts in its toolbox directory once, as its directory is made
(:func:`record_stack`), which is how the session tells, to its end, where its image was named (:func:`image_source`). A session taken up again -- ``run --resume``, ``final-only`` or ``conc-sweep`` -- is refused
before it tests anything when the image pinned now is not the one its root recipe was committed on: every test would be
refused as built on another image. The refusal names both, and, when both are stacks, the facts that changed.

An image the launcher names is its statement that the environment is that image's. A base launch an enablement
handed over after it installed packages in place says otherwise (:func:`require_image_names_environment`): the
session's compiled-code cache, native builds and RSI cases would be kept under an image the environment no longer is.

The stack of a session of the operator's own checkout or a Loom model package holds the session's snapshot of that
tree (:mod:`~hyperloom.measure.user_tree`): a new session takes it as its directory is made, before its stack is
pinned (:func:`take_user_tree`), and every later start of the session only loads it, refused when it is gone
(:func:`hold_user_tree`); either names it in this process, which everything after reads instead of the checkout. The
session's process then names what the operator's script runs (:func:`export_operator`).
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Mapping
from pathlib import Path

from hyperloom_common.io import SHARED, atomic_write_json
from hyperloom_common.jsonio import read_json_strict
from hyperloom.contracts.recipe import Recipe
from hyperloom.common.image_names import IMAGE_DIGEST_VAR, IMAGE_REF_VAR
from hyperloom.measure.pins import ActiveImage, ImagePinError, ImageSource, PinnedImage, pin_session_image
from hyperloom.measure.user_tree import USER_TREE_DIR, USER_TREE_ENV, UserTree, UserTreeError, load_snapshot
from hyperloom.session.layout import SessionLayout
from hyperloom.session.peers import PeersUnavailable
from hyperloom.session.settings import OperatorScript, Workload
from inference_suite.contracts import BaseLaunch

log = logging.getLogger(__name__)

#: How a base launch names packages an enablement installed into the environment it was measured in.
_INSTALLED_IN_PLACE = "environment_closure"


def pin_local_image(framework: str, session: SessionLayout | None) -> PinnedImage:
    """Pin the image a session of ``framework`` measured on this machine's cards runs on, and log where it was named
    from; ``session`` is the session taken up again, ``None`` for a new one. Raises :class:`PeersUnavailable` when the
    image cannot be pinned, or ``session``'s root was committed on another image. Blocks."""

    started = time.monotonic()
    try:
        pinned = pin_session_image(framework, os.environ)
    except ImagePinError as exc:
        raise PeersUnavailable(f"the measurement image cannot be pinned: {exc}") from exc
    image = pinned.image
    log.info(
        "the session runs on the %s image %s@%s (pinned in %.1f s)",
        image.source.value,
        image.ref,
        image.digest,
        time.monotonic() - started,
    )
    if session is not None:
        _require_root_on(session, pinned)
    return pinned


def require_image_names_environment(image: ActiveImage, base: BaseLaunch) -> None:
    """Refuse a session on ``image`` and ``base`` when a launcher named the image and ``base`` was measured after an
    enablement installed packages in place; raises :class:`PeersUnavailable` saying how to start it."""

    if image.source is ImageSource.STACK or _INSTALLED_IN_PLACE not in {e.partition(":")[0] for e in base.unexpressed}:
        return
    raise PeersUnavailable(
        f"the base launch was measured after an enablement installed packages into its environment"
        f" ({_INSTALLED_IN_PLACE}), so the environment is not the image {image.ref}@{image.digest} that"
        f" {IMAGE_REF_VAR} and {IMAGE_DIGEST_VAR} name. Unset both to run the session under the identity of the"
        " software stack this machine runs, after the handover's rebuild.sh when the container was restarted."
    )


def record_stack(layout: SessionLayout, pinned: PinnedImage) -> None:
    """Record the facts of the stack a new session in ``layout`` runs on; nothing when its launcher named the image."""

    if pinned.stack is not None:
        document = {"ref": pinned.image.ref, "digest": pinned.image.digest, "facts": dict(pinned.stack.facts)}
        atomic_write_json(layout.stack_identity, document, options=SHARED)


def image_source(layout: SessionLayout) -> ImageSource:
    """Where the image the session in ``layout`` runs on was named: its stack when it recorded one as it started
    (:func:`record_stack`), else its launcher."""

    return ImageSource.STACK if layout.stack_identity.is_file() else ImageSource.DECLARED


def _require_root_on(layout: SessionLayout, pinned: PinnedImage) -> None:
    """Refuse the session in ``layout`` when its root recipe was committed on another image than ``pinned``; a session
    that committed no root tested nothing on any image."""

    if not layout.root_recipe.is_file():
        return
    rooted = Recipe.from_document(read_json_strict(layout.root_recipe)).base_image_digest
    if rooted == pinned.image.digest:
        return
    changed = ""
    if pinned.stack is not None and layout.stack_identity.is_file():
        recorded = read_json_strict(layout.stack_identity, require_dict=True)["facts"]
        changed = f"; the stack facts that changed: {', '.join(_changed(recorded, pinned.stack.facts))}"
    raise PeersUnavailable(
        f"the session in {layout.root} was rooted on the image {rooted} and this machine runs"
        f" {pinned.image.ref}@{pinned.image.digest}{changed}. Every test would be refused as built on another image:"
        " take the session up again on the image it ran on, or start a new session."
    )


def _changed(recorded: Mapping[str, str], now: Mapping[str, str]) -> list[str]:
    return sorted(name for name in recorded.keys() | now.keys() if recorded.get(name) != now.get(name))


def take_user_tree(layout: SessionLayout, workload: Workload) -> None:
    """Snapshot the local source a new session runs before pinning its stack."""

    from hyperloom.common.model_paths import resolve_serving_model_path
    from hyperloom.common.outside_facts import component_layouts
    from hyperloom.measure.user_tree import take_snapshot

    directory = layout.toolbox / USER_TREE_DIR
    source = component_layouts()[workload.framework]
    operator = workload.operator
    try:
        if operator is not None:
            take_snapshot(Path(operator.framework_path), directory, source)
        else:
            from hyperloom.measure.loom_package import take_loom_snapshot

            take_loom_snapshot(Path(resolve_serving_model_path(workload.model)), directory, source)
    except UserTreeError as exc:
        origin = "checkout --framework-path" if operator else "package --model"
        raise PeersUnavailable(f"the {origin} names cannot be snapshotted: {exc}") from exc
    os.environ[USER_TREE_ENV] = str(directory)


def hold_user_tree(toolbox: Path, source: str = "--framework-path checkout") -> UserTree:
    """The snapshot of the operator's checkout the session with the toolbox directory ``toolbox`` took as it started,
    named in this process; raises :class:`PeersUnavailable` when it is gone or unreadable: a session never takes it
    again."""

    try:
        tree = load_snapshot(toolbox / USER_TREE_DIR)
    except UserTreeError as exc:
        raise PeersUnavailable(
            f"the session has no snapshot of its {source} to run on ({exc}); a session never takes it"
            " again: start a new session"
        ) from exc
    os.environ[USER_TREE_ENV] = str(tree.directory)
    return tree


def export_operator(operator: OperatorScript, framework: str, toolbox: Path) -> None:
    """Name in this process the snapshot the session with the toolbox directory ``toolbox`` took
    (:func:`hold_user_tree`), the checkout ``operator`` runs under every name a resolver of ``framework`` reads it by,
    its scripts directory, and its pins, these only in the blob the renderer reads
    (:func:`~hyperloom.common.env_safety.operator_extra_env`), never under their own names, which every process this
    one starts would inherit. Raises :class:`PeersUnavailable` when the session took no snapshot, or a pin names a
    path in the checkout the snapshot does not hold."""

    from hyperloom.frameworks.framework_paths import OPERATOR_SCRIPTS_DIR_ENV, point_session_framework_root
    from hyperloom_common.child_env import OPERATOR_EXTRA_ENV_VAR

    pins = dict(operator.extra_env)
    if strays := hold_user_tree(toolbox).strays(pins):
        raise PeersUnavailable(
            f"--extra-env names {', '.join(strays)} in the --framework-path checkout, which its snapshot does not hold"
            " (a test runs a copy of the snapshot): move it out of the checkout, or commit it"
        )
    os.environ[OPERATOR_EXTRA_ENV_VAR] = json.dumps(pins)
    point_session_framework_root(operator.framework_path, framework)
    os.environ[OPERATOR_SCRIPTS_DIR_ENV] = operator.scripts_dir


__all__ = [
    "export_operator",
    "hold_user_tree",
    "image_source",
    "pin_local_image",
    "record_stack",
    "require_image_names_environment",
    "take_user_tree",
]
