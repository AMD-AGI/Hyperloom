# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The option of ``run`` that names the server flags a session holds (``--pin-server-args``), and the flag names it
takes. The pins themselves are taken from the session's base launch when it starts
(:func:`~hyperloom_multibranch.scheduling.session_base.freeze_server_pins`)."""

from __future__ import annotations

import argparse
import re

from inference_suite.argv import canonical_flag_name

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]+")
_SEPARATOR = ","


def add_pin_option(run: argparse.ArgumentParser) -> None:
    run.add_argument(
        "--pin-server-args",
        type=pin_names,
        default=None,
        metavar="FLAG[,FLAG...]",
        help=(
            "Server flags every test of the session holds as the base launch has them, by long name without the"
            " dashes (max-model-len,enable-prefix-caching,max-num-seqs). A flag the base sets stays at its value; one"
            " it does not set stays unset, so the engine keeps choosing it. A test whose launch changes, removes or"
            " negates a pinned flag, or sets one pinned unset, is refused before its server starts. Refused for a"
            " scriptable workload and for --measurement hosted."
        ),
    )


def pin_names(text: str) -> tuple[str, ...]:
    """The flag names of the ``--pin-server-args`` value ``text``, comma separated, each as a canonical name; raises
    :class:`argparse.ArgumentTypeError` for a name that is no whole long flag name or is named twice."""
    names = tuple(canonical_flag_name(item.strip()) for item in text.split(_SEPARATOR) if item.strip())
    if not names:
        raise argparse.ArgumentTypeError("name at least one flag")
    for name in names:
        if len(name) == 1:
            raise argparse.ArgumentTypeError(
                f"{name!r} is a one-letter flag, which names no one option; use the long one"
            )
        if not _NAME.fullmatch(name):
            raise argparse.ArgumentTypeError(f"{name!r} is not a flag name: letters, digits and dashes only")
    twice = sorted({name for name in names if names.count(name) > 1})
    if twice:
        raise argparse.ArgumentTypeError(f"{', '.join(twice)} named more than once")
    return names


__all__ = ["add_pin_option", "pin_names"]
