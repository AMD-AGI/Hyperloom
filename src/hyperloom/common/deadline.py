# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What makes work stop: an absolute instant it must stop by, with the arithmetic that keeps it absolute, and the
cooperative cancellation channel between the dispatcher and blocking work."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

__all__ = [
    "CancelScope",
    "Deadline",
    "cancel_scope_listener",
    "current_cancel_scope",
    "seconds_until",
    "stop_was_asked_for",
    "use_cancel_scope",
]


@dataclass(frozen=True)
class Deadline:
    """An absolute ``time.monotonic()`` instant that bounds a piece of work."""

    at: float
    """The monotonic reading the work must have stopped by."""

    @classmethod
    def after(cls, seconds: float, *, now: float | None = None) -> "Deadline":
        """Anchor a deadline ``seconds`` from now.

        Args:
            seconds: Seconds of budget; a non-positive value anchors in the past.
            now: Monotonic reading to anchor from; defaults to the live clock.

        Returns:
            Deadline: The absolute instant the budget runs out.
        """
        origin = time.monotonic() if now is None else float(now)
        return cls(at=origin + float(seconds))

    def remaining(self) -> float:
        """Seconds left before this deadline, signed: negative once it has passed."""
        return self.at - time.monotonic()

    def expired(self) -> bool:
        """Whether no time is left."""
        return self.remaining() <= 0.0

    def tightened_to(self, other: "Deadline | None") -> "Deadline":
        """Return whichever of the two stops sooner.

        Args:
            other: A second bound, or ``None`` for unbounded.

        Returns:
            Deadline: The earlier of ``self`` and ``other``.
        """
        if other is None:
            return self
        return self if self.at <= other.at else other


def seconds_until(deadline: "Deadline | None", *, unbounded_cap: float) -> float:
    """Convert a bound into the finite, non-negative wait a poller may use.

    Args:
        deadline: The bound, or ``None`` for unbounded.
        unbounded_cap: Finite seconds to allow when nothing bounds the work.

    Returns:
        float: ``unbounded_cap`` when ``deadline`` is ``None``, otherwise the
            time left, floored at ``0.0``.

    Raises:
        ValueError: If ``unbounded_cap`` is not a positive finite number.
    """
    cap = float(unbounded_cap)
    if not cap > 0.0 or cap == float("inf"):
        raise ValueError(f"unbounded_cap must be a positive finite number, got {unbounded_cap!r}")
    if deadline is None:
        return cap
    return max(0.0, deadline.remaining())


class CancelScope:
    """One action's cancel channel: the flag, why it was raised, who watches it."""

    def __init__(self) -> None:
        """Create an uncancelled scope with no listeners."""
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._reason = ""
        self._listeners = 0

    def cancel(self, *, reason: str) -> None:
        """Ask the work running in this scope to stop."""
        with self._lock:
            if not self._reason:
                self._reason = str(reason)
        self._event.set()

    @property
    def cancelled(self) -> bool:
        """bool: Whether this scope has been cancelled."""
        return self._event.is_set()

    @property
    def reason(self) -> str:
        """str: Why the scope was cancelled; empty while it is not."""
        with self._lock:
            return self._reason

    @property
    def has_listeners(self) -> bool:
        """bool: Whether any blocking call is currently watching this scope."""
        with self._lock:
            return self._listeners > 0

    @contextmanager
    def listening(self) -> Iterator["CancelScope"]:
        """Count the caller as a watcher for the duration of the block."""
        with self._lock:
            self._listeners += 1
        try:
            yield self
        finally:
            with self._lock:
                self._listeners = max(0, self._listeners - 1)


_CURRENT_SCOPE: ContextVar[CancelScope | None] = ContextVar(
    "hyperloom_cancel_scope",
    default=None,
)


def current_cancel_scope() -> CancelScope | None:
    """Return the cancel scope of the action running in this context."""
    return _CURRENT_SCOPE.get()


def stop_was_asked_for() -> bool:
    """Whether the action running in this context has already been asked to stop."""
    scope = _CURRENT_SCOPE.get()
    return scope is not None and scope.cancelled


@contextmanager
def use_cancel_scope(scope: CancelScope | None) -> Iterator[CancelScope | None]:
    """Publish ``scope`` for the duration of the block."""
    if scope is None:
        yield None
        return
    token = _CURRENT_SCOPE.set(scope)
    try:
        yield scope
    finally:
        _CURRENT_SCOPE.reset(token)


@contextmanager
def cancel_scope_listener() -> Iterator[CancelScope | None]:
    """Watch the published scope, if there is one, for the duration of the block."""
    scope = _CURRENT_SCOPE.get()
    if scope is None:
        yield None
        return
    with scope.listening():
        yield scope
