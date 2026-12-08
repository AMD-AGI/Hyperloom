"""Resolve and bind session-scoped multi-node state file paths."""

from __future__ import annotations

import os
import stat
import tempfile
from pathlib import Path

from ..session.paths import ENV_CURRENT_SESSION_DIR

from ._internal.log import warn

_RUNTIME_REL = Path("runtime") / "multi_node_state.json"


def resolve_state_file() -> Path:
    """Return the multi-node CLI state file path for the current process."""
    explicit = os.environ.get("MULTI_NODE_STATE_FILE", "").strip()
    if explicit:
        return Path(explicit)
    pinned = os.environ.get(ENV_CURRENT_SESSION_DIR, "").strip()
    if pinned:
        return Path(pinned) / _RUNTIME_REL
    raise RuntimeError(
        "cannot resolve multi-node state file: set $MULTI_NODE_STATE_FILE explicitly "
        "or call bind_state_file_to_session() to pin it under the active session dir"
    )


def server_log_dir() -> str:
    """Where the pods write their server logs and GPU metrics: ``$HYPERLOOM_MN_SERVER_LOG_DIR`` when it expands to an
    absolute path, else ``server_logs`` beside this session's state file, which the pods see on the shared mount."""
    explicit = os.path.expandvars(os.environ.get("HYPERLOOM_MN_SERVER_LOG_DIR", "").strip())
    if explicit.startswith("/") and "$" not in explicit:
        return explicit
    try:
        return str(resolve_state_file().parent / "server_logs")
    except RuntimeError:  # state file unresolvable (dev/single box)
        return str(Path(tempfile.gettempdir()) / "multi_node_logs")


def multi_node_state_env() -> dict[str, str]:
    """``MULTI_NODE_STATE``, the state file path GEAK reads, for a child process, or empty when no state file exists."""
    try:
        path = resolve_state_file()
    except RuntimeError:
        return {}
    if not path.is_file():
        return {}
    return {"MULTI_NODE_STATE": str(path)}


def state_file_safe_to_read(path: Path) -> bool:
    """Return True when ``path`` is owned by the current uid and not group/world-writable."""
    try:
        st = path.stat()
    except OSError:
        return False
    if st.st_uid != os.getuid():
        return False
    if st.st_mode & stat.S_IWGRP or st.st_mode & stat.S_IWOTH:
        return False
    return True


def _ensure_runtime_dir(runtime_dir: Path) -> None:
    """Create the runtime directory with owner-only access."""
    runtime_dir.mkdir(parents=True, exist_ok=True)
    try:
        runtime_dir.chmod(0o700)
    except OSError as exc:
        warn(f"could not chmod runtime dir {runtime_dir} to 0700: {exc}")


def session_state_file(session_dir: Path) -> Path:
    """The multi-node state file of the session in ``session_dir``."""
    return session_dir / _RUNTIME_REL


def bind_state_file_to_session(session_dir: Path) -> Path:
    """Pin ``$MULTI_NODE_STATE_FILE`` under ``session_dir``."""
    target = session_state_file(session_dir)
    _ensure_runtime_dir(target.parent)
    os.environ["MULTI_NODE_STATE_FILE"] = str(target)
    return target
