# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Print a stdio MCP entry or verify it without editing either client's settings."""

from __future__ import annotations

import argparse
import json
import os
import stat
import subprocess  # nosec B404 - explicit local stdio handshake
import sys
from dataclasses import dataclass
from pathlib import Path
from threading import Event, Timer

_PROTOCOL = "2025-06-18"
_RPC = "2.0"
_SERVERS = "mcpServers"
_CHILD_ARGS = ("-I", "-B", "-X", "utf8")
_MAX_LINE = 1 << 20
_TIMEOUT = 15
_CLIENTS = ("workbuddy", "codebuddy")


@dataclass(frozen=True)
class Server:
    name: str
    args: tuple[str, ...]
    tools: frozenset[str]
    env_keys: tuple[str, ...] = ()

    def entry(self) -> dict:
        entry: dict[str, object] = {"command": sys.executable, "args": [*_CHILD_ARGS, *self.args]}
        env = {key: os.environ[key] for key in self.env_keys if os.environ.get(key, "").strip()}
        if env:
            entry["env"] = env
        return entry


def _target_args(directory: Path) -> tuple[str, ...]:
    root = directory.absolute()
    launcher = root / "kernelforge" / "knowledge" / "pr_knowledge" / "mcp_server.py"
    message = "Expected a regular KernelForge PR Monitor module in the --target directory"
    try:
        _check_path(launcher)
    except (FileNotFoundError, NotADirectoryError):
        raise ValueError(message) from None
    if not launcher.is_file():
        raise ValueError(message)
    # -I ignores PYTHONPATH. Keep both paths out of the code and run the exact
    # file so a stale entry cannot silently select another installed monitor.
    bootstrap = (
        "import runpy, sys; sys.path.insert(0, sys.argv.pop(1)); runpy.run_path(sys.argv.pop(1), run_name='__main__')"
    )
    return ("-c", bootstrap, str(root), str(launcher))


def monitor(target: Path | None = None) -> Server:
    # Keep the name and tools in sync with PR Monitor's SERVER_NAME and TOOL_NAMES.
    # Importing KernelForge here would require POSIX APIs even for previews on Windows.
    return Server(
        "kernelforge-pr-monitor",
        ("-m", "kernelforge.knowledge.pr_knowledge.mcp_server") if target is None else _target_args(target),
        frozenset({"pr_find_references", "pr_get_reference", "pr_get_file_patch", "pr_check_inclusion"}),
        env_keys=("KB_STORE_URL",),
    )


def _check_path(path: Path) -> None:
    if not path.is_absolute() or str(path).startswith(("//", "\\\\")) or ".." in path.parts:
        raise ValueError("Pass an absolute local path without parent references")
    if sys.platform == "win32":
        import ctypes

        # Removable, fixed, or RAM disk. Reject mapped network drives before inspecting files.
        if ctypes.windll.kernel32.GetDriveTypeW(path.anchor) not in (2, 3, 6):
            raise ValueError("Expected a local drive")
    for part in [*reversed(path.parents), path]:
        info = part.lstat()
        attrs = getattr(info, "st_file_attributes", 0)
        if stat.S_ISLNK(info.st_mode) or attrs & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError("Use a path without symlinks or reparse points")


def windows_adapter(directory: Path) -> Server:
    launcher = directory / "start.py"
    try:
        _check_path(launcher)
    except FileNotFoundError:
        raise ValueError("Expected a regular start.py in the adapter directory") from None
    if not launcher.is_file():
        raise ValueError("Expected a regular start.py in the adapter directory")
    launcher = launcher.resolve(strict=True)
    return Server(
        "hyperloom-windows",
        (str(launcher), "mcp"),
        frozenset("hyperloom_" + op for op in ("probe", "plan", "start", "list", "inspect", "cancel")),
    )


def _unique(pairs: list[tuple]) -> dict:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return obj


def _decode(raw: bytes) -> object:
    try:
        return json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique)
    except (ValueError, RecursionError):
        raise ValueError("Expected UTF-8 JSON with unique keys") from None


def check_entry(server: Server, config: Path) -> None:
    """Compare a single entry. Never print the file or execute commands from it."""
    if sys.platform == "win32":
        _check_path(config)
    if not config.is_file():
        raise ValueError("Expected a regular client settings file")
    with config.open("rb") as stream:
        raw = stream.read(_MAX_LINE + 1)
    if len(raw) > _MAX_LINE:
        raise ValueError("Client settings exceed 1 MiB")
    data = _decode(raw)
    entries = data.get(_SERVERS) if isinstance(data, dict) else None
    if not isinstance(entries, dict) or not isinstance(entries.get(server.name), dict):
        raise ValueError(f"No {server.name} entry in {_SERVERS}")
    entry = entries[server.name]
    disabled = entry.pop("disabled", False)
    if disabled is True:
        raise ValueError(f"{server.name} is disabled in the client")
    if disabled is not False:
        raise ValueError("The disabled setting must be a boolean")
    expected = server.entry()
    if entry not in (expected, {**expected, "type": "stdio"}):
        raise ValueError("The client entry differs from the generated command, arguments, transport or environment")


def _send(pipe, method: str, request_id: int | None, params: dict) -> None:
    frame = {"jsonrpc": _RPC, "method": method, "params": params}
    if request_id is not None:
        frame["id"] = request_id
    pipe.write(json.dumps(frame).encode() + b"\n")
    pipe.flush()


def _receive(pipe, request_id: int) -> dict:
    line = pipe.readline(_MAX_LINE + 1)
    if not line or len(line) > _MAX_LINE or not line.endswith(b"\n"):
        raise ValueError("Missing, incomplete or oversized MCP response")
    msg = _decode(line)
    if not isinstance(msg, dict) or msg.get("jsonrpc") != _RPC or "error" in msg:
        raise ValueError("Invalid or unsuccessful MCP response")
    if type(msg.get("id")) is not int or msg["id"] != request_id or not isinstance(msg.get("result"), dict):
        raise ValueError("Unexpected MCP response ID or result")
    return msg["result"]


def _handshake(proc, server: Server) -> None:
    hello = {
        "protocolVersion": _PROTOCOL,
        "capabilities": {},
        "clientInfo": {"name": "hyperloom-mcp-check", "version": "1"},
    }
    _send(proc.stdin, "initialize", 1, hello)
    result = _receive(proc.stdout, 1)
    info = result.get("serverInfo")
    caps = result.get("capabilities")
    if not isinstance(info, dict) or info.get("name") != server.name or result.get("protocolVersion") != _PROTOCOL:
        raise ValueError("Unexpected MCP server or protocol version")
    version = info.get("version")
    if not isinstance(version, str) or not version.strip():
        raise ValueError("Missing MCP server version")
    if not isinstance(caps, dict) or not isinstance(caps.get("tools"), dict):
        raise ValueError("Server did not advertise tools")
    _send(proc.stdin, "notifications/initialized", None, {})
    _send(proc.stdin, "tools/list", 2, {})
    proc.stdin.close()
    _check_catalog(_receive(proc.stdout, 2), server)


def _tool_name(tool: object) -> str:
    if not isinstance(tool, dict) or not isinstance(tool.get("name"), str):
        raise ValueError("Missing MCP tool name")
    schema = tool.get("inputSchema")
    if not isinstance(schema, dict) or schema.get("type") != "object":
        raise ValueError("Expected an object input schema for each MCP tool")
    return tool["name"]


def _check_catalog(catalog: dict, server: Server) -> None:
    tools = catalog.get("tools")
    if not isinstance(tools, list) or len(tools) != len(server.tools) or catalog.get("nextCursor"):
        raise ValueError("Unexpected MCP tool count or pagination")
    names = {_tool_name(tool) for tool in tools}
    if names != server.tools:
        raise ValueError("Unexpected MCP tool names")


def verify(server: Server) -> None:
    """Start only the selected server and check its catalog without invoking tools."""
    command = [sys.executable, *_CHILD_ARGS, *server.args]
    with subprocess.Popen(  # nosec B603 - never sourced from client settings
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
    ) as proc:
        expired = Event()

        def stop() -> None:
            expired.set()
            proc.kill()

        watchdog = Timer(_TIMEOUT, stop)
        watchdog.start()
        try:
            _handshake(proc, server)
            if proc.wait() != 0:
                raise ValueError("MCP server failed to exit cleanly")
        except (OSError, ValueError):
            if expired.is_set():
                raise TimeoutError("MCP verification timed out") from None
            raise
        finally:
            watchdog.cancel()
            if proc.poll() is None:
                proc.kill()
            watchdog.join()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pr-monitor", action="store_true", help="Use the installed KernelForge PR Monitor")
    group.add_argument("--windows-adapter", type=Path, metavar="DIR", help="Trusted local adapter containing start.py")
    parser.add_argument("--target", type=Path, metavar="DIR", help="Trusted pip --target directory for PR Monitor")
    parser.add_argument("--check", choices=_CLIENTS, help="Compare a user-level client entry without changing it")
    parser.add_argument("--verify", action="store_true", help="Run the selected server and verify its MCP catalog")
    args = parser.parse_args(argv)
    if args.target is not None and not args.pr_monitor:
        parser.error("--target requires --pr-monitor")
    try:
        server = monitor(args.target) if args.pr_monitor else windows_adapter(args.windows_adapter)
        if args.check:
            check_entry(server, Path.home() / f".{args.check}" / "mcp.json")
        if args.verify:
            verify(server)
    except (OSError, ValueError) as exc:
        print(f"MCP check failed: {exc}", file=sys.stderr)
        return 1
    if args.check or args.verify:
        result = {"server": server.name, "client_checked": args.check, "catalog_verified": args.verify}
    else:
        result = {_SERVERS: {server.name: server.entry()}}
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
