---
myst:
    html_meta:
        "description": "Generate and check a local MCP server entry for WorkBuddy or CodeBuddy without changing client settings or invoking tools."
        "keywords": "Hyperloom, WorkBuddy, CodeBuddy, MCP, stdio, KernelForge, PR Monitor"
---
# Connect WorkBuddy or CodeBuddy over MCP

Use `scripts/mcp_client.py` from a Hyperloom source checkout to print a local
[Model Context Protocol (MCP)](https://modelcontextprotocol.io/specification/2025-06-18/basic/transports)
stdio configuration. Choose one server below. Run the commands on the same host and
as the same user as the client. The client must be able to run the absolute paths in the output.

## Choose a server

### KernelForge PR Monitor on Linux

Use the Python interpreter you installed Hyperloom with. The child interpreter
uses isolated mode, so a checkout on `PYTHONPATH` alone is insufficient.

If you use your own knowledge base, export `KB_STORE_URL` in the shell that prints
the entry and in any shell that runs `--check`. The helper does not read `.env`.
It copies a nonblank URL into the PR Monitor entry's `env` so a desktop client can
use the same service. The URL appears in the printed JSON and client settings.
Keep credentials out of the URL. The helper never copies `KB_STORE_TOKEN`.

An unset or blank URL leaves the client's environment in control. If the client
also lacks a URL, PR Monitor in local mode uses the
[default knowledge base endpoint](../reference/environment-variables/env-vars-knowledge-base.md).

For a standard virtual environment install, run these commands from the repository root.

```bash
python scripts/mcp_client.py --pr-monitor
python scripts/mcp_client.py --pr-monitor --verify
```

For a `pip install --target .` install, run these commands from the installation
directory. Replace `/path/to/Hyperloom` with your source checkout.

```bash
python /path/to/Hyperloom/scripts/mcp_client.py --pr-monitor --target .
python /path/to/Hyperloom/scripts/mcp_client.py --pr-monitor --target . --verify
```

Only select a trusted local directory without symlinks. The generated command
uses absolute paths so the client can start elsewhere. Repeat `--target` with
the same directory for `--check` and `--verify`. Regenerate the entry if you move it.

The first command prints the configuration. The second starts the installed
`kernelforge-pr-monitor` server and checks for `pr_find_references`, `pr_get_reference`,
`pr_get_file_patch` and `pr_check_inclusion`. This server provides pull request
research tools. The first three tools send queries to the service configured through
`KB_STORE_URL`. Review that destination before sharing repository names, search terms
or file paths. `pr_check_inclusion` uses local Git. A Linux interpreter path only
works in a client that can launch it directly.

### Optional Windows adapter

For a native Windows client, use a trusted local installation of the
[experimental Windows adapter](https://github.com/hxhbluestar/Hyperloom/tree/d7bf2b5a17c6a735b87235f8928654bf6c00525e/clients/windows-buddies).
This external adapter has its own installation instructions and is distributed separately
from Hyperloom. Review its source before allowing it to run. Replace the example path
with the directory containing its `start.py`. Choose a local drive and a path without
symlinks or junctions. Run the following in PowerShell from the Hyperloom checkout.

```powershell
$adapter = 'C:\Hyperloom-Windows'
py -3.12 -I -B -X utf8 scripts/mcp_client.py --windows-adapter $adapter
py -3.12 -I -B -X utf8 scripts/mcp_client.py --windows-adapter $adapter --verify
```

The `hyperloom-windows` server advertises `hyperloom_probe`, `hyperloom_plan`,
`hyperloom_start`, `hyperloom_list`, `hyperloom_inspect` and `hyperloom_cancel`.
Keep approval enabled for tool calls. Review the model, device and time budget before
starting a run. The adapter can start local processes and cancel its own sessions.

## Register and check the entry

1. Back up the client settings. Open the user-level MCP configuration for
   [WorkBuddy](https://www.codebuddy.cn/docs/workbuddy/From-Beginner-to-Expert-Guide/Function-Description/MCP-Guide)
   (`~/.workbuddy/mcp.json`) or [CodeBuddy IDE](https://www.codebuddy.cn/docs/ide/User-guide/MCP)
   (`~/.codebuddy/mcp.json`). On Windows, `~` means your user profile directory.
2. For a new file, use the entire JSON printed by the first command. In an existing file,
   merge only the named entry under `mcpServers`. Keep other servers and settings intact.
   If the name already exists, compare it before making changes. Never redirect the
   output over an existing file.
3. Check the client you configured. Use the same interpreter and server as in the preview.
   For example, on Windows run either command below.

```powershell
py -3.12 -I -B -X utf8 scripts/mcp_client.py --windows-adapter $adapter --check workbuddy --verify
py -3.12 -I -B -X utf8 scripts/mcp_client.py --windows-adapter $adapter --check codebuddy --verify
```

On Linux use `python scripts/mcp_client.py --pr-monitor --check codebuddy --verify`
or substitute `workbuddy`. For a target installation, append `--target /path/to/install`.
A successful check reports the server, the client checked and
`"catalog_verified": true`.

- `--check` alone reads the settings without launching a server. It compares the command,
  arguments and environment with the generated entry, including `KB_STORE_URL` when set.
  The client may add `"type": "stdio"`, `"disabled": false` or both. If `"disabled": true`,
  enable the server in the client before checking again. A different endpoint, additional
  environment settings or duplicate JSON keys fail the check. Review differences
  locally and keep credentials private. Use a regular settings file of at most 1 MiB.
  On Windows, mapped drives and paths through junctions or symlinks are rejected.
- `--verify` runs the selected server directly using the generated command. It sends
  `initialize`, `notifications/initialized` and `tools/list` only. It never executes a command
  from client settings. With both options, a failed configuration check prevents launch.
- To confirm the actual client connection, reload the client, review the server under
  WorkBuddy's custom connectors or CodeBuddy's MCP settings and check that the expected
  tools appear. The separate verification process cannot confirm in-app approval
  or detect another registration that takes precedence in the client.

To disconnect a manually registered server, remove just its entry from `mcpServers`
and reload the client. If an installer manages the entry, use its uninstall procedure.
