# MCP client configuration examples

Copy the file for your client and replace every `/abs/path/to/...` with an absolute path. On Windows, write paths with forward slashes or escaped backslashes (`C:\\tools\\zword-mcp.exe`).

| File | Client | Where it goes |
| --- | --- | --- |
| `claude-code-stdio.mcp.json` | Claude Code, client-launched server | `.mcp.json` in the project root |
| `claude-code-http.mcp.json` | Claude Code, shared HTTP server | `.mcp.json` in the project root |
| `claude_desktop_config.json` | Claude Desktop (stdio) | Settings, Developer, Edit Config |
| `cursor-mcp.json` | Cursor (one stdio and one HTTP entry; keep the one you use) | `~/.cursor/mcp.json` or `.cursor/mcp.json` |
| `pi-mcp.json` | Pi (stdio) | `~/.pi/agent/mcp.json` (or `$PI_CODING_AGENT_DIR/mcp.json`), or `.pi/mcp.json` in a trusted project |
| `antigravity-mcp.json` | Antigravity (stdio) | `~/.gemini/config/mcp_config.json` (global) or `.agents/mcp_config.json` (workspace) |
| `vscode-mcp.json` | VS Code (HTTP) | `.vscode/mcp.json` |

The HTTP examples expect a server started with:

```sh
zword-mcp --listen 127.0.0.1:8765 --store /abs/path/to/zword-store --import-root /abs/path/to/samples
```

See [docs/quickstart-agents.md](../../docs/quickstart-agents.md) for the workflow.

The HTTP examples send `Authorization: Bearer TOKEN`. Replace `TOKEN` with the bearer token `zword-mcp --listen` prints at start-up or the one you set in `ZWORD_MCP_HTTP_TOKEN`. On Unix, `--http-token-file FILE` also accepts a regular file with no group or other access (for example, `chmod 600 FILE`). Windows token files are currently refused because their ACLs are not verified. The server answers 401 without a token.
