# Plugins and MCP setups for coding tools

`claude-code/smem-memory` is a full Claude Code plugin (hook, MCP server, skill, slash commands).

Other coding tools that can use MCP servers need only the MCP server, and one command starts it:

```bash
SMEM_URL=http://localhost:8000 SMEM_API_KEY=sm_... SMEM_NAMESPACE=me \
  /path/to/supermemory-scratch/.venv/bin/python -m smem.mcp_server
```

Give your tool that command (with `PYTHONPATH` set to the smem folder) and the same three environment variables.
Where each tool keeps its MCP settings, and what it calls them, is in that tool's own documentation (Cursor, Codex,
OpenCode and others each differ). I have not tested smem with those tools.

A session-start hook that hands over your profile is specific to Claude Code's hook system.
