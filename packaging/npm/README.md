# smem-memory (npm launcher)

A thin launcher for [smem](https://github.com/elishmasocialtweebs/Grounded-.ai), a self-hosted memory layer for AI apps.
smem itself is Python (the PyPI package `smem-memory`); this package only finds uv, pipx or Python and runs it.

```
npx smem-memory serve                 # run the server
npx smem-memory create-key "my app"   # make a customer key
npx smem-memory mcp                   # the MCP server for Claude Desktop (needs SMEM_URL and SMEM_API_KEY)
```

Claude Desktop config:
```json
{ "mcpServers": { "smem": { "command": "npx", "args": ["-y", "smem-memory", "mcp"],
  "env": { "SMEM_URL": "http://localhost:8000", "SMEM_API_KEY": "sm_..." } } } }
```
