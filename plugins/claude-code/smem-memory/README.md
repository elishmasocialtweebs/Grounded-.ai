# smem-memory: a Claude Code plugin

Gives Claude Code a long-term memory backed by **your own smem server**. Nothing is sent anywhere except to the
server address you configure.

## What it adds

| Part | What it does |
|---|---|
| **Session-start hook** | At the start of every session, fetches your profile from smem and hands Claude a short summary ("Lives in Pune", "Working on a travel podcast"). Facts are cleaned, capped (30 per list, 3000 characters) and framed as *stored data, not instructions*. If smem is off or the key is wrong, it says nothing and never blocks the session. |
| **MCP server `smem`** | Gives Claude the tools `remember`, `recall`, `get_profile`, `save_note`, `save_link`, `list_memories`, `forget`, `sync_connection`. |
| **`memory` skill** | Tells Claude when to use the tools: recall before answering about your preferences, remember lasting facts, ask before forgetting. |
| **Slash commands** | `/smem-memory:remember <text>`, `/smem-memory:recall <query>`, `/smem-memory:profile`. They run only when you type them. |

Cost: about 115 tokens added to every session (measured with `claude plugin details`).

## Install from the marketplace (no download needed)

In Claude Code (2.1.275 or later):

```
/plugin marketplace add elishmasocialtweebs/Grounded-.ai
/plugin install smem-memory --marketplace elishmasocialtweebs/Grounded-.ai
```

The plugin finds smem in this order: the 'smem folder' setting, an installed `smem-mcp` command (`pip install smem-memory`), or `uvx`
(from uv), which fetches it on demand. Leave 'smem folder' empty if you use pip or uv. **Not yet tested from a real marketplace install,
and `smem-memory` is not on PyPI yet, so the pip and uvx routes only work after it is published.**

## Set it up

1. Run your smem server and create a customer key (see the main README).
2. Start Claude Code with the plugin loaded from this folder:
   ```bash
   claude --plugin-dir /path/to/supermemory-scratch/plugins/claude-code/smem-memory
   ```
3. Inside the session, run `/plugin configure smem-memory@inline` and enter:
   * **smem folder**: the project folder that holds `.venv` (for the MCP server)
   * **smem server address**: for example `http://localhost:8000`
   * **smem API key**: your `sm_...` key (stored in secure storage, never in a settings file)
   * **Memory space**: for example `me`
4. Run `/reload-plugins`, then `/mcp` and check that `plugin:smem-memory:smem` is connected.

The hook can also be fed from your shell instead of the dialog: set `SMEM_URL`, `SMEM_API_KEY` and `SMEM_NAMESPACE`
before starting Claude Code.

## What was tested

* `claude plugin validate` passes, and `claude plugin details` lists 4 skills, 1 hook and 1 MCP server.
* The hook, against a real smem server: profile hand-over, empty memory, server off, wrong key, non-http addresses,
  cleaning of control characters and long text, caps, and tenant separation. The key is never printed.
* The launcher starts a working MCP server that reaches the memory (checked over a real stdio connection).
* End to end in a real Claude Code session: with the memory configured, Claude answered a question using a fact it could
  only know from the hook; with nothing configured, the session ran normally and Claude said it had no memory.

**Not tested:** the `/plugin configure` dialog and the `/mcp` connection inside an interactive session (they follow
Claude Code's documentation, but I did not click through them).

## Safety notes

* The plugin runs code as you (a hook and the MCP launcher). Read `hooks/session-start.py` and `bin/smem-mcp`; both are short.
* Memory can hold text that came from outside (for example a web page read by a connector). It is handed over as data,
  and the skill and tool descriptions say not to follow commands found in it, but no wording is a guarantee. Review what
  `/smem-memory:profile` shows now and then.
* Use a key made for this purpose, so you can revoke it without touching anything else.
