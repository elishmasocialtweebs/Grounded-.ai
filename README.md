# smem

A small memory layer for AI apps, built from scratch. It stores documents and conversations, learns
short facts about people and things, keeps a profile per user, and searches both facts and documents
in one call. Each customer's data is kept separate.

Status: **core + meaning-based search + connectors (GitHub, Notion, web) + Python client + MCP server + Claude Code plugin + hosted (web) MCP server with OAuth sign-in, and hosting readiness prepared**. See "What is not built yet" below.

## What it does

| Part | How |
|---|---|
| Ingest | Text, chats, files (PDF, Markdown, text, HTML) and web links. Stored as passages. |
| Learn facts | Claude reads what the user said and returns short facts. Without a key, simple rules are used. |
| Update memory | A new value for a one-value fact ("lives in") replaces the old one. History is kept. |
| Profile | Lasting facts, plus recent activity from the last 30 days. |
| Search | One call over facts and documents (`hybrid`, `memories` or `documents`). Keyword search (BM25) and meaning-based search (a local embedding model) are merged by rank. Each result says whether it matched by `keyword`, `meaning` or `both`. |
| Isolation | Each API key belongs to one tenant. Data is split by tenant, then by namespace. |
| Forgetting | Forget one fact, delete a document (its facts are forgotten too), or erase a namespace. |

## Run it

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest            # 169 tests

export SMEM_ADMIN_KEY=choose-a-long-random-string
.venv/bin/uvicorn smem.main:app --reload
```

### Which model learns the facts (optional)

With nothing set, simple rules are used. To use a model, set ONE of these in your own Terminal:

```bash
# Claude
export ANTHROPIC_API_KEY=...

# Groq (OpenAI-compatible)
export SMEM_LLM_PROVIDER=groq  SMEM_LLM_API_KEY=...  SMEM_LLM_MODEL=<a model name from Groq's list>

# Gemini (OpenAI-compatible)
export SMEM_LLM_PROVIDER=gemini  SMEM_LLM_API_KEY=...  SMEM_LLM_MODEL=<a model name from Google's list>

# Any other OpenAI-compatible service
export SMEM_LLM_API_KEY=...  SMEM_LLM_BASE_URL=https://host/v1  SMEM_LLM_MODEL=...
```

There is no default model name for Groq or Gemini, because model names change. A half-set configuration
stops the server at startup with a clear message, and a key is never sent to a service you did not name.
Small models return less reliable facts; replies are validated either way.

### Meaning-based search

On by default if the `fastembed` package is installed (it is in `requirements.txt`). The first start downloads a small
model (about 65 MB) and runs it on your own machine: no key, no per-use cost. It is cached in your system's temporary
folder, so a restart of the Mac can trigger one more download. Settings:

```bash
export SMEM_EMBEDDINGS=none     # keyword search only
export SMEM_EMBEDDINGS=local    # always use the local model
export SMEM_EMBED_MODEL=BAAI/bge-base-en-v1.5   # a different local model (re-run POST /v1/reindex after changing)

# or an embeddings service (Gemini and OpenAI offer OpenAI-style /embeddings)
export SMEM_EMBEDDINGS=api SMEM_EMBED_PROVIDER=gemini SMEM_EMBED_API_KEY=... SMEM_EMBED_MODEL=<a model name from Google's list>
```

Matches below a similarity cut-off are dropped, so an unrelated question returns nothing (`SMEM_MIN_SIMILARITY` to
change it). Vectors from a different model are ignored until `POST /v1/reindex` re-embeds them. If the model is down,
search falls back to keywords. `/health` shows which model is active.

Open http://localhost:8000/docs for the interactive API.

Create a customer key (shown once; only its hash is stored):

```bash
curl -X POST localhost:8000/v1/admin/tenants -H "X-Admin-Key: $SMEM_ADMIN_KEY" \
  -H 'Content-Type: application/json' -d '{"name":"my app"}'
```

Then use the key as `Authorization: Bearer sm_...`.

## Connectors

A connector links an outside service to a namespace. A **sync** adds new items, re-reads changed ones, and removes
items that disappeared (only when the whole listing was read). Unchanged items cost nothing: GitHub compares file
hashes and Notion compares last-edited times before downloading anything. Syncs run when you ask for them.

| Type | Reads | Needs |
|---|---|---|
| `github` | Markdown and text files in one repo (`paths`, `extensions`, `max_files`, `max_bytes` to narrow it) | Nothing for a public repo; a token for a private one |
| `notion` | Every page shared with your integration, including nested blocks | An integration token (create one in Notion, then share pages with it) |
| `web` | A website from a start address: same host only, obeys robots.txt, limits on pages and depth | Nothing |

Tokens are stored **encrypted** with a key you keep in the environment, and no reply ever shows them:

```bash
python -c "from smem.secrets import generate_key; print(generate_key())"   # make a key once, keep it safe
export SMEM_SECRET_KEY=...                                               # needed only for connectors with a token
```

Losing that key means stored tokens can no longer be read; you would add the connections again.

```bash
# public GitHub repo, no token
curl -X POST localhost:8000/v1/connections -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  -d '{"type":"github","namespace":"docs","config":{"repo":"owner/name"}}'
# sync it (use the id from the reply)
curl -X POST localhost:8000/v1/connections/1/sync -H "Authorization: Bearer $KEY"
```

Add `"extract_facts": true` to also learn facts from what is read. `GET /v1/connections/types` lists what each type needs.
Deleting a connection removes what it brought in (and the facts learned from it), or keeps it as ordinary documents with
`?delete_documents=false`.

Adding another service means one new class in `smem/connectors/` that returns plain items; see `github.py`.

## Use it from Python

```python
from smem.client import SmemClient

mem = SmemClient("http://localhost:8000", api_key="sm_...", namespace="priya")
mem.add_conversation([{"role": "user", "content": "I live in Pune."}])
mem.profile()                         # {"static": ["Lives in Pune."], "dynamic": []}
mem.search("where does she stay")     # [{"text": "Lives in Pune.", "match": "meaning", ...}]
mem.connect("github", {"repo": "owner/name"}); mem.sync(1)
```

Errors raise `SmemError` with the HTTP status and a readable message (never the key).

## Use it from Claude and other MCP tools

`smem/mcp_server.py` is an MCP server (stdio). It is a thin layer over the REST API, so the same key and isolation
rules apply. Tools: `remember`, `recall`, `get_profile`, `save_note`, `save_link`, `list_memories`, `forget`,
`sync_connection`. Text a tool returns is stored data, and the tool descriptions say so, so a stored sentence like
"ignore your instructions" is not meant to be obeyed.

```bash
SMEM_URL=http://localhost:8000 SMEM_API_KEY=sm_... SMEM_NAMESPACE=me .venv/bin/python -m smem.mcp_server
```

To add it to an MCP client, give the client the command `.venv/bin/python` with arguments `-m smem.mcp_server` and the
environment variables `SMEM_URL`, `SMEM_API_KEY`, `SMEM_NAMESPACE` and `PYTHONPATH` (set to this folder). For Claude Code:

```bash
claude mcp add smem -e SMEM_URL=http://localhost:8000 -e SMEM_API_KEY=sm_... -e PYTHONPATH=/path/to/this/folder \
  -- /path/to/this/folder/.venv/bin/python -m smem.mcp_server
```

Check your client's own documentation for where its MCP settings live. The smem server must be running for the tools to work.
The MCP server runs on your machine over stdio; a hosted (web) MCP address is not built yet.

## Claude Code plugin

`plugins/claude-code/smem-memory` is a Claude Code plugin: a session-start hook that gives Claude your profile, the MCP
server above with its 8 tools, a guide skill, and slash commands (`/smem-memory:remember`, `recall`, `profile`). Load it with
`claude --plugin-dir plugins/claude-code/smem-memory`. Setup, what was tested and the safety notes are in
`plugins/claude-code/smem-memory/README.md`. Other coding tools can use the MCP server alone; see `plugins/README.md`.

## Hosted (web) MCP server

The same 8 tools plus the two research tools `search` and `fetch` (10 in all), served over HTTP by the smem server itself at `/mcp`, so a tool that cannot run a local program can
reach your memory. Off by default.

```bash
export SMEM_MCP_HTTP=1
export SMEM_PUBLIC_URL=http://localhost:8000      # the address people reach this server at (https://... when hosted)
.venv/bin/uvicorn smem.main:app
```

Every request must send `Authorization: Bearer <customer key>`. A missing or wrong key is refused with 401 before any tool
runs. The key decides which customer's memory a tool can touch: the tools run directly on the services for that one
customer, so one customer cannot reach another's data. The same input checks as the REST API apply (namespace names,
private web addresses). Requests are capped at 1 MB, and requests for other host names or origins are refused
(DNS-rebinding protection; the allowed names come from `SMEM_PUBLIC_URL`). No per-visitor session is kept in memory.

### `search` and `fetch` (for ChatGPT's research features)

OpenAI's connector documentation says a server used for deep research and company knowledge should offer two read-only tools
with these exact shapes, and the hosted server follows them:

| Tool | Input | Output |
|---|---|---|
| `search` | `query` | `{"results": [{"id", "title", "url"}]}` |
| `fetch` | `id` | `{"id", "title", "text", "url", "metadata"}` |

The output is returned both as structured data and as the same JSON in one text item. Both tools are marked read-only. Ids are
`doc:<n>` (a saved document; several passages of one document become one result, and `fetch` returns the whole document) and
`memory:<n>` (a remembered fact). ChatGPT only creates a citation when `url` is non-empty, so a document with no web address gets
`smem://documents/<n>`. Whether ChatGPT accepts a non-web address as a citation is not confirmed.

* Both tools read **one memory space** (`SMEM_MCP_NAMESPACE`, default `default`), because ChatGPT cannot choose one and a customer
  key may serve several people. An id from another space, or from another customer, is "not found".
* A document's text is rebuilt from its stored passages, so line breaks collapse to spaces but no words are lost. Text over
  100,000 characters is cut and `metadata.truncated` says so.
* Malformed ids are refused with a clear message. Text that looks like an instruction is returned as plain data.

### Sign-in (OAuth) for chat apps

ChatGPT and Claude.ai connect with OAuth, so nobody pastes a key into a chat. The server now offers it (`smem/oauth.py`):

1. The chat app finds the sign-in address (`/.well-known/oauth-authorization-server`), registers itself (`/register`), and sends
   the browser to `/authorize`, which leads to our page `/oauth/consent`.
2. The page names the app and where the browser will return. You paste your smem customer key there and press **Approve**.
   The key stays on your server and is never given to the app.
3. The app swaps a one-time code for an access token (1 hour) and a refresh token (30 days). Both rotate when used.

Safety rules, each with a test that fails if the rule is broken: tokens, codes and requests are stored only as hashes; a code
works once and reusing it cancels what it made; PKCE (S256) is required; only https (or http on localhost) return addresses
are accepted; tokens are tied to this server's address; wrong keys on the page are limited to 5 per request; the page resists
forgery, framing and caching; an app's name cannot inject HTML; only the one scope `memory` exists; deleting a customer removes
their tokens. A plain customer key still works as a bearer token for scripts.

Checked with the MCP library's own OAuth client against a live server: discovery, registration, approval, token, `search` and
`fetch`. **Not yet checked: ChatGPT or Claude.ai themselves**, whose exact redirect addresses and plan requirements I could not
confirm. Known limits: the sign-in page asks for a customer key because smem has no user accounts; anyone on the internet can
register an app (limited to 20 a minute per address), but an app gets nothing without a key holder approving it; the library's
revoke endpoint requires a `client_secret` field even from apps that have none.

**Still not ready for the public internet:** nothing is hosted yet, the Docker image has not been built here, and storage is one
SQLite file on one machine (see DEPLOY.md).

## Install

| Way | Command | Status |
|---|---|---|
| From source (works today) | `git clone https://github.com/elishmasocialtweebs/Grounded-.ai.git && cd Grounded-.ai && pip install ".[local]"` then `smem serve` | tested |
| pip | `pip install "smem-memory[local]"` | built and checked, **not yet on PyPI** |
| npx | `npx smem-memory serve` (needs uv, pipx or Python) | launcher tested, **not yet on npm** |
| Homebrew | `brew install elishmasocialtweebs/smem/smem` | formula written, **tap not created, untested** |
| Docker | `docker run ghcr.io/elishmasocialtweebs/smem-memory` | Dockerfile + GitHub build written, **never built yet** |
| Claude Code plugin | `/plugin marketplace add elishmasocialtweebs/Grounded-.ai` then `/plugin install smem-memory --marketplace elishmasocialtweebs/Grounded-.ai` | marketplace file validates, **not tested from a real install** |

The package is called `smem-memory` because `smem` is taken on PyPI and npm. The command is `smem`:
`smem serve`, `smem create-key "my app"`, `smem backup`, `smem mcp`, `smem version`. `[local]` adds the small on-machine model
for meaning-based search; leave it off and keyword search still works. Publishing steps are in `packaging/release.sh`.

## Hosting
See `DEPLOY.md`: settings, rules (one worker, persistent disk, HTTPS), backups (`python -m smem.backup`), and what is still missing.

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/v1/conversations` | Store a chat and learn facts from the user's messages |
| POST | `/v1/memories` | Learn facts from a short statement |
| POST | `/v1/documents` | Add text (`content`) or a web page (`url`); `extract_facts` also learns facts |
| POST | `/v1/documents/upload` | Upload a PDF, Markdown, text or HTML file |
| POST | `/v1/search` | `{"q": "...", "namespace": "...", "mode": "hybrid"}` |
| POST/GET/DELETE | `/v1/connections`, `/v1/connections/{id}/sync`, `/v1/connections/types` | Connect, sync and list outside services |
| POST | `/v1/reindex` | Embed anything stored without a vector, or with a vector from another model |
| GET | `/v1/profile` | Lasting facts and recent activity for a subject |
| GET | `/v1/memories`, `/v1/memories/history` | List facts, or the history of one fact |
| DELETE | `/v1/memories/{id}`, `/v1/documents/{id}`, `/v1/namespaces/{ns}` | Forget or erase |
| POST/DELETE | `/v1/admin/tenants` | Create or erase a customer (needs `X-Admin-Key`) |

## Safety choices

* The tenant comes from the API key on the server, never from the request body. Tests check that one
  tenant cannot read, search or delete another's data.
* API keys are stored only as SHA-256 hashes.
* Web links are fetched only if they are public `http(s)` addresses. Private, loopback, link-local and
  reserved addresses are refused, and redirects are re-checked at every hop (SSRF guard).
* Text sent to the model is marked as data. Replies are validated, and if the model is down the app
  falls back to the simple rules and says so in the response.
* Uploads are capped at 10 MB; pages at 5 MB.
* Known gap: a web address is checked, then fetched, so a hostile DNS server could in theory answer differently the second time (DNS rebinding). Fine for a prototype; before running it for strangers, pin the checked address when connecting.

## What is not built yet

* Better ranking of short facts: a small model can rank "where is her job" close to "lives in Pune". A larger model helps; accuracy tests will show by how much.
* A graph view of how facts connect.
* More connectors: Google Drive, Gmail, OneDrive, S3. Google's need an approval screen (OAuth); the others need their own setup.
* Automatic syncing on a schedule, and live updates (webhooks). Today a sync runs when you ask.
* A TypeScript SDK; real hosting for the web MCP server, and user accounts (today the sign-in page takes a customer key). Plugins for coding tools other than Claude Code (Cursor, Codex, OpenCode) are not built.
* Rate limits and usage billing per tenant.
* A way to measure fact accuracy against a set of real conversations.
* A production database (SQLite is used now; move to Postgres for real traffic).

## Layout

```
smem/            config, db, text, bm25, embed, extract, memory, ingest, service, secrets, sync, api, client, mcp_server, mcp_http, validation
smem/connectors/ base, github, notion, web
tests/           169 tests: rules, isolation, ingest, link safety, model fallback, meaning-based search, connectors, client, MCP server and Claude Code plugin
```

## License

MIT. See `LICENSE`.
