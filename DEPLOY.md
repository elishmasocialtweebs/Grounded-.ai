# Putting smem on the internet

Not done or tested here: I could not run Docker or any hosting account from this Mac. What IS tested: the rate limits, the
start-up safety check, database settings under load, and backups (tests/test_hosting.py, and a live run of the server).

## Settings (environment variables)
| Name | Value |
|---|---|
| `SMEM_ENV` | `production` (the server then refuses to start on an unsafe setup) |
| `SMEM_ADMIN_KEY` | 24+ random characters: `openssl rand -hex 24` |
| `SMEM_PUBLIC_URL` | the real https address, e.g. `https://memory.yourdomain.com` |
| `SMEM_MCP_HTTP` | `1` |
| `SMEM_MCP_NAMESPACE` | the one memory space ChatGPT will read (default `default`) |
| `SMEM_DB` | a file on a persistent disk, e.g. `/data/smem.db` |
| `SMEM_SECRET_KEY` | only for Notion / private GitHub connectors (`python -c "from smem.secrets import generate_key; print(generate_key())"`) |
| `SMEM_OAUTH_REGISTER_LIMIT` | app registrations per address per minute (default 20) |
| `SMEM_TRUST_PROXY` | `1` only behind a hosting platform that sets `X-Forwarded-For` |
| `SMEM_RATE_LIMIT` / `_IP` / `SMEM_AUTH_FAIL_LIMIT` / `SMEM_ADMIN_RATE_LIMIT` | per minute: 120 per key, 600 per address, 20 refused requests, 10 admin |

## Rules that matter
1. **One worker, one machine.** Rate limits and the database live on that machine. Do not scale out until counters and storage move to shared services.
2. **A persistent disk is required** for `/data`, or every restart wipes all memory. Many hosts' free plans have no disk.
3. **HTTPS only.** The hosting platform usually provides it.
4. **Back up**: `python -m smem.backup /data/backups 14` (consistent while running; keeps the newest 14). Run it daily with the host's scheduler, and copy backups off the machine. Restore = stop the server, replace `smem.db` with a backup file, start.
5. The first start downloads the ~65 MB model into `SMEM_EMBED_CACHE`; keep that on the disk too.

## Still missing before real customers
A real test inside ChatGPT and Claude.ai (OAuth sign-in is built and tested, but not against them), a shared database if you ever need more than one machine, an alert if the server goes down, and a real test in ChatGPT.
