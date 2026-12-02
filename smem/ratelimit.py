"""Rate limits, so one caller cannot flood the server or guess customer keys.

Held in memory, so they count per process. Run one worker (see DEPLOY.md), or move the counters to a shared store before
running several.

Three limits, all per minute:
  * per customer key   - a caller sending a key (hashed here; the key itself is never stored or logged)
  * per address        - however many keys an address sends
  * refused requests   - an address that keeps sending wrong keys is blocked for a minute (slows key guessing)
plus a much lower limit on the admin routes. /health is exempt, so a load balancer can always check it.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict, deque
from typing import Callable

from .config import Settings

WINDOW = 60.0
MAX_TRACKED = 100_000        # callers remembered at once; the least recently seen are forgotten first
MAX_BODY_BYTES = 12 * 1024 * 1024  # a request announcing more than this is refused (uploads are capped at 10 MB)


class SlidingWindow:
    """Counts events per key in the last `window` seconds."""

    def __init__(self, clock: Callable[[], float] = time.monotonic, window: float = WINDOW):
        self.clock, self.window = clock, window
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()

    def _prune(self, key: str, now: float) -> deque[float]:
        q = self._hits.get(key)
        if q is None:
            q = self._hits[key] = deque()
            while len(self._hits) > MAX_TRACKED:
                self._hits.popitem(last=False)
        else:
            self._hits.move_to_end(key)
        while q and q[0] <= now - self.window:
            q.popleft()
        return q

    def count(self, key: str) -> int:
        return len(self._prune(key, self.clock()))

    def retry_after(self, key: str) -> int:
        q = self._prune(key, self.clock())
        return max(1, int(q[0] + self.window - self.clock()) + 1) if q else 1

    def hit(self, key: str, limit: int) -> bool:
        """Record one event. Returns False (and records nothing) if the caller is already at the limit."""
        if limit <= 0:
            return True  # a limit of 0 switches that limit off
        q = self._prune(key, self.clock())
        if len(q) >= limit:
            return False
        q.append(self.clock())
        return True


def client_address(scope: dict, trust_proxy: bool) -> str:
    """The caller's address. Behind a trusted proxy, the last X-Forwarded-For entry (the one the proxy itself added)."""
    if trust_proxy:
        for name, value in scope.get("headers", []):
            if name == b"x-forwarded-for":
                parts = [p.strip() for p in value.decode("latin-1").split(",") if p.strip()]
                if parts:
                    return parts[-1][:64]
    client = scope.get("client")
    return (client[0] if client else "unknown")[:64]


def credential_id(scope: dict) -> str | None:
    for name, value in scope.get("headers", []):
        if name == b"authorization":
            token = value.decode("latin-1").split(" ", 1)[-1].strip()
            return "k:" + hashlib.sha256(token.encode()).hexdigest()[:24] if token else None
    return None


class RateLimitMiddleware:
    """Pure ASGI middleware (it must not buffer streamed MCP responses)."""

    def __init__(self, app, settings: Settings, clock: Callable[[], float] = time.monotonic):  # noqa: ANN001
        self.app, self.s = app, settings
        self.calls, self.fails = SlidingWindow(clock), SlidingWindow(clock)

    async def _reject(self, send, status: int, detail: str, retry_after: int | None = None) -> None:  # noqa: ANN001
        body = json.dumps({"detail": detail}).encode()
        headers = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]
        if retry_after:
            headers.append((b"retry-after", str(retry_after).encode()))
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": body})

    async def __call__(self, scope, receive, send):  # noqa: ANN001
        if scope["type"] != "http" or scope.get("path") == "/health":
            return await self.app(scope, receive, send)
        for name, value in scope.get("headers", []):
            if name == b"content-length" and value.isdigit() and int(value) > MAX_BODY_BYTES:
                return await self._reject(send, 413, "request is too large")
        ip = client_address(scope, self.s.trust_proxy)
        cred = credential_id(scope)
        if self.fails.count("f:" + ip) >= self.s.auth_fail_limit > 0:
            return await self._reject(send, 429, "too many refused requests; try again in a minute", self.fails.retry_after("f:" + ip))
        if scope.get("path", "").startswith("/v1/admin/") and not self.calls.hit("a:" + ip, self.s.admin_rate_limit):
            return await self._reject(send, 429, "too many requests", self.calls.retry_after("a:" + ip))
        if scope.get("path") == "/register" and not self.calls.hit("r:" + ip, self.s.oauth_register_limit):
            return await self._reject(send, 429, "too many registrations", self.calls.retry_after("r:" + ip))
        if not self.calls.hit("ip:" + ip, self.s.rate_limit_ip):
            return await self._reject(send, 429, "too many requests", self.calls.retry_after("ip:" + ip))
        if cred and not self.calls.hit(cred, self.s.rate_limit):
            return await self._reject(send, 429, "too many requests for this key", self.calls.retry_after(cred))

        async def watch(message):  # noqa: ANN001
            if message["type"] == "http.response.start" and message["status"] in (401, 403):
                self.fails.hit("f:" + ip, 10**9)  # count every refusal; the check above decides when to block
            await send(message)

        await self.app(scope, receive, watch)
