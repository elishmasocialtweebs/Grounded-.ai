"""Web crawler: reads a website from a start address, following links on the same host.

Polite and safe by default: it obeys robots.txt, stays on one host, limits pages and depth, waits between requests,
and refuses private or internal addresses at every request (the same guard as a single link).
"""

from __future__ import annotations

import time
from collections import deque
from html.parser import HTMLParser
from urllib import robotparser
from urllib.parse import urldefrag, urljoin, urlparse

import httpx

from ..ingest import IngestError, check_url, fetch_raw, html_to_text
from .base import FetchResult, Item

SKIP_EXT = (".pdf", ".jpg", ".jpeg", ".png", ".gif", ".svg", ".webp", ".zip", ".gz", ".mp4", ".mp3", ".css", ".js", ".ico", ".xml", ".json")
USER_AGENT = "smem-crawler"


class _Links(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.hrefs: list[str] = []

    def handle_starttag(self, tag, attrs):  # noqa: ANN001
        if tag == "a":
            for k, v in attrs:
                if k == "href" and v:
                    self.hrefs.append(v)


def normalise(url: str) -> str:
    url, _ = urldefrag(url)
    p = urlparse(url)
    path = p.path or "/"
    return f"{p.scheme}://{p.netloc.lower()}{path}" + (f"?{p.query}" if p.query else "")


class WebConnector:
    type = "web"
    needs_secret = False
    help = ("config: url (required, http or https), max_pages (default 30, up to 200), max_depth (default 2, up to 5), "
            "delay (seconds between requests, default 0.5). Stays on the same host and obeys robots.txt.")

    def validate(self, config: dict) -> dict:
        url = str(config.get("url", "")).strip()
        try:
            check_url(url)
        except IngestError as exc:
            raise ValueError(str(exc)) from exc
        try:
            max_pages, max_depth, delay = int(config.get("max_pages", 30)), int(config.get("max_depth", 2)), float(config.get("delay", 0.5))
        except (TypeError, ValueError) as exc:
            raise ValueError("max_pages, max_depth and delay must be numbers") from exc
        if not 1 <= max_pages <= 200:
            raise ValueError("max_pages must be between 1 and 200")
        if not 0 <= max_depth <= 5:
            raise ValueError("max_depth must be between 0 and 5")
        if not 0 <= delay <= 10:
            raise ValueError("delay must be between 0 and 10 seconds")
        return {"url": url, "max_pages": max_pages, "max_depth": max_depth, "delay": delay}

    def _robots(self, start: str, client: httpx.Client) -> robotparser.RobotFileParser:
        p = urlparse(start)
        rp = robotparser.RobotFileParser()
        try:
            body, _ = fetch_raw(f"{p.scheme}://{p.netloc}/robots.txt", client)
            rp.parse(body.splitlines())
        except IngestError:
            rp.parse([])  # no robots.txt (or unreadable): everything is allowed
        return rp

    def fetch(self, config: dict, secret: str | None, state: dict, client: httpx.Client) -> FetchResult:
        start = normalise(config["url"])
        host = urlparse(start).netloc
        rp = self._robots(start, client)
        queue: deque[tuple[str, int]] = deque([(start, 0)])
        seen = {start}
        items: list[Item] = []
        notes: list[str] = []
        ids: set[str] = set()
        complete = True
        while queue:
            url, depth = queue.popleft()
            if not rp.can_fetch(USER_AGENT, url):
                notes.append(f"skipped {url}: robots.txt asks crawlers not to read it")
                continue
            if len(ids) >= config["max_pages"]:
                complete = False
                notes.append(f"stopped after {config['max_pages']} pages")
                break
            if ids and config["delay"]:
                time.sleep(config["delay"])
            try:
                body, ctype = fetch_raw(url, client)
            except IngestError as exc:
                notes.append(f"skipped {url}: {exc}")
                continue
            is_html = "html" in ctype or body.lstrip().lower().startswith(("<!doctype", "<html"))
            ids.add(url)
            if is_html:
                text, title = html_to_text(body)
                links = _Links()
                links.feed(body)
                if depth < config["max_depth"]:
                    for href in links.hrefs:
                        nxt = normalise(urljoin(url, href))
                        q = urlparse(nxt)
                        if q.scheme in ("http", "https") and q.netloc == host and nxt not in seen and not q.path.lower().endswith(SKIP_EXT):
                            seen.add(nxt)
                            queue.append((nxt, depth + 1))
            else:
                text, title = body, ""
            if text.strip():
                items.append(Item(url, title or url, text, url, {"depth": depth}))
        return FetchResult(items, ids, complete and not queue, {}, notes)
