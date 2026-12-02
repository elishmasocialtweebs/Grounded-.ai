"""Notion: reads every page the integration has been shared with.

Setup in Notion: create an internal integration, copy its token, and share the pages (or a parent page) with it.
Pages that were not shared are invisible to the API, so they are not read.

Only pages whose last-edited time changed since the last sync are read again.
"""

from __future__ import annotations

import time

import httpx

from .base import ConnectorError, FetchResult, Item

API = "https://api.notion.com/v1"
VERSION = "2022-06-28"
MAX_DEPTH = 4


def _plain(rich: list | None) -> str:
    return "".join(part.get("plain_text", "") for part in (rich or []) if isinstance(part, dict))


def block_text(block: dict) -> str:
    """One Notion block as a line of text. Unknown block types give an empty string."""
    kind = block.get("type", "")
    body = block.get(kind, {}) if isinstance(block.get(kind), dict) else {}
    if kind in ("paragraph", "quote", "callout", "toggle"):
        return _plain(body.get("rich_text"))
    if kind in ("heading_1", "heading_2", "heading_3"):
        return "#" * int(kind[-1]) + " " + _plain(body.get("rich_text"))
    if kind == "bulleted_list_item":
        return "- " + _plain(body.get("rich_text"))
    if kind == "numbered_list_item":
        return "1. " + _plain(body.get("rich_text"))
    if kind == "to_do":
        return ("[x] " if body.get("checked") else "[ ] ") + _plain(body.get("rich_text"))
    if kind == "code":
        return _plain(body.get("rich_text"))
    if kind == "table_row":
        return " | ".join(_plain(cell) for cell in body.get("cells", []))
    if kind == "child_page":
        return f"(sub-page: {body.get('title', '')})"
    return ""


def page_title(page: dict) -> str:
    for prop in (page.get("properties") or {}).values():
        if isinstance(prop, dict) and prop.get("type") == "title":
            return _plain(prop.get("title")) or "Untitled"
    return "Untitled"


class NotionConnector:
    type = "notion"
    needs_secret = True
    help = ("secret: your Notion integration token (required). config: max_pages (default 100). "
            "Share the pages you want read with the integration inside Notion.")

    def validate(self, config: dict) -> dict:
        try:
            max_pages = int(config.get("max_pages", 100))
        except (TypeError, ValueError) as exc:
            raise ValueError("max_pages must be a number") from exc
        if not 1 <= max_pages <= 1000:
            raise ValueError("max_pages must be between 1 and 1000")
        return {"max_pages": max_pages}

    # ---- http ------------------------------------------------------------------
    def _call(self, client: httpx.Client, method: str, path: str, secret: str, **kw) -> dict:
        headers = {"Authorization": f"Bearer {secret}", "Notion-Version": VERSION, "Content-Type": "application/json"}
        for attempt in range(3):
            try:
                r = client.request(method, f"{API}{path}", headers=headers, **kw)
            except httpx.HTTPError as exc:
                raise ConnectorError(f"could not reach Notion ({exc.__class__.__name__})") from exc
            if r.status_code == 429 and attempt < 2:
                time.sleep(min(float(r.headers.get("retry-after", "1") or 1), 10))
                continue
            if r.status_code == 401:
                raise ConnectorError("Notion refused the token")
            if r.status_code == 429:
                raise ConnectorError("Notion's rate limit was hit: try again in a minute")
            if r.status_code >= 400:
                raise ConnectorError(f"Notion returned an error ({r.status_code})")
            try:
                return r.json()
            except ValueError as exc:
                raise ConnectorError("Notion sent a reply that could not be read") from exc
        raise ConnectorError("Notion did not answer")

    def _blocks(self, client: httpx.Client, block_id: str, secret: str, depth: int = 0) -> list[str]:
        lines: list[str] = []
        cursor = None
        while True:
            data = self._call(client, "GET", f"/blocks/{block_id}/children", secret, params={"page_size": 100, **({"start_cursor": cursor} if cursor else {})})
            for b in data.get("results", []):
                line = block_text(b)
                if line.strip():
                    lines.append(line)
                if b.get("has_children") and depth < MAX_DEPTH and b.get("type") != "child_page":
                    lines.extend(self._blocks(client, b["id"], secret, depth + 1))
            if not data.get("has_more"):
                return lines
            cursor = data.get("next_cursor")

    def fetch(self, config: dict, secret: str | None, state: dict, client: httpx.Client) -> FetchResult:
        if not secret:
            raise ConnectorError("Notion needs an integration token")
        pages: list[dict] = []
        cursor = None
        complete = True
        while True:
            body: dict = {"filter": {"property": "object", "value": "page"}, "page_size": 100}
            if cursor:
                body["start_cursor"] = cursor
            data = self._call(client, "POST", "/search", secret, json=body)
            pages.extend(p for p in data.get("results", []) if p.get("object") == "page" and not p.get("archived") and not p.get("in_trash"))
            if len(pages) >= config["max_pages"]:
                complete = not data.get("has_more") and len(pages) == config["max_pages"]
                pages = pages[: config["max_pages"]]
                break
            if not data.get("has_more"):
                break
            cursor = data.get("next_cursor")

        notes = [] if complete else [f"only the first {config['max_pages']} pages were read"]
        old = state.get("edited", {})
        new_state: dict[str, str] = {}
        items: list[Item] = []
        for p in pages:
            pid, edited = p["id"], p.get("last_edited_time", "")
            if old.get(pid) == edited and edited:
                new_state[pid] = edited
                continue
            try:
                lines = self._blocks(client, pid, secret)
            except ConnectorError as exc:
                if "refused" in str(exc) or "rate limit" in str(exc):
                    raise
                notes.append(f"skipped a page: {exc}")
                continue
            new_state[pid] = edited
            title = page_title(p)
            text = "\n".join(lines).strip() or title
            items.append(Item(pid, title, f"{title}\n\n{text}" if text != title else title, p.get("url", ""), {"last_edited_time": edited}))
        return FetchResult(items, {p["id"] for p in pages}, complete, {"edited": new_state}, notes)
