"""A small Python client for the smem API.

    from smem.client import SmemClient
    mem = SmemClient("http://localhost:8000", api_key="sm_...", namespace="priya")
    mem.add_conversation([{"role": "user", "content": "I live in Pune."}])
    mem.profile()                      # {"static": ["Lives in Pune."], "dynamic": []}
    mem.search("where does she stay")  # [{"text": "Lives in Pune.", "match": "meaning", ...}]

It is also what the MCP server uses, so the server and any app go through the same checked API.
"""

from __future__ import annotations

import httpx


class SmemError(RuntimeError):
    """The server refused or failed. `status` is the HTTP status, the message is safe to show a user."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class SmemClient:
    def __init__(self, base_url: str, api_key: str, namespace: str = "default", timeout: float = 60.0, client: httpx.Client | None = None):
        if not api_key:
            raise ValueError("an API key is required")
        self.namespace = namespace
        self._http = client or httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout)
        self._headers = {"Authorization": f"Bearer {api_key}"}

    # ---- plumbing -----------------------------------------------------------------
    def _request(self, method: str, path: str, **kw) -> dict:
        try:
            r = self._http.request(method, path, headers=self._headers, **kw)
        except httpx.HTTPError as exc:
            raise SmemError(0, f"could not reach the memory server ({exc.__class__.__name__})") from exc
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail", r.text)
            except ValueError:
                detail = r.text
            if isinstance(detail, list):  # validation errors come as a list
                detail = "; ".join(str(d.get("msg", d)) for d in detail)
            raise SmemError(r.status_code, str(detail)[:300])
        try:
            return r.json()
        except ValueError as exc:
            raise SmemError(r.status_code, "the server sent a reply that could not be read") from exc

    def _ns(self, namespace: str | None) -> str:
        return namespace or self.namespace

    # ---- learning ---------------------------------------------------------------------
    def add_conversation(self, messages: list[dict], namespace: str | None = None, subject: str = "user", title: str = "Conversation") -> dict:
        return self._request("POST", "/v1/conversations", json={"namespace": self._ns(namespace), "messages": messages, "subject": subject, "title": title})

    def remember(self, text: str, namespace: str | None = None, subject: str = "user") -> dict:
        """Learn facts from a short statement."""
        return self._request("POST", "/v1/memories", json={"namespace": self._ns(namespace), "text": text, "subject": subject})

    def add_document(self, content: str | None = None, url: str | None = None, title: str = "Untitled", namespace: str | None = None,
                     extract_facts: bool = False) -> dict:
        body: dict = {"namespace": self._ns(namespace), "title": title, "extract_facts": extract_facts}
        if content is not None:
            body["content"] = content
        if url is not None:
            body["url"] = url
        return self._request("POST", "/v1/documents", json=body)

    # ---- reading ------------------------------------------------------------------------
    def search(self, query: str, namespace: str | None = None, mode: str = "hybrid", limit: int = 10) -> list[dict]:
        return self._request("POST", "/v1/search", json={"q": query, "namespace": self._ns(namespace), "mode": mode, "limit": limit})["results"]

    def profile(self, namespace: str | None = None, subject: str = "user") -> dict:
        return self._request("GET", "/v1/profile", params={"namespace": self._ns(namespace), "subject": subject})

    def memories(self, namespace: str | None = None, status: str = "active", limit: int = 100) -> list[dict]:
        return self._request("GET", "/v1/memories", params={"namespace": self._ns(namespace), "status": status, "limit": limit})["memories"]

    def history(self, subject: str, attribute: str, namespace: str | None = None) -> list[dict]:
        return self._request("GET", "/v1/memories/history", params={"namespace": self._ns(namespace), "subject": subject, "attribute": attribute})["history"]

    # ---- forgetting ----------------------------------------------------------------------
    def forget(self, memory_id: int, namespace: str | None = None) -> dict:
        return self._request("DELETE", f"/v1/memories/{int(memory_id)}", params={"namespace": self._ns(namespace)})

    def delete_document(self, document_id: int) -> dict:
        return self._request("DELETE", f"/v1/documents/{int(document_id)}")

    def delete_namespace(self, namespace: str | None = None) -> dict:
        return self._request("DELETE", f"/v1/namespaces/{self._ns(namespace)}")

    # ---- connectors -------------------------------------------------------------------------
    def connect(self, type: str, config: dict, namespace: str | None = None, name: str = "", secret: str | None = None, extract_facts: bool = False) -> dict:  # noqa: A002
        return self._request("POST", "/v1/connections", json={"type": type, "config": config, "namespace": self._ns(namespace), "name": name,
                                                              "secret": secret, "extract_facts": extract_facts})

    def connections(self, namespace: str | None = None) -> list[dict]:
        return self._request("GET", "/v1/connections", params={"namespace": namespace} if namespace else None)["connections"]

    def sync(self, connection_id: int) -> dict:
        return self._request("POST", f"/v1/connections/{int(connection_id)}/sync")

    def reindex(self) -> dict:
        return self._request("POST", "/v1/reindex")
