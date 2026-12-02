"""Turning files and web pages into plain text.

URL fetching is a server-side request made on someone else's behalf, so it is guarded against
SSRF: only http(s), only public addresses, redirects re-checked at every hop, response size capped.
"""

from __future__ import annotations

import io
import ipaddress
import re
import socket
from html.parser import HTMLParser
from urllib.parse import urljoin, urlparse

import httpx

MAX_FETCH_BYTES = 5 * 1024 * 1024
MAX_REDIRECTS = 3


class IngestError(ValueError):
    pass


class _TextExtractor(HTMLParser):
    SKIP = {"script", "style", "noscript", "head", "svg"}

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._skip = 0
        self.title = ""
        self._in_title = False

    def handle_starttag(self, tag, attrs):  # noqa: ANN001
        if tag == "title":
            self._in_title = True
        if tag in self.SKIP:
            self._skip += 1
        if tag in {"p", "br", "div", "li", "h1", "h2", "h3", "tr"}:
            self.parts.append("\n")

    def handle_endtag(self, tag):  # noqa: ANN001
        if tag == "title":
            self._in_title = False
        if tag in self.SKIP and self._skip:
            self._skip -= 1

    def handle_data(self, data):  # noqa: ANN001
        if self._in_title:
            self.title += data
        elif not self._skip:
            self.parts.append(data)


def html_to_text(html: str) -> tuple[str, str]:
    p = _TextExtractor()
    p.feed(html)
    text = re.sub(r"[ \t]+", " ", "".join(p.parts))
    return re.sub(r"\n\s*\n+", "\n\n", text).strip(), p.title.strip()


def load_bytes(data: bytes, filename: str) -> tuple[str, str]:
    """Return (text, kind) for an uploaded file."""
    name = (filename or "").lower()
    if name.endswith(".pdf") or data[:5] == b"%PDF-":
        from pypdf import PdfReader
        from pypdf.errors import PyPdfError

        try:
            reader = PdfReader(io.BytesIO(data))
            text = "\n\n".join((page.extract_text() or "") for page in reader.pages)
        except (PyPdfError, ValueError, KeyError) as exc:
            raise IngestError("could not read the PDF") from exc
        if not text.strip():
            raise IngestError("the PDF has no text layer (scanned PDFs are not supported)")
        return text, "pdf"
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    if name.endswith((".html", ".htm")):
        return html_to_text(text)[0], "html"
    return text, "text"


def is_public_host(host: str) -> bool:
    """True only if every address the host resolves to is public."""
    if not host:
        return False
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        return False
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast or ip.is_unspecified:
            return False
    return bool(infos)


def check_url(url: str) -> str:
    parts = urlparse(url)
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        raise IngestError("only http and https links are allowed")
    if parts.username or parts.password:
        raise IngestError("links with a username or password are not allowed")
    if not is_public_host(parts.hostname):
        raise IngestError("that address is not a public website")
    return url


def fetch_raw(url: str, client: httpx.Client | None = None) -> tuple[str, str]:
    """Fetch a page safely and return (body text, content type). Follows up to MAX_REDIRECTS, checking every hop."""
    own = client is None
    client = client or httpx.Client(timeout=15, follow_redirects=False, headers={"User-Agent": "smem-fetch/0.1"})
    try:
        current = check_url(url)
        for _ in range(MAX_REDIRECTS + 1):
            with client.stream("GET", current) as r:
                if r.is_redirect:
                    current = check_url(urljoin(current, r.headers.get("location", "")))
                    continue
                r.raise_for_status()
                body = b""
                for part in r.iter_bytes():
                    body += part
                    if len(body) > MAX_FETCH_BYTES:
                        raise IngestError("the page is too large")
                return body.decode(r.encoding or "utf-8", errors="replace"), r.headers.get("content-type", "")
        raise IngestError("too many redirects")
    except httpx.HTTPError as exc:
        raise IngestError(f"could not fetch the page ({exc.__class__.__name__})") from exc
    finally:
        if own:
            client.close()


def fetch_url(url: str, client: httpx.Client | None = None) -> tuple[str, str]:
    """Fetch a page and return (text, title)."""
    text, ctype = fetch_raw(url, client)
    if "html" in ctype or text.lstrip().lower().startswith(("<!doctype", "<html")):
        return html_to_text(text)
    return text, ""
