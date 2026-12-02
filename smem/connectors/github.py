"""GitHub: reads text files (Markdown, text, reStructuredText by default) from one repository.

Public repositories work with no token (GitHub allows 60 API calls an hour without one; file contents are read
from raw.githubusercontent.com, which does not use that allowance). A private repository needs a token with
read access to contents.

Only files whose blob hash changed since the last sync are downloaded again.
"""

from __future__ import annotations

import re

import httpx

from .base import ConnectorError, FetchResult, Item

API = "https://api.github.com"
RAW = "https://raw.githubusercontent.com"
REPO_RE = re.compile(r"^[A-Za-z0-9_.-]{1,100}/[A-Za-z0-9_.-]{1,100}$")
REF_RE = re.compile(r"^[A-Za-z0-9_./-]{1,200}$")
DEFAULT_EXTENSIONS = [".md", ".mdx", ".txt", ".rst"]


class GitHubConnector:
    type = "github"
    needs_secret = False
    help = ("config: repo ('owner/name', required), branch, paths (list of folder prefixes), extensions "
            "(default .md .mdx .txt .rst), max_files (default 200), max_bytes (default 200000). "
            "secret: a GitHub token, only for private repositories.")

    def validate(self, config: dict) -> dict:
        repo = str(config.get("repo", "")).strip()
        if not REPO_RE.match(repo):
            raise ValueError("repo must look like 'owner/name'")
        branch = str(config.get("branch", "") or "").strip()
        if branch and not REF_RE.match(branch):
            raise ValueError("branch has characters that are not allowed")
        paths = [str(p).strip().strip("/") for p in (config.get("paths") or []) if str(p).strip()]
        exts = [str(e).lower() if str(e).startswith(".") else "." + str(e).lower() for e in (config.get("extensions") or DEFAULT_EXTENSIONS)]
        try:
            max_files = int(config.get("max_files", 200))
            max_bytes = int(config.get("max_bytes", 200_000))
        except (TypeError, ValueError) as exc:
            raise ValueError("max_files and max_bytes must be numbers") from exc
        if not 1 <= max_files <= 1000:
            raise ValueError("max_files must be between 1 and 1000")
        if not 1000 <= max_bytes <= 2_000_000:
            raise ValueError("max_bytes must be between 1000 and 2000000")
        return {"repo": repo, "branch": branch, "paths": paths[:20], "extensions": exts[:20], "max_files": max_files, "max_bytes": max_bytes}

    # ---- helpers ------------------------------------------------------------
    @staticmethod
    def _headers(secret: str | None, raw: bool = False) -> dict:
        h = {"Accept": "application/vnd.github.raw+json" if raw else "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28",
             "User-Agent": "smem-connector"}
        if secret:
            h["Authorization"] = f"Bearer {secret}"
        return h

    @staticmethod
    def _check(r: httpx.Response, what: str) -> None:
        if r.status_code in (403, 429) and r.headers.get("x-ratelimit-remaining") == "0":
            raise ConnectorError("GitHub's rate limit is used up: add a token, or try again later")
        if r.status_code in (401, 403):
            raise ConnectorError("GitHub refused the token (check it has read access to the repository)")
        if r.status_code == 404:
            raise ConnectorError(f"{what} was not found, or the token cannot see it")
        if r.status_code >= 400:
            raise ConnectorError(f"GitHub returned an error ({r.status_code}) for {what}")

    def fetch(self, config: dict, secret: str | None, state: dict, client: httpx.Client) -> FetchResult:
        repo = config["repo"]
        try:
            r = client.get(f"{API}/repos/{repo}", headers=self._headers(secret))
            self._check(r, "the repository")
            info = r.json()
            branch = config.get("branch") or info.get("default_branch") or "main"
            r = client.get(f"{API}/repos/{repo}/git/trees/{branch}", params={"recursive": "1"}, headers=self._headers(secret))
            self._check(r, f"branch '{branch}'")
            tree = r.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise ConnectorError(f"could not reach GitHub ({exc.__class__.__name__})") from exc

        notes: list[str] = []
        complete = not tree.get("truncated", False)
        if not complete:
            notes.append("GitHub cut the file list short (very large repository)")
        wanted = [
            t for t in tree.get("tree", [])
            if t.get("type") == "blob"
            and any(t["path"].lower().endswith(e) for e in config["extensions"])
            and (not config["paths"] or any(t["path"] == p or t["path"].startswith(p + "/") for p in config["paths"]))
            and int(t.get("size", 0)) <= config["max_bytes"]
        ]
        wanted.sort(key=lambda t: t["path"])
        if len(wanted) > config["max_files"]:
            complete = False
            notes.append(f"only the first {config['max_files']} matching files were read")
            wanted = wanted[: config["max_files"]]

        old = state.get("shas", {})
        new_shas: dict[str, str] = {}
        items: list[Item] = []
        for t in wanted:
            path, sha = t["path"], t["sha"]
            if old.get(path) == sha:
                new_shas[path] = sha  # unchanged: nothing to download
                continue
            try:
                if secret:
                    cr = client.get(f"{API}/repos/{repo}/contents/{path}", params={"ref": branch}, headers=self._headers(secret, raw=True))
                else:
                    cr = client.get(f"{RAW}/{repo}/{branch}/{path}", headers={"User-Agent": "smem-connector"})
                self._check(cr, f"the file {path}")
            except ConnectorError as exc:
                if "rate limit" in str(exc) or "refused" in str(exc):
                    raise
                notes.append(f"skipped {path}: {exc}")
                continue
            except httpx.HTTPError:
                notes.append(f"skipped {path}: could not download")
                continue
            text = cr.text.strip()
            if not text:
                new_shas[path] = sha
                continue
            new_shas[path] = sha
            items.append(Item(path, path, text, f"https://github.com/{repo}/blob/{branch}/{path}", {"repo": repo, "branch": branch, "sha": sha}))
        return FetchResult(items, {t["path"] for t in wanted}, complete, {"shas": new_shas}, notes)
