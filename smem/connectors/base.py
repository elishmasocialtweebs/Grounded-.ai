"""The connector contract. A connector reads from one outside service and hands back plain items.

It knows nothing about the database, tenants or search: the sync engine (smem/sync.py) does the storing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import httpx


class ConnectorError(RuntimeError):
    """A failure the user can act on. The message must never contain a token."""


@dataclass
class Item:
    external_id: str          # stable id inside the service: a file path, a page id, a URL
    title: str
    text: str
    source: str = ""          # a link a person can open
    metadata: dict = field(default_factory=dict)


@dataclass
class FetchResult:
    items: list[Item]                 # items that are new or may have changed (unchanged ones are left out)
    seen_ids: set[str]                # every id that exists now, changed or not
    complete: bool                    # True if the listing was not cut short; only then may missing items be removed
    state: dict = field(default_factory=dict)   # remembered for next time (for example, last-seen versions)
    notes: list[str] = field(default_factory=list)


class Connector(Protocol):
    type: str
    needs_secret: bool
    help: str

    def validate(self, config: dict) -> dict:
        """Return a cleaned config, or raise ValueError with a message the user can read."""

    def fetch(self, config: dict, secret: str | None, state: dict, client: httpx.Client) -> FetchResult: ...
