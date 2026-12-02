"""Connectors: one small class per outside service. Add a service by adding a class here and listing it."""

from __future__ import annotations

from .base import Connector, ConnectorError, FetchResult, Item
from .github import GitHubConnector
from .notion import NotionConnector
from .web import WebConnector

REGISTRY: dict[str, Connector] = {c.type: c for c in (GitHubConnector(), NotionConnector(), WebConnector())}  # type: ignore[misc]


def get_connector(kind: str) -> Connector:
    try:
        return REGISTRY[kind]
    except KeyError:
        raise ValueError(f"unknown connector '{kind}'; available: {sorted(REGISTRY)}") from None


__all__ = ["Connector", "ConnectorError", "FetchResult", "Item", "REGISTRY", "get_connector"]
