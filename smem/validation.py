"""Input checks shared by the REST API and the MCP server, so both refuse the same things."""

from __future__ import annotations

import re

NAMESPACE_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")


def check_namespace(value: str) -> str:
    """Return the namespace, or raise ValueError with a message safe to show."""
    if not NAMESPACE_RE.match(value or ""):
        raise ValueError("namespace must be 1 to 64 letters, digits, or _ . : -")
    return value
