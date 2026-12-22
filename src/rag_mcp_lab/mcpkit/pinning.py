"""Tool pinning: fingerprint every tool definition when a person approves it, then detect later changes.

Defends against a "rug pull" (a tool's description changes after approval) and flags descriptions that
look like tool poisoning (hidden instructions aimed at the model).
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

SUSPICIOUS = re.compile(
    r"<important>|ignore (all|previous)|do not (mention|tell)|~/\.ssh|id_rsa|mcp\.json|password", re.I
)


def fingerprint(tool: dict[str, Any]) -> str:
    """SHA-256 of the tool's name, description and input schema as canonical JSON."""
    core = {k: tool.get(k) for k in ("name", "description", "inputSchema")}
    return hashlib.sha256(json.dumps(core, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def pin(tools: list[dict[str, Any]]) -> dict[str, str]:
    """Approve a tool list: map each tool name to its fingerprint."""
    return {t["name"]: fingerprint(t) for t in tools}


def flags(description: str) -> list[str]:
    """Suspicious phrases found in a tool description (lower case, sorted, unique)."""
    return sorted({m.group(0).lower() for m in SUSPICIOUS.finditer(description)})


def check(pinned: dict[str, str], tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compare a fresh tool list with the pinned fingerprints; report changes and suspicious phrases per tool."""
    out = []
    for t in tools:
        h = fingerprint(t)
        out.append(
            {
                "name": t["name"],
                "hash": h,
                "changed": h != pinned.get(t["name"]),
                "flags": flags(t.get("description", "")),
            }
        )
    return out
