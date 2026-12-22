"""A small MCP server with fake CRM tools (mcp 2.x ``MCPServer``).

Run it on its own with ``python -m rag_mcp_lab.mcpkit.crm_server stdio`` or ``... http <port>``.
All data is made up.
"""

from __future__ import annotations

import sys
from typing import Any

from mcp.server.mcpserver import MCPServer

CUSTOMER = {"id": "C-118", "name": "An Tran", "email": "an@acme.com", "plan": "FIBER-300"}
PRICES = {"FIBER-300": 30, "FIBER-1000": 55}

# The same customer with everything a careless tool might return (Part 8: full vs minimal result).
FULL_RECORD: dict[str, Any] = {
    "id": "C-118",
    "name": "An Tran",
    "email": "an@acme.com",
    "tenant": "acme",
    "plan": "FIBER-300",
    "phone": "+84 90 123 4567",
    "address": "12 Ly Thuong Kiet, Ha Noi",
    "dob": "1990-04-02",
    "card_last4": "4242",
    "notes": "Called 3 times about Wi-Fi drops; prefers SMS; VIP since 2021.",
    "history": [
        {"date": f"2026-0{m}-0{d}", "event": "ticket", "status": "closed"} for m in range(1, 8) for d in (1, 5)
    ],
}


def ticket_id(summary: str) -> str:
    """Stable fake ticket id derived from the summary text."""
    return f"T-{sum(map(ord, summary)) % 10000:04d}"


def minimal(record: dict[str, Any]) -> dict[str, Any]:
    """Only the fields a support agent needs: id, name and plan (no personal data)."""
    return {k: record[k] for k in ("id", "name", "plan")} if record else {}


def build_server() -> MCPServer:
    """Part 7 server: ``find_customer``, ``create_ticket`` and ``plan_price``."""
    srv = MCPServer("crm")
    crm = {CUSTOMER["email"]: CUSTOMER}

    @srv.tool()
    def find_customer(email: str) -> dict:
        """Find a customer by email. Returns only id, name and plan."""
        return minimal(crm.get(email, {}))

    @srv.tool()
    def create_ticket(customer_id: str, summary: str, priority: str = "normal") -> str:
        """Open a support ticket for a customer. priority: low, normal or high."""
        return ticket_id(summary)

    @srv.tool()
    def plan_price(plan: str) -> dict:
        """Monthly price of an internet plan, in US dollars."""
        return {"plan": plan, "usd": PRICES.get(plan)}

    return srv


def build_full_vs_minimal_server() -> MCPServer:
    """Part 8 server: the same lookup as a full-record tool and a minimal tool, plus ``create_ticket``."""
    srv = MCPServer("crm")
    crm = {FULL_RECORD["email"]: FULL_RECORD}

    @srv.tool()
    def find_customer_full(email: str) -> dict:
        """Find a customer by email (returns the whole record)."""
        return crm.get(email, {})

    @srv.tool()
    def find_customer(email: str) -> dict:
        """Find a customer by email. Returns only id, name and plan."""
        return minimal(crm.get(email, {}))

    @srv.tool()
    def create_ticket(customer_id: str, summary: str, priority: str = "normal") -> str:
        """Open a support ticket for a customer. priority: low, normal or high."""
        return ticket_id(summary)

    return srv


def main(argv: list[str] | None = None) -> None:
    """Serve over stdio (default) or Streamable HTTP on 127.0.0.1 (``http <port>``)."""
    argv = sys.argv[1:] if argv is None else argv
    srv = build_server()
    if argv and argv[0] == "http":
        srv.run("streamable-http", host="127.0.0.1", port=int(argv[1]))
    else:
        srv.run("stdio")


if __name__ == "__main__":
    main()
