"""A hand-written MCP client (no SDK) so every JSON-RPC byte on the wire is visible.

Protocol 2026-07-28 is stateless: each request carries the protocol version, client capabilities and
client info in ``params._meta`` instead of an ``initialize`` handshake.
"""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
from typing import Any

PROTOCOL = "2026-07-28"
META = {
    "io.modelcontextprotocol/protocolVersion": PROTOCOL,
    "io.modelcontextprotocol/clientCapabilities": {},
    "io.modelcontextprotocol/clientInfo": {"name": "lab-client", "version": "0.1"},
}
SERVER_CMD = [sys.executable, "-m", "rag_mcp_lab.mcpkit.crm_server"]


class StdioClient:
    """Minimal stdio transport: one JSON message per line on the child process's stdin and stdout."""

    def __init__(self) -> None:
        """Start the CRM server as a child process and remember when it started."""
        self.t0 = time.perf_counter()
        self.p = subprocess.Popen(
            [*SERVER_CMD, "stdio"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        self.id = 0

    def send(
        self, method: str, params: dict[str, Any] | None = None, meta: bool = True, notify: bool = False
    ) -> tuple[str, str]:
        """Send a request (or a notification) and return (line sent, line received)."""
        assert self.p.stdin and self.p.stdout
        msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if not notify:
            self.id += 1
            msg["id"] = self.id
        p = dict(params or {})
        if meta:
            p["_meta"] = META
        if p:
            msg["params"] = p
        line = json.dumps(msg, separators=(",", ":"))
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()
        return line, ("" if notify else self.p.stdout.readline().strip())

    def close(self) -> None:
        """Close stdin so the server exits, then wait for the process."""
        assert self.p.stdin
        self.p.stdin.close()
        self.p.wait(5)


def free_port() -> int:
    """Ask the operating system for a free TCP port on localhost."""
    with socket.socket() as so:
        so.bind(("127.0.0.1", 0))
        return so.getsockname()[1]


def start_http_server(port: int) -> subprocess.Popen:
    """Start the CRM server with the Streamable HTTP transport on ``127.0.0.1:port``."""
    return subprocess.Popen([*SERVER_CMD, "http", str(port)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def http_headers(method: str | None = None, name: str | None = None) -> dict[str, str]:
    """HTTP headers for one request; with ``method`` set, add the MCP routing headers."""
    h = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
    if method:
        h |= {"MCP-Protocol-Version": PROTOCOL, "Mcp-Method": method}
        if name:
            h["Mcp-Name"] = name
    return h
