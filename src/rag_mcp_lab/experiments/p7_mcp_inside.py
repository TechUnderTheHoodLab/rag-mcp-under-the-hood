"""Part 7 · MCP inside out: capture real JSON-RPC messages and time stdio vs Streamable HTTP.

The server is :mod:`rag_mcp_lab.mcpkit.crm_server`; the client is hand-written (no SDK) so every byte is
visible. Runs in about 20 seconds, CPU only, no downloads.
"""

from __future__ import annotations

import json
import statistics as st
import time
from importlib.metadata import version
from typing import Any

import httpx

from rag_mcp_lab.mcpkit.wire import META, PROTOCOL, StdioClient, free_port, http_headers, start_http_server
from rag_mcp_lab.text import ntok

N = 300  # timed calls per transport
CALL = {"name": "find_customer", "arguments": {"email": "an@acme.com"}}


def summary(ms: list[float]) -> dict[str, float]:
    """Median, p95 and p99 of a list of milliseconds."""
    q = sorted(ms)
    return {
        "n": len(q),
        "p50": round(st.median(q), 3),
        "p95": round(q[int(0.95 * len(q)) - 1], 3),
        "p99": round(q[int(0.99 * len(q)) - 1], 3),
    }


def stdio_part(out: dict[str, Any]) -> None:
    """Capture real messages over stdio, try the error cases, time ``tools/call``, then try the legacy handshake."""
    s = StdioClient()
    req, res = s.send("server/discover")
    out["discover"] = {"req": req, "res": res, "cold_start_ms": round((time.perf_counter() - s.t0) * 1000, 1)}
    req, res = s.send("tools/list")
    tools = json.loads(res)["result"]["tools"]
    out["tools_list"] = {
        "req": req,
        "res": res,
        "bytes": len(res),
        "tokens": ntok(json.dumps(tools)),
        "per_tool": [[t["name"], ntok(json.dumps(t))] for t in tools],
        "one_tool": tools[0],
    }
    req, res = s.send("tools/call", CALL)
    out["tools_call"] = {
        "req": req,
        "res": res,
        "req_bytes": len(req),
        "res_bytes": len(res),
        "meta_bytes": len(json.dumps({"_meta": META}, separators=(",", ":"))),
    }
    req, res = s.send("tools/call", CALL, meta=False)
    out["no_meta"] = {"req": req, "res": res}
    req, res = s.send("tools/call", {"name": "delete_customer", "arguments": {"email": "an@acme.com"}})
    out["unknown_tool"] = {"req": req, "res": res}
    req, res = s.send("tools/call", {"name": "plan_price", "arguments": {}})
    out["bad_args"] = {"req": req, "res": res}
    for _ in range(20):  # warm-up
        s.send("tools/call", CALL)
    ms = []
    for _ in range(N):
        t = time.perf_counter()
        s.send("tools/call", CALL)
        ms.append((time.perf_counter() - t) * 1000)
    s.close()
    out["stdio_ms"] = summary(ms)
    # Older protocol (2025-11-25): initialize handshake on a fresh process
    s = StdioClient()
    init = {"protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "lab-client", "version": "0.1"}}
    req, res = s.send("initialize", init, meta=False)
    nreq, _ = s.send("notifications/initialized", meta=False, notify=True)
    _, lres = s.send("tools/list", meta=False)
    out["legacy"] = {"init_req": req, "init_res": res, "initialized": nreq, "list_ok": "tools" in lres}
    s.close()


def http_part(out: dict[str, Any]) -> None:
    """Run the Streamable HTTP server, capture one exchange and time ``tools/call``."""
    port = free_port()
    p = start_http_server(port)
    url = f"http://127.0.0.1:{port}/mcp"
    try:
        with httpx.Client(timeout=10) as c:
            for _ in range(100):  # wait for the server to come up
                try:
                    c.get(url)
                    break
                except httpx.HTTPError:
                    time.sleep(0.1)

            def call(method: str, params: dict[str, Any], name: str | None = None, hdr: bool = True):
                """POST one JSON-RPC request; return (headers sent, status, headers received, body)."""
                body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": dict(params, _meta=META)}
                h = http_headers(method, name) if hdr else http_headers()
                r = c.post(url, json=body, headers=h)
                return h, r.status_code, dict(r.headers), r.text

            h, code, rh, body = call("tools/call", CALL, "find_customer")
            keep = ("content-type", "content-length")
            out["http_call"] = {
                "req_headers": h,
                "status": code,
                "res_headers": {k: v for k, v in rh.items() if k.lower() in keep},
                "body": body,
            }
            h, code, _, body = call("tools/call", CALL, hdr=False)
            out["http_no_headers"] = {"h": h, "status": code, "body": body}
            for _ in range(20):
                call("tools/call", CALL, "find_customer")
            ms = []
            for _ in range(N):
                t = time.perf_counter()
                call("tools/call", CALL, "find_customer")
                ms.append((time.perf_counter() - t) * 1000)
            out["http_ms"] = summary(ms)
    finally:
        p.terminate()
        p.wait(5)


def run() -> dict[str, Any]:
    """Run both transports, print a summary and return the captured messages and timings."""
    out: dict[str, Any] = {"protocol": PROTOCOL, "sdk": version("mcp")}
    stdio_part(out)
    http_part(out)
    print(
        "\n".join(
            [
                f"mcp SDK {out['sdk']} · protocol {PROTOCOL}",
                f"cold start (spawn + server/discover): {out['discover']['cold_start_ms']} ms",
                f"tools/list: {out['tools_list']['bytes']} bytes, {out['tools_list']['tokens']} tokens,"
                f" per tool {out['tools_list']['per_tool']}",
                f"tools/call request {out['tools_call']['req_bytes']} B"
                f" (of which _meta {out['tools_call']['meta_bytes']} B),"
                f" response {out['tools_call']['res_bytes']} B",
                f"stdio tools/call: {out['stdio_ms']}",
                f"http  tools/call: {out['http_ms']}",
                f"no _meta → {out['no_meta']['res'][:200]}",
                f"unknown tool → {out['unknown_tool']['res'][:200]}",
                f"bad args → {out['bad_args']['res'][:300]}",
                f"http without MCP headers → {out['http_no_headers']['status']} {out['http_no_headers']['body'][:200]}",
                f"legacy initialize → {out['legacy']['init_res'][:300]} · tools/list ok {out['legacy']['list_ok']}",
            ]
        )
    )
    return out
