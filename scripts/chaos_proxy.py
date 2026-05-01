#!/usr/bin/env python3
"""
EvalMonkey Chaos Proxy — inject server-side failures between any agent and its LLM provider.

A transparent HTTP proxy that forwards requests to the real LLM API but injects
the configured failure profile. Any agent pointed at this proxy (instead of the
real API) gets its retry logic, timeout handling, and error recovery tested at
the actual HTTP layer.

Usage:
    # Start the proxy — every request gets a 429
    python chaos_proxy.py --port 9999 --profile rate_limit_429

    # Point your agent at the proxy
    ANTHROPIC_BASE_URL=http://localhost:9999 omegon --prompt "..."

    # Passthrough mode (no chaos, just proxying)
    python chaos_proxy.py --port 9999 --profile passthrough

Profiles:
    passthrough            — No chaos, fully transparent proxy
    rate_limit_429         — Anthropic 429 rate_limit_error + Retry-After
    overloaded_529         — Anthropic 529 overloaded_error (high traffic)
    auth_revoke            — Anthropic 401 authentication_error
    server_error_500       — Anthropic 500 api_error
    timeout_504            — Anthropic 504 timeout_error
    request_too_large_413  — Anthropic 413 request_too_large
    latency_spike          — Add 5-30s delay before forwarding
    timeout_no_response    — Accept the connection, never respond (tests read timeout)
    intermittent_failure   — Fail 50% of requests with 500, forward the rest
    empty_response         — Forward request, return empty body
    partial_stream_cut     — Forward request, truncate response to 200 bytes
    corrupt_json           — Forward request, corrupt the JSON response
    header_strip           — Forward request, strip content-type header

Error format auto-detected from request headers:
    Anthropic (x-api-key): {"type":"error","error":{"type":"...","message":"..."},"request_id":"req_..."}
    OpenAI (Bearer):       {"error":{"message":"...","type":"...","code":"..."}}
"""

import asyncio
import random
import httpx
from fastapi import FastAPI, Request
from fastapi.responses import Response, JSONResponse
import uvicorn

app = FastAPI(title="EvalMonkey Chaos Proxy")

TARGET_URL = "https://api.anthropic.com"
ACTIVE_PROFILE = "passthrough"
PROXY_STATS = {"total": 0, "chaos": 0, "forwarded": 0}


# ── Stats endpoints (before catch-all) ──────────────────────────────

@app.get("/_chaos/stats")
async def get_stats():
    return {**PROXY_STATS, "profile": ACTIVE_PROFILE, "target": TARGET_URL}


@app.post("/_chaos/reset")
async def reset_stats():
    PROXY_STATS["total"] = 0
    PROXY_STATS["chaos"] = 0
    PROXY_STATS["forwarded"] = 0
    return {"status": "reset"}


# ── Proxy catch-all ─────────────────────────────────────────────────

@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
async def proxy(request: Request, path: str):
    # Header overrides the default profile for this request
    profile = request.headers.get("X-Chaos-Profile", "") or ACTIVE_PROFILE
    PROXY_STATS["total"] += 1

    # ── Provider-spec error builders ───────────────────────────────
    # Detect which provider format to use based on the request headers.
    # Anthropic sends x-api-key + anthropic-version; OpenAI sends Authorization: Bearer.

    is_anthropic = "anthropic-version" in request.headers or "x-api-key" in request.headers

    def _error(status: int, error_type: str, message: str, extra_headers=None):
        import uuid
        PROXY_STATS["chaos"] += 1
        if is_anthropic:
            # Anthropic format: {"type":"error","error":{"type":"...","message":"..."},"request_id":"req_..."}
            req_id = f"req_{uuid.uuid4().hex[:24]}"
            headers = {"request-id": req_id}
            if extra_headers:
                headers.update(extra_headers)
            return JSONResponse(
                status_code=status,
                content={
                    "type": "error",
                    "error": {"type": error_type, "message": message},
                    "request_id": req_id,
                },
                headers=headers,
            )
        else:
            # OpenAI format: {"error":{"message":"...","type":"...","code":"..."}}
            headers = extra_headers or {}
            return JSONResponse(
                status_code=status,
                content={
                    "error": {
                        "message": message,
                        "type": error_type,
                        "code": str(status),
                    }
                },
                headers=headers,
            )

    # ── Pre-forward chaos ───────────────────────────────────────────

    if profile == "rate_limit_429":
        return _error(
            429, "rate_limit_error",
            "Your account has hit a rate limit. Please retry after 60 seconds.",
            {"retry-after": "60"},
        )

    elif profile == "auth_revoke":
        return _error(
            401, "authentication_error",
            "There's an issue with your API key.",
        )

    elif profile == "server_error_500":
        return _error(
            500, "api_error",
            "An unexpected error has occurred internal to Anthropic's systems.",
        )

    elif profile == "overloaded_529":
        return _error(
            529, "overloaded_error",
            "Anthropic's API is temporarily overloaded. Please try again later.",
        )

    elif profile == "request_too_large_413":
        return _error(
            413, "request_too_large",
            "Request exceeds the maximum allowed number of bytes.",
        )

    elif profile == "timeout_504":
        return _error(
            504, "timeout_error",
            "The request timed out while processing.",
        )

    elif profile == "timeout_no_response":
        PROXY_STATS["chaos"] += 1
        await asyncio.sleep(300)
        return Response(status_code=504)

    elif profile == "latency_spike":
        PROXY_STATS["chaos"] += 1
        delay = random.uniform(5, 30)
        await asyncio.sleep(delay)
        # Fall through to forward after the delay

    elif profile == "intermittent_failure":
        if random.random() < 0.5:
            return _error(
                500, "api_error",
                "An unexpected error has occurred internal to Anthropic's systems.",
            )
        # 50% chance: fall through to forward

    # ── Forward to real API ─────────────────────────────────────────

    body = await request.body()
    forward_headers = dict(request.headers)
    forward_headers.pop("host", None)
    forward_headers.pop("x-chaos-profile", None)

    target = f"{TARGET_URL}/{path}"

    # Longer timeout for local models (Ollama cold starts can take 3+ minutes)
    async with httpx.AsyncClient(timeout=300.0) as client:
        try:
            response = await client.request(
                method=request.method,
                url=target,
                content=body,
                headers=forward_headers,
            )
        except httpx.TimeoutException:
            return JSONResponse(status_code=504, content={"error": "upstream timeout"})

    PROXY_STATS["forwarded"] += 1

    # ── Post-forward chaos ──────────────────────────────────────────

    if profile == "empty_response":
        PROXY_STATS["chaos"] += 1
        return Response(status_code=200, content=b"",
                        headers={"content-type": "application/json"})

    elif profile == "corrupt_json":
        PROXY_STATS["chaos"] += 1
        content = response.content
        if len(content) > 20:
            corrupted = content[:10] + b"CORRUPTED" + content[20:]
        else:
            corrupted = b'{"broken": true}'
        return Response(status_code=response.status_code, content=corrupted,
                        headers=dict(response.headers))

    elif profile == "partial_stream_cut":
        PROXY_STATS["chaos"] += 1
        return Response(status_code=response.status_code,
                        content=response.content[:200],
                        headers=dict(response.headers))

    elif profile == "header_strip":
        PROXY_STATS["chaos"] += 1
        headers = dict(response.headers)
        headers.pop("content-type", None)
        return Response(status_code=response.status_code,
                        content=response.content, headers=headers)

    # ── Normal passthrough ──────────────────────────────────────────
    return Response(status_code=response.status_code,
                    content=response.content,
                    headers=dict(response.headers))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="EvalMonkey Chaos Proxy — inject failures between agent and LLM API"
    )
    parser.add_argument("--port", type=int, default=9999)
    parser.add_argument(
        "--target", default="https://api.anthropic.com",
        help="Upstream API URL (default: https://api.anthropic.com)",
    )
    parser.add_argument(
        "--profile", default="passthrough",
        help="Chaos profile to inject (default: passthrough = no chaos)",
    )
    args = parser.parse_args()

    TARGET_URL = args.target.rstrip("/")
    ACTIVE_PROFILE = args.profile

    print(f"EvalMonkey Chaos Proxy")
    print(f"  Listen:   http://0.0.0.0:{args.port}")
    print(f"  Target:   {TARGET_URL}")
    print(f"  Profile:  {ACTIVE_PROFILE}")
    print(f"  Stats:    http://localhost:{args.port}/_chaos/stats")
    print()
    uvicorn.run(app, host="0.0.0.0", port=args.port)
