"""ASGI middleware: request IDs, access logs, body limits, and request guards."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import time
import uuid
from collections.abc import Awaitable, Callable

from ragforge.core.config import Settings
from ragforge.core.rate_limit import ConcurrencyLimiter, TokenBucketRateLimiter

logger = logging.getLogger("ragforge.access")

_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
# C0/DEL controls plus Unicode NEL and line/paragraph separators (U+0085,
# U+2028, U+2029) so untrusted paths cannot forge or visually split log lines.
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f\u0085\u2028\u2029]")
_EXEMPT_PATHS = frozenset({"/health", "/ready"})
_PROBE_METHODS = frozenset({"GET", "HEAD"})
_BODY_METHODS = frozenset({"POST", "PUT", "PATCH"})


def loggable_path(path: str) -> str:
    """Collapse control characters so untrusted paths cannot forge log lines."""
    return _CONTROL_CHARS_RE.sub("?", path)[:512]


def _header_map(scope: dict) -> dict[bytes, bytes]:
    return {key.lower(): value for key, value in (scope.get("headers") or [])}


def _body_limit(scope: dict, settings: Settings) -> int:
    headers = _header_map(scope)
    content_type = headers.get(b"content-type", b"").decode("latin-1", errors="ignore").lower()
    # Compare the media type before any parameters. A strict equality check on
    # the type token means malformed types like "multipart/form-datax" get the
    # smaller non-multipart cap instead of the larger upload allowance.
    media_type = content_type.split(";", 1)[0].strip()
    if media_type == "multipart/form-data":
        return settings.max_upload_bytes + settings.multipart_overhead_bytes
    return settings.max_json_body_bytes


class RequestGuardsMiddleware:
    """Enforce pre-parse body limits plus in-process rate/concurrency guards.

    Runs inside ``RequestContextMiddleware`` so responses emitted here still
    receive request IDs, security headers, and access logs.
    """

    def __init__(
        self,
        app: Callable,  # type: ignore[type-arg]
        *,
        settings: Settings,
        rate_limiter: TokenBucketRateLimiter,
        global_rate_limiter: TokenBucketRateLimiter,
        concurrency: ConcurrencyLimiter,
    ) -> None:
        self.app = app
        self.settings = settings
        self.rate_limiter = rate_limiter
        self.global_rate_limiter = global_rate_limiter
        self.concurrency = concurrency

    async def _send_error(
        self,
        scope: dict,
        receive: Callable[[], Awaitable[dict]],
        send: Callable[[dict], Awaitable[None]],
        *,
        status_code: int,
        code: str,
        message: str,
        retry_after: int | None = None,
    ) -> None:
        request_id = (scope.get("state") or {}).get("request_id")
        body = json.dumps(
            {
                "error": {
                    "code": code,
                    "message": message,
                    "details": None,
                    "request_id": request_id,
                }
            }
        ).encode("utf-8")
        headers = [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode("ascii")),
        ]
        if retry_after is not None:
            headers.append((b"retry-after", str(retry_after).encode("ascii")))
        await send({"type": "http.response.start", "status": status_code, "headers": headers})
        await send({"type": "http.response.body", "body": body})

    async def __call__(
        self,
        scope: dict,
        receive: Callable[[], Awaitable[dict]],
        send: Callable[[dict], Awaitable[None]],
    ) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = str(scope.get("path", ""))
        method = str(scope.get("method", "")).upper()
        # Only safe probe methods are exempt. Non-GET/HEAD requests to probe
        # paths (e.g. body-bearing POST /health) remain fully guarded so they
        # cannot bypass rate/concurrency limits or buffer unguarded bodies.
        exempt = path in _EXEMPT_PATHS and method in _PROBE_METHODS
        limit = _body_limit(scope, self.settings)
        headers = _header_map(scope)
        raw_length = headers.get(b"content-length")
        declared_length: int | None = None
        if raw_length is not None:
            try:
                declared_length = int(raw_length.decode("ascii").strip())
            except (UnicodeDecodeError, ValueError):
                declared_length = None
        if declared_length is not None and declared_length > limit:
            await self._send_error(
                scope,
                receive,
                send,
                status_code=413,
                code="payload_too_large",
                message="Request body exceeds the size limit",
            )
            return

        if not exempt:
            # Rate-limit key is the direct peer address. Behind a reverse proxy
            # all traffic shares the proxy address unless the proxy itself
            # applies per-client limits (see README deployment notes).
            client = scope.get("client")
            client_key = str(client[0]) if client else "unknown"
            allowed, retry_after = self.rate_limiter.allow(client_key)
            if allowed:
                allowed, retry_after = self.global_rate_limiter.allow("global")
            if not allowed:
                await self._send_error(
                    scope,
                    receive,
                    send,
                    status_code=429,
                    code="rate_limited",
                    message="Too many requests; retry later",
                    retry_after=max(1, math.ceil(retry_after)),
                )
                return
            if not self.concurrency.try_acquire():
                await self._send_error(
                    scope,
                    receive,
                    send,
                    status_code=503,
                    code="service_unavailable",
                    message="Server is busy; retry later",
                    retry_after=1,
                )
                return

        acquired = not exempt
        slot_released = False

        def release_slot() -> None:
            nonlocal slot_released
            if acquired and not slot_released:
                slot_released = True
                self.concurrency.release()

        async def guarded_send(message: dict) -> None:
            await send(message)
            # Starlette/FastAPI awaits BackgroundTasks after sending the response
            # body. The HTTP exchange is complete once the final body message is
            # sent, so release the request concurrency slot here instead of
            # holding it for the full background job.
            if message.get("type") == "http.response.body" and not message.get("more_body", False):
                release_slot()

        try:
            stream_receive = receive
            if method in _BODY_METHODS:
                # Buffer the bounded body ourselves. Letting Starlette read the
                # stream lazily would parse/spool oversized chunked bodies
                # before any size check, and exceptions raised inside receive()
                # are rewritten to generic 400s by framework body parsers.
                body = bytearray()
                timeout = self.settings.request_body_timeout_seconds
                loop = asyncio.get_running_loop()
                deadline = loop.time() + timeout if timeout > 0 else None
                while True:
                    if deadline is not None:
                        remaining = deadline - loop.time()
                        if remaining <= 0:
                            await self._send_error(
                                scope,
                                receive,
                                send,
                                status_code=408,
                                code="request_timeout",
                                message="Request body was not received in time",
                            )
                            return
                        try:
                            message = await asyncio.wait_for(receive(), timeout=remaining)
                        except TimeoutError:
                            await self._send_error(
                                scope,
                                receive,
                                send,
                                status_code=408,
                                code="request_timeout",
                                message="Request body was not received in time",
                            )
                            return
                    else:
                        message = await receive()
                    message_type = message.get("type")
                    if message_type == "http.disconnect":
                        await self._send_error(
                            scope,
                            receive,
                            send,
                            status_code=400,
                            code="bad_request",
                            message="Client disconnected before request body completed",
                        )
                        return
                    if message_type != "http.request":
                        continue
                    chunk = message.get("body") or b""
                    if len(body) + len(chunk) > limit:
                        await self._send_error(
                            scope,
                            receive,
                            send,
                            status_code=413,
                            code="payload_too_large",
                            message="Request body exceeds the size limit",
                        )
                        return
                    body.extend(chunk)
                    if not message.get("more_body", False):
                        break
                buffered: bytes | None = bytes(body)
                del body
                replayed = False

                async def replay_receive() -> dict:
                    nonlocal replayed, buffered
                    if not replayed and buffered is not None:
                        replayed = True
                        payload = buffered
                        # Hand ownership to the app and drop this closure's
                        # reference so the middleware frame does not retain the
                        # body for the rest of the request/background lifecycle.
                        buffered = None
                        return {
                            "type": "http.request",
                            "body": payload,
                            "more_body": False,
                        }
                    return await receive()

                stream_receive = replay_receive
            await self.app(scope, stream_receive, guarded_send)
        finally:
            release_slot()


class RequestContextMiddleware:
    """Outermost HTTP middleware for request correlation and access logs."""

    def __init__(self, app: Callable) -> None:  # type: ignore[arg-type]
        self.app = app

    async def __call__(
        self,
        scope: dict,
        receive: Callable[[], Awaitable[dict]],
        send: Callable[[dict], Awaitable[None]],
    ) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers") or [])
        incoming = headers.get(b"x-request-id", b"").decode("latin-1", errors="ignore")
        request_id = incoming if _REQUEST_ID_RE.match(incoming) else uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id
        started = time.perf_counter()
        status_code = 500
        response_started = False
        completed_at: float | None = None
        logged = False

        def emit_access_log() -> None:
            nonlocal logged
            if logged:
                return
            logged = True
            end = completed_at if completed_at is not None else time.perf_counter()
            duration_ms = round((end - started) * 1000, 2)
            path = loggable_path(str(scope.get("path", "")))
            code = status_code if response_started else 500
            logger.info(
                "%s %s",
                scope.get("method", ""),
                path,
                extra={
                    "request_id": request_id,
                    "method": scope.get("method", ""),
                    "path": path,
                    "status_code": code,
                    "duration_ms": duration_ms,
                },
            )

        async def send_wrapper(message: dict) -> None:
            nonlocal status_code, response_started, completed_at
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
                response_started = True
                raw_headers = list(message.get("headers") or [])
                existing = {key.lower() for key, _ in raw_headers}
                additions = {
                    b"x-request-id": request_id.encode("ascii"),
                    b"x-content-type-options": b"nosniff",
                    b"x-frame-options": b"DENY",
                    b"referrer-policy": b"no-referrer",
                }
                for key, value in additions.items():
                    if key not in existing:
                        raw_headers.append((key, value))
                message["headers"] = raw_headers
            await send(message)
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                # Starlette awaits BackgroundTasks after the final response body
                # is sent. Capture response completion and emit the access log
                # here so duration_ms covers the HTTP exchange only and the log
                # is not delayed until a long background job finishes.
                completed_at = time.perf_counter()
                emit_access_log()

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            emit_access_log()
