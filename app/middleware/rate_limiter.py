import math
import time
from collections import Counter

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import Response
from starlette.types import ASGIApp

WINDOW_SECONDS = 60


class RateLimiterMiddleware(BaseHTTPMiddleware):
    """Limits the POST requests of each client per minute, because each of them costs money.

    The counts live in memory, so every server process has its own. The client is the address of
    the connection. Behind a reverse proxy, set FORWARDED_ALLOW_IPS to the address of that proxy:
    uvicorn then takes the client from X-Forwarded-For, which nobody else can fake.
    """

    def __init__(self, app: ASGIApp, requests_per_minute: int) -> None:
        super().__init__(app)
        self.requests_per_minute = requests_per_minute
        self.window_start = time.monotonic()
        self.requests: Counter[str] = Counter()

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        if request.method != "POST":
            return await call_next(request)

        now = time.monotonic()
        if now - self.window_start >= WINDOW_SECONDS:
            self.window_start = now
            self.requests.clear()

        client = request.client.host if request.client else "unknown"
        self.requests[client] += 1
        if self.requests[client] > self.requests_per_minute:
            wait = math.ceil(self.window_start + WINDOW_SECONDS - now)
            return JSONResponse(
                {"detail": "Too many requests"},
                status_code=429,
                headers={"Retry-After": str(wait)},
            )
        return await call_next(request)
