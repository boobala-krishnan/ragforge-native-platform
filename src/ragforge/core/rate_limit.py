"""In-process request guards for the single-process MVP.

These are token-bucket and concurrency counters held in process memory. They
bound accidental or abusive request bursts and background-job pileups for one
API process only; they are not a distributed rate limiter and reset on restart.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(slots=True)
class _Bucket:
    tokens: float
    updated: float
    last_seen: float


class TokenBucketRateLimiter:
    """Thread-safe per-key token bucket rate limiter."""

    def __init__(
        self,
        *,
        per_minute: int,
        burst: int,
        max_keys: int = 10_000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.per_minute = per_minute
        self.burst = max(1, burst)
        self.max_keys = max(1, max_keys)
        self._clock = clock
        self._lock = threading.Lock()
        self._buckets: dict[str, _Bucket] = {}

    @property
    def enabled(self) -> bool:
        return self.per_minute > 0

    def _prune(self, now: float) -> None:
        if len(self._buckets) < self.max_keys:
            return
        stale_before = now - max(120.0, self.burst * 60.0 / max(self.per_minute, 1) * 2)
        for key in [k for k, bucket in self._buckets.items() if bucket.last_seen < stale_before]:
            del self._buckets[key]
        while len(self._buckets) >= self.max_keys:
            oldest = next(iter(self._buckets))
            del self._buckets[oldest]

    def allow(self, key: str) -> tuple[bool, float]:
        """Try to consume one token for ``key``.

        Returns ``(allowed, retry_after_seconds)``. When disabled every request
        is allowed.
        """
        if not self.enabled:
            return True, 0.0
        rate_per_second = self.per_minute / 60.0
        now = self._clock()
        with self._lock:
            bucket = self._buckets.get(key)
            if bucket is None:
                self._prune(now)
                bucket = _Bucket(tokens=float(self.burst), updated=now, last_seen=now)
                self._buckets[key] = bucket
            else:
                elapsed = max(0.0, now - bucket.updated)
                bucket.tokens = min(float(self.burst), bucket.tokens + elapsed * rate_per_second)
                bucket.updated = now
                bucket.last_seen = now
            # Track least-recently-used order so max_keys eviction drops
            # clients that have not been seen recently.
            self._buckets.pop(key, None)
            self._buckets[key] = bucket
            if bucket.tokens >= 1.0:
                bucket.tokens -= 1.0
                return True, 0.0
            retry_after = (1.0 - bucket.tokens) / rate_per_second
            return False, max(0.001, retry_after)


class ConcurrencyLimiter:
    """Simple in-process admission counter for concurrent requests."""

    def __init__(self, limit: int) -> None:
        self.limit = max(1, limit)
        self._active = 0
        self._lock = threading.Lock()

    @property
    def active(self) -> int:
        with self._lock:
            return self._active

    def try_acquire(self) -> bool:
        with self._lock:
            if self._active >= self.limit:
                return False
            self._active += 1
            return True

    def release(self) -> None:
        with self._lock:
            if self._active > 0:
                self._active -= 1
