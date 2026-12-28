"""Small retry helper with exponential backoff for provider calls."""

from __future__ import annotations

import random
import time
from collections.abc import Callable


class RetryableCallError(Exception):
    """Raised internally when a call may succeed on retry."""

    def __init__(self, message: str, *, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


def call_with_retries[T](
    func: Callable[[], T],
    *,
    max_retries: int,
    base_delay: float = 0.25,
    max_delay: float = 4.0,
    sleep: Callable[[float], None] = time.sleep,
    rng: Callable[[], float] = random.random,
) -> T:
    """Run ``func``, retrying RetryableCallError with bounded exponential backoff.

    ``max_retries`` is the number of retries after the initial attempt.
    """
    attempts = max_retries + 1
    for attempt in range(attempts):
        try:
            return func()
        except RetryableCallError as exc:
            if attempt >= attempts - 1:
                raise
            if exc.retry_after is not None:
                delay = min(max_delay, max(0.0, exc.retry_after))
            else:
                delay = min(max_delay, base_delay * (2**attempt))
                delay += rng() * 0.05
            sleep(delay)
    raise AssertionError("unreachable")  # pragma: no cover
