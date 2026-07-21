from __future__ import annotations

import threading
import time
from collections import defaultdict

import redis

from .settings import Settings


class RateLimitExceeded(RuntimeError):
    pass


class RateLimiter:
    """Fixed-window rate limiter with Redis in production and a dev fallback."""

    def __init__(self, settings: Settings):
        self._redis = redis.Redis.from_url(settings.redis_url, decode_responses=True) if settings.redis_url else None
        self._local: dict[str, tuple[int, int]] = defaultdict(lambda: (0, 0))
        self._lock = threading.Lock()

    def check(self, key: str, *, limit: int, window_seconds: int) -> None:
        window = int(time.time()) // window_seconds
        namespaced = f"abiotic:limit:{key}:{window}"
        if self._redis is not None:
            pipeline = self._redis.pipeline(transaction=True)
            pipeline.incr(namespaced)
            pipeline.expire(namespaced, window_seconds + 2, nx=True)
            count, _ = pipeline.execute()
        else:
            with self._lock:
                stored_window, stored_count = self._local[namespaced]
                count = stored_count + 1 if stored_window == window else 1
                self._local[namespaced] = (window, count)
        if int(count) > limit:
            raise RateLimitExceeded("Too many requests; try again shortly")

    def ready(self) -> bool:
        return bool(self._redis.ping()) if self._redis is not None else True
