"""In-memory rate limiting for the public demo: per-IP per-minute, per-IP per-day and a global daily cap.

Single-process only (which is what the demo deployment is). State is lost on restart, which is acceptable
for abuse protection of a free demo.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable


class RateLimiter:
    def __init__(
        self,
        per_ip_per_minute: int = 10,
        per_ip_per_day: int = 100,
        global_per_day: int = 2000,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.per_ip_per_minute = per_ip_per_minute
        self.per_ip_per_day = per_ip_per_day
        self.global_per_day = global_per_day
        self._clock = clock
        self._lock = threading.Lock()
        self._minute: dict[str, deque[float]] = defaultdict(deque)
        self._day_counts: dict[str, int] = defaultdict(int)
        self._global_count = 0
        self._day = self._today()

    def _today(self) -> int:
        return int(self._clock() // 86400)

    def check(self, ip: str) -> tuple[bool, str | None, int]:
        """Returns (allowed, reason, retry_after_seconds) and counts the request when allowed."""
        now = self._clock()
        with self._lock:
            if self._today() != self._day:  # new UTC day: reset the daily counters
                self._day = self._today()
                self._day_counts.clear()
                self._global_count = 0
            seconds_left_today = int(86400 - (now % 86400)) + 1
            if self._global_count >= self.global_per_day:
                return False, "global daily cap reached", seconds_left_today
            if self._day_counts[ip] >= self.per_ip_per_day:
                return False, "daily limit per IP reached", seconds_left_today
            window = self._minute[ip]
            while window and now - window[0] >= 60:
                window.popleft()
            if len(window) >= self.per_ip_per_minute:
                return False, "too many requests per minute", int(60 - (now - window[0])) + 1
            window.append(now)
            self._day_counts[ip] += 1
            self._global_count += 1
            return True, None, 0
