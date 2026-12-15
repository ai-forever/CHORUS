"""ServerGate: "can this server be called right now", and an honest wait if not."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from typing import Dict, Optional

import httpx

logger = logging.getLogger(__name__)

READY = "ready"
RESTARTING = "restarting"
DEAD = "dead"


class ServerUnavailable(Exception):
    """Marker: the call failed BECAUSE OF INFRASTRUCTURE, not model quality."""


class ServerDead(ServerUnavailable, RuntimeError):
    """The server is lost for good: waiting is pointless, the swarm is already stopping."""


class ServerRestartTimeout(ServerUnavailable, TimeoutError):
    """The server did not come up within the wait budget. Subclass of TimeoutError:
    calling code that catches timeouts sees it as a regular call timeout."""


class ServerGate:
    """Server availability states + waiting for a restart before sending a request."""

    def __init__(
        self,
        health_urls: Dict[str, str],
        *,
        wait_budget_sec: float,
        poll_interval_sec: float = 2.0,
        probe_timeout_sec: float = 5.0,
    ):
        self._health_urls = dict(health_urls)
        self._budget = wait_budget_sec
        self._poll = poll_interval_sec
        self._probe_timeout = probe_timeout_sec
        self._lock = threading.Lock()
        self._state: Dict[str, str] = {k: RESTARTING for k in self._health_urls}
        self._reason: Dict[str, str] = {k: "startup" for k in self._health_urls}
        self._since: Dict[str, float] = {k: time.monotonic() for k in self._health_urls}
        self._probe_locks: Dict[str, asyncio.Lock] = {}
        self._probe_locks_guard = threading.Lock()

    # -- synchronous part: state transitions (called by ServerManager from the watchdog) --

    def state(self, key: str) -> str:
        with self._lock:
            return self._state.get(key, READY)

    def mark_ready(self, key: str) -> None:
        with self._lock:
            if self._state.get(key) == READY:
                return
            waited = time.monotonic() - self._since.get(key, time.monotonic())
            self._state[key] = READY
            self._reason[key] = ""
            self._since[key] = time.monotonic()
        logger.info("[gate:%s] READY (waited %.0f s): requests are flowing", key, waited)

    def mark_restarting(self, key: str, reason: str) -> None:
        """Close the gate. A repeated call with the same state does not reset the wait clock
        (otherwise the budget would never run out: the watchdog refreshes the status every 15 seconds)."""
        with self._lock:
            if self._state.get(key) == DEAD:
                return  # dead is terminal, never roll back from it
            if self._state.get(key) == RESTARTING:
                self._reason[key] = reason
                return
            self._state[key] = RESTARTING
            self._reason[key] = reason
            self._since[key] = time.monotonic()
        logger.error("[gate:%s] CLOSED (%s): requests to it wait instead of failing", key, reason)

    def mark_dead(self, key: str, reason: str) -> None:
        with self._lock:
            if self._state.get(key) == DEAD:
                return
            self._state[key] = DEAD
            self._reason[key] = reason
            self._since[key] = time.monotonic()
        logger.error("[gate:%s] DEAD (%s): waiting requests are released with an error", key, reason)

    # -- asynchronous part: waiting before sending (called by ModelClient) --------------

    def note_failure(self, key: str, reason: str) -> bool:
        """Report a network failure of a call. True: an infrastructure failure, a retry makes sense."""
        if key not in self._health_urls:
            return False
        if self.state(key) == DEAD:
            return False
        self.mark_restarting(key, reason)
        return True

    async def wait_ready(self, key: str, *, deadline: Optional[float] = None) -> None:
        """Wait until the server is ready. ``ready`` → returns immediately (fast path)."""
        if key not in self._health_urls or self.state(key) == READY:
            return
        if deadline is None:
            deadline = time.monotonic() + self._budget
        announced = False
        while True:
            st = self.state(key)
            if st == READY:
                return
            if st == DEAD:
                raise ServerDead(f"server '{key}' is lost for good ({self._reason_of(key)})")
            if not announced:
                logger.warning("[gate:%s] request waits for the server to recover (%s), budget %.0f s",
                               key, self._reason_of(key), max(0.0, deadline - time.monotonic()))
                announced = True
            if time.monotonic() >= deadline:
                raise ServerRestartTimeout(
                    f"server '{key}' did not come up within the wait budget "
                    f"({self._reason_of(key)}): returning an honest failure instead of silent degradation",
                )
            await self._probe_or_sleep(key)

    async def _probe_or_sleep(self, key: str) -> None:
        """One wait tick. The lock holder checks ``/health``, the rest just sleep,
        so the server gets one check per tick however many requests are waiting."""
        lock = self._probe_lock(key)
        if lock.locked():
            await asyncio.sleep(self._poll)
            return
        async with lock:
            if self.state(key) != RESTARTING:
                return
            if await self._health_ok(key):
                self.mark_ready(key)
                return
            await asyncio.sleep(self._poll)

    async def _health_ok(self, key: str) -> bool:
        try:
            async with httpx.AsyncClient(timeout=self._probe_timeout) as client:
                resp = await client.get(self._health_urls[key])
                return resp.status_code == 200
        except (httpx.HTTPError, OSError):
            return False

    def _probe_lock(self, key: str) -> asyncio.Lock:
        with self._probe_locks_guard:
            lock = self._probe_locks.get(key)
            if lock is None:
                lock = asyncio.Lock()
                self._probe_locks[key] = lock
            return lock

    def _reason_of(self, key: str) -> str:
        with self._lock:
            return self._reason.get(key) or "reason unknown"

    def snapshot(self) -> Dict[str, str]:
        """``key -> state``, for logs and tests."""
        with self._lock:
            return dict(self._state)
