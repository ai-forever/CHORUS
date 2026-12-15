"""ServerGate：“现在能否调用这台服务器”；不能时如实等待。"""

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
    """标记：调用失败是因为基础设施，而不是模型质量。"""


class ServerDead(ServerUnavailable, RuntimeError):
    """服务器已永久丢失：等待没有意义，swarm 已在停止。"""


class ServerRestartTimeout(ServerUnavailable, TimeoutError):
    """服务器没有在等待预算内恢复。TimeoutError 的子类：
    捕获超时的调用方代码会把它当作普通的调用超时。"""


class ServerGate:
    """服务器可用状态 + 发送请求前等待重启。"""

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

    # -- 同步部分：状态转换（由 ServerManager 在 watchdog 中调用）--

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
        """关闭 gate。以相同状态重复调用不会重置等待计时
        （否则预算永远不会耗尽：watchdog 每 15 秒刷新一次状态）。"""
        with self._lock:
            if self._state.get(key) == DEAD:
                return  # dead 是终态，永远不会从它回退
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

    # -- 异步部分：发送前的等待（由 ModelClient 调用）--------------

    def note_failure(self, key: str, reason: str) -> bool:
        """报告一次调用的网络故障。True：基础设施故障，重试有意义。"""
        if key not in self._health_urls:
            return False
        if self.state(key) == DEAD:
            return False
        self.mark_restarting(key, reason)
        return True

    async def wait_ready(self, key: str, *, deadline: Optional[float] = None) -> None:
        """等待服务器就绪。``ready`` → 立即返回（快速路径）。"""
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
        """一次等待 tick。持有锁的一方检查 ``/health``，其余的只休眠，
        因此无论有多少请求在等待，服务器每个 tick 只被检查一次。"""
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
        """``key -> state``，用于日志和测试。"""
        with self._lock:
            return dict(self._state)
