"""ServerGate: «можно ли сейчас звонить в этот сервер» — и честное ожидание, если нельзя."""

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
    """Маркер: вызов не состоялся ПО ВИНЕ ИНФРАСТРУКТУРЫ, а не качества модели."""


class ServerDead(ServerUnavailable, RuntimeError):
    """Сервер потерян окончательно — ждать бессмысленно, сварм уже останавливается."""


class ServerRestartTimeout(ServerUnavailable, TimeoutError):
    """Сервер не поднялся в отведённый бюджет ожидания. Наследник TimeoutError:
    вызывающий код, ловящий таймауты, увидит его как обычный таймаут вызова."""


class ServerGate:
    """Состояния доступности серверов + ожидание перезапуска перед отправкой запроса."""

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
        self._reason: Dict[str, str] = {k: "старт" for k in self._health_urls}
        self._since: Dict[str, float] = {k: time.monotonic() for k in self._health_urls}
        self._probe_locks: Dict[str, asyncio.Lock] = {}
        self._probe_locks_guard = threading.Lock()

    # -- синхронная часть: переходы состояний (зовёт ServerManager из вотчдога) ----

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
        logger.info("[gate:%s] READY (ожидание длилось %.0f с) — запросы пошли", key, waited)

    def mark_restarting(self, key: str, reason: str) -> None:
        """Закрыть гейт. Повторный вызов с тем же состоянием не сбрасывает отсчёт ожидания
        (иначе бюджет никогда бы не истёк: вотчдог обновляет статус каждые 15 секунд)."""
        with self._lock:
            if self._state.get(key) == DEAD:
                return  # dead — терминальное состояние, назад не откатываем
            if self._state.get(key) == RESTARTING:
                self._reason[key] = reason
                return
            self._state[key] = RESTARTING
            self._reason[key] = reason
            self._since[key] = time.monotonic()
        logger.error("[gate:%s] ЗАКРЫТ (%s) — запросы к нему ждут, а не падают", key, reason)

    def mark_dead(self, key: str, reason: str) -> None:
        with self._lock:
            if self._state.get(key) == DEAD:
                return
            self._state[key] = DEAD
            self._reason[key] = reason
            self._since[key] = time.monotonic()
        logger.error("[gate:%s] DEAD (%s) — ожидающие запросы освобождаются с ошибкой", key, reason)

    # -- асинхронная часть: ожидание перед отправкой (зовёт ModelClient) ----------------

    def note_failure(self, key: str, reason: str) -> bool:
        """Сообщить о сетевом отказе вызова. True — отказ инфраструктурный, ретрай осмыслен."""
        if key not in self._health_urls:
            return False
        if self.state(key) == DEAD:
            return False
        self.mark_restarting(key, reason)
        return True

    async def wait_ready(self, key: str, *, deadline: Optional[float] = None) -> None:
        """Дождаться готовности сервера. ``ready`` → возврат мгновенно (быстрый путь)."""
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
                raise ServerDead(f"сервер '{key}' потерян окончательно ({self._reason_of(key)})")
            if not announced:
                logger.warning("[gate:%s] запрос ждёт восстановления сервера (%s), бюджет %.0f с",
                               key, self._reason_of(key), max(0.0, deadline - time.monotonic()))
                announced = True
            if time.monotonic() >= deadline:
                raise ServerRestartTimeout(
                    f"сервер '{key}' не поднялся за отведённое ожидание "
                    f"({self._reason_of(key)}) — отдаём честный отказ вместо тихой деградации",
                )
            await self._probe_or_sleep(key)

    async def _probe_or_sleep(self, key: str) -> None:
        """Один такт ожидания. Держатель лока проверяет ``/health``, остальные просто спят —
        так на сервер идёт одна проверка в такт, сколько бы запросов ни ждало."""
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
            return self._reason.get(key) or "причина неизвестна"

    def snapshot(self) -> Dict[str, str]:
        """``key -> state`` — для логов и тестов."""
        with self._lock:
            return dict(self._state)
