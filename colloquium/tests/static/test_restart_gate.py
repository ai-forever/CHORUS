"""Надёжность перезапуска: запросы ЖДУТ сервер, а деградация — громкая."""

from __future__ import annotations

import asyncio
import json
import os
import time
from types import SimpleNamespace

import httpx
import pytest
from openai import APIConnectionError, APIStatusError, APITimeoutError

from colloquium.configs.config import ServerSpec
from colloquium.utils.model_client import ModelClient
from colloquium.utils.server_gate import (
    DEAD,
    READY,
    RESTARTING,
    ServerDead,
    ServerGate,
    ServerRestartTimeout,
)
from colloquium.utils.server_manager import ServerManager

HOSTS = ["h0", "h1", "h2", "h3"]
# Половина бенча в полёте: max-num-seqs 32 × роли (complexity_classifier+панель+судья+writer).
STORM = 128


def spec(key: str, rank: int = 0, port: int = 8101) -> ServerSpec:
    return ServerSpec(model_path=key, port=port, node_rank=rank)


def gate_for(keys=("m",), *, budget=5.0, poll=0.005) -> ServerGate:
    g = ServerGate({k: f"http://{k}/health" for k in keys},
                   wait_budget_sec=budget, poll_interval_sec=poll)
    for k in keys:
        g.mark_ready(k)
    return g


class Health:
    """Подменённый ``/health`` с учётом числа проверок (нужен для single-flight)."""

    def __init__(self, up: bool = True):
        self.up = up
        self.probes = 0

    def install(self, gate: ServerGate) -> "Health":
        async def _health_ok(key: str) -> bool:
            self.probes += 1
            return self.up
        gate._health_ok = _health_ok  # noqa: SLF001 — точка подмены в тестах
        return self


def run(coro):
    return asyncio.run(coro)


# =============================================================== ServerGate

def test_ready_is_fast_path_without_probe():
    """У здорового сервера гейт не должен стоить ничего: ни ожидания, ни /health."""
    gate = gate_for()
    health = Health().install(gate)
    run(gate.wait_ready("m"))
    assert health.probes == 0


def test_unknown_key_is_transparent():
    """Ключа нет в гейте (например, ModelClient собран из другого набора) → не мешаем вызову."""
    gate = gate_for()
    run(gate.wait_ready("не-наш-ключ"))


def test_note_failure_closes_gate_before_watchdog_notices():
    """Сетевой отказ закрывает гейт САМ."""
    gate = gate_for()
    assert gate.state("m") == READY
    assert gate.note_failure("m", "нет соединения") is True
    assert gate.state("m") == RESTARTING


def test_dead_is_terminal_and_frees_waiters_at_once():
    """``dead`` = ждать нечего (сварм уже останавливается) → ошибка сразу, а не через весь бюджет."""
    gate = gate_for(budget=1000.0)
    Health(up=False).install(gate)
    gate.mark_dead("m", "исчерпан лимит перезапусков")

    started = time.monotonic()
    with pytest.raises(ServerDead):
        run(gate.wait_ready("m"))
    assert time.monotonic() - started < 1.0

    gate.mark_restarting("m", "поздний рестарт")
    assert gate.state("m") == DEAD
    assert gate.note_failure("m", "нет соединения") is False


def test_budget_exhausted_gives_honest_timeout():
    """Не поднялся за бюджет → ЧЕСТНЫЙ отказ вместо тихой деградации."""
    gate = gate_for(budget=0.05)
    Health(up=False).install(gate)
    gate.mark_restarting("m", "перезапуск")
    with pytest.raises(ServerRestartTimeout):
        run(gate.wait_ready("m"))


def test_single_flight_probe_one_health_per_tick():
    """Сто ожидающих не должны молотить по поднимающемуся серверу."""
    gate = gate_for(budget=5.0, poll=0.01)
    health = Health(up=False).install(gate)
    gate.mark_restarting("m", "перезапуск")

    async def scenario():
        waiters = [asyncio.create_task(gate.wait_ready("m")) for _ in range(100)]
        await asyncio.sleep(0.08)
        health.up = True
        await asyncio.gather(*waiters)

    run(scenario())
    assert gate.state("m") == READY
    assert health.probes <= 20, f"single-flight сломан: {health.probes} проверок на 100 ждущих"


# =================================================================== ModelClient

class FakeCompletions:
    def __init__(self, state):
        self._state = state

    async def create(self, **body):
        self._state["sends"] += 1
        await asyncio.sleep(0.001)
        if not self._state["up"]:
            self._state["failed"] += 1
            raise APIConnectionError(request=httpx.Request("POST", "http://m/v1/chat"))
        return SimpleNamespace(ok=True)


def model_client_with(gate, state, *, budget=5.0) -> ModelClient:
    r = ModelClient({"m": "http://m:8101/v1"}, {"m": spec("m")},
               seed=42, request_timeout_sec=60.0,
               gate=gate, restart_wait_budget_sec=budget)
    r._clients["m"] = SimpleNamespace(  # noqa: SLF001 — подмена транспорта
        chat=SimpleNamespace(completions=FakeCompletions(state)),
    )
    return r


def test_inflight_storm_waits_through_restart_and_retries():
    """ШТОРМ: 128 запросов в полёте в момент смерти сервера — все доезжают."""
    state = {"up": False, "sends": 0, "failed": 0}
    gate = gate_for(budget=5.0, poll=0.01)
    health = Health(up=False).install(gate)
    model_client = model_client_with(gate, state)

    async def scenario():
        calls = [asyncio.create_task(model_client.call("m", [{"role": "user", "content": "x"}]))
                 for _ in range(STORM)]
        await asyncio.sleep(0.05)          # сервер лежит: все успели упасть
        state["up"] = True                 # vLLM поднялся…
        health.up = True                   # …и /health это подтверждает
        return await asyncio.gather(*calls)

    results = run(scenario())

    assert len(results) == STORM and all(r.ok for r in results), "часть запросов потеряна"
    assert state["failed"] == STORM, "шторм не воспроизвёлся — падали не все"
    assert state["sends"] == 2 * STORM, "каждый запрос должен уйти ровно один раз повторно"
    assert gate.state("m") == READY
    assert health.probes <= 20, "проверки живости не single-flight"


def test_storm_does_not_dispatch_into_dead_server_after_gate_closed():
    """Пока гейт закрыт, НОВЫЕ запросы в мёртвый сервер не уходят — они ждут."""
    state = {"up": False, "sends": 0, "failed": 0}
    gate = gate_for(budget=5.0, poll=0.01)
    health = Health(up=False).install(gate)
    model_client = model_client_with(gate, state)
    gate.note_failure("m", "нет соединения")   # гейт уже закрыт первым упавшим

    async def scenario():
        calls = [asyncio.create_task(model_client.call("m", [{"role": "user", "content": "x"}]))
                 for _ in range(STORM)]
        await asyncio.sleep(0.05)
        assert state["sends"] == 0, "запросы ушли в лежащий сервер вместо ожидания"
        state["up"] = True
        health.up = True
        return await asyncio.gather(*calls)

    results = run(scenario())
    assert state["failed"] == 0 and state["sends"] == STORM


def test_wait_budget_is_shared_by_all_retries_of_one_call():
    """Бюджет — на ВЫЗОВ, а не на попытку: иначе 2 ретрая растянули бы ожидание втрое."""
    state = {"up": False, "sends": 0, "failed": 0}
    gate = gate_for(budget=0.1, poll=0.01)
    Health(up=False).install(gate)
    model_client = model_client_with(gate, state, budget=0.1)

    started = time.monotonic()
    with pytest.raises(ServerRestartTimeout):
        run(model_client.call("m", [{"role": "user", "content": "x"}]))
    assert time.monotonic() - started < 0.5, "бюджет умножился на число попыток"


def test_read_timeout_is_not_an_infra_failure():
    """Таймаут ОТВЕТА не ретраим и гейт не закрываем."""
    sends = {"n": 0}

    class Timeouting:
        async def create(self, **body):
            sends["n"] += 1
            raise APITimeoutError(request=httpx.Request("POST", "http://m/v1/chat"))

    gate = gate_for()
    model_client = model_client_with(gate, {"up": True, "sends": 0, "failed": 0})
    model_client._clients["m"] = SimpleNamespace(chat=SimpleNamespace(completions=Timeouting()))

    with pytest.raises(APITimeoutError):
        run(model_client.call("m", [{"role": "user", "content": "x"}]))
    assert sends["n"] == 1
    assert gate.state("m") == READY, "таймаут ответа не должен закрывать гейт всем остальным"


def test_client_error_is_not_retried():
    """400 — это наш кривой запрос, а не отсутствующий сервер: ретрай его не исправит."""
    sends = {"n": 0}

    class Rejecting:
        async def create(self, **body):
            sends["n"] += 1
            raise APIStatusError("bad request", response=httpx.Response(
                400, request=httpx.Request("POST", "http://m/v1/chat")), body=None)

    gate = gate_for()
    model_client = model_client_with(gate, {"up": True, "sends": 0, "failed": 0})
    model_client._clients["m"] = SimpleNamespace(chat=SimpleNamespace(completions=Rejecting()))

    with pytest.raises(APIStatusError):
        run(model_client.call("m", [{"role": "user", "content": "x"}]))
    assert sends["n"] == 1
    assert gate.state("m") == READY


def test_without_gate_behaviour_is_unchanged():
    """gate=None → одна отправка, отказ уходит наверх (на этом построены тесты стадий)."""
    state = {"up": False, "sends": 0, "failed": 0}
    model_client = model_client_with(None, state)
    with pytest.raises(APIConnectionError):
        run(model_client.call("m", [{"role": "user", "content": "x"}]))
    assert state["sends"] == 1


# ============================================================ ServerManager

class FakeProc:
    """Минимальный Popen: живой (poll None) либо вышедший с кодом."""

    def __init__(self, code=None, pid=4242):
        self._code = code
        self.returncode = code
        self.pid = pid

    def poll(self):
        return self._code

    def wait(self, timeout=None):
        self._code = self.returncode = -9
        return -9


def manager(specs, *, rank=0, hosts=HOSTS, tmp, budget=60.0, **kw):
    return ServerManager(specs, startup_timeout_sec=1, log_dir=str(tmp), watchdog=False,
                         node_rank=rank, node_hosts=hosts,
                         restart_wait_budget_sec=budget, **kw)


def four(tmp, **kw):
    return manager([spec(f"m{r}", r) for r in range(4)], tmp=tmp, **kw)


def instrument(sm, monkeypatch, *, healthy: bool, ready_after_restart: bool = True,
               probe: str = ""):
    """Подменить всё, что требует настоящего vLLM, и записывать перезапуски.
    ``probe`` — исход /health для вотчдога (ok|slow|down); пусто → по ``healthy``."""
    log = {"spawned": [], "terminated": [], "killed": []}
    probe = probe or ("ok" if healthy else "down")
    monkeypatch.setattr(sm, "_is_healthy", lambda client, s: healthy)
    monkeypatch.setattr(sm, "_probe_health", lambda client, s: probe)
    monkeypatch.setattr(sm, "_wait_one_ready", lambda s: ready_after_restart)
    monkeypatch.setattr(sm, "_spawn", lambda s: log["spawned"].append(s.key))
    monkeypatch.setattr(type(sm), "_terminate_group",
                        staticmethod(lambda k, p, g: log["terminated"].append(k)))
    from colloquium.utils import server_manager as sm_mod
    monkeypatch.setattr(sm_mod.os, "kill", lambda pid, sig: log["killed"].append(sig))
    return log


def test_hung_but_alive_process_is_detected_and_restarted(tmp_path, monkeypatch):
    """Движок мёртв, а процесс жив (рантайм-OOM): ловится по /health."""
    from colloquium.utils import server_manager as sm_mod

    sm = four(tmp_path)
    log = instrument(sm, monkeypatch, healthy=False)
    sm._procs = {"m0": FakeProc()}          # процесс ЖИВ (poll → None)
    sm._local_state["m0"] = READY

    for _ in range(sm_mod._LOCAL_HANG_STRIKES - 1):
        sm.watchdog_tick()
    assert log["spawned"] == [], "перезапустили по первому же промаху /health — так нельзя"

    sm.watchdog_tick()
    assert log["terminated"] == ["m0"], "зависший процесс надо погасить, иначе GPU занята"
    assert log["spawned"] == ["m0"]
    assert sm.gate.state("m0") == READY, "после успешного рестарта гейт обязан открыться"


def test_health_timeout_counts_as_hang_by_default(tmp_path, monkeypatch):
    """watchdog_slow_health_strikes=None → таймаут /health идёт под общий порог."""
    from colloquium.utils import server_manager as sm_mod

    sm = four(tmp_path)
    log = instrument(sm, monkeypatch, healthy=False, probe="slow")
    sm._procs = {"m0": FakeProc()}
    sm._local_state["m0"] = READY

    for _ in range(sm_mod._LOCAL_HANG_STRIKES):
        sm.watchdog_tick()
    assert log["terminated"] == ["m0"]


def test_health_timeout_has_own_threshold(tmp_path, monkeypatch):
    """DeepSeek-V4: API-сервер занят decode'ом, /health ждёт дольше таймаута, но ответы идут.
    Общий порог (8) такой сервер гасить не должен — только свой, отдельный."""
    from colloquium.utils import server_manager as sm_mod

    limit = sm_mod._LOCAL_HANG_STRIKES * 3
    sm = four(tmp_path, slow_health_strikes=limit)
    log = instrument(sm, monkeypatch, healthy=False, probe="slow")
    sm._procs = {"m0": FakeProc()}
    sm._local_state["m0"] = READY

    for _ in range(limit - 1):
        sm.watchdog_tick()
    assert log["terminated"] == [], "живой, но занятый сервер погашен по общему порогу"

    monkeypatch.setattr(sm, "_probe_health", lambda client, s: "ok")
    sm.watchdog_tick()
    monkeypatch.setattr(sm, "_probe_health", lambda client, s: "slow")
    for _ in range(limit - 1):
        sm.watchdog_tick()
    assert log["terminated"] == [], "успешный /health обязан сбрасывать счётчик таймаутов"

    sm.watchdog_tick()
    assert log["terminated"] == ["m0"], "вечное молчание всё-таки лечится рестартом"


def test_health_refusal_keeps_common_threshold_with_slow_limit(tmp_path, monkeypatch):
    """Отказ соединения / 5xx — движок мёртв: общий порог, даже если задан slow-лимит."""
    from colloquium.utils import server_manager as sm_mod

    sm = four(tmp_path, slow_health_strikes=100)
    log = instrument(sm, monkeypatch, healthy=False, probe="down")
    sm._procs = {"m0": FakeProc()}
    sm._local_state["m0"] = READY

    for _ in range(sm_mod._LOCAL_HANG_STRIKES):
        sm.watchdog_tick()
    assert log["terminated"] == ["m0"]


def test_health_strikes_only_count_for_ready_server(tmp_path, monkeypatch):
    """В окно перезапуска /health молчит ШТАТНО — страйки там копить нельзя."""
    from colloquium.utils import server_manager as sm_mod

    sm = four(tmp_path)
    log = instrument(sm, monkeypatch, healthy=False)
    sm._procs = {"m0": FakeProc()}
    sm._local_state["m0"] = RESTARTING

    for _ in range(sm_mod._LOCAL_HANG_STRIKES + 3):
        sm.watchdog_tick()
    assert log["terminated"] == [] and log["spawned"] == []


def test_dead_process_is_restarted_and_gate_reopens(tmp_path, monkeypatch):
    sm = four(tmp_path)
    log = instrument(sm, monkeypatch, healthy=True)
    sm._procs = {"m0": FakeProc(code=0)}    # чистый выход (так ведёт себя OOM)
    sm._local_state["m0"] = READY

    sm.watchdog_tick()
    assert log["spawned"] == ["m0"]
    assert sm.gate.state("m0") == READY


def test_restart_cap_marks_dead_and_kills_the_run(tmp_path, monkeypatch):
    """Флап без надежды = гасим замер. Держать 8×H100 ради правдоподобного мусора незачем."""
    from colloquium.utils import server_manager as sm_mod

    sm = four(tmp_path)
    log = instrument(sm, monkeypatch, healthy=True)
    sm._procs = {"m0": FakeProc(code=1)}
    sm._local_state["m0"] = READY
    sm._attempts["m0"] = sm_mod._MAX_RESTARTS + 1   # лимит исчерпан

    sm.watchdog_tick()
    assert log["spawned"] == [], "после исчерпания лимита перезапускать нельзя"
    assert sm.gate.state("m0") == DEAD, "ожидающие запросы должны освободиться сразу"
    assert log["killed"] == [sm_mod.signal.SIGTERM]


def test_state_file_tells_peers_restarting_then_ready(tmp_path, monkeypatch):
    """State-файл на общей ФС — единственный способ для чужой ноды отличить рестарт от смерти."""
    sm = four(tmp_path)
    instrument(sm, monkeypatch, healthy=True)
    path = sm._state_path("m0")

    sm._set_state("m0", RESTARTING, "запуск (попытка 0)")
    assert json.load(open(path))["state"] == RESTARTING

    sm._set_state("m0", READY)
    data = json.load(open(path))
    assert data["state"] == READY and data["rank"] == 0

    before = json.load(open(path))["ts"]
    time.sleep(0.01)
    sm._heartbeat_local()
    assert json.load(open(path))["ts"] > before, "без heartbeat'а замерший файл не отличить от живого"


def test_peer_restarting_is_waited_not_aborted(tmp_path, monkeypatch):
    """Чужая нода сама сообщила «перезапускаюсь» → ждём, гейт закрыт, сварм не останавливаем."""
    sm = four(tmp_path, hosts=HOSTS)
    log = instrument(sm, monkeypatch, healthy=False)
    os.makedirs(sm._state_dir, exist_ok=True)
    with open(sm._state_path("m1"), "w") as fh:
        json.dump({"state": RESTARTING, "reason": "процесс умер (code 0)",
                   "ts": time.time(), "rank": 1}, fh)

    sm.watchdog_tick()
    assert log["killed"] == [], "штатный рестарт на чужой ноде не повод гасить замер"
    assert sm.gate.state("m1") == RESTARTING, "запросы к нему должны ждать, а не падать"
    assert "m1" not in sm._remote_strikes, "страйки на честном рестарте копить нельзя"


def test_peer_dead_aborts_immediately(tmp_path, monkeypatch):
    """Владелец сказал ``dead`` → ждать нечего: гасим сразу, а не через 10 минут страйков."""
    from colloquium.utils import server_manager as sm_mod

    sm = four(tmp_path)
    log = instrument(sm, monkeypatch, healthy=False)
    os.makedirs(sm._state_dir, exist_ok=True)
    with open(sm._state_path("m1"), "w") as fh:
        json.dump({"state": DEAD, "reason": "исчерпан лимит перезапусков",
                   "ts": time.time(), "rank": 1}, fh)

    sm.watchdog_tick()
    assert log["killed"] == [sm_mod.signal.SIGTERM]
    assert sm.gate.state("m1") == DEAD


def test_stale_peer_state_is_treated_as_lost_node(tmp_path, monkeypatch):
    """Файл замер (нода умерла целиком) → не верим статусу, копим страйки."""
    from colloquium.utils import server_manager as sm_mod

    sm = four(tmp_path)
    log = instrument(sm, monkeypatch, healthy=False)
    os.makedirs(sm._state_dir, exist_ok=True)
    with open(sm._state_path("m1"), "w") as fh:
        json.dump({"state": RESTARTING, "reason": "рестарт",
                   "ts": time.time() - sm_mod._PEER_STATE_STALE_SEC - 10, "rank": 1}, fh)

    sm.watchdog_tick()
    assert log["killed"] == []
    assert sm._remote_strikes["m1"] == 1


def test_endless_peer_restart_eventually_aborts(tmp_path, monkeypatch):
    """Вечный рестарт на чужой ноде не должен тихо блокировать запросы."""
    from colloquium.utils import server_manager as sm_mod

    sm = manager([spec(f"m{r}", r) for r in range(4)], tmp=tmp_path)
    sm._startup_timeout_sec = 0.01
    log = instrument(sm, monkeypatch, healthy=False)
    os.makedirs(sm._state_dir, exist_ok=True)

    def refresh():
        with open(sm._state_path("m1"), "w") as fh:
            json.dump({"state": RESTARTING, "reason": "рестарт", "ts": time.time(), "rank": 1}, fh)

    refresh()
    sm._check_remote()
    assert log["killed"] == []
    time.sleep(0.02)
    refresh()
    sm._check_remote()
    assert log["killed"] == [sm_mod.signal.SIGTERM]


def test_startup_death_marks_dead_for_peers(tmp_path, monkeypatch):
    """Упал на старте → пишем dead, чтобы ранг 0 не ждал его 10 минут впустую."""
    sm = manager([spec("m0", 0)], tmp=tmp_path, hosts=["h0", "h1"], rank=0)
    monkeypatch.setattr(sm, "_is_healthy", lambda client, s: False)
    sm._procs = {"m0": FakeProc(code=1)}

    with pytest.raises(RuntimeError, match="exited during startup"):
        sm._wait_all_ready()
    assert json.load(open(sm._state_path("m0")))["state"] == DEAD
    assert sm.gate.state("m0") == DEAD


# ------------------------------------------------- одно-нодовый режим не тронут

def test_single_node_writes_no_state_files(tmp_path, monkeypatch):
    """Одна нода — читателей state-файлов нет, каталог state/ создавать не за что."""
    sm = ServerManager([spec("m0")], startup_timeout_sec=1, log_dir=str(tmp_path),
                       watchdog=False, restart_wait_budget_sec=60.0)
    sm._set_state("m0", RESTARTING, "запуск")
    sm._set_state("m0", READY)
    assert not os.path.exists(os.path.join(str(tmp_path), "state"))
    assert sm.gate.state("m0") == READY, "гейт нужен и в одно-нодовом режиме: рестарты бывают и там"


def test_gate_disabled_by_zero_budget(tmp_path):
    """budget=0 → гейта нет вовсе (нужно тестам стадий)."""
    sm = ServerManager([spec("m0")], startup_timeout_sec=1, log_dir=str(tmp_path),
                       watchdog=False, restart_wait_budget_sec=0.0)
    assert sm.gate is None
    sm._set_state("m0", READY)   # не должно бросить
