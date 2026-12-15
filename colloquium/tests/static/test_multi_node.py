"""ServerManager в мульти-нодовом режиме: кого спавним, куда звоним, чем биндимся."""

from __future__ import annotations

import httpx
import pytest

from colloquium.configs.config import ServerSpec
from colloquium.utils.server_manager import ServerManager, _build_vllm_command

HOSTS = ["h0", "h1", "h2", "h3"]


def spec(key: str, rank: int, port: int = 8101) -> ServerSpec:
    return ServerSpec(model_path=key, port=port, node_rank=rank)


@pytest.fixture
def four_specs():
    """4 модели по одной на ноду — форма больших конфигов."""
    return [spec(f"m{r}", r) for r in range(4)]


def manager(specs, *, rank=0, hosts=HOSTS, tmp="/tmp/colloquium_test_logs", **kw):
    """ServerManager без вотчдога: тесты проверяют сборку, а не фоновые потоки."""
    return ServerManager(specs, startup_timeout_sec=1, log_dir=tmp, watchdog=False,
                         node_rank=rank, node_hosts=hosts, **kw)


# ------------------------------------------------- эндпоинты и адресация

def test_endpoints_known_before_start(four_specs):
    """Эндпоинты ВСЕХ спеков известны сразу после конструктора, а не после start_all."""
    sm = manager(four_specs, rank=2)
    assert sorted(sm.endpoints) == ["m0", "m1", "m2", "m3"]


def test_remote_dialed_by_host_local_by_localhost(four_specs):
    sm = manager(four_specs, rank=2)
    eps = sm.endpoints
    assert eps["m2"] == "http://localhost:8101/v1", "свой ранг → localhost"
    assert eps["m1"] == "http://h1:8101/v1", "чужой ранг → хост из карты"
    assert eps["m3"] == "http://h3:8101/v1"


def test_spec_host_ignored_in_multi_node():
    """spec.host в мульти-ноде игнорируется НАМЕРЕННО."""
    s = ServerSpec(model_path="m1", port=8101, node_rank=1, host="somewhere-else")
    sm = manager([spec("m0", 0), s], rank=0, hosts=["h0", "h1"])
    assert sm.endpoints["m1"] == "http://h1:8101/v1"


def test_same_port_on_different_nodes_is_fine():
    """Ноды разные → один порт у всех не конфликтует."""
    specs = [spec(f"m{r}", r, port=8101) for r in range(4)]
    sm = manager(specs, rank=0)
    assert {v.split(":")[1] for v in sm.endpoints.values()} == {"//h1", "//h2", "//h3", "//localhost"}


# ------------------------------------------------- гейт спавна

def test_is_local_only_own_rank(four_specs):
    sm = manager(four_specs, rank=2)
    assert [s.key for s in four_specs if sm._is_local(s)] == ["m2"]


def test_spawn_gate_starts_only_local(four_specs, monkeypatch):
    """start_all не должен пытаться поднять чужие модели — их поднимает их же нода."""
    sm = manager(four_specs, rank=1)
    spawned = []
    monkeypatch.setattr(sm, "_spawn", lambda s: spawned.append(s.key))
    monkeypatch.setattr(sm, "_wait_ready_keys", lambda keys, deadline: None)
    monkeypatch.setattr(sm, "_start_watchdog", lambda: None)
    sm.start_all()
    assert spawned == ["m1"]


# ------------------------------------------------- bind vs dial

def test_bind_host_is_all_interfaces_in_multi_node(four_specs):
    """Слушать надо 0.0.0.0, иначе чужая нода не дозвонится (с localhost — connection refused)."""
    argv = _build_vllm_command(four_specs[0], bind_host="0.0.0.0")
    assert argv[argv.index("--host") + 1] == "0.0.0.0"


def test_bind_host_defaults_to_spec_host():
    """bind_host=None → одно-нодовое поведение (argv не меняется)."""
    s = ServerSpec(model_path="m", port=8101)
    argv = _build_vllm_command(s)
    assert argv[argv.index("--host") + 1] == "localhost"


# ------------------------------------------------- ожидание готовности

def test_wait_scope_rank0_waits_for_everyone(four_specs, monkeypatch):
    """Ранг 0 ждёт ВСЕ серверы: без рабочего ModelClient'а он не может принимать запросы."""
    sm = manager(four_specs, rank=0)
    checked = []
    monkeypatch.setattr(sm, "_is_healthy", lambda client, s: (checked.append(s.key), True)[1])
    sm._wait_all_ready()
    assert sorted(checked) == ["m0", "m1", "m2", "m3"]


def test_wait_scope_worker_waits_only_itself(four_specs, monkeypatch):
    """Воркер ждёт только свой: пиры ему не нужны, взаимное ожидание лишь отсрочит вотчдог."""
    sm = manager(four_specs, rank=3)
    checked = []
    monkeypatch.setattr(sm, "_is_healthy", lambda client, s: (checked.append(s.key), True)[1])
    sm._wait_all_ready()
    assert checked == ["m3"]


def test_wait_does_not_crash_on_missing_local_process(four_specs, monkeypatch):
    """Для удалённых спеков локального процесса нет — проверка не должна падать с KeyError."""
    sm = manager(four_specs, rank=0)
    assert sm._procs == {}
    monkeypatch.setattr(sm, "_is_healthy", lambda client, s: True)
    sm._wait_all_ready()   # не должно бросить


def test_timeout_message_names_node_and_logs(four_specs, monkeypatch):
    """Текст таймаута обязан различать локальный сбой и недоступную ноду."""
    sm = manager(four_specs, rank=0)
    monkeypatch.setattr(sm, "_is_healthy", lambda client, s: False)
    with pytest.raises(TimeoutError) as e:
        sm._wait_all_ready()
    msg = str(e.value)
    assert "локальный" in msg and "нода h1" in msg and "логи" in msg


# ------------------------------------------------- ошибки конфигурации

def test_rank_without_host_map_raises(four_specs):
    """Конфиг просит 4 ноды, а запуск одно-нодовый → падаем сразу, а не health-таймаутом."""
    with pytest.raises(ValueError, match="карта нод не задана"):
        ServerManager(four_specs, startup_timeout_sec=1, watchdog=False)


def test_rank_beyond_host_map_raises(four_specs):
    with pytest.raises(ValueError, match="вне карты нод"):
        manager(four_specs, rank=0, hosts=["h0", "h1"])


def test_single_host_map_is_not_multi_node():
    """Одна нода в карте — это НЕ мульти-нода: спеки с рангом>0 недопустимы."""
    with pytest.raises(ValueError, match="карта нод не задана"):
        manager([spec("m0", 0), spec("m1", 1)], rank=0, hosts=["h0"])


# ------------------------------------------------- наблюдение за чужими нодами

def _fake_health(monkeypatch, sm, healthy: bool):
    monkeypatch.setattr(sm, "_is_healthy", lambda client, s: healthy)


def test_remote_death_aborts_after_strikes(four_specs, monkeypatch):
    """Потерянная нода = остановка сварма."""
    from colloquium.utils import server_manager as sm_mod

    sm = manager(four_specs, rank=0)
    _fake_health(monkeypatch, sm, healthy=False)
    killed = []
    monkeypatch.setattr(sm_mod.os, "kill", lambda pid, sig: killed.append(sig))

    for _ in range(sm_mod._REMOTE_DEATH_STRIKES - 1):
        sm._check_remote()
    assert killed == [], "до порога не убиваем — чужая нода могла штатно перезапускать модель"

    sm._check_remote()
    assert killed == [sm_mod.signal.SIGTERM]


def test_remote_recovery_resets_strikes(four_specs, monkeypatch):
    """Штатный рестарт на чужой ноде (минуты, порт тот же) не должен копить счётчик."""
    sm = manager(four_specs, rank=0)
    _fake_health(monkeypatch, sm, healthy=False)
    sm._check_remote()
    assert sm._remote_strikes["m1"] == 1
    _fake_health(monkeypatch, sm, healthy=True)
    sm._check_remote()
    assert "m1" not in sm._remote_strikes


def test_abort_can_be_disabled(four_specs, monkeypatch):
    from colloquium.utils import server_manager as sm_mod

    sm = manager(four_specs, rank=0, abort_on_remote_death=False)
    _fake_health(monkeypatch, sm, healthy=False)
    killed = []
    monkeypatch.setattr(sm_mod.os, "kill", lambda pid, sig: killed.append(sig))
    for _ in range(sm_mod._REMOTE_DEATH_STRIKES + 2):
        sm._check_remote()
    assert killed == []


def test_worker_does_not_watch_peers(four_specs, monkeypatch):
    """Наблюдает только ранг 0: воркеры к пирам не ходят вообще."""
    sm = manager(four_specs, rank=2)
    calls = []
    monkeypatch.setattr(sm, "_check_remote", lambda: calls.append(1))
    # эмулируем один тик вотчдога так же, как в _watchdog_loop
    if sm._multi_node and sm._my_rank == 0:
        sm._check_remote()
    assert calls == []


def test_health_url_uses_dial_host(four_specs, monkeypatch):
    """/health чужой ноды опрашивается по её хосту, а не по localhost."""
    sm = manager(four_specs, rank=0)
    urls = []

    class FakeClient:
        def get(self, url):
            urls.append(url)
            raise httpx.ConnectError("nope")

    sm._is_healthy(FakeClient(), four_specs[1])
    assert urls == ["http://h1:8101/health"]
