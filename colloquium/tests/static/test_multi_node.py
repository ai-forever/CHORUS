"""多节点模式下的 ServerManager：启动什么、连接哪里、监听什么地址。"""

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
    """4 个模型，每个节点一个：大型配置的形态。"""
    return [spec(f"m{r}", r) for r in range(4)]


def manager(specs, *, rank=0, hosts=HOSTS, tmp="/tmp/colloquium_test_logs", **kw):
    """不带 watchdog 的 ServerManager：测试检查的是配置，而不是后台线程。"""
    return ServerManager(specs, startup_timeout_sec=1, log_dir=tmp, watchdog=False,
                         node_rank=rank, node_hosts=hosts, **kw)


# ------------------------------------------------- 端点与寻址

def test_endpoints_known_before_start(four_specs):
    """所有 spec 的端点在构造函数之后就已知，而不是在 start_all 之后。"""
    sm = manager(four_specs, rank=2)
    assert sorted(sm.endpoints) == ["m0", "m1", "m2", "m3"]


def test_remote_dialed_by_host_local_by_localhost(four_specs):
    sm = manager(four_specs, rank=2)
    eps = sm.endpoints
    assert eps["m2"] == "http://localhost:8101/v1", "own rank → localhost"
    assert eps["m1"] == "http://h1:8101/v1", "another rank → host from the map"
    assert eps["m3"] == "http://h3:8101/v1"


def test_spec_host_ignored_in_multi_node():
    """多节点模式下 spec.host 被【有意】忽略。"""
    s = ServerSpec(model_path="m1", port=8101, node_rank=1, host="somewhere-else")
    sm = manager([spec("m0", 0), s], rank=0, hosts=["h0", "h1"])
    assert sm.endpoints["m1"] == "http://h1:8101/v1"


def test_same_port_on_different_nodes_is_fine():
    """不同节点 → 所有节点使用同一端口也不冲突。"""
    specs = [spec(f"m{r}", r, port=8101) for r in range(4)]
    sm = manager(specs, rank=0)
    assert {v.split(":")[1] for v in sm.endpoints.values()} == {"//h1", "//h2", "//h3", "//localhost"}


# ------------------------------------------------- 启动 gate

def test_is_local_only_own_rank(four_specs):
    sm = manager(four_specs, rank=2)
    assert [s.key for s in four_specs if sm._is_local(s)] == ["m2"]


def test_spawn_gate_starts_only_local(four_specs, monkeypatch):
    """start_all 不能尝试启动其他节点的模型：由它们自己的节点启动。"""
    sm = manager(four_specs, rank=1)
    spawned = []
    monkeypatch.setattr(sm, "_spawn", lambda s: spawned.append(s.key))
    monkeypatch.setattr(sm, "_wait_ready_keys", lambda keys, deadline: None)
    monkeypatch.setattr(sm, "_start_watchdog", lambda: None)
    sm.start_all()
    assert spawned == ["m1"]


# ------------------------------------------------- bind vs dial

def test_bind_host_is_all_interfaces_in_multi_node(four_specs):
    """监听 0.0.0.0，否则其他节点无法连接（监听 localhost 时会 connection refused）。"""
    argv = _build_vllm_command(four_specs[0], bind_host="0.0.0.0")
    assert argv[argv.index("--host") + 1] == "0.0.0.0"


def test_bind_host_defaults_to_spec_host():
    """bind_host=None → 单节点行为（argv 不变）。"""
    s = ServerSpec(model_path="m", port=8101)
    argv = _build_vllm_command(s)
    assert argv[argv.index("--host") + 1] == "localhost"


# ------------------------------------------------- 等待就绪

def test_wait_scope_rank0_waits_for_everyone(four_specs, monkeypatch):
    """rank 0 等待【所有】服务器：没有可用的 ModelClient 就无法接收请求。"""
    sm = manager(four_specs, rank=0)
    checked = []
    monkeypatch.setattr(sm, "_is_healthy", lambda client, s: (checked.append(s.key), True)[1])
    sm._wait_all_ready()
    assert sorted(checked) == ["m0", "m1", "m2", "m3"]


def test_wait_scope_worker_waits_only_itself(four_specs, monkeypatch):
    """工作节点只等待自己的服务器：它不需要其他节点，相互等待只会推迟 watchdog。"""
    sm = manager(four_specs, rank=3)
    checked = []
    monkeypatch.setattr(sm, "_is_healthy", lambda client, s: (checked.append(s.key), True)[1])
    sm._wait_all_ready()
    assert checked == ["m3"]


def test_wait_does_not_crash_on_missing_local_process(four_specs, monkeypatch):
    """远程 spec 没有本地进程：检查不能因 KeyError 而失败。"""
    sm = manager(four_specs, rank=0)
    assert sm._procs == {}
    monkeypatch.setattr(sm, "_is_healthy", lambda client, s: True)
    sm._wait_all_ready()   # 不得抛出异常


def test_timeout_message_names_node_and_logs(four_specs, monkeypatch):
    """超时文本必须能区分本地故障和节点不可达。"""
    sm = manager(four_specs, rank=0)
    monkeypatch.setattr(sm, "_is_healthy", lambda client, s: False)
    with pytest.raises(TimeoutError) as e:
        sm._wait_all_ready()
    msg = str(e.value)
    assert "local" in msg and "node h1" in msg and "logs" in msg


# ------------------------------------------------- 配置错误

def test_rank_without_host_map_raises(four_specs):
    """配置要求 4 个节点，但以单节点启动 → 立即失败，而不是等到 health 超时。"""
    with pytest.raises(ValueError, match="no node map is set"):
        ServerManager(four_specs, startup_timeout_sec=1, watchdog=False)


def test_rank_beyond_host_map_raises(four_specs):
    with pytest.raises(ValueError, match="outside the node map"):
        manager(four_specs, rank=0, hosts=["h0", "h1"])


def test_single_host_map_is_not_multi_node():
    """映射中只有一个节点【不是】多节点：不允许 rank>0 的 spec。"""
    with pytest.raises(ValueError, match="no node map is set"):
        manager([spec("m0", 0), spec("m1", 1)], rank=0, hosts=["h0"])


# ------------------------------------------------- 监视其他节点

def _fake_health(monkeypatch, sm, healthy: bool):
    monkeypatch.setattr(sm, "_is_healthy", lambda client, s: healthy)


def test_remote_death_aborts_after_strikes(four_specs, monkeypatch):
    """节点丢失 = swarm 停止。"""
    from colloquium.utils import server_manager as sm_mod

    sm = manager(four_specs, rank=0)
    _fake_health(monkeypatch, sm, healthy=False)
    killed = []
    monkeypatch.setattr(sm_mod.os, "kill", lambda pid, sig: killed.append(sig))

    for _ in range(sm_mod._REMOTE_DEATH_STRIKES - 1):
        sm._check_remote()
    assert killed == [], "no kill before the threshold: another node may be restarting a model normally"

    sm._check_remote()
    assert killed == [sm_mod.signal.SIGTERM]


def test_remote_recovery_resets_strikes(four_specs, monkeypatch):
    """其他节点上的正常重启（几分钟，端口不变）不应累积计数。"""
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
    """只有 rank 0 负责监视：工作节点完全不联系其他节点。"""
    sm = manager(four_specs, rank=2)
    calls = []
    monkeypatch.setattr(sm, "_check_remote", lambda: calls.append(1))
    # 用与 _watchdog_loop 相同的方式模拟一次 watchdog tick
    if sm._multi_node and sm._my_rank == 0:
        sm._check_remote()
    assert calls == []


def test_health_url_uses_dial_host(four_specs, monkeypatch):
    """另一个节点的 /health 在其主机上轮询，而不是在 localhost 上。"""
    sm = manager(four_specs, rank=0)
    urls = []

    class FakeClient:
        def get(self, url):
            urls.append(url)
            raise httpx.ConnectError("nope")

    sm._is_healthy(FakeClient(), four_specs[1])
    assert urls == ["http://h1:8101/health"]
