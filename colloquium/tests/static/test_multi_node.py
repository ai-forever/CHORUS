"""ServerManager in multi-node mode: what we spawn, where we dial, what we bind to."""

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
    """4 models, one per node: the shape of the large configs."""
    return [spec(f"m{r}", r) for r in range(4)]


def manager(specs, *, rank=0, hosts=HOSTS, tmp="/tmp/colloquium_test_logs", **kw):
    """ServerManager without a watchdog: the tests check the setup, not background threads."""
    return ServerManager(specs, startup_timeout_sec=1, log_dir=tmp, watchdog=False,
                         node_rank=rank, node_hosts=hosts, **kw)


# ------------------------------------------------- endpoints and addressing

def test_endpoints_known_before_start(four_specs):
    """Endpoints of ALL specs are known right after the constructor, not after start_all."""
    sm = manager(four_specs, rank=2)
    assert sorted(sm.endpoints) == ["m0", "m1", "m2", "m3"]


def test_remote_dialed_by_host_local_by_localhost(four_specs):
    sm = manager(four_specs, rank=2)
    eps = sm.endpoints
    assert eps["m2"] == "http://localhost:8101/v1", "own rank → localhost"
    assert eps["m1"] == "http://h1:8101/v1", "another rank → host from the map"
    assert eps["m3"] == "http://h3:8101/v1"


def test_spec_host_ignored_in_multi_node():
    """spec.host is ignored in multi-node mode ON PURPOSE."""
    s = ServerSpec(model_path="m1", port=8101, node_rank=1, host="somewhere-else")
    sm = manager([spec("m0", 0), s], rank=0, hosts=["h0", "h1"])
    assert sm.endpoints["m1"] == "http://h1:8101/v1"


def test_same_port_on_different_nodes_is_fine():
    """Different nodes → one port for all of them does not conflict."""
    specs = [spec(f"m{r}", r, port=8101) for r in range(4)]
    sm = manager(specs, rank=0)
    assert {v.split(":")[1] for v in sm.endpoints.values()} == {"//h1", "//h2", "//h3", "//localhost"}


# ------------------------------------------------- spawn gate

def test_is_local_only_own_rank(four_specs):
    sm = manager(four_specs, rank=2)
    assert [s.key for s in four_specs if sm._is_local(s)] == ["m2"]


def test_spawn_gate_starts_only_local(four_specs, monkeypatch):
    """start_all must not try to start other nodes' models: their own node starts them."""
    sm = manager(four_specs, rank=1)
    spawned = []
    monkeypatch.setattr(sm, "_spawn", lambda s: spawned.append(s.key))
    monkeypatch.setattr(sm, "_wait_ready_keys", lambda keys, deadline: None)
    monkeypatch.setattr(sm, "_start_watchdog", lambda: None)
    sm.start_all()
    assert spawned == ["m1"]


# ------------------------------------------------- bind vs dial

def test_bind_host_is_all_interfaces_in_multi_node(four_specs):
    """Listen on 0.0.0.0, otherwise another node cannot connect (on localhost: connection refused)."""
    argv = _build_vllm_command(four_specs[0], bind_host="0.0.0.0")
    assert argv[argv.index("--host") + 1] == "0.0.0.0"


def test_bind_host_defaults_to_spec_host():
    """bind_host=None → single-node behavior (argv unchanged)."""
    s = ServerSpec(model_path="m", port=8101)
    argv = _build_vllm_command(s)
    assert argv[argv.index("--host") + 1] == "localhost"


# ------------------------------------------------- waiting for readiness

def test_wait_scope_rank0_waits_for_everyone(four_specs, monkeypatch):
    """Rank 0 waits for ALL servers: without a working ModelClient it cannot accept requests."""
    sm = manager(four_specs, rank=0)
    checked = []
    monkeypatch.setattr(sm, "_is_healthy", lambda client, s: (checked.append(s.key), True)[1])
    sm._wait_all_ready()
    assert sorted(checked) == ["m0", "m1", "m2", "m3"]


def test_wait_scope_worker_waits_only_itself(four_specs, monkeypatch):
    """A worker waits only for its own: it does not need peers, mutual waiting would only delay the watchdog."""
    sm = manager(four_specs, rank=3)
    checked = []
    monkeypatch.setattr(sm, "_is_healthy", lambda client, s: (checked.append(s.key), True)[1])
    sm._wait_all_ready()
    assert checked == ["m3"]


def test_wait_does_not_crash_on_missing_local_process(four_specs, monkeypatch):
    """Remote specs have no local process: the check must not fail with KeyError."""
    sm = manager(four_specs, rank=0)
    assert sm._procs == {}
    monkeypatch.setattr(sm, "_is_healthy", lambda client, s: True)
    sm._wait_all_ready()   # must not raise


def test_timeout_message_names_node_and_logs(four_specs, monkeypatch):
    """The timeout text must tell a local failure from an unreachable node."""
    sm = manager(four_specs, rank=0)
    monkeypatch.setattr(sm, "_is_healthy", lambda client, s: False)
    with pytest.raises(TimeoutError) as e:
        sm._wait_all_ready()
    msg = str(e.value)
    assert "local" in msg and "node h1" in msg and "logs" in msg


# ------------------------------------------------- configuration errors

def test_rank_without_host_map_raises(four_specs):
    """The config asks for 4 nodes but the launch is single-node → fail at once, not with a health timeout."""
    with pytest.raises(ValueError, match="no node map is set"):
        ServerManager(four_specs, startup_timeout_sec=1, watchdog=False)


def test_rank_beyond_host_map_raises(four_specs):
    with pytest.raises(ValueError, match="outside the node map"):
        manager(four_specs, rank=0, hosts=["h0", "h1"])


def test_single_host_map_is_not_multi_node():
    """One node in the map is NOT multi-node: specs with rank>0 are not allowed."""
    with pytest.raises(ValueError, match="no node map is set"):
        manager([spec("m0", 0), spec("m1", 1)], rank=0, hosts=["h0"])


# ------------------------------------------------- watching other nodes

def _fake_health(monkeypatch, sm, healthy: bool):
    monkeypatch.setattr(sm, "_is_healthy", lambda client, s: healthy)


def test_remote_death_aborts_after_strikes(four_specs, monkeypatch):
    """A lost node = the swarm stops."""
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
    """A normal restart on another node (minutes, same port) must not accumulate the counter."""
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
    """Only rank 0 watches: workers do not contact peers at all."""
    sm = manager(four_specs, rank=2)
    calls = []
    monkeypatch.setattr(sm, "_check_remote", lambda: calls.append(1))
    # emulate one watchdog tick the same way as in _watchdog_loop
    if sm._multi_node and sm._my_rank == 0:
        sm._check_remote()
    assert calls == []


def test_health_url_uses_dial_host(four_specs, monkeypatch):
    """/health of another node is polled at its host, not at localhost."""
    sm = manager(four_specs, rank=0)
    urls = []

    class FakeClient:
        def get(self, url):
            urls.append(url)
            raise httpx.ConnectError("nope")

    sm._is_healthy(FakeClient(), four_specs[1])
    assert urls == ["http://h1:8101/health"]
