"""重启可靠性：请求会【等待】服务器，降级要明确报出。"""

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
# 半个基准的并发请求：max-num-seqs 32 × 角色数（complexity_classifier+panel+judge+writer）。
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
    """替换后的 ``/health``，会统计探测次数（single-flight 需要）。"""

    def __init__(self, up: bool = True):
        self.up = up
        self.probes = 0

    def install(self, gate: ServerGate) -> "Health":
        async def _health_ok(key: str) -> bool:
            self.probes += 1
            return self.up
        gate._health_ok = _health_ok  # noqa: SLF001 — 供测试替换的位置
        return self


def run(coro):
    return asyncio.run(coro)


# =============================================================== ServerGate

def test_ready_is_fast_path_without_probe():
    """对健康的服务器，gate 必须零开销：不等待，不调用 /health。"""
    gate = gate_for()
    health = Health().install(gate)
    run(gate.wait_ready("m"))
    assert health.probes == 0


def test_unknown_key_is_transparent():
    """键不在 gate 中（例如 ModelClient 由另一组服务器构建）→ 不阻塞调用。"""
    gate = gate_for()
    run(gate.wait_ready("not-our-key"))


def test_note_failure_closes_gate_before_watchdog_notices():
    """网络故障会【自动】关闭 gate。"""
    gate = gate_for()
    assert gate.state("m") == READY
    assert gate.note_failure("m", "no connection") is True
    assert gate.state("m") == RESTARTING


def test_dead_is_terminal_and_frees_waiters_at_once():
    """``dead`` = 没什么可等的（swarm 已在停止）→ 立即报错，而不是耗尽整个预算之后。"""
    gate = gate_for(budget=1000.0)
    Health(up=False).install(gate)
    gate.mark_dead("m", "restart limit exhausted")

    started = time.monotonic()
    with pytest.raises(ServerDead):
        run(gate.wait_ready("m"))
    assert time.monotonic() - started < 1.0

    gate.mark_restarting("m", "late restart")
    assert gate.state("m") == DEAD
    assert gate.note_failure("m", "no connection") is False


def test_budget_exhausted_gives_honest_timeout():
    """在预算内没有恢复 → 明确失败，而不是悄无声息地降级。"""
    gate = gate_for(budget=0.05)
    Health(up=False).install(gate)
    gate.mark_restarting("m", "restart")
    with pytest.raises(ServerRestartTimeout):
        run(gate.wait_ready("m"))


def test_single_flight_probe_one_health_per_tick():
    """一百个等待者不能狂轰一台正在恢复的服务器。"""
    gate = gate_for(budget=5.0, poll=0.01)
    health = Health(up=False).install(gate)
    gate.mark_restarting("m", "restart")

    async def scenario():
        waiters = [asyncio.create_task(gate.wait_ready("m")) for _ in range(100)]
        await asyncio.sleep(0.08)
        health.up = True
        await asyncio.gather(*waiters)

    run(scenario())
    assert gate.state("m") == READY
    assert health.probes <= 20, f"single-flight is broken: {health.probes} probes for 100 waiters"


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
    r._clients["m"] = SimpleNamespace(  # noqa: SLF001 — 替换传输层
        chat=SimpleNamespace(completions=FakeCompletions(state)),
    )
    return r


def test_inflight_storm_waits_through_restart_and_retries():
    """风暴：服务器死亡时有 128 个请求在途：全部都能完成。"""
    state = {"up": False, "sends": 0, "failed": 0}
    gate = gate_for(budget=5.0, poll=0.01)
    health = Health(up=False).install(gate)
    model_client = model_client_with(gate, state)

    async def scenario():
        calls = [asyncio.create_task(model_client.call("m", [{"role": "user", "content": "x"}]))
                 for _ in range(STORM)]
        await asyncio.sleep(0.05)          # 服务器已宕：所有请求都已失败一次
        state["up"] = True                 # vLLM 恢复了……
        health.up = True                   # ……并且 /health 确认了这一点
        return await asyncio.gather(*calls)

    results = run(scenario())

    assert len(results) == STORM and all(r.ok for r in results), "some requests were lost"
    assert state["failed"] == STORM, "the storm did not reproduce: not all of them failed"
    assert state["sends"] == 2 * STORM, "every request must be resent exactly once"
    assert gate.state("m") == READY
    assert health.probes <= 20, "liveness probes are not single-flight"


def test_storm_does_not_dispatch_into_dead_server_after_gate_closed():
    """gate 关闭期间，新请求不会发往已死亡的服务器：它们会等待。"""
    state = {"up": False, "sends": 0, "failed": 0}
    gate = gate_for(budget=5.0, poll=0.01)
    health = Health(up=False).install(gate)
    model_client = model_client_with(gate, state)
    gate.note_failure("m", "no connection")   # gate 已被第一次失败关闭

    async def scenario():
        calls = [asyncio.create_task(model_client.call("m", [{"role": "user", "content": "x"}]))
                 for _ in range(STORM)]
        await asyncio.sleep(0.05)
        assert state["sends"] == 0, "requests went to the dead server instead of waiting"
        state["up"] = True
        health.up = True
        return await asyncio.gather(*calls)

    results = run(scenario())
    assert state["failed"] == 0 and state["sends"] == STORM


def test_wait_budget_is_shared_by_all_retries_of_one_call():
    """预算按【调用】计算，而不是按尝试：否则 2 次重试会让等待时间变成三倍。"""
    state = {"up": False, "sends": 0, "failed": 0}
    gate = gate_for(budget=0.1, poll=0.01)
    Health(up=False).install(gate)
    model_client = model_client_with(gate, state, budget=0.1)

    started = time.monotonic()
    with pytest.raises(ServerRestartTimeout):
        run(model_client.call("m", [{"role": "user", "content": "x"}]))
    assert time.monotonic() - started < 0.5, "the budget was multiplied by the number of attempts"


def test_read_timeout_is_not_an_infra_failure():
    """【响应】超时不重试，也不关闭 gate。"""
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
    assert gate.state("m") == READY, "a response timeout must not close the gate for everyone else"


def test_client_error_is_not_retried():
    """400 是我们发出的请求格式有误，而不是服务器不在：重试也修不好。"""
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
    """gate=None → 只发送一次，失败向上抛出（阶段测试依赖这一点）。"""
    state = {"up": False, "sends": 0, "failed": 0}
    model_client = model_client_with(None, state)
    with pytest.raises(APIConnectionError):
        run(model_client.call("m", [{"role": "user", "content": "x"}]))
    assert state["sends"] == 1


# ============================================================ ServerManager

class FakeProc:
    """最小化的 Popen：存活（poll 返回 None）或以某个退出码退出。"""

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
    """替换所有需要真实 vLLM 的部分，并记录重启。
    ``probe`` 是 watchdog 看到的 /health 结果（ok|slow|down）；为空 → 按 ``healthy``。"""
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
    """引擎已死但进程仍存活（运行时 OOM）：由 /health 发现。"""
    from colloquium.utils import server_manager as sm_mod

    sm = four(tmp_path)
    log = instrument(sm, monkeypatch, healthy=False)
    sm._procs = {"m0": FakeProc()}          # 进程【存活】（poll → None）
    sm._local_state["m0"] = READY

    for _ in range(sm_mod._LOCAL_HANG_STRIKES - 1):
        sm.watchdog_tick()
    assert log["spawned"] == [], "restarted on the very first /health miss: that is not allowed"

    sm.watchdog_tick()
    assert log["terminated"] == ["m0"], "a hung process must be killed, otherwise the GPU stays busy"
    assert log["spawned"] == ["m0"]
    assert sm.gate.state("m0") == READY, "after a successful restart the gate must open"


def test_health_timeout_counts_as_hang_by_default(tmp_path, monkeypatch):
    """watchdog_slow_health_strikes=None → /health 超时计入公共阈值。"""
    from colloquium.utils import server_manager as sm_mod

    sm = four(tmp_path)
    log = instrument(sm, monkeypatch, healthy=False, probe="slow")
    sm._procs = {"m0": FakeProc()}
    sm._local_state["m0"] = READY

    for _ in range(sm_mod._LOCAL_HANG_STRIKES):
        sm.watchdog_tick()
    assert log["terminated"] == ["m0"]


def test_health_timeout_has_own_threshold(tmp_path, monkeypatch):
    """DeepSeek-V4：API 服务器忙于解码，/health 等待超过超时，但回答仍在不断产出。
    公共阈值（8）不能杀掉这样的服务器：只看它自己单独的阈值。"""
    from colloquium.utils import server_manager as sm_mod

    limit = sm_mod._LOCAL_HANG_STRIKES * 3
    sm = four(tmp_path, slow_health_strikes=limit)
    log = instrument(sm, monkeypatch, healthy=False, probe="slow")
    sm._procs = {"m0": FakeProc()}
    sm._local_state["m0"] = READY

    for _ in range(limit - 1):
        sm.watchdog_tick()
    assert log["terminated"] == [], "a live but busy server was killed by the common threshold"

    monkeypatch.setattr(sm, "_probe_health", lambda client, s: "ok")
    sm.watchdog_tick()
    monkeypatch.setattr(sm, "_probe_health", lambda client, s: "slow")
    for _ in range(limit - 1):
        sm.watchdog_tick()
    assert log["terminated"] == [], "a successful /health must reset the timeout counter"

    sm.watchdog_tick()
    assert log["terminated"] == ["m0"], "endless silence is still cured by a restart"


def test_health_refusal_keeps_common_threshold_with_slow_limit(tmp_path, monkeypatch):
    """连接被拒绝 / 5xx 表示引擎已死：即使设置了 slow 限制，也按公共阈值处理。"""
    from colloquium.utils import server_manager as sm_mod

    sm = four(tmp_path, slow_health_strikes=100)
    log = instrument(sm, monkeypatch, healthy=False, probe="down")
    sm._procs = {"m0": FakeProc()}
    sm._local_state["m0"] = READY

    for _ in range(sm_mod._LOCAL_HANG_STRIKES):
        sm.watchdog_tick()
    assert log["terminated"] == ["m0"]


def test_health_strikes_only_count_for_ready_server(tmp_path, monkeypatch):
    """在重启窗口内 /health 没有响应是【正常】的：这期间不能累积 strike。"""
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
    sm._procs = {"m0": FakeProc(code=0)}    # 正常退出（OOM 就是这样表现的）
    sm._local_state["m0"] = READY

    sm.watchdog_tick()
    assert log["spawned"] == ["m0"]
    assert sm.gate.state("m0") == READY


def test_restart_cap_marks_dead_and_kills_the_run(tmp_path, monkeypatch):
    """反复崩溃且没有希望 = 停止运行。为了看似可信的垃圾结果占着 8×H100 没有意义。"""
    from colloquium.utils import server_manager as sm_mod

    sm = four(tmp_path)
    log = instrument(sm, monkeypatch, healthy=True)
    sm._procs = {"m0": FakeProc(code=1)}
    sm._local_state["m0"] = READY
    sm._attempts["m0"] = sm_mod._MAX_RESTARTS + 1   # 次数已用完

    sm.watchdog_tick()
    assert log["spawned"] == [], "no restarts after the limit is exhausted"
    assert sm.gate.state("m0") == DEAD, "waiting requests must be released at once"
    assert log["killed"] == [sm_mod.signal.SIGTERM]


def test_state_file_tells_peers_restarting_then_ready(tmp_path, monkeypatch):
    """共享文件系统上的状态文件是另一节点区分重启与死亡的唯一途径。"""
    sm = four(tmp_path)
    instrument(sm, monkeypatch, healthy=True)
    path = sm._state_path("m0")

    sm._set_state("m0", RESTARTING, "startup (attempt 0)")
    assert json.load(open(path))["state"] == RESTARTING

    sm._set_state("m0", READY)
    data = json.load(open(path))
    assert data["state"] == READY and data["rank"] == 0

    before = json.load(open(path))["ts"]
    time.sleep(0.01)
    sm._heartbeat_local()
    assert json.load(open(path))["ts"] > before, "without a heartbeat a frozen file cannot be told from a live one"


def test_peer_restarting_is_waited_not_aborted(tmp_path, monkeypatch):
    """另一节点自己报告了 "restarting" → 等待，gate 关闭，swarm 不停止。"""
    sm = four(tmp_path, hosts=HOSTS)
    log = instrument(sm, monkeypatch, healthy=False)
    os.makedirs(sm._state_dir, exist_ok=True)
    with open(sm._state_path("m1"), "w") as fh:
        json.dump({"state": RESTARTING, "reason": "process died (code 0)",
                   "ts": time.time(), "rank": 1}, fh)

    sm.watchdog_tick()
    assert log["killed"] == [], "a normal restart on another node is no reason to stop the run"
    assert sm.gate.state("m1") == RESTARTING, "requests to it must wait, not fail"
    assert "m1" not in sm._remote_strikes, "no strikes may accumulate on an honest restart"


def test_peer_dead_aborts_immediately(tmp_path, monkeypatch):
    """所有者报告 ``dead`` → 没什么可等的：立即停止，而不是累积 10 分钟 strike 之后。"""
    from colloquium.utils import server_manager as sm_mod

    sm = four(tmp_path)
    log = instrument(sm, monkeypatch, healthy=False)
    os.makedirs(sm._state_dir, exist_ok=True)
    with open(sm._state_path("m1"), "w") as fh:
        json.dump({"state": DEAD, "reason": "restart limit exhausted",
                   "ts": time.time(), "rank": 1}, fh)

    sm.watchdog_tick()
    assert log["killed"] == [sm_mod.signal.SIGTERM]
    assert sm.gate.state("m1") == DEAD


def test_stale_peer_state_is_treated_as_lost_node(tmp_path, monkeypatch):
    """文件不再更新（整个节点已死）→ 不信任状态，累积 strike。"""
    from colloquium.utils import server_manager as sm_mod

    sm = four(tmp_path)
    log = instrument(sm, monkeypatch, healthy=False)
    os.makedirs(sm._state_dir, exist_ok=True)
    with open(sm._state_path("m1"), "w") as fh:
        json.dump({"state": RESTARTING, "reason": "restart",
                   "ts": time.time() - sm_mod._PEER_STATE_STALE_SEC - 10, "rank": 1}, fh)

    sm.watchdog_tick()
    assert log["killed"] == []
    assert sm._remote_strikes["m1"] == 1


def test_endless_peer_restart_eventually_aborts(tmp_path, monkeypatch):
    """另一节点上无休止的重启不能悄无声息地阻塞请求。"""
    from colloquium.utils import server_manager as sm_mod

    sm = manager([spec(f"m{r}", r) for r in range(4)], tmp=tmp_path)
    sm._startup_timeout_sec = 0.01
    log = instrument(sm, monkeypatch, healthy=False)
    os.makedirs(sm._state_dir, exist_ok=True)

    def refresh():
        with open(sm._state_path("m1"), "w") as fh:
            json.dump({"state": RESTARTING, "reason": "restart", "ts": time.time(), "rank": 1}, fh)

    refresh()
    sm._check_remote()
    assert log["killed"] == []
    time.sleep(0.02)
    refresh()
    sm._check_remote()
    assert log["killed"] == [sm_mod.signal.SIGTERM]


def test_startup_death_marks_dead_for_peers(tmp_path, monkeypatch):
    """启动时崩溃 → 写入 dead，让 rank 0 不必白等 10 分钟。"""
    sm = manager([spec("m0", 0)], tmp=tmp_path, hosts=["h0", "h1"], rank=0)
    monkeypatch.setattr(sm, "_is_healthy", lambda client, s: False)
    sm._procs = {"m0": FakeProc(code=1)}

    with pytest.raises(RuntimeError, match="exited during startup"):
        sm._wait_all_ready()
    assert json.load(open(sm._state_path("m0")))["state"] == DEAD
    assert sm.gate.state("m0") == DEAD


# ------------------------------------------------- 单节点模式不受影响

def test_single_node_writes_no_state_files(tmp_path, monkeypatch):
    """单节点：没有状态文件的读取方，没有理由创建 state/ 目录。"""
    sm = ServerManager([spec("m0")], startup_timeout_sec=1, log_dir=str(tmp_path),
                       watchdog=False, restart_wait_budget_sec=60.0)
    sm._set_state("m0", RESTARTING, "startup")
    sm._set_state("m0", READY)
    assert not os.path.exists(os.path.join(str(tmp_path), "state"))
    assert sm.gate.state("m0") == READY, "the gate is needed in single-node mode too: restarts happen there as well"


def test_gate_disabled_by_zero_budget(tmp_path):
    """budget=0 → 完全没有 gate（阶段测试需要）。"""
    sm = ServerManager([spec("m0")], startup_timeout_sec=1, log_dir=str(tmp_path),
                       watchdog=False, restart_wait_budget_sec=0.0)
    assert sm.gate is None
    sm._set_state("m0", READY)   # 不得抛出异常
