"""Restart reliability: requests WAIT for the server, and degradation is loud."""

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
# Half a benchmark in flight: max-num-seqs 32 × roles (complexity_classifier+panel+judge+writer).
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
    """A substituted ``/health`` that counts probes (needed for single-flight)."""

    def __init__(self, up: bool = True):
        self.up = up
        self.probes = 0

    def install(self, gate: ServerGate) -> "Health":
        async def _health_ok(key: str) -> bool:
            self.probes += 1
            return self.up
        gate._health_ok = _health_ok  # noqa: SLF001 — substitution point for tests
        return self


def run(coro):
    return asyncio.run(coro)


# =============================================================== ServerGate

def test_ready_is_fast_path_without_probe():
    """For a healthy server the gate must cost nothing: no waiting, no /health."""
    gate = gate_for()
    health = Health().install(gate)
    run(gate.wait_ready("m"))
    assert health.probes == 0


def test_unknown_key_is_transparent():
    """The key is not in the gate (e.g. the ModelClient was built from another set) → do not block the call."""
    gate = gate_for()
    run(gate.wait_ready("not-our-key"))


def test_note_failure_closes_gate_before_watchdog_notices():
    """A network failure closes the gate BY ITSELF."""
    gate = gate_for()
    assert gate.state("m") == READY
    assert gate.note_failure("m", "no connection") is True
    assert gate.state("m") == RESTARTING


def test_dead_is_terminal_and_frees_waiters_at_once():
    """``dead`` = nothing to wait for (the swarm is already stopping) → error at once, not after the whole budget."""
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
    """Did not come up within the budget → an HONEST failure instead of silent degradation."""
    gate = gate_for(budget=0.05)
    Health(up=False).install(gate)
    gate.mark_restarting("m", "restart")
    with pytest.raises(ServerRestartTimeout):
        run(gate.wait_ready("m"))


def test_single_flight_probe_one_health_per_tick():
    """A hundred waiters must not hammer a server that is coming up."""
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
    r._clients["m"] = SimpleNamespace(  # noqa: SLF001 — transport substitution
        chat=SimpleNamespace(completions=FakeCompletions(state)),
    )
    return r


def test_inflight_storm_waits_through_restart_and_retries():
    """STORM: 128 requests in flight when the server dies: all of them get through."""
    state = {"up": False, "sends": 0, "failed": 0}
    gate = gate_for(budget=5.0, poll=0.01)
    health = Health(up=False).install(gate)
    model_client = model_client_with(gate, state)

    async def scenario():
        calls = [asyncio.create_task(model_client.call("m", [{"role": "user", "content": "x"}]))
                 for _ in range(STORM)]
        await asyncio.sleep(0.05)          # the server is down: all of them managed to fail
        state["up"] = True                 # vLLM came up…
        health.up = True                   # …and /health confirms it
        return await asyncio.gather(*calls)

    results = run(scenario())

    assert len(results) == STORM and all(r.ok for r in results), "some requests were lost"
    assert state["failed"] == STORM, "the storm did not reproduce: not all of them failed"
    assert state["sends"] == 2 * STORM, "every request must be resent exactly once"
    assert gate.state("m") == READY
    assert health.probes <= 20, "liveness probes are not single-flight"


def test_storm_does_not_dispatch_into_dead_server_after_gate_closed():
    """While the gate is closed, NEW requests do not go to the dead server: they wait."""
    state = {"up": False, "sends": 0, "failed": 0}
    gate = gate_for(budget=5.0, poll=0.01)
    health = Health(up=False).install(gate)
    model_client = model_client_with(gate, state)
    gate.note_failure("m", "no connection")   # the gate is already closed by the first failure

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
    """The budget is per CALL, not per attempt: otherwise 2 retries would triple the wait."""
    state = {"up": False, "sends": 0, "failed": 0}
    gate = gate_for(budget=0.1, poll=0.01)
    Health(up=False).install(gate)
    model_client = model_client_with(gate, state, budget=0.1)

    started = time.monotonic()
    with pytest.raises(ServerRestartTimeout):
        run(model_client.call("m", [{"role": "user", "content": "x"}]))
    assert time.monotonic() - started < 0.5, "the budget was multiplied by the number of attempts"


def test_read_timeout_is_not_an_infra_failure():
    """A RESPONSE timeout is not retried and does not close the gate."""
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
    """400 is our malformed request, not a missing server: a retry will not fix it."""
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
    """gate=None → one send, the failure goes up (the stage tests rely on this)."""
    state = {"up": False, "sends": 0, "failed": 0}
    model_client = model_client_with(None, state)
    with pytest.raises(APIConnectionError):
        run(model_client.call("m", [{"role": "user", "content": "x"}]))
    assert state["sends"] == 1


# ============================================================ ServerManager

class FakeProc:
    """Minimal Popen: alive (poll None) or exited with a code."""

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
    """Substitute everything that needs a real vLLM, and record restarts.
    ``probe`` is the /health outcome for the watchdog (ok|slow|down); empty → by ``healthy``."""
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
    """The engine is dead but the process is alive (runtime OOM): caught by /health."""
    from colloquium.utils import server_manager as sm_mod

    sm = four(tmp_path)
    log = instrument(sm, monkeypatch, healthy=False)
    sm._procs = {"m0": FakeProc()}          # the process is ALIVE (poll → None)
    sm._local_state["m0"] = READY

    for _ in range(sm_mod._LOCAL_HANG_STRIKES - 1):
        sm.watchdog_tick()
    assert log["spawned"] == [], "restarted on the very first /health miss: that is not allowed"

    sm.watchdog_tick()
    assert log["terminated"] == ["m0"], "a hung process must be killed, otherwise the GPU stays busy"
    assert log["spawned"] == ["m0"]
    assert sm.gate.state("m0") == READY, "after a successful restart the gate must open"


def test_health_timeout_counts_as_hang_by_default(tmp_path, monkeypatch):
    """watchdog_slow_health_strikes=None → a /health timeout counts toward the common threshold."""
    from colloquium.utils import server_manager as sm_mod

    sm = four(tmp_path)
    log = instrument(sm, monkeypatch, healthy=False, probe="slow")
    sm._procs = {"m0": FakeProc()}
    sm._local_state["m0"] = READY

    for _ in range(sm_mod._LOCAL_HANG_STRIKES):
        sm.watchdog_tick()
    assert log["terminated"] == ["m0"]


def test_health_timeout_has_own_threshold(tmp_path, monkeypatch):
    """DeepSeek-V4: the API server is busy decoding, /health waits longer than the timeout, but answers keep coming.
    The common threshold (8) must not kill such a server: only its own, separate one."""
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
    """Connection refused / 5xx means the engine is dead: the common threshold, even if a slow limit is set."""
    from colloquium.utils import server_manager as sm_mod

    sm = four(tmp_path, slow_health_strikes=100)
    log = instrument(sm, monkeypatch, healthy=False, probe="down")
    sm._procs = {"m0": FakeProc()}
    sm._local_state["m0"] = READY

    for _ in range(sm_mod._LOCAL_HANG_STRIKES):
        sm.watchdog_tick()
    assert log["terminated"] == ["m0"]


def test_health_strikes_only_count_for_ready_server(tmp_path, monkeypatch):
    """During a restart window /health is silent NORMALLY: no strikes may accumulate there."""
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
    sm._procs = {"m0": FakeProc(code=0)}    # clean exit (this is how OOM behaves)
    sm._local_state["m0"] = READY

    sm.watchdog_tick()
    assert log["spawned"] == ["m0"]
    assert sm.gate.state("m0") == READY


def test_restart_cap_marks_dead_and_kills_the_run(tmp_path, monkeypatch):
    """Flapping with no hope = stop the run. There is no point holding 8×H100 for plausible garbage."""
    from colloquium.utils import server_manager as sm_mod

    sm = four(tmp_path)
    log = instrument(sm, monkeypatch, healthy=True)
    sm._procs = {"m0": FakeProc(code=1)}
    sm._local_state["m0"] = READY
    sm._attempts["m0"] = sm_mod._MAX_RESTARTS + 1   # limit exhausted

    sm.watchdog_tick()
    assert log["spawned"] == [], "no restarts after the limit is exhausted"
    assert sm.gate.state("m0") == DEAD, "waiting requests must be released at once"
    assert log["killed"] == [sm_mod.signal.SIGTERM]


def test_state_file_tells_peers_restarting_then_ready(tmp_path, monkeypatch):
    """A state file on the shared FS is the only way for another node to tell a restart from a death."""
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
    """Another node itself reported "restarting" → wait, the gate is closed, the swarm is not stopped."""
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
    """The owner said ``dead`` → nothing to wait for: stop at once, not after 10 minutes of strikes."""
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
    """The file is frozen (the whole node died) → do not trust the status, accumulate strikes."""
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
    """An endless restart on another node must not silently block requests."""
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
    """Crashed at startup → write dead, so that rank 0 does not wait 10 minutes for nothing."""
    sm = manager([spec("m0", 0)], tmp=tmp_path, hosts=["h0", "h1"], rank=0)
    monkeypatch.setattr(sm, "_is_healthy", lambda client, s: False)
    sm._procs = {"m0": FakeProc(code=1)}

    with pytest.raises(RuntimeError, match="exited during startup"):
        sm._wait_all_ready()
    assert json.load(open(sm._state_path("m0")))["state"] == DEAD
    assert sm.gate.state("m0") == DEAD


# ------------------------------------------------- single-node mode is unaffected

def test_single_node_writes_no_state_files(tmp_path, monkeypatch):
    """One node: there are no state-file readers, no reason to create the state/ directory."""
    sm = ServerManager([spec("m0")], startup_timeout_sec=1, log_dir=str(tmp_path),
                       watchdog=False, restart_wait_budget_sec=60.0)
    sm._set_state("m0", RESTARTING, "startup")
    sm._set_state("m0", READY)
    assert not os.path.exists(os.path.join(str(tmp_path), "state"))
    assert sm.gate.state("m0") == READY, "the gate is needed in single-node mode too: restarts happen there as well"


def test_gate_disabled_by_zero_budget(tmp_path):
    """budget=0 → no gate at all (needed by the stage tests)."""
    sm = ServerManager([spec("m0")], startup_timeout_sec=1, log_dir=str(tmp_path),
                       watchdog=False, restart_wait_budget_sec=0.0)
    assert sm.gate is None
    sm._set_state("m0", READY)   # must not raise
