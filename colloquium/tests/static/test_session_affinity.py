"""Binding a session to a vLLM DP engine (utils/session_affinity.py, ModelClient.call, swarm generate)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

from colloquium.configs.config import ServerSpec
from colloquium.swarm import ColloquiumSwarm
from colloquium.swarm_hard import ColloquiumHardSwarm
from colloquium.utils.model_client import ModelClient
from colloquium.utils.session_affinity import (
    DP_RANK_HEADER,
    bind_session,
    current_session_key,
    dp_rank,
    reset_session,
    session_key,
)

_SYSTEM = {"role": "system", "content": "You are an AI assistant running in a tool-capable runtime."}


def _turns(task: str, n: int) -> List[Dict[str, Any]]:
    """n agent turns of one task: the head is the same, the tail grows."""
    head = [_SYSTEM, {"role": "user", "content": task}]
    out = []
    for i in range(n):
        tail = []
        for j in range(i):
            tail += [{"role": "assistant", "content": None,
                      "tool_calls": [{"id": f"c{j}", "type": "function",
                                      "function": {"name": "fs_list_files", "arguments": "{}"}}]},
                     {"role": "tool", "tool_call_id": f"c{j}", "content": f"result {j}"}]
        out.append({"model": "m", "messages": head + tail})
    return out


def test_head_key_stable_across_turns_and_distinct_between_tasks():
    a = {session_key(r) for r in _turns("You are the secretary of the program committee…", 6)}
    b = {session_key(r) for r in _turns("Prepare a sales report…", 6)}
    assert len(a) == 1 and len(b) == 1 and a != b
    assert next(iter(a)).startswith("head:")


def test_explicit_session_id_wins():
    req = _turns("task", 3)[2]
    assert session_key({**req, "session_id": "s-1"}) == "session_id:s-1"
    assert session_key({**req, "metadata": {"session_id": "s-2"}}) == "metadata.session_id:s-2"


def test_no_messages_no_key():
    assert session_key({"model": "m"}) is None


def test_dp_rank_needs_key_and_dp():
    assert dp_rank(8) is None  # key not set
    token = bind_session({"session_id": "x"})
    try:
        assert dp_rank(1) is None
        rank = dp_rank(8)
        assert rank is not None and 0 <= rank < 8
        assert dp_rank(8) == rank
    finally:
        reset_session(token)
    assert current_session_key() is None


def test_ranks_spread_over_engines():
    ranks = set()
    for i in range(64):
        token = bind_session({"session_id": f"task-{i}"})
        ranks.add(dp_rank(8))
        reset_session(token)
    assert ranks == set(range(8))


def _model_client(dp_by_key: Dict[str, int]):
    servers = {key: ServerSpec(model_path=key, port=8001 + i, data_parallel_size=dp)
               for i, (key, dp) in enumerate(dp_by_key.items())}
    model_client = ModelClient({key: f"http://127.0.0.1:{s.port}/v1" for key, s in servers.items()},
                    servers, seed=0, request_timeout_sec=60)
    sent = []

    async def _send(model_key, body):
        sent.append((model_key, body))
        return None

    model_client._send = _send
    return model_client, sent


def test_model_client_header_only_for_dp_servers():
    model_client, sent = _model_client({"m/dp8": 8, "m/tp8": 1})

    async def turn():
        await asyncio.gather(
            model_client.call("m/dp8", [{"role": "user", "content": "x"}]),
            model_client.call("m/tp8", [{"role": "user", "content": "x"}]),
        )

    async def run():
        token = bind_session({"session_id": "task-1"})
        try:
            await turn()
            await turn()
        finally:
            reset_session(token)

    asyncio.run(run())
    dp_headers = [b.get("extra_headers") for k, b in sent if k == "m/dp8"]
    assert len(dp_headers) == 2 and dp_headers[0] == dp_headers[1]
    assert 0 <= int(dp_headers[0][DP_RANK_HEADER]) < 8
    assert all("extra_headers" not in b for k, b in sent if k == "m/tp8")


def test_model_client_without_session_leaves_balancing_to_vllm():
    model_client, sent = _model_client({"m/dp8": 8})
    asyncio.run(model_client.call("m/dp8", [{"role": "user", "content": "x"}]))
    assert "extra_headers" not in sent[0][1]


@pytest.mark.parametrize("swarm_cls", [ColloquiumSwarm, ColloquiumHardSwarm])
def test_generate_binds_session_for_request(swarm_cls):
    swarm = swarm_cls.__new__(swarm_cls)
    swarm.config = SimpleNamespace(agentic_mode=False)
    seen = []

    async def _generate(request):
        seen.append(current_session_key())
        raise RuntimeError("boom")  # the key is removed on error too

    swarm._generate = _generate
    with pytest.raises(RuntimeError):
        asyncio.run(swarm.generate({"session_id": "abc", "messages": []}))
    assert seen == ["session_id:abc"]
    assert current_session_key() is None
