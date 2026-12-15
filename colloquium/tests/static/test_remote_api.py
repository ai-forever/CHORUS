"""model_backend: remote_api (configs/config.py, utils/model_client.py, utils/remote_api_manager.py)."""

from __future__ import annotations

import asyncio
import copy
from typing import Any, Dict, List

import pytest

from colloquium.configs.config import (
    ColloquiumHardSwarmConfig,
    RemoteApiSpec,
    ServerSpec,
)
from colloquium.utils.remote_api_manager import RemoteApiManager
from colloquium.utils.model_client import ModelClient
from colloquium.utils.session_affinity import (
    DP_RANK_HEADER,
    bind_session,
    provider_session_id,
    reset_session,
)

_REMOTE = {"base_url": "https://api.example.com/v1/", "api_key": "sk-test"}


def _hard_data(**top) -> Dict[str, Any]:
    tools = {"enable_auto_tool_choice": True}
    data = {
        "swarm_class": "colloquium.ColloquiumHardSwarm",
        "servers": [
            {"model_path": "vendor/a", "model_key": "m/a", "port": 1, **tools},
            {"model_path": "vendor/b", "model_key": "m/b", "port": 1, **tools},
            {"model_path": "vendor/judge", "model_key": "m/judge", "port": 1, **tools},
        ],
        "roles": {"judge": "m/judge"},
        "routes": {"complex": {
            "policy": "ColloquiumHardComboPolicy", "prompt_version": "hard_v1",
            "agent_prompt_version": "agent_hard_v1",
            "panel": [{"model_key": "m/a"}, {"model_key": "m/b"}],
        }},
    }
    data.update(top)
    return data


# -- config ------------------------------------------------------------------------------------


def test_remote_config_needs_no_parser_or_distinct_ports():
    cfg = ColloquiumHardSwarmConfig(**_hard_data(model_backend="remote_api", remote_api=_REMOTE))
    assert cfg.remote_api.resolved_base_url == "https://api.example.com/v1"
    assert cfg.remote_api.session.headers == ["X-Session-ID"]
    assert cfg.remote_api.session.body_fields == []


def test_same_config_on_vllm_still_checked():
    with pytest.raises(ValueError):  # same ports and no tool_call_parser for the judge
        ColloquiumHardSwarmConfig(**_hard_data())


@pytest.mark.parametrize("top", [
    {"model_backend": "remote_api"},                          # no remote_api block
    {"remote_api": _REMOTE},                                  # block without model_backend
    {"model_backend": "remote_api", "remote_api": {**_REMOTE, "api_key": " "}},
    {"model_backend": "remote_api",
     "remote_api": {**_REMOTE, "session": {"header": ["x"]}}},  # typo in a field
])
def test_remote_config_errors(top):
    with pytest.raises(ValueError):
        ColloquiumHardSwarmConfig(**_hard_data(**top))


def test_manager_points_every_model_to_provider():
    cfg = ColloquiumHardSwarmConfig(**_hard_data(model_backend="remote_api", remote_api=_REMOTE))
    manager = RemoteApiManager(cfg.servers, cfg.remote_api)
    assert manager.gate is None
    assert manager.start_all() == {k: "https://api.example.com/v1" for k in ("m/a", "m/b", "m/judge")}


# -- ModelClient ------------------------------------------------------------------------------------


def _model_client(session: Dict[str, Any] | None = None, *, dp: int = 1):
    remote = RemoteApiSpec(**_REMOTE, headers={"X-Title": "colloquium", "HTTP-Referer": ""},
                           **({"session": session} if session is not None else {}))
    servers = {"m/a": ServerSpec(model_path="vendor/a", model_key="m/a", port=1,
                                 data_parallel_size=dp, enable_auto_tool_choice=True)}
    model_client = ModelClient({"m/a": remote.resolved_base_url}, servers, seed=0,
                    request_timeout_sec=60, remote_api=remote)
    sent: List[Dict[str, Any]] = []

    async def _send(model_key, body):
        sent.append(copy.deepcopy(body))
        return None

    model_client._send = _send
    return model_client, sent


def _run_session(model_client, session_request: Dict[str, Any], n_calls: int = 1, **call_kw):
    async def run():
        token = bind_session(session_request)
        try:
            await asyncio.gather(*(
                model_client.call("m/a", [{"role": "user", "content": "x"}], **call_kw)
                for _ in range(n_calls)
            ))
        finally:
            reset_session(token)

    asyncio.run(run())


def test_model_client_remote_body_and_client():
    model_client, sent = _model_client()
    client = model_client._clients["m/a"]
    assert client.api_key == "sk-test"
    assert client._client.headers.get("X-Title") == "colloquium"
    assert "HTTP-Referer" not in client._client.headers  # empty headers are not sent
    assert model_client.supports_auto_tool_choice("m/a")  # the parser is on the provider side

    _run_session(model_client, {"session_id": "s"}, guided_json={"type": "object"})
    body = sent[0]
    assert body["model"] == "vendor/a"
    assert body["response_format"]["json_schema"]["schema"] == {"type": "object"}
    assert "structured_outputs" not in body.get("extra_body", {})


def test_session_id_goes_to_provider_header_by_default():
    model_client, sent = _model_client(dp=8)
    _run_session(model_client, {"session_id": "client-secret-id"}, n_calls=3)
    headers = [b["extra_headers"] for b in sent]
    sid = headers[0]["X-Session-ID"]
    assert all(h == {"X-Session-ID": sid} for h in headers)  # panel from gather: one id
    assert sid.startswith("colloquium-") and "client-secret-id" not in sid
    assert DP_RANK_HEADER not in headers[0]  # DP rank: only for our own vLLM
    assert "session_id" not in sent[0].get("extra_body", {})


def test_session_id_in_configured_headers_and_body_fields():
    model_client, sent = _model_client({"headers": ["x-session-id", "x-session-affinity"],
                            "body_fields": ["session_id", "prompt_cache_key"]})
    _run_session(model_client, {"session_id": "s"})
    body = sent[0]
    sid = body["extra_headers"]["x-session-id"]
    assert body["extra_headers"] == {"x-session-id": sid, "x-session-affinity": sid}
    assert body["extra_body"]["session_id"] == sid
    assert body["extra_body"]["prompt_cache_key"] == sid


def test_session_off_and_no_session_send_nothing():
    model_client, sent = _model_client({"headers": [], "body_fields": []})
    _run_session(model_client, {"session_id": "s"})
    model_client2, sent2 = _model_client()
    asyncio.run(model_client2.call("m/a", [{"role": "user", "content": "x"}]))  # bind_session was not called
    for body in sent + sent2:
        assert "extra_headers" not in body
        assert "session_id" not in body.get("extra_body", {})


def test_provider_id_stable_across_turns_and_distinct_between_tasks():
    system = {"role": "system", "content": "agent"}

    def ids(task: str) -> set:
        out = set()
        for i in range(4):  # turns of one task: the head is the same, the tail grows
            msgs = [system, {"role": "user", "content": task}]
            msgs += [{"role": "assistant", "content": f"step {j}"} for j in range(i)]
            token = bind_session({"messages": msgs})
            out.add(provider_session_id())
            reset_session(token)
        return out

    a, b = ids("task A"), ids("task B")
    assert len(a) == 1 and len(b) == 1 and a != b
    assert len(next(iter(a))) <= 256
    assert provider_session_id() is None
