"""ModelInferencePolicy: a single model as is."""

from __future__ import annotations

import asyncio
import json
import os
import types
from typing import Any, Dict

import pytest
import yaml

from colloquium.configs.config import ColloquiumSwarmConfig
from colloquium.policies.base import PolicyDeps
from colloquium.swarm import _POLICY_REGISTRY
from colloquium.utils.schemas import Lang, Route
from colloquium.utils.tracer import Tracer


class _Obj(types.SimpleNamespace):
    def model_dump(self) -> Dict[str, Any]:
        def dump(value):
            if isinstance(value, _Obj):
                return value.model_dump()
            if isinstance(value, list):
                return [dump(v) for v in value]
            return value
        return {k: dump(v) for k, v in vars(self).items()}


def _resp(content, *, reasoning=None, finish_reason="stop"):
    message = _Obj(role="assistant", content=content, reasoning=reasoning, tool_calls=[])
    return _Obj(
        choices=[_Obj(index=0, message=message, finish_reason=finish_reason)],
        usage=_Obj(prompt_tokens=100, completion_tokens=8192, total_tokens=8292),
    )


class _ModelClient:
    seed = 0

    def __init__(self, resp):
        self._resp = resp
        self.calls = []

    async def call(self, model_key, messages, **kwargs):
        self.calls.append({"model_key": model_key, "messages": messages, **kwargs})
        return self._resp


def _config_data(**route_overrides) -> Dict[str, Any]:
    route = {"policy": "ModelInferencePolicy", "writer_cot": "on"}
    route.update(route_overrides)
    return {
        "swarm_class": "colloquium.ColloquiumSwarm",
        "servers": [{
            "model_path": "m/w", "port": 8001,
            "cot": {"on": {"chat_template_kwargs": {"reasoning_effort": "high"},
                           "sampling": {"temperature": 1.0, "top_p": 0.95}}},
        }],
        "roles": {"writer": "m/w"},
        "routes": {"trivial": route},
        "force_route": "trivial",
        "writer_default_max_tokens": 32768,
    }


def _run(request, resp, tmp_path, **config_overrides):
    config = ColloquiumSwarmConfig(**{**_config_data(), **config_overrides})
    model_client = _ModelClient(resp)
    deps = PolicyDeps(
        model_client=model_client, config=config, route_spec=config.routes[Route.trivial],
        complexity_classifier_result=None, language=Lang.en,
        tracer=Tracer(str(tmp_path), enabled=True), request_id="rid",
    )
    out = asyncio.run(_POLICY_REGISTRY["ModelInferencePolicy"](deps).run(request))
    return out, model_client.calls[0]


def test_truncated_answer_is_not_promoted(tmp_path):
    resp = _resp(None, reasoning="Let me analyze the inputs...", finish_reason="length")
    out, _ = _run({"messages": [{"role": "user", "content": "summarize"}], "max_tokens": 8192}, resp, tmp_path)
    msg = out["choices"][0]["message"]
    assert msg["content"] is None
    assert out["choices"][0]["finish_reason"] == "length"
    trace = [json.loads(l) for l in open(tmp_path / "writer.jsonl")]
    assert trace[0]["policy"] == "model_inference" and trace[0]["finish_reason"] == "length"


def test_leading_newlines_kept(tmp_path):
    out, _ = _run({"messages": [{"role": "user", "content": "q"}]}, _resp("\n\nB"), tmp_path)
    assert out["choices"][0]["message"]["content"] == "\n\nB"


def test_client_cannot_set_reasoning(tmp_path):
    request = {
        "messages": [{"role": "user", "content": "q"}],
        "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}],
        "tool_choice": "auto",
        "max_tokens": 8192, "stop": ["</x>"],
        "temperature": 0.0,
        "reasoning_effort": "max",
        "chat_template_kwargs": {"reasoning_effort": "max", "enable_thinking": False},
        "extra_body": {"chat_template_kwargs": {"reasoning_effort": "max"}},
    }
    _, call = _run(request, _resp("ok"), tmp_path)
    trace = [json.loads(l) for l in open(tmp_path / "writer.jsonl")]
    assert "reasoning_effort" in trace[0]["client_ignored_fields"]
    assert call["cot"] == "on"
    assert call["sampling"] == {"max_tokens": 8192}
    assert "stop" in trace[0]["client_ignored_fields"]
    assert call["tools"] == request["tools"] and call["tool_choice"] == "auto"
    assert set(call) == {"model_key", "messages", "sampling", "tools", "tool_choice", "cot"}


@pytest.mark.parametrize("agentic_mode", [False, True])
def test_model_inference_respects_sampling_flag_only_in_one_turn_mode(tmp_path, agentic_mode):
    request = {
        "messages": [{"role": "user", "content": "q"}],
        "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
        if agentic_mode else [],
        "temperature": 0.0, "top_p": 0.8, "max_tokens": 8192, "stop": ["end"],
    }
    _, call = _run(request, _resp("ok"), tmp_path, agentic_mode=agentic_mode, enforce_client_sampling=True)
    expected = {"max_tokens": 8192}
    if not agentic_mode:
        expected.update(temperature=0.0, top_p=0.8, stop=["end"])
    assert call["sampling"] == expected


def test_default_max_tokens(tmp_path):
    _, call = _run({"messages": [{"role": "user", "content": "q"}]}, _resp("ok"), tmp_path)
    assert call["sampling"] == {"max_tokens": 32768}


@pytest.mark.parametrize("field,value", [
    ("writer_prompt_version", "v6"),
    ("writer_promote_reasoning_with_tools", False),
    ("writer_strip_leading_newlines", True),
    ("panel", []),
])
def test_config_rejects_writer_fields(field, value):
    with pytest.raises(ValueError, match="ModelInferencePolicy"):
        ColloquiumSwarmConfig(**_config_data(**{field: value}))


def test_config_requires_writer_cot():
    data = _config_data()
    del data["routes"]["trivial"]["writer_cot"]
    with pytest.raises(ValueError, match="writer_cot"):
        ColloquiumSwarmConfig(**data)


_API_CONFIGS = os.path.join(os.path.dirname(__file__), "..", "..", "configs", "remote")


@pytest.mark.parametrize("name", sorted(n for n in os.listdir(_API_CONFIGS) if n.endswith(".yaml")))
def test_api_configs_parse(name, monkeypatch):
    """Configs for an API provider (configs/remote/) are valid and really go through remote_api."""
    from colloquium.configs.config import ColloquiumHardSwarmConfig

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    with open(os.path.join(_API_CONFIGS, name)) as f:
        data = yaml.safe_load(f)
    cls = ColloquiumHardSwarmConfig if data.get("swarm_class", "").endswith("ColloquiumHardSwarm") else ColloquiumSwarmConfig
    config = cls(**data)
    assert config.model_backend == "remote_api" and config.remote_api is not None


# -- writer_cot_without_tools: agent service requests (without tools) go without CoT ------------------

_TOOL = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]


def _adaptive_config(policy: str) -> ColloquiumSwarmConfig:
    data = _config_data(policy=policy, writer_cot_without_tools="off")
    data["servers"][0]["cot"]["off"] = {"chat_template_kwargs": {"thinking": False}}
    if policy == "TrivialPolicy":
        data["routes"]["trivial"].update(writer_prompt_version=None)
    return ColloquiumSwarmConfig(**data)


@pytest.mark.parametrize("policy", ["ModelInferencePolicy", "TrivialPolicy"])
@pytest.mark.parametrize("tools, expected", [(None, "off"), (_TOOL, "on")])
def test_writer_cot_without_tools(tmp_path, policy, tools, expected):
    config = _adaptive_config(policy)
    model_client = _ModelClient(_resp("ok"))
    deps = PolicyDeps(
        model_client=model_client, config=config, route_spec=config.routes[Route.trivial],
        complexity_classifier_result=None, language=Lang.en,
        tracer=Tracer(str(tmp_path), enabled=True), request_id="rid",
    )
    request = {"messages": [{"role": "user", "content": "q"}], **({"tools": tools} if tools else {})}
    asyncio.run(_POLICY_REGISTRY[policy](deps).run(request))
    assert model_client.calls[0]["cot"] == expected


def test_writer_cot_without_tools_requires_writer_cot():
    data = _config_data(policy="TrivialPolicy", writer_cot_without_tools="off")
    del data["routes"]["trivial"]["writer_cot"]
    with pytest.raises(ValueError, match="writer_cot_without_tools"):
        ColloquiumSwarmConfig(**data)


def test_model_inference_rejects_empty_cot_without_tools_profile():
    with pytest.raises(ValueError, match="cot.off"):
        ColloquiumSwarmConfig(**_config_data(writer_cot_without_tools="off"))
