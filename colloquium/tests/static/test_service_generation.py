"""Auxiliary generation settings take precedence at the model API boundary."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from colloquium.configs.config import ColloquiumSwarmConfig, ColloquiumHardSwarmConfig, RemoteApiSpec, ServerSpec
from colloquium.swarm import ColloquiumSwarm
from colloquium.swarm_hard import ColloquiumHardSwarm
from colloquium.utils.model_client import ModelClient


def test_agent_mode_defaults_follow_swarm_type():
    assert ColloquiumSwarmConfig.model_fields["agentic_mode"].default is False
    assert ColloquiumHardSwarmConfig.model_fields["agentic_mode"].default is True


@pytest.mark.parametrize("swarm_class", [ColloquiumSwarm, ColloquiumHardSwarm])
@pytest.mark.parametrize("remote", [False, True])
def test_service_options_override_stage_defaults_without_leaking(swarm_class, remote):
    # Use a real model client for the two dispatch paths, without making an HTTP request.
    async def run():
        spec = ServerSpec(
            model_path="m", model_key="m", port=8001,
            default_extra_body={"reasoning": {"effort": "max"}} if remote else {},
            cot={"on": {"chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": True}}},
        )
        remote_config = RemoteApiSpec(api_key="test-key", base_url="https://openrouter.ai/api/v1") if remote else None
        client = ModelClient(
            {"m": "http://localhost:8001/v1"}, {"m": spec},
            seed=7, request_timeout_sec=10, remote_api=remote_config,
        )
        client._send = AsyncMock(side_effect=lambda _model_key, body: body)
        swarm = object.__new__(swarm_class)
        swarm.config = SimpleNamespace(agentic_mode=True)

        async def dispatch(request):
            return await client.call(
                "m", request["messages"],
                cot="on", seed=8,
                sampling={"temperature": 1.0, "max_tokens": 32768, "stop": ["stage"], "top_k": 40},
                guided_json={"type": "object"} if request.get("use_internal_schema") else None,
            )

        swarm._generate = dispatch
        request = {
            "messages": [{"role": "user", "content": "Summarize the session"}],
            "temperature": 0.0, "max_completion_tokens": 8192, "stop": [], "seed": 0,
            "extra_body": {"top_k": 9, "min_p": 0.1, "model": "ignored", "max_tokens": 123},
            "chat_template_kwargs": {"enable_thinking": False}, "separate_reasoning": False,
            "response_format": {"type": "text"},
        }
        try:
            service, main, internal = await asyncio.gather(
                swarm.generate(request),
                swarm.generate({**request, "tools": [{"type": "function", "function": {"name": "f"}}]}),
                swarm.generate({**request, "use_internal_schema": True}),
            )
            assert service["max_completion_tokens"] == 8192 and "max_tokens" not in service
            assert service["temperature"] == 0.0 and service["seed"] == 0 and service["stop"] == []
            assert service["response_format"] == {"type": "text"}
            extra = service["extra_body"]
            assert extra["top_k"] == 9 and extra["min_p"] == 0.1 and extra["separate_reasoning"] is False
            assert "model" not in extra and "max_tokens" not in extra
            assert extra["chat_template_kwargs"] == {"enable_thinking": False, "preserve_thinking": True}
            assert main["max_tokens"] == 32768 and "max_completion_tokens" not in main
            assert main["temperature"] == 1.0 and main["seed"] == 8 and main["stop"] == ["stage"]
            assert main["extra_body"]["chat_template_kwargs"]["enable_thinking"] is True
            swarm.config.agentic_mode = False
            benchmark = await swarm.generate(request)
            assert benchmark == main
            if remote:
                assert extra["reasoning"] == {"enabled": False}
                assert internal["response_format"]["type"] == "json_schema"
            else:
                assert "response_format" not in internal
                assert internal["extra_body"]["structured_outputs"] == {"json": {"type": "object"}}
            after = await client.call("m", request["messages"], cot="on")
            assert after["extra_body"]["chat_template_kwargs"]["enable_thinking"] is True
        finally:
            await client.aclose()

    asyncio.run(run())
