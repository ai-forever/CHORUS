"""Agent/tool-call pack: the panel calls native tools, the judge reviews in JSON, the writer decides."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import types

import pytest
import yaml

from colloquium.configs.config import ColloquiumSwarmConfig, RouteSpec
from colloquium.stages.judge import JudgeFailed, JudgeStage
from colloquium.stages.panel import PanelMemberAnswer, PanelStage
from colloquium.utils.agentic import resolve_route_prompts
from colloquium.utils.prompts_loader import load_prompt
from colloquium.utils.schemas import (
    JudgeAgentOutput,
    Route,
    TaskType,
    is_agentic_request,
    serialize_message_tool_calls,
)


_YAML = Path(__file__).resolve().parents[2] / "configs/local/h200/verifiable_large_agentic.yaml"

_AGENT_JSON = {
    "overview": "one bash proposal",
    "tool_call_reviews": [
        {
            "source_model": "glm",
            "name": "bash",
            "arguments": '{"command": "ls"}',
            "verdict": "keep",
            "review": "reasonable next step",
            "fixed_arguments": "",
        },
    ],
    "recommendation": "emit bash",
    "final_answer": "",
}


class _ModelClient:
    seed = 0

    def __init__(self, content):
        self._content = content
        self.calls = 0
        self.kwargs = None

    async def call(self, model_key, messages, **kwargs):
        self.calls += 1
        self.kwargs = kwargs
        msg = types.SimpleNamespace(content=self._content, reasoning=None)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])


def _judge(content: str, *, salvage: bool = False):
    stage = JudgeStage(
        _ModelClient(content), "m/judge", guided=True, version="agent_v7",
        salvage_truncated_json=salvage,
        sampling={"temperature": 0.0},
    )
    return asyncio.run(
        stage.run(
            [{"role": "user", "content": "list files"}],
            "en",
            "=== Model 1 ===\n\ncalling bash\n",
            extra_render={"panel_tool_calls": '=== glm ===\n[{"function": {"name": "bash"}}]'},
        ),
    )


def test_tools_or_fc_task_type_are_agentic():
    tools = [{"type": "function", "function": {"name": "bash"}}]
    assert is_agentic_request(tools, TaskType.code) is True
    assert is_agentic_request(None, TaskType.function_calling) is True
    assert is_agentic_request(None, TaskType.multi_turn_agent) is True
    assert is_agentic_request(None, TaskType.code) is False
    assert is_agentic_request([], TaskType.math) is False
    assert is_agentic_request(None, None) is False


def test_resolve_keeps_v7_without_tools():
    spec = RouteSpec(
        policy="VerifiableAdaptiveFullColloquiumLarge",
        prompt_version="v6",
        writer_prompt_version="v7",
        agent_prompt_version="agent_v7",
        agent_writer_prompt_version="agent_v7",
        panel_guided_json=True,
    )
    resolved = resolve_route_prompts(spec, tools=None, task_type=TaskType.math)
    assert resolved.agentic is False
    assert resolved.prompt_version == "v6"
    assert resolved.writer_prompt_version == "v7"
    assert resolved.panel_guided_json is True
    assert resolved.panel_tool_calls_as_text is False


def test_resolve_switches_agent_pack_when_tools_present():
    spec = RouteSpec(
        policy="VerifiableAdaptiveFullColloquiumLarge",
        prompt_version="v6",
        writer_prompt_version="v7",
        agent_prompt_version="agent_v7",
        panel_guided_json=True,
    )
    tools = [{"type": "function", "function": {"name": "bash"}}]
    resolved = resolve_route_prompts(spec, tools=tools, task_type=TaskType.code)
    assert resolved.agentic is True
    assert resolved.prompt_version == "agent_v7"
    assert resolved.writer_prompt_version == "agent_v7"
    assert resolved.panel_guided_json is False
    assert resolved.panel_tool_calls_as_text is True
    assert resolved.judge_guided_json is True


def test_resolve_noop_without_agent_prompt_version():
    spec = RouteSpec(
        policy="VerifiableAdaptiveFullColloquiumLarge",
        prompt_version="v6",
        writer_prompt_version="v7",
    )
    tools = [{"type": "function", "function": {"name": "bash"}}]
    resolved = resolve_route_prompts(spec, tools=tools, task_type=TaskType.code)
    assert resolved.agentic is False
    assert resolved.prompt_version == "v6"


def test_judge_agent_passes_full_json_to_writer():
    packed = _judge(json.dumps(_AGENT_JSON))
    data = json.loads(packed)
    assert data["recommendation"] == "emit bash"
    assert data["tool_call_reviews"][0]["name"] == "bash"
    assert data["final_answer"] == ""


def test_judge_agent_empty_fails():
    with pytest.raises(JudgeFailed):
        _judge("{}")


def test_judge_agent_schema_is_agent_output():
    stage = JudgeStage(_ModelClient("{}"), "m/judge", guided=True, version="agent_v7")
    assert stage._schema_for_version() is JudgeAgentOutput


def test_assemble_proposed_tool_calls():
    answers = [
        PanelMemberAnswer(
            model_key="glm",
            final_answer="calling bash",
            tool_calls=[{"function": {"name": "bash", "arguments": '{"command": "ls"}'}}],
        ),
        PanelMemberAnswer(model_key="qwen", final_answer="wait", tool_calls=None),
    ]
    text = PanelStage.assemble_proposed_tool_calls(answers)
    assert "=== glm ===" in text
    assert "bash" in text
    assert "qwen" not in text
    assert PanelStage.assemble_proposed_tool_calls([]) == "(none)"


def test_serialize_namespace_tool_calls():
    tc = types.SimpleNamespace(
        id="call_1",
        type="function",
        function=types.SimpleNamespace(name="bash", arguments='{"command": "ls"}'),
    )
    dumped = serialize_message_tool_calls([tc])
    assert dumped[0]["function"]["name"] == "bash"


@pytest.mark.parametrize("stage,lang", [
    ("panel", "en"), ("panel", "ru"),
    ("judge", "en"), ("judge", "ru"),
    ("writer", "en"), ("writer", "ru"),
])
def test_agent_v7_prompts_exist(stage, lang):
    text = load_prompt("full_colloquium", stage, lang, "agent_v7")
    assert text.strip()
    if stage == "judge":
        assert "{panel_text}" in text
        assert "{panel_tool_calls}" in text
    if stage == "writer":
        assert "{judge_analysis_text}" in text


def test_agent_yaml_loads_and_wires_pack():
    cfg = ColloquiumSwarmConfig(**yaml.safe_load(_YAML.read_text()))
    for route in (Route.simple, Route.complex):
        spec = cfg.routes[route]
        assert spec.agent_prompt_version == "agent_v7"
        assert spec.agent_writer_prompt_version == "agent_v7"
        assert spec.writer_prompt_version in ("v7", "simple_v7")
    assert cfg.routes[Route.trivial].agent_prompt_version is None
    assert cfg.routes[Route.complex].writer_prompt_version == "v7"


def test_route_spec_agent_fields_default_none():
    spec = RouteSpec(policy="full_colloquium", prompt_version="v6")
    assert spec.agent_prompt_version is None
    assert spec.agent_writer_prompt_version is None
