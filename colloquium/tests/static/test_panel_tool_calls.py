"""面板成员返回了原生 tool_call 而不是文本。"""

from __future__ import annotations

import asyncio
import types

import pytest

from colloquium.configs.config import PanelMemberSpec, RouteSpec
from colloquium.stages.panel import PanelStage


def _tool_call(name: str, arguments: str):
    """vLLM 回答的形态：choices[0].message.tool_calls[i].function.{name,arguments}。"""
    return types.SimpleNamespace(function=types.SimpleNamespace(name=name, arguments=arguments))


class _ModelClient:
    """ModelClient 桩：返回预设消息，不发起调用。"""

    def __init__(self, message, *, auto_ok: bool = True):
        self._message = message
        self._auto_ok = auto_ok
        self.calls = []

    def supports_auto_tool_choice(self, model_key):
        return self._auto_ok

    async def call(self, model_key, messages, **kwargs):
        self.calls.append((model_key, kwargs))
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=self._message)])


_TOOLS = [{"type": "function", "function": {"name": "solve_quadratic_equation"}}]


def _model_client(*, tool_calls_as_text: bool, content: str = "", tool_calls=None, tools=_TOOLS,
            auto_ok: bool = True):
    """运行该阶段并返回 expert selector 桩：``calls`` 中保存请求的 kwargs。"""
    msg = types.SimpleNamespace(content=content, reasoning=None, tool_calls=tool_calls)
    model_client = _ModelClient(msg, auto_ok=auto_ok)
    stage = PanelStage(
        model_client, [PanelMemberSpec(model_key="m/writer-co-located")],
        guided=False, version="simple_v4", tool_calls_as_text=tool_calls_as_text,
    )
    model_client.answers = asyncio.run(
        stage.run([{"role": "user", "content": "2x²+3x-4=0"}], "ru", tools=tools),
    )
    return model_client


def _run(*, tool_calls_as_text: bool, content: str = "", tool_calls=None):
    return _model_client(tool_calls_as_text=tool_calls_as_text, content=content,
                   tool_calls=tool_calls).answers


def test_default_drops_tool_call_answer():
    """默认（标志关闭）：即使有调用，空 content 也会被丢弃。"""
    answers = _run(tool_calls_as_text=False,
                   tool_calls=[_tool_call("solve_quadratic_equation", '{"a": 2, "b": 3, "c": -4}')])
    assert answers == []


def test_flag_keeps_tool_call_as_answer():
    answers = _run(tool_calls_as_text=True,
                   tool_calls=[_tool_call("solve_quadratic_equation", '{"a": 2, "b": 3, "c": -4}')])
    assert len(answers) == 1
    final = answers[0].final_answer
    assert "solve_quadratic_equation(" in final
    for part in ("a=2", "b=3", "c=-4"):
        assert part in final.replace(" ", ""), final
    assert answers[0].tool_calls
    assert answers[0].tool_calls[0]["function"]["name"] == "solve_quadratic_equation"


def test_text_answer_unaffected_by_flag():
    """该标志在两种位置下都不影响【不带】调用的回答：没有可追加的内容。"""
    for flag in (False, True):
        answers = _run(tool_calls_as_text=flag, content="Answer: x = 0.85 and x = -2.35")
        assert len(answers) == 1
        assert answers[0].final_answer == "Answer: x = 0.85 and x = -2.35"


def test_default_ignores_tool_call_next_to_text():
    """默认：文本非空时，工具调用不会被传递。"""
    answers = _run(tool_calls_as_text=False, content="Calling the solver now.",
                   tool_calls=[_tool_call("solve_quadratic_equation", '{"a": 2}')])
    assert answers[0].final_answer == "Calling the solver now."


def test_tool_call_appended_to_text_answer():
    """既有文本又有调用：两者【都】需要。"""
    answers = _run(tool_calls_as_text=True, content="Calling the solver now.",
                   tool_calls=[_tool_call("solve_quadratic_equation", '{"a": 2}')])
    final = answers[0].final_answer
    assert "Calling the solver now." in final
    assert "solve_quadratic_equation(a=2)" in final


def test_broken_arguments_do_not_crash():
    """模型以字符串返回参数；无效的 JSON 不能让该阶段崩溃。"""
    answers = _run(tool_calls_as_text=True, tool_calls=[_tool_call("f", "{not json")])
    assert len(answers) == 1
    assert "f(" in answers[0].final_answer


def test_flag_switches_tool_choice_to_auto():
    """关键点：没有 "auto"，服务器不会返回 tool_calls，也就没有可追加的内容。"""
    assert _model_client(tool_calls_as_text=False).calls[0][1]["tool_choice"] == "none"
    assert _model_client(tool_calls_as_text=True).calls[0][1]["tool_choice"] == "auto"


def test_no_parser_gets_none_even_under_flag():
    """对没有 tool parser 的服务器【绝不能】请求 "auto"，无论标志如何。"""
    for flag in (False, True):
        model_client = _model_client(tool_calls_as_text=flag, auto_ok=False, content="answer")
        assert model_client.calls[0][1]["tool_choice"] == "none"


def test_tool_choice_omitted_without_tools():
    """没有 ``tools`` 时完全不发送该字段，否则 vLLM 协议校验器会返回 400。"""
    for flag in (False, True):
        model_client = _model_client(tool_calls_as_text=flag, content="answer", tools=None)
        assert model_client.calls[0][1]["tool_choice"] is None


def test_route_default_is_off():
    """该字段默认为 False → 不含该字段的 YAML 文件行为不变。"""
    spec = RouteSpec(policy="full_colloquium", prompt_version="simple_v4")
    assert spec.panel_tool_calls_as_text is False
    assert spec.agent_prompt_version is None


@pytest.mark.parametrize("empty", [None, []])
def test_no_tool_calls_still_dropped(empty):
    assert _run(tool_calls_as_text=True, tool_calls=empty) == []
