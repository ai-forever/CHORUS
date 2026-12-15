"""Панелист, отдавший нативный tool_call вместо текста."""

from __future__ import annotations

import asyncio
import types

import pytest

from colloquium.configs.config import PanelMemberSpec, RouteSpec
from colloquium.stages.panel import PanelStage


def _tool_call(name: str, arguments: str):
    """Форма ответа vLLM: choices[0].message.tool_calls[i].function.{name,arguments}."""
    return types.SimpleNamespace(function=types.SimpleNamespace(name=name, arguments=arguments))


class _ModelClient:
    """Роутер-заглушка: отдаёт заранее заданное message, вызовы не делает."""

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
    """Прогнать стадию и вернуть роутер-заглушку: в ``calls`` лежат kwargs запроса."""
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
    """По умолчанию (флаг выключен) пустой content отбрасывается, даже если вызов есть."""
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
    """Ответ БЕЗ вызова флаг не трогает ни в одном положении — дописывать нечего."""
    for flag in (False, True):
        answers = _run(tool_calls_as_text=flag, content="Ответ: x = 0.85 и x = -2.35")
        assert len(answers) == 1
        assert answers[0].final_answer == "Ответ: x = 0.85 и x = -2.35"


def test_default_ignores_tool_call_next_to_text():
    """Дефолт: при непустом тексте вызов инструмента не передаётся."""
    answers = _run(tool_calls_as_text=False, content="Сейчас позову решатель.",
                   tool_calls=[_tool_call("solve_quadratic_equation", '{"a": 2}')])
    assert answers[0].final_answer == "Сейчас позову решатель."


def test_tool_call_appended_to_text_answer():
    """Есть и текст, и вызов — нужны ОБА."""
    answers = _run(tool_calls_as_text=True, content="Сейчас позову решатель.",
                   tool_calls=[_tool_call("solve_quadratic_equation", '{"a": 2}')])
    final = answers[0].final_answer
    assert "Сейчас позову решатель." in final
    assert "solve_quadratic_equation(a=2)" in final


def test_broken_arguments_do_not_crash():
    """Модель отдаёт arguments строкой; невалидный JSON не должен ронять стадию."""
    answers = _run(tool_calls_as_text=True, tool_calls=[_tool_call("f", "{не json")])
    assert len(answers) == 1
    assert "f(" in answers[0].final_answer


def test_flag_switches_tool_choice_to_auto():
    """Ключевое: без "auto" сервер не отдаёт tool_calls и дописывать нечего."""
    assert _model_client(tool_calls_as_text=False).calls[0][1]["tool_choice"] == "none"
    assert _model_client(tool_calls_as_text=True).calls[0][1]["tool_choice"] == "auto"


def test_no_parser_gets_none_even_under_flag():
    """Сервер без tool-парсера: "auto" ему просить НЕЛЬЗЯ ни при каком флаге."""
    for flag in (False, True):
        model_client = _model_client(tool_calls_as_text=flag, auto_ok=False, content="ответ")
        assert model_client.calls[0][1]["tool_choice"] == "none"


def test_tool_choice_omitted_without_tools():
    """Без ``tools`` поле не шлём вовсе — иначе валидатор протокола vLLM отдаёт 400."""
    for flag in (False, True):
        model_client = _model_client(tool_calls_as_text=flag, content="ответ", tools=None)
        assert model_client.calls[0][1]["tool_choice"] is None


def test_route_default_is_off():
    """Поле по умолчанию False → YAML без него поведения не меняют."""
    spec = RouteSpec(policy="full_colloquium", prompt_version="simple_v4")
    assert spec.panel_tool_calls_as_text is False
    assert spec.agent_prompt_version is None


@pytest.mark.parametrize("empty", [None, []])
def test_no_tool_calls_still_dropped(empty):
    assert _run(tool_calls_as_text=True, tool_calls=empty) == []
