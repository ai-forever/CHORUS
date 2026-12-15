"""Судья, оборвавшийся по лимиту токенов посреди JSON."""

from __future__ import annotations

import asyncio
import types

import pytest

from colloquium.configs.config import RouteSpec
from colloquium.stages.judge import JudgeFailed, JudgeStage
from colloquium.utils.schemas import parse_json_lenient, parse_json_truncated

# Обрыв посреди final_answer — ровно то, что видно в трассах.
TRUNCATED = (
    '{"consensus": "обе модели решают через дискриминант", '
    '"contradictions": "", "partial_coverage": "", "unique_insights": "", '
    '"blind_spots": "", "final_answer": "Вызываю solve_quadratic_equation(a=2, b=3'
)


class _ModelClient:
    seed = 0

    def __init__(self, content):
        self._content = content
        self.calls = 0

    async def call(self, model_key, messages, **kwargs):
        self.calls += 1
        msg = types.SimpleNamespace(content=self._content, reasoning=None)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])


def _run(content: str, *, salvage: bool):
    stage = JudgeStage(
        _ModelClient(content), "m/judge", guided=True, version="v4",
        salvage_truncated_json=salvage,
        sampling={"temperature": 0.0},   # greedy → один attempt, retry не мешает счёту
    )
    return asyncio.run(stage.run([{"role": "user", "content": "2x²+3x-4=0"}], "ru", ""))


def test_lenient_parser_does_not_handle_truncation():
    """Предпосылка теста: обычный разбор тут действительно бессилен (иначе флаг был бы не нужен)."""
    assert parse_json_lenient(TRUNCATED) is None


def test_default_still_fails():
    """По умолчанию (флаг выключен) оборванный JSON — отказ судьи."""
    with pytest.raises(JudgeFailed):
        _run(TRUNCATED, salvage=False)


def test_salvage_returns_truncated_final_answer():
    final = _run(TRUNCATED, salvage=True)
    assert final.startswith("Вызываю solve_quadratic_equation(a=2, b=3")


def test_salvage_keeps_earlier_fields():
    """Достраиваем весь объект, а не выдираем одно поле регуляркой."""
    data = parse_json_truncated(TRUNCATED)
    assert data["consensus"] == "обе модели решают через дискриминант"
    assert data["blind_spots"] == ""


def test_valid_json_unaffected_by_flag():
    whole = '{"consensus": "c", "contradictions": "", "partial_coverage": "", '\
            '"unique_insights": "", "blind_spots": "", "final_answer": "x = 0.85"}'
    for flag in (False, True):
        assert _run(whole, salvage=flag) == "x = 0.85"


@pytest.mark.parametrize("text, expected_tail", [
    # обрыв на середине эскейпа: закрывающая кавычка не должна достроить битую пару
    (r'{"final_answer": "строка с переносом\\', "строка с переносом"),
    (r'{"final_answer": "юникод \u04', "юникод"),
    # обрыв в ключе следующего поля — откат к последней запятой, финал уже дописан
    ('{"final_answer": "готово", "extra', "готово"),
    # незакрытые вложенные скобки
    ('{"final_answer": "готово", "items": [1, 2', "готово"),
])
def test_salvage_edge_cases(text, expected_tail):
    data = parse_json_truncated(text)
    assert data is not None, text
    assert data.get("final_answer", "").strip().startswith(expected_tail)


@pytest.mark.parametrize("junk", ["", "   ", "не json вовсе", "[1, 2, 3]"])
def test_salvage_rejects_junk(junk):
    assert parse_json_truncated(junk) is None


def test_salvage_of_unsalvageable_still_fails():
    """Обрыв ДО final_answer: достроили объект, но финала в нём нет → отказ."""
    with pytest.raises(JudgeFailed):
        _run('{"consensus": "панель согласна, что', salvage=True)


def test_route_default_is_off():
    assert RouteSpec(policy="full_colloquium",
                     prompt_version="v4").judge_salvage_truncated_json is False
