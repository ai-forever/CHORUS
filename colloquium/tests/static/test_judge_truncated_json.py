"""judge 因 token 上限在 JSON 中间被截断。"""

from __future__ import annotations

import asyncio
import types

import pytest

from colloquium.configs.config import RouteSpec
from colloquium.stages.judge import JudgeFailed, JudgeStage
from colloquium.utils.schemas import parse_json_lenient, parse_json_truncated

# 在 final_answer 中间截断：正是 trace 中看到的情况。
TRUNCATED = (
    '{"consensus": "both models solve it via the discriminant", '
    '"contradictions": "", "partial_coverage": "", "unique_insights": "", '
    '"blind_spots": "", "final_answer": "Calling solve_quadratic_equation(a=2, b=3'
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
        sampling={"temperature": 0.0},   # greedy → 一次尝试，重试不影响计数
    )
    return asyncio.run(stage.run([{"role": "user", "content": "2x²+3x-4=0"}], "ru", ""))


def test_lenient_parser_does_not_handle_truncation():
    """测试前提：普通解析在这里确实无能为力（否则就不需要这个标志）。"""
    assert parse_json_lenient(TRUNCATED) is None


def test_default_still_fails():
    """默认（标志关闭）：被截断的 JSON 视为 judge 失败。"""
    with pytest.raises(JudgeFailed):
        _run(TRUNCATED, salvage=False)


def test_salvage_returns_truncated_final_answer():
    final = _run(TRUNCATED, salvage=True)
    assert final.startswith("Calling solve_quadratic_equation(a=2, b=3")


def test_salvage_keeps_earlier_fields():
    """补全整个对象，而不是用正则抽取单个字段。"""
    data = parse_json_truncated(TRUNCATED)
    assert data["consensus"] == "both models solve it via the discriminant"
    assert data["blind_spots"] == ""


def test_valid_json_unaffected_by_flag():
    whole = '{"consensus": "c", "contradictions": "", "partial_coverage": "", '\
            '"unique_insights": "", "blind_spots": "", "final_answer": "x = 0.85"}'
    for flag in (False, True):
        assert _run(whole, salvage=flag) == "x = 0.85"


@pytest.mark.parametrize("text, expected_tail", [
    # 在转义序列中间截断：闭合引号不能补全一个被破坏的转义对
    (r'{"final_answer": "line with a break\\', "line with a break"),
    (r'{"final_answer": "unicode \u04', "unicode"),
    # 在下一个字段的键中截断：回退到最后一个逗号，最终答案已经完整
    ('{"final_answer": "done", "extra', "done"),
    # 未闭合的嵌套括号
    ('{"final_answer": "done", "items": [1, 2', "done"),
])
def test_salvage_edge_cases(text, expected_tail):
    data = parse_json_truncated(text)
    assert data is not None, text
    assert data.get("final_answer", "").strip().startswith(expected_tail)


@pytest.mark.parametrize("junk", ["", "   ", "not json at all", "[1, 2, 3]"])
def test_salvage_rejects_junk(junk):
    assert parse_json_truncated(junk) is None


def test_salvage_of_unsalvageable_still_fails():
    """在 final_answer 之前截断：对象被补全，但没有最终答案 → 失败。"""
    with pytest.raises(JudgeFailed):
        _run('{"consensus": "the panel agrees that', salvage=True)


def test_route_default_is_off():
    assert RouteSpec(policy="full_colloquium",
                     prompt_version="v4").judge_salvage_truncated_json is False
