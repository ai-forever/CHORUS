"""_heuristic_lang：按最后一条用户消息字母中西里尔字母的占比判断语言（阈值 0.10），
代码块不计入。"""

from __future__ import annotations

import pytest

from colloquium.stages.complexity_classifier import _heuristic_lang
from colloquium.utils.schemas import Lang


def _user(text):
    return [{"role": "system", "content": "Ты помощник."}, {"role": "user", "content": text}]


@pytest.mark.parametrize("text, lang", [
    ("Привет! Как дела?", Lang.ru),
    ("hi", Lang.en),
    # 带 LaTeX 的 MMLU-RU：西里尔字母占比约 0.46
    (r"Каковы размеры $\hat{u}^t \hat{u}$? A. T x k B. T x 1 C. k x 1 D. 1 x 1 Ответ:", Lang.ru),
    # GPQA："25°С" 中的 С 是西里尔字母：一个字母不会让请求变成俄语
    ("What is the correct answer to this question: We would like to dissolve (at 25°С) "
     "Fe(OH)3 in 100 cm3 total volume. What is the minimum volume of a 0.1 M acid needed?", Lang.en),
    # 智能体步骤：英文上下文加上几条俄语的智能体备注
    ("<dialog_history> " + "Precompute the CDF of several distributions and run tests. " * 40
     + "Все правки применены, теперь запускаю тесты.", Lang.en),
    # 俄语请求 + 一个长代码块：代码不计入
    ("Почини функцию, она падает на пустом списке:\n```python\n"
     + "def mean(xs):\n    return sum(xs) / len(xs)\n" * 30 + "```", Lang.ru),
    ("Почему `numpy.linalg.solve` падает с LinAlgError?", Lang.ru),
])
def test_share_threshold(text, lang):
    assert _heuristic_lang(_user(text)) is lang


def test_last_user_message_wins():
    msgs = [{"role": "user", "content": "Привет"}, {"role": "assistant", "content": "Hi"},
            {"role": "user", "content": "Now answer in English, please."}]
    assert _heuristic_lang(msgs) is Lang.en


def test_no_letters_and_no_user():
    assert _heuristic_lang(_user("2 + 2 = ?")) is Lang.en
    assert _heuristic_lang([{"role": "system", "content": "x"}]) is Lang.ru


def test_non_string_content_is_en():
    assert _heuristic_lang(_user([{"type": "text", "text": "Привет"}])) is Lang.en
