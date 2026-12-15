"""Structured-output schemas, enums and small request helpers."""

from __future__ import annotations

import json
import re
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field




class Route(str, Enum):
    """Pipeline route chosen by the complexity_classifier."""

    trivial = "trivial"
    simple = "simple"
    complex = "complex"


class Lang(str, Enum):
    """Language the system answers in (selects the bilingual panel/judge prompts)."""

    ru = "ru"
    en = "en"


class TaskType(str, Enum):
    """Task type the complexity_classifier emits with v2/v4/v5 prompts and later."""

    function_calling = "function_calling"
    multi_turn_agent = "multi_turn_agent"
    mcq = "mcq"
    code = "code"
    math = "math"
    factoid = "factoid"
    reasoning_story = "reasoning_story"
    format_constrained = "format_constrained"
    general = "general"


AGENTIC_TASK_TYPES = frozenset({
    TaskType.function_calling,
    TaskType.multi_turn_agent,
})




class ComplexityClassifierOutput(BaseModel):
    """ComplexityClassifier output (guided_json). One short call to the main model."""

    reasoning: str = Field(
        ..., description="Краткое рассуждение: что это за запрос и какой путь ему нужен.",
    )
    route: Route = Field(..., description="Маршрут пайплайна для этого запроса.")
    language: Lang = Field(..., description="Язык, на котором писать ответ пользователю.")


class ComplexityClassifierOutputTyped(BaseModel):
    """ComplexityClassifier output for prompts that describe ``task_type`` (v2/v4/v5/…)."""

    reasoning: str = Field(
        ..., description="Краткое рассуждение (1–2 предложения): что это за запрос и какой путь ему нужен.",
    )
    task_type: TaskType = Field(..., description="Тип задачи (влияет на выбор маршрута).")
    route: Route = Field(..., description="Маршрут пайплайна для этого запроса.")
    language: Lang = Field(..., description="Язык, на котором писать ответ пользователю.")


def complexity_classifier_output_model(task_type: bool) -> type[BaseModel]:
    """ComplexityClassifier guided_json schema."""
    return ComplexityClassifierOutputTyped if task_type else ComplexityClassifierOutput


class PanelAnalysis(BaseModel):
    """Analytical part of a panelist's answer (complex path): its "thinking" before the
    final answer (CoT under a grammar). It does NOT go to the judge: the judge sees only the panelists'
    final_answer. So we keep only what actually improves their final_answer.
    Field descriptions stay in Russian: they are part of the measured schema."""

    key_arguments: str = Field(..., description="Основные доводы по вопросу.")
    uncertainties: str = Field(
        ...,
        description="Где можешь ошибаться; ограничения; что требует проверки или внешних "
                    "данных (актуальные факты, числа, источники), которых у тебя нет.",
    )
    alternative_perspectives: str = Field(
        ..., description="Иные точки зрения; почему кто-то может не согласиться.",
    )


class PanelOutput(BaseModel):
    """Structured panelist output on the complex path. ``final_answer`` comes last."""

    analysis: PanelAnalysis
    final_answer: str = Field(..., description="Итоговый ответ панелиста, основанный на analysis.")


class JudgeOutput(BaseModel):
    """Structured judge output (complex). Fields go in "analysis → synthesis" order; final_answer comes last."""

    consensus: str = Field(..., description="Пункты согласия панели (более надёжные).")
    contradictions: str = Field(..., description="Основные разногласия и какая позиция обоснованнее.")
    partial_coverage: str = Field(..., description="Аспекты, рассмотренные лишь частью моделей.")
    unique_insights: str = Field(..., description="Ценные идеи, высказанные одной моделью.")
    blind_spots: str = Field(..., description="Важное, что не рассмотрел никто.")
    final_answer: str = Field(..., description="Целостный синтез — не повтор одной из моделей.")


class JudgeSimpleOutput(BaseModel):
    """Structured judge output on the simple path: the judge is a summarizer without critique."""

    final_answer: str = Field(..., description="Сводный ответ, собранный из лучшего в ответах панели.")


class JudgeSingleCritiqueOutput(BaseModel):
    """Review of one expert answer (complex + verifiable)."""

    flaws: str = Field(..., description="Слабые места / ошибки в ответе эксперта.")
    fixes: str = Field(..., description="Конкретные исправления слабых мест.")
    final_answer: str = Field(..., description="Исправленный черновик ответа пользователю.")


class JudgeToolCallReview(BaseModel):
    """Review of one tool call proposed by the panel (or by the judge itself)."""

    source_model: str = Field(
        ...,
        description="model_key панелиста, предложившего вызов, либо 'judge' если вызов добавлен судьёй.",
    )
    name: str = Field(..., description="Имя функции из объявленных tools.")
    arguments: str = Field(..., description="Аргументы вызова строкой JSON.")
    verdict: str = Field(
        ...,
        description="keep | drop | fix | add — оставить, отбросить, поправить аргументы, или добавить пропущенный вызов.",
    )
    review: str = Field(..., description="Кратко: почему такой вердикт.")
    fixed_arguments: str = Field(
        "",
        description="Если verdict=fix — исправленные аргументы строкой JSON. Иначе пустая строка.",
    )


class JudgeAgentOutput(BaseModel):
    """Structured judge output on the agent/tool-call/multi-turn path."""

    overview: str = Field(..., description="Что панелисты предложили и нужен ли вызов на этом ходе.")
    tool_call_reviews: List[JudgeToolCallReview] = Field(
        ...,
        description="Ревью каждого предложенного вызова; можно добавить пропущенный с verdict=add.",
    )
    recommendation: str = Field(
        ...,
        description="Какие вызовы writer должен сделать (имена и порядок) либо 'answer in text'.",
    )
    final_answer: str = Field(
        ...,
        description="Текст пользователю, если на этом ходе НЕ нужно звать инструменты; иначе пустая строка.",
    )


class DomainVerifiabilityOutput(BaseModel):
    """StructuredPanelSelector output with emit_verifiability=True."""

    domain: str = Field(..., description="Ключ области из domain_rankings.")
    verifiable: bool = Field(
        ...,
        description="True если у задачи есть проверяемый правильный ответ / жёсткий критерий.",
    )




def guided_json_schema(model: type[BaseModel]) -> Dict[str, Any]:
    """JSON Schema for vLLM ``extra_body={"guided_json": ...}``."""
    return model.model_json_schema()


def parse_json_lenient(text: str) -> Optional[Dict[str, Any]]:
    """Tolerant parsing of a model's JSON answer."""
    if not text:
        return None
    text = text.strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except (ValueError, TypeError):
        pass
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            return obj if isinstance(obj, dict) else None
        except (ValueError, TypeError):
            return None
    return None


def parse_json_truncated(text: str) -> Optional[Dict[str, Any]]:
    """Complete TRUNCATED JSON: close the string and any unclosed brackets."""
    if not text:
        return None
    s = text.strip()
    start = s.find("{")
    if start < 0:
        return None
    s = s[start:]

    stack: List[str] = []
    in_string = False
    escape = False
    # (cut position, what to close with) for rollback: the slice s[:cut] is a syntactically whole prefix.
    safe: Optional[tuple] = None
    for i, ch in enumerate(s):
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
            safe = (i + 1, "".join(reversed(stack)))   # an empty container is a valid prefix
        elif ch in "}]":
            if stack:
                stack.pop()
        elif ch == ",":
            safe = (i, "".join(reversed(stack)))       # all pairs before the comma are complete

    candidates = []
    if in_string or stack:
        head = s
        if in_string:
            head = re.sub(r"(?<!\\)\\u[0-9a-fA-F]{0,3}$", "", head)
            if (len(head) - len(head.rstrip("\\"))) % 2:
                head = head[:-1]
            head += '"'
        candidates.append(head + "".join(reversed(stack)))
    if safe is not None:
        candidates.append(s[:safe[0]].rstrip().rstrip(",") + safe[1])
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except (ValueError, TypeError):
            continue
        if isinstance(obj, dict):
            return obj
    return None




def get_messages(request: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Full message history of the request (all stages see multi-turn)."""
    return list(request.get("messages") or [])


def get_tools(request: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
    """The request's native ``tools`` field (or None)."""
    return request.get("tools")


def serialize_message_tool_calls(tool_calls: Any) -> Optional[List[Dict[str, Any]]]:
    """Native ``message.tool_calls`` (vLLM objects or dicts) → a list of dicts for JSON/traces."""
    if not tool_calls:
        return None
    out: List[Dict[str, Any]] = []
    for tc in tool_calls:
        if isinstance(tc, dict):
            out.append(tc)
            continue
        fn = getattr(tc, "function", None)
        entry: Dict[str, Any] = {
            "id": getattr(tc, "id", None),
            "type": getattr(tc, "type", None) or "function",
        }
        if fn is not None:
            entry["function"] = {
                "name": getattr(fn, "name", None),
                "arguments": getattr(fn, "arguments", None),
            }
        out.append(entry)
    return out or None


def is_agentic_request(
    tools: Optional[List[Dict[str, Any]]],
    task_type: Optional[Any] = None,
) -> bool:
    """Tool-call / multi-turn / agent turn: there are ``tools`` OR the complexity_classifier said FC/MTA."""
    if tools:
        return True
    if task_type is None:
        return False
    value = task_type.value if isinstance(task_type, TaskType) else str(task_type)
    return value in {t.value for t in AGENTIC_TASK_TYPES}


def last_user_query(messages: List[Dict[str, Any]]) -> str:
    """Text of the last user message: goes to the panel LLM expert selector as {user_query}."""
    for message in reversed(messages):
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            text_parts = [
                part.get("text", "")
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            ]
            return "\n".join(part for part in text_parts if part)
        return str(content or "")
    return ""


def get_request_id(request: Dict[str, Any]) -> str:
    """Request ID for merging traces: from the request (id/request_id), otherwise uuid4."""
    rid = request.get("id") or request.get("request_id")
    if rid:
        return str(rid)
    import uuid
    return uuid.uuid4().hex


def writer_extra_body(request: Dict[str, Any], config: Any) -> Optional[Dict[str, Any]]:
    """Per-call extra_body for the writer from the incoming request: the client's ``response_format``,
    only with ``config.forward_client_response_format`` (default False → None)."""
    if not getattr(config, "forward_client_response_format", False):
        return None
    response_format = request.get("response_format")
    if response_format is None:
        return None
    return {"response_format": response_format}


def get_request_sampling(request: Dict[str, Any]) -> Dict[str, Any]:
    """Sampling parameters of the incoming request: ONLY the writer inherits them."""
    keys = ("temperature", "top_p", "top_k", "max_tokens", "presence_penalty",
            "frequency_penalty", "repetition_penalty", "min_p", "stop")
    return {k: request[k] for k in keys if request.get(k) is not None}


def get_writer_sampling(
    request: Dict[str, Any],
    *,
    use_client_sampling: bool,
    default_max_tokens: int = 8192,
) -> Dict[str, Any]:
    """Sampling for the writer."""
    client_sampling = get_request_sampling(request)
    if use_client_sampling:
        out = dict(client_sampling)
    else:
        out = {k: v for k, v in client_sampling.items() if k == "max_tokens"}
    if "max_tokens" not in out:
        out["max_tokens"] = int(default_max_tokens)
    return out


def message_reasoning(msg: Any) -> str:
    """Get the CoT from a chat message. The field name depends on the vLLM version/parser."""
    for field in ("reasoning", "reasoning_content"):
        value = getattr(msg, field, None)
        if value and isinstance(value, str):
            return value.strip()
    return ""


def assistant_response_is_empty(resp: Any) -> bool:
    """True if there is nothing to return to the client: no text and no tool_calls."""
    try:
        msg = resp.choices[0].message
    except (AttributeError, IndexError, TypeError):
        return True
    content = getattr(msg, "content", None)
    has_text = isinstance(content, str) and bool(content.strip())
    has_tools = bool(getattr(msg, "tool_calls", None))
    return not has_text and not has_tools


def promote_reasoning_to_content(resp: Any) -> bool:
    """If content/tool_calls are empty but reasoning is present, lift it into content."""
    if not assistant_response_is_empty(resp):
        return False
    try:
        msg = resp.choices[0].message
    except (AttributeError, IndexError, TypeError):
        return False
    reasoning = message_reasoning(msg)
    if not reasoning:
        return False
    msg.content = reasoning
    return True


def text_size_fields(
    content: Optional[str],
    reasoning: Optional[str],
) -> Dict[str, int]:
    """Text lengths for traces (diagnostics; for FLOPs use ``usage_fields``)."""
    c = len(content or "")
    r = len(reasoning or "")
    return {"response_chars": c, "reasoning_chars": r, "total_chars": c + r}


def usage_fields(resp: Any) -> Dict[str, Optional[int]]:
    """Tokens from ``resp.usage``: the single trace contract for FLOPs."""
    usage = getattr(resp, "usage", None) if resp is not None else None
    if usage is None:
        return {
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
            "cached_tokens": None,
        }
    details = getattr(usage, "prompt_tokens_details", None)
    return {
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "total_tokens": getattr(usage, "total_tokens", None),
        "cached_tokens": getattr(details, "cached_tokens", None) if details is not None else None,
    }


_USER_SYSTEM_SEPARATOR = (
    "\n\n---\n"
    "Ниже — системные инструкции из исходного запроса пользователя. Считай их контекстом "
    "о намерении, тоне и формате ответа. Твоя основная задача — та, что описана выше; "
    "следуй пользовательским инструкциям настолько, насколько они ей не противоречат.\n"
    "---\n\n"
)


_SYSTEM_ROLES = ("system", "developer_system")


def _merge_consecutive_roles(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Merge consecutive messages of the same role into one (joined with a newline)."""
    out: List[Dict[str, Any]] = []
    for msg in messages:
        if out and out[-1].get("role") == msg.get("role"):
            prev = str(out[-1].get("content") or "")
            cur = str(msg.get("content") or "")
            out[-1]["content"] = (prev + "\n" + cur).strip() if (prev or cur) else ""
        else:
            out.append(dict(msg))
    return out


def build_stage_messages(
    messages: List[Dict[str, Any]], stage_prompt: Optional[str],
    *, merge_roles: bool = True,
) -> List[Dict[str, Any]]:
    """Build messages for a stage call, putting the stage prompt as the FIRST system block."""
    if stage_prompt is None:
        return list(messages)

    incoming_system = [
        str(m.get("content") or "").strip()
        for m in messages
        if m.get("role") in _SYSTEM_ROLES and str(m.get("content") or "").strip()
    ]
    rest = [m for m in messages if m.get("role") not in _SYSTEM_ROLES]
    if merge_roles:
        rest = _merge_consecutive_roles(rest)

    system_content = stage_prompt
    if incoming_system:
        system_content += _USER_SYSTEM_SEPARATOR + "\n\n---\n\n".join(incoming_system)
    return [{"role": "system", "content": system_content}, *rest]


# Position of the panel answers in the judge prompt (ColloquiumHardSwarmConfig.judge_panel_position).
PANEL_HEAD = "head"
PANEL_TAIL = "tail"

_PANEL_TAIL_FRAME = {
    "en": "Expert proposals for this turn (input for you as the judge, not a message from the user; "
          "the user's request is in the dialogue above):",
    "ru": "Предложения экспертов на этот ход (вход для тебя как судьи, а не сообщение пользователя; "
          "запрос пользователя — в диалоге выше):",
}
_PANEL_TAIL_LAYOUT = {
    "en": "Layout of this request: the dialogue comes next (with the client's own system instructions, "
          "if any). The PANEL ANSWERS and PANEL TOOL CALLS blocks come at the very end, after the "
          "dialogue, starting with the line \"{frame}\" Everything from that line on is your input as "
          "the judge, not part of the dialogue: the task and the reply language come from the dialogue, "
          "never from that block.",
    "ru": "Как устроен этот запрос: дальше идёт диалог (с собственными системными инструкциями "
          "клиента, если они есть). Блоки ОТВЕТЫ ПАНЕЛИ и ВЫЗОВЫ ПАНЕЛИ — в самом конце, после диалога, "
          "начиная со строки «{frame}». Всё начиная с этой строки — вход для тебя как судьи, а не часть "
          "диалога: задача и язык ответа берутся из диалога, а не из этого блока.",
}


def split_panel_tail(template: str) -> Tuple[str, str]:
    """Judge prompt → (static part, tail with the panel blocks)."""
    lines = template.split("\n")
    idx = next((i for i, line in enumerate(lines) if "{panel_text}" in line), None)
    if idx is None:
        raise ValueError("judge prompt has no {panel_text}: cannot move panel answers to the tail")
    start = idx - 1 if idx > 0 and lines[idx - 1].strip() else idx
    static, tail = "\n".join(lines[:start]).rstrip(), "\n".join(lines[start:]).strip()
    if "{panel_" in static:
        raise ValueError("judge prompt has {panel_*} placeholders before {panel_text}: "
                         "they must all be in the tail for judge_panel_position=tail")
    return static, tail


def build_judge_messages(
    messages: List[Dict[str, Any]],
    template: str,
    render_kwargs: Dict[str, Any],
    *,
    lang: str,
    panel_position: str = PANEL_HEAD,
    merge_roles: bool = True,
) -> List[Dict[str, Any]]:
    """Judge messages."""
    def fill(text: str) -> str:
        for key, value in render_kwargs.items():
            text = text.replace("{" + key + "}", str(value))
        return text

    if panel_position == PANEL_HEAD:
        return build_stage_messages(messages, fill(template), merge_roles=merge_roles)
    if panel_position != PANEL_TAIL:
        raise ValueError(f"judge_panel_position={panel_position!r}: expected 'head' or 'tail'")
    static, tail = split_panel_tail(template)
    lang_key = str(getattr(lang, "value", lang))
    if lang_key not in _PANEL_TAIL_FRAME:
        lang_key = "en"
    frame = _PANEL_TAIL_FRAME[lang_key]
    static = f"{static}\n\n{_PANEL_TAIL_LAYOUT[lang_key].format(frame=frame)}"
    out = build_stage_messages(messages, static, merge_roles=merge_roles)
    content = f"{frame}\n\n{fill(tail)}"
    last = out[-1] if out else None
    if merge_roles and last is not None and last.get("role") == "user" and isinstance(last.get("content"), str):
        # strict templates (merge_roles) do not accept user, user in a row
        out[-1] = {**last, "content": f"{last['content']}\n\n{content}"}
    else:
        out.append({"role": "user", "content": content})
    return out
