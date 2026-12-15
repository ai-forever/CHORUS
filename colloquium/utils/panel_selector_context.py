"""Deterministic summary of the request context for the LLM expert selector."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence


def _as_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return []


def _tool_name(tool: Any) -> Optional[str]:
    if not isinstance(tool, dict):
        return None
    if isinstance(tool.get("name"), str) and tool["name"].strip():
        return tool["name"].strip()
    fn = tool.get("function")
    if isinstance(fn, dict) and isinstance(fn.get("name"), str) and fn["name"].strip():
        return fn["name"].strip()
    return None


def _tool_names(tools: Optional[Sequence[Any]], *, limit: int = 24) -> List[str]:
    names: List[str] = []
    seen = set()
    for tool in _as_list(tools):
        name = _tool_name(tool)
        if not name or name in seen:
            continue
        seen.add(name)
        names.append(name)
        if len(names) >= limit:
            break
    return names


def _message_has_tool_calls(message: Dict[str, Any]) -> bool:
    if message.get("tool_calls"):
        return True
    fn_call = message.get("function_call")
    return isinstance(fn_call, dict) and bool(fn_call)


def build_panel_selector_context_summary(
    messages: Optional[Sequence[Dict[str, Any]]] = None,
    tools: Optional[Sequence[Any]] = None,
    *,
    lang: str = "en",
) -> str:
    """Build a short block of facts about the request modality (tools / multi-turn)."""
    msgs = [m for m in _as_list(messages) if isinstance(m, dict)]
    tool_list = _as_list(tools)
    names = _tool_names(tool_list)

    n_user = sum(1 for m in msgs if m.get("role") == "user")
    n_assistant = sum(1 for m in msgs if m.get("role") == "assistant")
    n_tool = sum(1 for m in msgs if m.get("role") in ("tool", "function"))
    n_total = len(msgs)

    prior_tool_calls = any(
        m.get("role") == "assistant" and _message_has_tool_calls(m) for m in msgs
    )
    prior_tool_results = n_tool > 0
    tools_available = len(tool_list) > 0

    if tools_available and (prior_tool_calls or prior_tool_results or n_user >= 2):
        modality = "multi_turn_tools"
    elif tools_available:
        modality = "tool_calling"
    else:
        modality = "no_tools"

    if lang == "ru":
        lines = [
            "# Контекст запроса (распознан парсером, не моделью)",
            f"tools_available: {'yes' if tools_available else 'no'}",
            f"tool_count: {len(tool_list)}",
            f"tool_names: {', '.join(names) if names else '(none)'}",
            f"dialogue_messages: {n_total}",
            f"user_turns: {n_user}",
            f"assistant_turns: {n_assistant}",
            f"tool_result_messages: {n_tool}",
            f"prior_tool_calls: {'yes' if prior_tool_calls else 'no'}",
            f"prior_tool_results: {'yes' if prior_tool_results else 'no'}",
            f"suggested_modality: {modality}",
            "",
            "Интерпретация suggested_modality:",
            "- tool_calling — в запросе есть tools; предпочитай function_calling, даже если тема math/code/science.",
            "- multi_turn_tools — tools + история/уже были tool-вызовы; предпочитай multi_turn_agents, иначе function_calling.",
            "- no_tools — tools нет; math/code/science_qa/knowledge/instructive_task = ответ из памяти/рассуждения.",
        ]
    else:
        lines = [
            "# Request context (parsed deterministically, not by a model)",
            f"tools_available: {'yes' if tools_available else 'no'}",
            f"tool_count: {len(tool_list)}",
            f"tool_names: {', '.join(names) if names else '(none)'}",
            f"dialogue_messages: {n_total}",
            f"user_turns: {n_user}",
            f"assistant_turns: {n_assistant}",
            f"tool_result_messages: {n_tool}",
            f"prior_tool_calls: {'yes' if prior_tool_calls else 'no'}",
            f"prior_tool_results: {'yes' if prior_tool_results else 'no'}",
            f"suggested_modality: {modality}",
            "",
            "How to read suggested_modality:",
            "- tool_calling — tools are present; prefer function_calling even if the topic looks like math/code/science.",
            "- multi_turn_tools — tools plus dialogue/prior tool use; prefer multi_turn_agents, else function_calling.",
            "- no_tools — no tools; math/code/science_qa/knowledge/instructive_task mean solve from memory/reasoning.",
        ]
    return "\n".join(lines)
