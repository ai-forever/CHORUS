"""在工具调用 / 多轮 / 智能体回合中切换 v7/simple_v7 → 智能体提示词组。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional

from ..configs.config import RouteSpec
from .schemas import is_agentic_request


@dataclass(frozen=True)
class ResolvedRoutePrompts:
    """应用智能体提示词组后各阶段实际使用的版本/开关。"""

    prompt_version: Optional[str]
    writer_prompt_version: Optional[str]
    panel_guided_json: bool
    panel_tool_calls_as_text: bool
    judge_guided_json: Optional[bool]
    agentic: bool


def resolve_route_prompts(
    spec: RouteSpec,
    *,
    tools: Optional[List[Any]] = None,
    task_type: Optional[Any] = None,
) -> ResolvedRoutePrompts:
    """YAML 中设置了 ``agent_prompt_version`` 且该回合属于智能体回合 → 使用智能体提示词组。"""
    agentic = bool(spec.agent_prompt_version) and is_agentic_request(tools, task_type)
    if not agentic:
        return ResolvedRoutePrompts(
            prompt_version=spec.prompt_version,
            writer_prompt_version=spec.writer_prompt_version,
            panel_guided_json=spec.panel_guided_json,
            panel_tool_calls_as_text=spec.panel_tool_calls_as_text,
            judge_guided_json=spec.judge_guided_json,
            agentic=False,
        )
    writer_ver = spec.agent_writer_prompt_version or spec.agent_prompt_version
    return ResolvedRoutePrompts(
        prompt_version=spec.agent_prompt_version,
        writer_prompt_version=writer_ver,
        # 面板成员的 JSON 语法约束与原生 tool_calls 冲突。
        panel_guided_json=False,
        panel_tool_calls_as_text=True,
        judge_guided_json=True,
        agentic=True,
    )
