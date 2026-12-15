"""Switching v7/simple_v7 → agent pack on tool-call / multi-turn / agent turns."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional

from ..configs.config import RouteSpec
from .schemas import is_agentic_request


@dataclass(frozen=True)
class ResolvedRoutePrompts:
    """Effective stage versions/flags after applying the agent pack."""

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
    """If the YAML sets ``agent_prompt_version`` and the turn is agentic → agent pack."""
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
        # The panelist's JSON grammar conflicts with native tool_calls.
        panel_guided_json=False,
        panel_tool_calls_as_text=True,
        judge_guided_json=True,
        agentic=True,
    )
