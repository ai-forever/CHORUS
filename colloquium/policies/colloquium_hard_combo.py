"""ColloquiumHardComboPolicy: level 0 on turns with long calls, level 1 on the rest."""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, List, Optional

from ..stages.panel import PanelMemberAnswer, PanelStage
from ..utils.agentic import ResolvedRoutePrompts
from .colloquium_hard_native import ColloquiumHardNativePolicy


class ColloquiumHardComboPolicy(ColloquiumHardNativePolicy):
    async def _judge_turn(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        tool_choice: Any,
        panel: PanelStage,
        answers: List[PanelMemberAnswer],
        resolved: ResolvedRoutePrompts,
    ) -> Dict[str, Any]:
        longest = _longest_proposed_arguments(answers)
        self._trace_extra["longest_args_chars"] = longest
        if tools and longest >= self.deps.config.combo_review_min_args_chars:
            review = dataclasses.replace(
                resolved,
                prompt_version=self.deps.route_spec.agent_prompt_version,
                judge_guided_json=True,
                agentic=True,
            )
            return await self._review_turn(messages, tools, tool_choice, panel, answers, review)
        return await self._native_turn(messages, tools, tool_choice, panel, answers, resolved)


def _longest_proposed_arguments(answers: List[PanelMemberAnswer]) -> int:
    """Length (in characters) of the longest arguments among the panel's native calls; no calls → 0."""
    return max(
        (len(str((call.get("function") or {}).get("arguments") or ""))
         for answer in answers for call in (answer.tool_calls or [])),
        default=0,
    )
