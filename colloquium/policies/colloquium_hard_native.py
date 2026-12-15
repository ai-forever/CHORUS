"""ColloquiumHardNativePolicy (уровень 1): panel (все кандидаты) → нативный судья, без JSON и сборки в коде."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from ..stages.judge import JudgeFailed
from ..stages.judge_native import JudgeNativeStage
from ..stages.panel import PanelMemberAnswer, PanelStage
from ..utils.agentic import ResolvedRoutePrompts
from ..utils.server_gate import ServerUnavailable
from .colloquium_hard import NATIVE, ColloquiumHardPolicy

logger = logging.getLogger(__name__)


class ColloquiumHardNativePolicy(ColloquiumHardPolicy):
    def _prompts(self, tools: Optional[List[Dict[str, Any]]]) -> ResolvedRoutePrompts:
        """Один пакет на все ходы: панель — plain text (+ native-вызовы при tools), судья — нативный."""
        return ResolvedRoutePrompts(
            prompt_version=self.deps.route_spec.prompt_version,
            writer_prompt_version=None,
            panel_guided_json=False,
            panel_tool_calls_as_text=True,
            judge_guided_json=None,
            agentic=bool(tools),
        )

    async def _judge_turn(
        self, messages, tools, tool_choice, panel, answers, resolved,
    ) -> Dict[str, Any]:
        return await self._native_turn(messages, tools, tool_choice, panel, answers, resolved)

    async def _native_turn(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        tool_choice: Any,
        panel: PanelStage,
        answers: List[PanelMemberAnswer],
        resolved: ResolvedRoutePrompts,
    ) -> Dict[str, Any]:
        """Уровень 1: судья сам отдаёт нативные вызовы или текст, ответ уходит клиенту как есть."""
        spec = self.deps.route_spec
        judge = JudgeNativeStage(
            self.deps.model_client, self.deps.role_key("judge"),
            version=resolved.prompt_version,
            reasoning_effort=spec.judge_reasoning_effort,
            sampling=self._judge_sampling(),
            tracer=self.deps.tracer, request_id=self.deps.request_id,
            panel_position=getattr(self.deps.config, "judge_panel_position", "head"),
        )
        try:
            resp = await judge.run(
                messages, self.deps.lang, panel.assemble(answers),
                panel.assemble_labelled_tool_calls(answers),
                tools=tools, tool_choice=tool_choice,
            )
        except ServerUnavailable:
            logger.error("[colloquium_hard_native] сервер судьи недоступен → роняю запрос, а не деградирую")
            raise
        except (JudgeFailed, Exception) as exc:
            logger.warning("[colloquium_hard_native] judge failed (%s) → ответ панелиста", exc)
            return self._panel_response(
                answers, resolved, tool_choice, judge_mode=NATIVE,
                reason=f"judge: {type(exc).__name__}: {exc}",
            )
        if resp.choices[0].finish_reason == "length":
            # Текст или вызов оборван по max_tokens — дописать его некому, целый ответ панелиста лучше.
            reason = "judge: ответ обрезан по max_tokens"
            logger.warning("[colloquium_hard_native] %s → ответ панелиста", reason)
            return self._panel_response(answers, resolved, tool_choice, judge_mode=NATIVE, reason=reason)

        out = resp.model_dump()
        choice = out["choices"][0]
        message = choice["message"]
        if getattr(self.deps.config, "judge_tools_from_panel", False):
            off_panel = _off_panel_names(message.get("tool_calls") or [], answers)
            if off_panel:
                judged = _names(message.get("tool_calls") or [])
                ranked = sorted(answers, key=lambda a: -len(_names(a.tool_calls or []) & judged))
                reason = f"judge: не из панели {sorted(off_panel)}"
                logger.info("[colloquium_hard_native] %s → ответ панелиста", reason)
                return self._panel_response(ranked, resolved, tool_choice, judge_mode=NATIVE, reason=reason)
        skipped: List[str] = []
        if message.get("tool_calls"):
            message["tool_calls"] = self._cap_tool_calls(message["tool_calls"], skipped)
        self._trace_response(
            source="judge", judge_mode=NATIVE, resolved=resolved,
            content=message.get("content"), tool_calls=message.get("tool_calls") or [],
            finish_reason=choice.get("finish_reason"), skipped_calls=skipped,
        )
        return out


_TEXT = "<text>"   # ответ текстом, без вызовов


def _names(calls: List[Dict[str, Any]]) -> set:
    names = {(call.get("function") or {}).get("name") for call in calls}
    return names or {_TEXT}


def _off_panel_names(judge_calls: List[Dict[str, Any]], answers: List[PanelMemberAnswer]) -> set:
    """judge_tools_from_panel: функции судьи, которых не предлагал ни один панелист. Ответ текстом —
    тоже «функция»: судья ответил текстом, хотя все панелисты звали инструменты, — это его ход."""
    allowed = set().union(*(_names(a.tool_calls or []) for a in answers))
    return _names(judge_calls) - allowed
