"""FullColloquiumPolicy: expert selector (optional) → panel → judge → writer."""

from __future__ import annotations

import logging
from typing import Any, Dict

from ..stages.judge import JudgeFailed, JudgeStage
from ..stages.panel import PanelStage
from ..stages.structured_panel_selector import StructuredPanelSelectorStage
from ..stages.writer import WriterStage
from ..utils.agentic import resolve_route_prompts
from ..utils.schemas import (
    get_messages,
    get_request_sampling,
    get_tools,
    last_user_query,
    get_writer_sampling,
    writer_extra_body,
)
from ..utils.server_gate import ServerUnavailable
from .base import PipelinePolicy

logger = logging.getLogger(__name__)

_POLICY = "full_colloquium"


class FullColloquiumPolicy(PipelinePolicy):
    async def run(self, request: Dict[str, Any]) -> Dict[str, Any]:
        messages = get_messages(request)
        tools = get_tools(request)
        spec = self.deps.route_spec
        lang = self.deps.lang
        resolved = resolve_route_prompts(
            spec,
            tools=tools,
            task_type=self.deps.complexity_classifier_result.task_type,
        )

        enforced = self.deps.enforced_sampling

        panel_members = spec.panel
        if self.deps.config.panel_selector is not None:
            selector_spec = self.deps.config.panel_selector
            panel_selector = StructuredPanelSelectorStage(
                self.deps.model_client,
                selector_spec,
                spec.panel,
                seed=self.deps.config.seed,
                tracer=self.deps.tracer,
            )
            selector_output = await panel_selector.run(
                self.deps.complexity_classifier_result,
                last_user_query(messages),
                request_id=self.deps.request_id,
                messages=messages,
                tools=tools,
            )
            panel_members = selector_output.members

        # -- PANEL --
        panel = PanelStage(
            self.deps.model_client, panel_members,
            guided=resolved.panel_guided_json, version=resolved.prompt_version,
            tool_calls_as_text=resolved.panel_tool_calls_as_text,
            reasoning_fallback=spec.panel_reasoning_fallback,
            seed=self.deps.config.seed,
            sampling_override=enforced,
            tracer=self.deps.tracer, request_id=self.deps.request_id,
        )
        answers = await panel.run(messages, lang, tools=tools)
        if not answers:
            logger.warning("[full_colloquium] panel produced no answers → degrade to trivial writer")
            return await self._writer_only(request, reason="panel: no answers at all")
        panel_text = panel.assemble(answers)

        if resolved.judge_guided_json is not None:
            judge_guided = bool(resolved.judge_guided_json)
        else:
            judge_guided = not (resolved.prompt_version or "").startswith("simple")
        judge = JudgeStage(
            self.deps.model_client, self.deps.role_key("judge"),
            guided=judge_guided, version=resolved.prompt_version,
            salvage_truncated_json=spec.judge_salvage_truncated_json or resolved.agentic,
            reasoning_fallback=spec.judge_reasoning_fallback,
            reasoning_effort=spec.judge_reasoning_effort,
            sampling=spec.resolve_judge_sampling(enforced),
            tracer=self.deps.tracer, request_id=self.deps.request_id,
        )
        extra_render = None
        if resolved.agentic:
            extra_render = {
                "panel_tool_calls": panel.assemble_proposed_tool_calls(answers),
            }
        try:
            analysis_text = await judge.run(
                messages, lang, panel_text, tools=tools, extra_render=extra_render,
            )
        except ServerUnavailable:
            logger.error("[full_colloquium] judge server is unavailable → failing the request instead of degrading")
            raise
        except (JudgeFailed, Exception) as exc:
            logger.warning("[full_colloquium] judge failed (%s) → degrade to trivial writer", exc)
            return await self._writer_only(request, reason=f"judge: {type(exc).__name__}: {exc}")

        # -- WRITER --
        writer = WriterStage(
            self.deps.model_client, self.deps.role_key("writer"),
            policy=_POLICY, version=resolved.writer_prompt_version, lang=lang,
            reasoning=spec.writer_reasoning, cot=spec.writer_cot,
            strip_leading_newlines=spec.writer_strip_leading_newlines,
            promote_reasoning_with_tools=spec.writer_promote_reasoning_with_tools,
            tracer=self.deps.tracer, request_id=self.deps.request_id,
        )
        writer_sampling = get_writer_sampling(
            request,
            use_client_sampling=self.deps.config.client_sampling_enabled,
            default_max_tokens=self.deps.config.writer_default_max_tokens,
        )
        resp = await writer.run(
            messages,
            request_sampling=writer_sampling,
            judge_analysis_text=analysis_text,
            tools=tools,
            tool_choice=request.get("tool_choice"),
            extra_body=writer_extra_body(request, self.deps.config),
        )
        return resp.model_dump()

    async def _writer_only(self, request: Dict[str, Any], *, reason: str) -> Dict[str, Any]:
        """Degradation: the writer answers straight from the history (like trivial), without
        a stage prompt (policy=None), on its default or the user's system prompt.
        """
        writer = WriterStage(
            self.deps.model_client, self.deps.role_key("writer"),
            policy=None, version=None,  # degradation → no stage prompt, history as is
            reasoning=self.deps.route_spec.writer_reasoning,
            cot=self.deps.route_spec.writer_cot,
            strip_leading_newlines=self.deps.route_spec.writer_strip_leading_newlines,
            promote_reasoning_with_tools=self.deps.route_spec.writer_promote_reasoning_with_tools,
            degraded_reason=reason,
            tracer=self.deps.tracer, request_id=self.deps.request_id,
        )
        writer_sampling = get_writer_sampling(
            request,
            use_client_sampling=self.deps.config.client_sampling_enabled,
            default_max_tokens=self.deps.config.writer_default_max_tokens,
        )
        resp = await writer.run(
            get_messages(request),
            request_sampling=writer_sampling,
            tools=get_tools(request),
            tool_choice=request.get("tool_choice"),
            extra_body=writer_extra_body(request, self.deps.config),
        )
        return resp.model_dump()
