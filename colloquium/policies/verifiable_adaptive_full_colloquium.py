"""VerifiableAdaptiveFullColloquium: route × verifiability → adaptive panel/judge/writer."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from ..configs.config import PanelMemberSpec, RouteSpec
from ..stages.judge import JudgeFailed, JudgeStage
from ..stages.panel import PanelStage
from ..stages.structured_panel_selector import StructuredPanelSelectorStage
from ..stages.writer import WriterStage
from ..utils.agentic import resolve_route_prompts
from ..utils.schemas import (
    Route,
    assistant_response_is_empty,
    get_messages,
    get_request_sampling,
    get_tools,
    last_user_query,
    promote_reasoning_to_content,
    writer_extra_body,
)
from ..utils.schemas import get_writer_sampling
from ..utils.server_gate import ServerUnavailable
from .base import PipelinePolicy

logger = logging.getLogger(__name__)

_POLICY = "full_colloquium"  # panel/judge/writer prompts live under full_colloquium/


def _resolve_judge_guided(spec: RouteSpec, *, default: bool) -> bool:
    if spec.judge_guided_json is not None:
        return bool(spec.judge_guided_json)
    return default


_COT_BUDGET_MIN = 8192
_COT_BUDGET_CAP = 16384


def _ensure_cot_budget(
    sampling: Dict[str, Any],
    *,
    minimum: int = _COT_BUDGET_MIN,
    cap: int = _COT_BUDGET_CAP,
) -> Dict[str, Any]:
    """For cot=on expert_as_final: thinking + final do not fit into a short max_tokens."""
    out = dict(sampling)
    cur = out.get("max_tokens")
    try:
        cur_i = int(cur) if cur is not None else 0
    except (TypeError, ValueError):
        cur_i = 0
    out["max_tokens"] = min(max(cur_i, minimum), cap)
    return out


class VerifiableAdaptiveFullColloquium(PipelinePolicy):
    async def run(self, request: Dict[str, Any]) -> Dict[str, Any]:
        messages = get_messages(request)
        tools = get_tools(request)
        spec = self.deps.route_spec
        lang = self.deps.lang
        route = self.deps.complexity_classifier_result.route
        enforced = self.deps.enforced_sampling

        if self.deps.config.panel_selector is None:
            raise ValueError(
                "VerifiableAdaptiveFullColloquium requires panel_selector "
                "(StructuredPanelSelector + emit_verifiability)",
            )
        selector_spec = self.deps.config.panel_selector
        if selector_spec.selector_class != "StructuredPanelSelector":
            raise ValueError(
                "VerifiableAdaptiveFullColloquium requires "
                "panel_selector.selector_class='StructuredPanelSelector'",
            )
        if not selector_spec.emit_verifiability:
            raise ValueError(
                "VerifiableAdaptiveFullColloquium requires "
                "panel_selector.emit_verifiability=true",
            )

        # Panel selector always resolves domain(+verifiable) via a top-1 lookup; k is filled in later.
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
            selected_count=1,
            messages=messages,
            tools=tools,
        )
        verifiable = bool(selector_output.verifiable)
        domain = selector_output.domain or panel_selector.fallback_domain
        k = selector_spec.selected_count
        logger.info(
            "[verifiable_adaptive] route=%s domain=%s verifiable=%s k=%d",
            route.value, domain, verifiable, k,
        )

        # --- branch table ---
        if route == Route.trivial or (route == Route.simple and verifiable):
            return await self._expert_as_final(
                request, selector_output.members, tools=tools,
            )

        if route == Route.simple and not verifiable:
            members = panel_selector.members_for_domain(domain, k)
            return await self._panel_judge_writer(
                request,
                members=members,
                panel_guided=spec.panel_guided_json,
                panel_version=spec.prompt_version or "simple_v4",
                judge_version=spec.simple_judge_version,
                judge_guided=_resolve_judge_guided(spec, default=False),
                assemble_priority=True,
                tools=tools,
                enforced=enforced,
            )

        if route == Route.complex and verifiable:
            members = panel_selector.members_for_domain(domain, 1)
            judge_version = spec.complex_verifiable_judge_version
            soft_critique = judge_version == "single_critique_v1"
            return await self._panel_judge_writer(
                request,
                members=members,
                panel_guided=spec.panel_guided_json,
                panel_version=spec.prompt_version or "v4",
                judge_version=judge_version,
                judge_guided=_resolve_judge_guided(spec, default=True),
                assemble_priority=soft_critique,
                tools=tools,
                enforced=enforced,
            )

        # complex + non-verifiable (and any odd fallback)
        members = panel_selector.members_for_domain(domain, k)
        return await self._panel_judge_writer(
            request,
            members=members,
            panel_guided=spec.panel_guided_json,
            panel_version=spec.prompt_version or "v4",
            judge_version=spec.complex_judge_version or spec.prompt_version or "v4",
            judge_guided=_resolve_judge_guided(spec, default=True),
            assemble_priority=False,
            tools=tools,
            enforced=enforced,
        )

    async def _expert_as_final(
        self,
        request: Dict[str, Any],
        members: List[PanelMemberSpec],
        *,
        tools: Optional[List[Dict[str, Any]]],
    ) -> Dict[str, Any]:
        """The top-1 expert answers directly (with tools), no judge and no writer rewrite."""
        if not members:
            logger.warning("[verifiable_adaptive] no expert → degrade to writer-only")
            return await self._writer_only(request, reason="expert_as_final: empty expert list")

        expert = members[0]
        sampling = get_writer_sampling(
            request,
            use_client_sampling=self.deps.config.client_sampling_enabled,
            default_max_tokens=self.deps.config.writer_default_max_tokens,
        )
        if expert.cot == "on":
            sampling = _ensure_cot_budget(sampling)

        async def _call(sampling_params: Dict[str, Any]) -> Any:
            writer = WriterStage(
                self.deps.model_client,
                expert.model_key,
                policy="expert_as_final",
                version=None,
                lang=self.deps.lang,
                cot=expert.cot,
                strip_leading_newlines=self.deps.route_spec.writer_strip_leading_newlines,
                tracer=self.deps.tracer,
                request_id=self.deps.request_id,
            )
            return await writer.run(
                get_messages(request),
                request_sampling=sampling_params,
                tools=tools,
                tool_choice=request.get("tool_choice"),
                extra_body=writer_extra_body(request, self.deps.config),
            )

        resp = await _call(sampling)
        if promote_reasoning_to_content(resp):
            logger.info(
                "[verifiable_adaptive] expert_as_final: promoted reasoning→content "
                "(model=%s cot=%s)",
                expert.model_key, expert.cot,
            )

        if assistant_response_is_empty(resp):
            finish = None
            try:
                finish = resp.choices[0].finish_reason
            except (AttributeError, IndexError, TypeError):
                pass
            if finish == "length" and expert.cot == "on":
                retry_sampling = _ensure_cot_budget(
                    sampling, minimum=_COT_BUDGET_CAP, cap=_COT_BUDGET_CAP,
                )
                logger.warning(
                    "[verifiable_adaptive] expert_as_final empty after length "
                    "(model=%s cot=on) → retry same expert max_tokens=%s",
                    expert.model_key, retry_sampling.get("max_tokens"),
                )
                resp = await _call(retry_sampling)
                if promote_reasoning_to_content(resp):
                    logger.info(
                        "[verifiable_adaptive] expert_as_final retry: "
                        "promoted reasoning→content (model=%s)",
                        expert.model_key,
                    )

        if assistant_response_is_empty(resp):
            logger.error(
                "[verifiable_adaptive] expert_as_final: empty answer after promote and retry "
                "(model=%s cot=%s) → failing the request instead of returning a placeholder",
                expert.model_key, expert.cot,
            )
            raise RuntimeError(
                f"expert_as_final: empty response from {expert.model_key} "
                f"(cot={expert.cot}) after reasoning promote and retry",
            )

        return resp.model_dump()

    async def _panel_judge_writer(
        self,
        request: Dict[str, Any],
        *,
        members: List[PanelMemberSpec],
        panel_guided: bool,
        panel_version: str,
        judge_version: str,
        judge_guided: bool,
        assemble_priority: bool,
        tools: Optional[List[Dict[str, Any]]],
        enforced: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        messages = get_messages(request)
        spec = self.deps.route_spec
        lang = self.deps.lang
        resolved = resolve_route_prompts(
            spec,
            tools=tools,
            task_type=self.deps.complexity_classifier_result.task_type,
        )
        if resolved.agentic:
            panel_guided = resolved.panel_guided_json
            panel_version = resolved.prompt_version
            judge_version = resolved.prompt_version
            judge_guided = True
            writer_version = resolved.writer_prompt_version
        else:
            writer_version = spec.writer_prompt_version

        panel = PanelStage(
            self.deps.model_client, members,
            guided=panel_guided, version=panel_version,
            tool_calls_as_text=resolved.panel_tool_calls_as_text,
            reasoning_fallback=spec.panel_reasoning_fallback,
            seed=self.deps.config.seed,
            sampling_override=enforced,
            tracer=self.deps.tracer, request_id=self.deps.request_id,
        )
        answers = await panel.run(messages, lang, tools=tools)
        if not answers:
            logger.warning("[verifiable_adaptive] empty panel → degrade to writer-only")
            return await self._writer_only(request, reason="panel: no answers at all")

        # Keep the expert selector's priority order (Model 1 = top-1).
        by_key = {a.model_key: a for a in answers}
        ordered = [by_key[m.model_key] for m in members if m.model_key in by_key]
        if not ordered:
            ordered = answers
        panel_text = (
            panel.assemble_priority(ordered)
            if assemble_priority
            else panel.assemble(ordered)
        )

        judge = JudgeStage(
            self.deps.model_client, self.deps.role_key("judge"),
            guided=judge_guided, version=judge_version,
            salvage_truncated_json=spec.judge_salvage_truncated_json or resolved.agentic,
            reasoning_fallback=spec.judge_reasoning_fallback,
            reasoning_effort=spec.judge_reasoning_effort,
            sampling=spec.resolve_judge_sampling(enforced),
            tracer=self.deps.tracer, request_id=self.deps.request_id,
        )
        extra_render = None
        if resolved.agentic:
            extra_render = {
                "panel_tool_calls": panel.assemble_proposed_tool_calls(ordered),
            }
        try:
            analysis_text = await judge.run(
                messages, lang, panel_text, tools=tools, extra_render=extra_render,
            )
        except ServerUnavailable:
            logger.error("[verifiable_adaptive] judge server is unavailable → failing the request "
                         "instead of degrading")
            raise
        except (JudgeFailed, Exception) as exc:
            logger.warning("[verifiable_adaptive] judge failed (%s) → degrade", exc)
            return await self._writer_only(request, reason=f"judge: {type(exc).__name__}: {exc}")

        writer = WriterStage(
            self.deps.model_client, self.deps.role_key("writer"),
            policy=_POLICY, version=writer_version, lang=lang,
            reasoning=spec.writer_reasoning, cot=spec.writer_cot,
            strip_leading_newlines=spec.writer_strip_leading_newlines,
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
        """Degradation: the writer answers straight from the history. ``reason`` → traces/writer.jsonl
        (see FullColloquiumPolicy._writer_only: quality vs infrastructure is told apart
        by the reason, not by policy=None alone)."""
        writer = WriterStage(
            self.deps.model_client, self.deps.role_key("writer"),
            policy=None, version=None,
            reasoning=self.deps.route_spec.writer_reasoning,
            cot=self.deps.route_spec.writer_cot,
            strip_leading_newlines=self.deps.route_spec.writer_strip_leading_newlines,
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
