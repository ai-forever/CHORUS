"""ModelInferencePolicy: одна модель как есть, без вмешательства харнесса в её ответ."""

from __future__ import annotations

import logging
from typing import Any, Dict

from ..utils.schemas import (
    get_messages,
    get_tools,
    get_writer_sampling,
    message_reasoning,
    text_size_fields,
    usage_fields,
)
from ..utils.service_generation import service_generation_options
from .base import PipelinePolicy

logger = logging.getLogger(__name__)

_POLICY = "model_inference"

_CLIENT_CONTROL_FIELDS = (
    "chat_template_kwargs", "reasoning_effort", "reasoning", "thinking", "enable_thinking",
    "extra_body", "temperature", "top_p", "top_k", "min_p", "presence_penalty",
    "frequency_penalty", "repetition_penalty", "seed", "stop",
)


class ModelInferencePolicy(PipelinePolicy):
    async def run(self, request: Dict[str, Any]) -> Dict[str, Any]:
        model_key = self.deps.role_key("writer")
        tools = get_tools(request)
        spec = self.deps.route_spec
        # writer_cot_without_tools: служебный запрос агента (без tools) — свой cot-профиль.
        cot = spec.writer_cot_without_tools if (not tools and spec.writer_cot_without_tools) else spec.writer_cot
        # Только длина/stop клиента; temperature и прочее — из cot-профиля (use_client_sampling=False).
        sampling = get_writer_sampling(
            request,
            use_client_sampling=self.deps.config.client_sampling_enabled,
            default_max_tokens=self.deps.config.writer_default_max_tokens,
        )
        resp = await self.deps.model_client.call(
            model_key,
            get_messages(request),
            sampling=sampling,
            tools=tools,
            tool_choice=request.get("tool_choice"),
            cot=cot,
        )
        service_options = service_generation_options()
        ignored = sorted(
            k for k in _CLIENT_CONTROL_FIELDS
            if request.get(k) is not None and k not in sampling and k not in service_options and not (k == "extra_body" and service_options)
        )
        max_tokens = service_options.get(
            "max_completion_tokens", service_options.get("max_tokens", sampling.get("max_tokens")),
        )
        if ignored:
            logger.debug("[model_inference] клиентские поля не переданы в модель: %s", ignored)
        msg = resp.choices[0].message
        content = msg.content
        reasoning = message_reasoning(msg) or None
        self.deps.tracer.writer(
            self.deps.request_id, model_key=model_key, policy=_POLICY, version=None, cot=cot,
            degraded_reason=None, judge_analysis_text=None,
            content=content,
            reasoning_content=reasoning,
            **text_size_fields(content if isinstance(content, str) else None, reasoning),
            **usage_fields(resp),
            tool_calls=[tc.model_dump() for tc in (msg.tool_calls or [])] or None,
            finish_reason=resp.choices[0].finish_reason,
            max_tokens=max_tokens,
            client_ignored_fields=ignored or None,
            usage=resp.usage.model_dump() if resp.usage else None,
        )
        return resp.model_dump()
