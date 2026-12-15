"""TrivialPolicy: a direct writer call, no panel and no judge."""

from __future__ import annotations

from typing import Any, Dict

from ..stages.writer import WriterStage
from ..utils.schemas import (
    get_messages, get_request_sampling, get_tools, get_writer_sampling, writer_extra_body,
)
from .base import PipelinePolicy


_POLICY = "trivial"


class TrivialPolicy(PipelinePolicy):
    async def run(self, request: Dict[str, Any]) -> Dict[str, Any]:
        messages = get_messages(request)
        version = self.deps.route_spec.writer_prompt_version
        tools = get_tools(request)
        spec = self.deps.route_spec
        # writer_cot_without_tools: an agent service request (no tools) gets its own cot profile.
        cot = spec.writer_cot_without_tools if (not tools and spec.writer_cot_without_tools) else spec.writer_cot
        writer = WriterStage(
            self.deps.model_client,
            self.deps.role_key("writer"),
            policy=_POLICY,
            version=version,
            lang=self.deps.lang,
            reasoning=self.deps.route_spec.writer_reasoning,
            cot=cot,
            strip_leading_newlines=self.deps.route_spec.writer_strip_leading_newlines,
            promote_reasoning_with_tools=self.deps.route_spec.writer_promote_reasoning_with_tools,
            tracer=self.deps.tracer,
            request_id=self.deps.request_id,
        )
        writer_sampling = get_writer_sampling(
            request,
            use_client_sampling=self.deps.config.client_sampling_enabled,
            default_max_tokens=self.deps.config.writer_default_max_tokens,
        )
        resp = await writer.run(
            messages,
            request_sampling=writer_sampling,
            tools=tools,
            tool_choice=request.get("tool_choice"),
            extra_body=writer_extra_body(request, self.deps.config),
        )
        return resp.model_dump()
