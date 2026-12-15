"""Writer stage: финальная модель, единственная, чей ответ видит пользователь."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from ..configs.config import CotMode
from ..utils.prompts_loader import load_prompt, render
from ..utils.model_client import ModelClient
from ..utils.schemas import (
    build_stage_messages,
    message_reasoning,
    promote_reasoning_to_content,
    text_size_fields,
    usage_fields,
)
from ..utils.tracer import Tracer

logger = logging.getLogger(__name__)

_STAGE = "writer"


class WriterStage:
    def __init__(self, model_client: ModelClient, model_key: str, *, policy: Optional[str],
                 version: Optional[str], lang: str = "ru",
                 reasoning: Optional[bool] = None,
                 cot: Optional[CotMode] = None,
                 strip_leading_newlines: bool = False,
                 promote_reasoning_with_tools: bool = True,
                 degraded_reason: Optional[str] = None,
                 tracer: Optional[Tracer] = None, request_id: str = ""):
        self._model_client = model_client
        self._model_key = model_key
        self._policy = policy
        self._version = version
        self._lang = lang
        self._reasoning = reasoning
        self._cot = cot
        self._strip_leading_newlines = strip_leading_newlines
        self._promote_reasoning_with_tools = promote_reasoning_with_tools
        self._degraded_reason = degraded_reason
        self._tracer = tracer
        self._request_id = request_id

    async def run(
        self,
        messages: List[Dict[str, Any]],
        *,
        request_sampling: Dict[str, Any],
        judge_analysis_text: Optional[str] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> Any:
        if self._version is None:
            call_messages = list(messages)
        else:
            template = load_prompt(self._policy, _STAGE, self._lang, self._version)
            prompt = (
                render(template, judge_analysis_text=judge_analysis_text)
                if judge_analysis_text is not None
                else template
            )
            call_messages = build_stage_messages(messages, prompt, merge_roles=False)
        ctk = None if self._reasoning is None else {"enable_thinking": self._reasoning}
        resp = await self._model_client.call(
            self._model_key,
            call_messages,
            sampling=request_sampling,
            chat_template_kwargs=ctk,
            tools=tools,
            tool_choice=tool_choice,
            extra_body=extra_body,  # None (по умолчанию) → не передаём; см. utils.schemas.writer_extra_body
            cot=self._cot,
        )
        msg = resp.choices[0].message
        if (self._promote_reasoning_with_tools or not tools) and promote_reasoning_to_content(resp):
            logger.info(
                "[writer] promoted reasoning→content (model=%s cot=%s finish=%s)",
                self._model_key, self._cot, resp.choices[0].finish_reason,
            )
            msg = resp.choices[0].message
        if (self._strip_leading_newlines
                and isinstance(msg.content, str) and msg.content.startswith("\n")):
            msg.content = msg.content.lstrip("\n")
        if self._tracer is not None:
            reasoning = message_reasoning(msg) or None
            content = msg.content
            self._tracer.writer(
                self._request_id, model_key=self._model_key, policy=self._policy,
                version=self._version, cot=self._cot,
                degraded_reason=self._degraded_reason,
                judge_analysis_text=judge_analysis_text,
                content=content,
                reasoning_content=reasoning,   # vLLM 0.23: msg.reasoning, см. message_reasoning
                **text_size_fields(content if isinstance(content, str) else None, reasoning),
                **usage_fields(resp),
                tool_calls=[tc.model_dump() for tc in (msg.tool_calls or [])] or None,
                finish_reason=resp.choices[0].finish_reason,
                usage=resp.usage.model_dump() if resp.usage else None,
            )
        return resp
