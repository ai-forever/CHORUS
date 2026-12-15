"""Judge-native stage: the judge gives the final answer (ColloquiumHardNativePolicy / ColloquiumHardComboPolicy)."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from ..configs.config import CotMode
from ..utils.prompts_loader import load_prompt
from ..utils.model_client import ModelClient
from ..utils.schemas import (
    assistant_response_is_empty,
    build_judge_messages,
    message_reasoning,
    text_size_fields,
)
from ..utils.tracer import Tracer
from .judge import JudgeFailed, _response_meta, is_greedy_sampling

logger = logging.getLogger(__name__)

_POLICY = "full_colloquium"
_STAGE = "judge"


class JudgeNativeStage:
    def __init__(
        self,
        model_client: ModelClient,
        model_key: str,
        *,
        version: str,
        reasoning_effort: Optional[str] = None,
        sampling: Optional[Dict[str, Any]] = None,
        cot: Optional[CotMode] = "on",
        tracer: Optional[Tracer] = None,
        request_id: str = "",
        panel_position: str = "head",
    ):
        self._model_client = model_client
        self._panel_position = panel_position
        self._model_key = model_key
        self._version = version
        self._reasoning_effort = reasoning_effort
        # Empty sampling → ModelClient.merge takes servers[].cot[on|off].sampling.
        self._sampling = sampling or {}
        self._cot = cot
        self._tracer = tracer
        self._request_id = request_id

    async def run(
        self,
        messages: List[Dict[str, Any]],
        lang: str,
        panel_text: str,
        panel_tool_calls: str,
        *,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
    ) -> Any:
        """The judge's vLLM answer (native tool_calls or text): this is what the policy returns to the client."""
        template = load_prompt(_POLICY, _STAGE, lang, self._version)
        call_messages = build_judge_messages(
            messages, template, {"panel_text": panel_text, "panel_tool_calls": panel_tool_calls},
            lang=lang, panel_position=self._panel_position, merge_roles=False,
        )
        ctk = {"reasoning_effort": self._reasoning_effort} if self._reasoning_effort else None

        max_attempts = 1 if is_greedy_sampling(self._sampling) else 2
        for attempt in range(max_attempts):
            # With the same seed a retry would give the same empty answer (ModelClient fixes the seed per call).
            seed = self._model_client.seed if attempt == 0 else self._model_client.seed + attempt
            resp = await self._model_client.call(
                self._model_key,
                call_messages,
                sampling=self._sampling or None,
                cot=self._cot,
                chat_template_kwargs=ctk,
                tools=tools,
                tool_choice=tool_choice if tools else None,
                seed=seed,
            )
            msg = resp.choices[0].message
            reasoning = message_reasoning(msg) or None
            content = msg.content if isinstance(msg.content, str) else None
            if content and "</think>" in content:
                # like PanelStage._strip_leaked_cot: cut at the FIRST </think>, the cut part is CoT
                cut = content.index("</think>") + len("</think>")
                reasoning = (reasoning or "") + content[:cut]
                content = content[cut:]
            if content is not None:
                msg.content = content.lstrip("\n")
            empty = assistant_response_is_empty(resp)
            meta = _response_meta(resp)
            meta["attempt"] = attempt
            meta["max_tokens"] = self._sampling.get("max_tokens")
            self._trace(msg.content, reasoning, panel_text, failed=empty,
                        reason="empty response" if empty else None, **meta)
            if not empty:
                return resp
            if attempt < max_attempts - 1:
                logger.info("[judge-native] empty answer (attempt %d/%d) → retry (non-greedy)",
                            attempt + 1, max_attempts)
        raise JudgeFailed("native judge returned neither text nor tool calls")

    def _trace(self, content, reasoning, panel_text, **fields) -> None:
        if self._tracer is not None:
            self._tracer.judge(
                self._request_id, model_key=self._model_key, mode="native",
                version=self._version, reasoning_effort=self._reasoning_effort,
                response_content=content, reasoning_content=reasoning,
                **text_size_fields(content if isinstance(content, str) else None, reasoning),
                panel_text=panel_text, **fields,
            )
