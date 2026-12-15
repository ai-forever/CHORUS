"""Judge stage: one judge call (gpt-oss-20b) over the panel answers."""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

from ..configs.config import CotMode
from ..utils.prompts_loader import load_prompt
from ..utils.model_client import ModelClient
from ..utils.schemas import (
    JudgeAgentOutput,
    JudgeOutput,
    JudgeSimpleOutput,
    JudgeSingleCritiqueOutput,
    build_judge_messages,
    guided_json_schema,
    message_reasoning,
    parse_json_lenient,
    parse_json_truncated,
    serialize_message_tool_calls,
    text_size_fields,
    usage_fields,
)
from ..utils.tracer import Tracer

logger = logging.getLogger(__name__)

_POLICY = "full_colloquium"
_STAGE = "judge"


class JudgeFailed(Exception):
    """The judge gave no valid answer → the policy degrades to trivial."""


def _response_meta(resp: Any) -> Dict[str, Any]:
    """finish_reason / token usage / tool_calls for the judge trace."""
    meta: Dict[str, Any] = {
        "finish_reason": None,
        "tool_calls": None,
        **usage_fields(resp),
    }
    try:
        choice = resp.choices[0]
    except (AttributeError, IndexError, TypeError):
        return meta
    meta["finish_reason"] = getattr(choice, "finish_reason", None)
    msg = getattr(choice, "message", None)
    if msg is not None:
        meta["tool_calls"] = serialize_message_tool_calls(getattr(msg, "tool_calls", None))
    return meta


def is_greedy_sampling(sampling: Dict[str, Any]) -> bool:
    """Effectively deterministic sampling → repeating the same request gives the same
    output, so a retry on an empty answer is pointless. Greedy if ANY of these holds:
    """
    temp = sampling.get("temperature")
    if temp is not None and float(temp) == 0.0:
        return True
    top_k = sampling.get("top_k")
    if top_k is not None and int(top_k) == 1:
        return True
    top_p = sampling.get("top_p")
    if top_p is not None and float(top_p) <= 0.01:
        return True
    return False


class JudgeStage:
    def __init__(
        self,
        model_client: ModelClient,
        model_key: str,
        *,
        guided: bool,
        version: str,
        salvage_truncated_json: bool = False,
        reasoning_fallback: bool = False,
        reasoning_effort: Optional[str] = None,
        sampling: Optional[Dict[str, Any]] = None,
        cot: Optional[CotMode] = "on",
        tracer: Optional["Tracer"] = None,
        request_id: str = "",
        panel_position: str = "head",
    ):
        self._model_client = model_client
        self._model_key = model_key
        self._panel_position = panel_position
        self._guided = guided
        self._version = version
        self._salvage_truncated_json = salvage_truncated_json
        self._reasoning_fallback = reasoning_fallback
        self._reasoning_effort = reasoning_effort
        # Empty sampling → ModelClient.merge takes servers[].cot[on|off].sampling.
        self._sampling = sampling or {}
        self._cot = cot
        self._tracer = tracer
        self._request_id = request_id
        self.last_meta: Dict[str, Any] = {}

    def _is_greedy(self) -> bool:
        """A retry on an empty answer is pointless with greedy sampling (see is_greedy_sampling)."""
        return is_greedy_sampling(self._sampling)

    async def run(
        self,
        messages: List[Dict[str, Any]],
        lang: str,
        panel_text: str,
        *,
        tools: Optional[List[Dict[str, Any]]] = None,
        extra_render: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Returns the text for the writer (final_answer, packed single_critique or agent JSON)."""
        template = load_prompt(_POLICY, _STAGE, lang, self._version)
        render_kwargs = {"panel_text": panel_text, **(extra_render or {})}
        call_messages = build_judge_messages(
            messages, template, render_kwargs, lang=lang, panel_position=self._panel_position,
        )

        schema = self._schema_for_version()
        ctk = {"reasoning_effort": self._reasoning_effort} if self._reasoning_effort else None
        guided_schema = guided_json_schema(schema) if self._guided else None

        max_attempts = 1 if self._is_greedy() else 2
        last_exc: Optional[JudgeFailed] = None
        for attempt in range(max_attempts):
            seed = self._model_client.seed if attempt == 0 else self._model_client.seed + attempt
            resp = await self._model_client.call(
                self._model_key,
                call_messages,
                sampling=self._sampling or None,
                cot=self._cot,
                guided_json=guided_schema,
                chat_template_kwargs=ctk,
                tools=tools,
                tool_choice="none" if tools else None,
                seed=seed,
            )
            msg = resp.choices[0].message
            content = msg.content or ""
            reasoning = message_reasoning(msg) or None
            meta = _response_meta(resp)
            meta["attempt"] = attempt
            meta["max_tokens"] = self._sampling.get("max_tokens")
            self.last_meta = meta
            try:
                return self._extract(content, reasoning, panel_text, call_meta=meta)
            except JudgeFailed as exc:
                last_exc = exc
                if attempt < max_attempts - 1:
                    logger.info("[judge] %s (attempt %d/%d) → retry (non-greedy)",
                                exc, attempt + 1, max_attempts)
        assert last_exc is not None
        raise last_exc

    def _schema_for_version(self):
        if self._version.startswith("simple"):
            return JudgeSimpleOutput
        if self._version.startswith("single_critique"):
            return JudgeSingleCritiqueOutput
        if self._version.startswith("agent"):
            return JudgeAgentOutput
        return JudgeOutput

    def _source_text(self, content: str, reasoning: Optional[str]) -> str:
        """Text to parse. By default only content. With the
        ``judge_reasoning_fallback`` flag: empty content → take reasoning (harmony
        sometimes empties the final channel and the whole answer stays in the CoT)."""
        text = (content or "").strip()
        if text or not self._reasoning_fallback:
            return text
        return (reasoning or "").strip()

    def _extract(
        self,
        content: str,
        reasoning: Optional[str],
        panel_text: str,
        *,
        call_meta: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Extract the payload for the writer; empty/broken → JudgeFailed."""
        text = self._source_text(content, reasoning)
        meta = call_meta or {}

        if self._version.startswith("simple"):
            # plain-text judge (simple): return the text as is
            if not text:
                self._trace(content, reasoning, panel_text, analysis_text=None,
                            failed=True, reason="empty content", **meta)
                raise JudgeFailed("judge returned empty content")
            self._trace(content, reasoning, panel_text, analysis_text=text,
                        failed=False, **meta)
            return text

        if self._version.startswith("agent"):
            data = parse_json_lenient(text) if text else None
            packed = self._pack_agent(data) if data else ""
            salvaged = False
            if not packed and self._salvage_truncated_json and text:
                data = parse_json_truncated(text)
                packed = self._pack_agent(data) if data else ""
                salvaged = bool(packed)
            if packed:
                if salvaged:
                    logger.info("[judge] truncated JSON completed (agent, %d chars)",
                                len(packed))
                self._trace(content, reasoning, panel_text, analysis_text=packed,
                            failed=False, salvaged=salvaged, **meta)
                return packed
            if not self._guided and text:
                self._trace(
                    content, reasoning, panel_text, analysis_text=text, failed=False,
                    reason="unguided plaintext fallback (no usable agent payload)",
                    **meta,
                )
                return text
            self._trace(content, reasoning, panel_text, analysis_text=None,
                        failed=True,
                        reason="no usable agent payload" if text else "empty content",
                        **meta)
            raise JudgeFailed(
                f"judge returned no usable agent payload: {content!r}"
                if text else "judge returned empty content",
            )

        if self._version.startswith("single_critique"):
            data = parse_json_lenient(text) if text else None
            packed = self._pack_single_critique(data) if data else ""
            salvaged = False
            if not packed and self._salvage_truncated_json and text:
                data = parse_json_truncated(text)
                packed = self._pack_single_critique(data) if data else ""
                salvaged = bool(packed)
            if packed:
                if salvaged:
                    logger.info("[judge] truncated JSON completed (single_critique, "
                                "%d chars)", len(packed))
                self._trace(content, reasoning, panel_text, analysis_text=packed,
                            failed=False, salvaged=salvaged, **meta)
                return packed
            # JSON failed / no final_answer
            if not self._guided and text:
                self._trace(
                    content, reasoning, panel_text, analysis_text=text, failed=False,
                    reason="unguided plaintext fallback (no usable single_critique payload)",
                    **meta,
                )
                return text
            self._trace(content, reasoning, panel_text, analysis_text=None,
                        failed=True,
                        reason="no usable single_critique payload" if text else "empty content",
                        **meta)
            raise JudgeFailed(
                f"judge returned no usable single_critique payload: {content!r}"
                if text else "judge returned empty content",
            )

        # v4 / hard structured judge
        data = parse_json_lenient(text) if text else None
        final = str((data or {}).get("final_answer") or "").strip()
        salvaged = False
        if not final and self._salvage_truncated_json and text:
            data = parse_json_truncated(text)
            final = str((data or {}).get("final_answer") or "").strip()
            salvaged = bool(final)
        if final:
            if salvaged:
                logger.info("[judge] truncated JSON completed, final_answer cut at the point "
                            "of truncation (%d chars)", len(final))
            self._trace(content, reasoning, panel_text, analysis_text=final,
                        failed=False, salvaged=salvaged, **meta)
            return final
        # JSON failed / no final_answer
        if not self._guided and text:
            self._trace(
                content, reasoning, panel_text, analysis_text=text, failed=False,
                reason="unguided plaintext fallback (no usable final_answer)",
                **meta,
            )
            return text
        fail_reason = (
            "no usable final_answer" if data else
            ("unparseable guided json" if text else "empty content")
        )
        self._trace(content, reasoning, panel_text, analysis_text=None,
                    failed=True, reason=fail_reason, **meta)
        raise JudgeFailed(
            f"judge returned {fail_reason}: {content!r}"
            if text else "judge returned empty content",
        )

    @staticmethod
    def _pack_single_critique(data: Dict[str, Any]) -> str:
        """Pack the review + corrected draft into one text for the writer."""
        flaws = str(data.get("flaws") or "").strip()
        fixes = str(data.get("fixes") or "").strip()
        final = str(data.get("final_answer") or "").strip()
        if not final:
            return ""
        parts = [
            "Expert answer review:",
            "",
            "Flaws:",
            flaws or "None identified",
            "",
            "Suggested fixes:",
            fixes or "None",
            "",
            "Corrected draft:",
            final,
        ]
        return "\n".join(parts)

    @staticmethod
    def _pack_agent(data: Dict[str, Any]) -> str:
        """The whole judge JSON goes to the writer, including the review of every tool call."""
        reviews = data.get("tool_call_reviews")
        overview = str(data.get("overview") or "").strip()
        rec = str(data.get("recommendation") or "").strip()
        final = str(data.get("final_answer") or "").strip()
        if not isinstance(reviews, list):
            reviews = []
        if not (overview or rec or final or reviews):
            return ""
        payload = {
            "overview": overview,
            "tool_call_reviews": reviews,
            "recommendation": rec,
            "final_answer": final,
        }
        return json.dumps(payload, ensure_ascii=False, indent=2)

    def _trace(self, content, reasoning, panel_text, **fields) -> None:
        if self._tracer is not None:
            self._tracer.judge(
                self._request_id, model_key=self._model_key, guided=self._guided,
                version=self._version, reasoning_effort=self._reasoning_effort,
                response_content=content, reasoning_content=reasoning,
                **text_size_fields(content, reasoning),
                panel_text=panel_text, **fields,
            )
