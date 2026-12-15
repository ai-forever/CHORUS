"""Panel stage: parallel independent querying of the panel + assembling the answers."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from ..configs.config import PanelMemberSpec
from ..utils.prompts_loader import load_prompt
from ..utils.model_client import ModelClient
from ..utils.server_gate import ServerUnavailable
from ..utils.schemas import (
    PanelOutput,
    build_stage_messages,
    guided_json_schema,
    message_reasoning,
    parse_json_lenient,
    serialize_message_tool_calls,
    text_size_fields,
    usage_fields,
)
from ..utils.tracer import Tracer

logger = logging.getLogger(__name__)

_POLICY = "full_colloquium"
_STAGE = "panel"


@dataclass
class PanelMemberAnswer:
    model_key: str
    final_answer: str
    tool_calls: Optional[List[Dict[str, Any]]] = None
    usage: Optional[Dict[str, Optional[int]]] = None


class PanelStage:
    """Parallel panel querying and assembly of the ``=== Model N ===`` block."""

    def __init__(
        self,
        model_client: ModelClient,
        members: List[PanelMemberSpec],
        *,
        guided: bool,
        version: str,
        tool_calls_as_text: bool = False,
        reasoning_fallback: bool = False,
        seed: int = 0,
        sampling_override: Optional[Dict[str, Any]] = None,
        tracer: Optional[Tracer] = None,
        request_id: str = "",
    ):
        self._model_client = model_client
        self._members = members
        self._guided = guided
        self._version = version
        self._tool_calls_as_text = tool_calls_as_text
        self._reasoning_fallback = reasoning_fallback
        self._panel_tool_choice = {
            m.model_key: ("auto" if tool_calls_as_text
                          and model_client.supports_auto_tool_choice(m.model_key) else "none")
            for m in members
        }
        self._seed = seed
        self._sampling_override = sampling_override
        self._tracer = tracer
        self._request_id = request_id

    async def run(
        self,
        messages: List[Dict[str, Any]],
        lang: str,
        *,
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> List[PanelMemberAnswer]:
        prompt = load_prompt(_POLICY, _STAGE, lang, self._version)
        results = await asyncio.gather(
            *[self._ask_member(i, m, messages, prompt, tools)
              for i, m in enumerate(self._members)],
            return_exceptions=True,
        )
        answers: List[PanelMemberAnswer] = []
        for idx, (member, res) in enumerate(zip(self._members, results)):
            if isinstance(res, ServerUnavailable):
                self._trace(idx, member, content="", dropped=True, reason=repr(res))
                logger.error("[panel:%s] server unavailable (%s) → failing the request "
                             "instead of going on with k−1", member.model_key, res)
                raise res
            if isinstance(res, Exception):
                logger.warning("[panel:%s] failed: %s", member.model_key, res)
                self._trace(idx, member, content="", dropped=True, reason=repr(res))
                continue
            if res is not None:
                answers.append(res)
        return answers

    async def _ask_member(
        self,
        index: int,
        member: PanelMemberSpec,
        messages: List[Dict[str, Any]],
        prompt: str,
        tools: Optional[List[Dict[str, Any]]],
    ) -> Optional[PanelMemberAnswer]:
        call_messages = build_stage_messages(messages, prompt)
        base_sampling = member.sampling.as_dict() if member.sampling else {}
        if self._sampling_override is not None:
            base_sampling.update(self._sampling_override)
        sampling = base_sampling if base_sampling else None
        resp = await self._model_client.call(
            member.model_key,
            call_messages,
            sampling=sampling,
            guided_json=guided_json_schema(PanelOutput) if self._guided else None,
            tools=tools,
            tool_choice=self._panel_tool_choice[member.model_key] if tools else None,
            cot=member.cot,
            seed=self._seed + member.seed_offset,
        )
        msg = resp.choices[0].message
        content = msg.content or ""
        # vLLM 0.23: reasoning_content→reasoning; message_reasoning reads both.
        reasoning = message_reasoning(msg) or None
        tokens = usage_fields(resp)
        content, leaked = self._strip_leaked_cot(content)
        if leaked:
            reasoning = (reasoning or "") + leaked
        tool_calls_text = self._tool_calls_as_text_repr(getattr(msg, "tool_calls", None))
        final = self._extract_final(content)
        payload_source = "content"
        if not final and reasoning and self._reasoning_fallback:
            final = self._extract_final(reasoning)
            payload_source = "reasoning"
        if tool_calls_text and self._tool_calls_as_text:
            final = f"{final}\n{tool_calls_text}".strip() if final else tool_calls_text
        if not final:
            logger.warning("[panel:%s] empty/unparseable answer, dropping", member.model_key)
            self._trace(index, member, content=content, reasoning_content=reasoning,
                        tool_calls=tool_calls_text or None,
                        dropped=True, reason="empty/unparseable", **tokens)
            return None
        self._trace(index, member, content=content, reasoning_content=reasoning,
                    tool_calls=tool_calls_text or None,
                    final_answer=final, payload_source=payload_source, dropped=False,
                    **tokens)
        return PanelMemberAnswer(
            model_key=member.model_key,
            final_answer=final,
            tool_calls=serialize_message_tool_calls(getattr(msg, "tool_calls", None)),
            usage=tokens,
        )

    def _trace(self, index: int, member: PanelMemberSpec, **fields) -> None:
        if self._tracer is not None:
            content = fields.get("content")
            reasoning = fields.get("reasoning_content")
            self._tracer.panel(
                self._request_id, model_key=member.model_key, member_index=index,
                guided=self._guided, prompt_version=self._version, cot=member.cot,
                **text_size_fields(
                    content if isinstance(content, str) else None,
                    reasoning if isinstance(reasoning, str) else None,
                ),
                **fields,
            )

    @staticmethod
    def _tool_calls_as_text_repr(tool_calls: Any) -> str:
        """Native tool_calls → text like ``name(arg=..., ...)``, one call per line."""
        if not tool_calls:
            return ""
        lines = []
        for call in tool_calls:
            fn = getattr(call, "function", None)
            name = getattr(fn, "name", None) or "?"
            raw_args = getattr(fn, "arguments", None) or ""
            try:
                args = json.loads(raw_args) if raw_args else {}
                shown = ", ".join(f"{k}={v!r}" for k, v in args.items())
            except (json.JSONDecodeError, TypeError, AttributeError):
                shown = str(raw_args)
            lines.append(f"{name}({shown})")
        return "\n".join(lines)

    @staticmethod
    def _strip_leaked_cot(content: str) -> tuple[str, str]:
        """Separate leaked CoT from the answer. Returns (clean_content, leaked_cot)."""
        if "</think>" not in content:
            return content, ""
        idx = content.index("</think>") + len("</think>")
        return content[idx:].lstrip("\n"), content[:idx]

    def _extract_final(self, content: str) -> str:
        """Extract the panelist's final answer: from JSON (guided) or plain text (simple)."""
        if not self._guided:
            return content.strip()
        data = parse_json_lenient(content)
        if not data:
            return ""
        return str(data.get("final_answer") or "").strip()

    def _shuffled(self, answers: List[PanelMemberAnswer]) -> List[PanelMemberAnswer]:
        """Order of the "Model N" blocks: the same permutation for the panel's answers and calls."""
        shuffled = list(answers)
        digest = hashlib.blake2b(self._request_id.encode(), digest_size=4).digest()
        mix = self._seed ^ int.from_bytes(digest, "big")
        random.Random(mix).shuffle(shuffled)
        return shuffled

    def labelled(self, answers: List[PanelMemberAnswer]) -> List[PanelMemberAnswer]:
        """Answers in label order: ``labelled(answers)[N - 1]`` is "Model N" in ``assemble``."""
        return self._shuffled(answers)

    def assemble(self, answers: List[PanelMemberAnswer]) -> str:
        """Assemble ``panel_text`` (like utils.create_panel: shuffle + ``=== Model N ===``)."""
        blocks = [
            f"=== Model {i + 1} ===\n\n{a.final_answer}\n"
            for i, a in enumerate(self._shuffled(answers))
        ]
        return "\n".join(blocks)

    def assemble_labelled_tool_calls(self, answers: List[PanelMemberAnswer]) -> str:
        """The panel's native tool_calls under the same "Model N" labels as in ``assemble``."""
        blocks: List[str] = []
        for i, answer in enumerate(self._shuffled(answers)):
            if not answer.tool_calls:
                continue
            calls = []
            for call in answer.tool_calls:
                fn = call.get("function") or {}
                raw = fn.get("arguments")
                try:
                    arguments = json.loads(raw) if isinstance(raw, str) and raw.strip() else raw
                except (json.JSONDecodeError, TypeError):
                    arguments = raw   # invalid JSON is passed as is: the judge will see that too
                calls.append({"name": fn.get("name"), "arguments": arguments})
            blocks.append(f"=== Model {i + 1} ===")
            blocks.append(json.dumps(calls, ensure_ascii=False, indent=2))
        return "\n".join(blocks) if blocks else "(none)"

    def assemble_priority(self, answers: List[PanelMemberAnswer]) -> str:
        """Assemble panel_text WITHOUT shuffling: order = expert selector priority (Model 1 = top-1)."""
        priority_labels = ("highest", "medium", "lower", "lowest")
        blocks = []
        for i, answer in enumerate(answers):
            label = priority_labels[i] if i < len(priority_labels) else "lowest"
            blocks.append(
                f"=== Model {i + 1} (priority={label}) ===\n\n{answer.final_answer}\n",
            )
        return "\n".join(blocks)

    @staticmethod
    def assemble_proposed_tool_calls(answers: List[PanelMemberAnswer]) -> str:
        """Structured dump of the panel's native tool_calls for the judge (by model_key)."""
        blocks: List[str] = []
        for answer in answers:
            if not answer.tool_calls:
                continue
            blocks.append(f"=== {answer.model_key} ===")
            blocks.append(json.dumps(answer.tool_calls, ensure_ascii=False, indent=2))
        return "\n".join(blocks) if blocks else "(none)"
