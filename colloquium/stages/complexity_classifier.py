"""ComplexityClassifier stage: one call to the complexity_classifier model with guided_json (route, task_type, language)."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Optional

from ..configs.config import CotMode
from ..utils.prompts_loader import load_complexity_classifier_prompt
from ..utils.model_client import ModelClient
from ..utils.server_gate import ServerUnavailable
from ..utils.schemas import (
    Lang,
    Route,
    TaskType,
    build_stage_messages,
    complexity_classifier_output_model,
    guided_json_schema,
    parse_json_lenient,
    usage_fields,
)
from ..utils.tracer import Tracer

logger = logging.getLogger(__name__)


@dataclass
class ComplexityClassifierResult:
    route: Route
    language: Lang
    task_type: Optional[TaskType] = None


_CYRILLIC_SHARE_RU = 0.10
_CODE_RE = re.compile(r"```.*?(?:```|$)|`[^`\n]*`", re.DOTALL)


def _heuristic_lang(messages) -> Lang:
    """Rough language heuristic (fallback): in the last user message without code blocks, a share
    of Cyrillic letters among all letters ≥ _CYRILLIC_SHARE_RU → ru, otherwise en."""
    for msg in reversed(messages):
        if msg.get("role") == "user":
            content = msg.get("content") or ""
            if not isinstance(content, str):
                return Lang.en
            text = _CODE_RE.sub(" ", content).lower()
            cyr = sum(1 for c in text if "а" <= c <= "я" or c == "ё")
            lat = sum(1 for c in text if "a" <= c <= "z")
            if cyr and cyr >= _CYRILLIC_SHARE_RU * (cyr + lat):
                return Lang.ru
            return Lang.en
    return Lang.ru


class ComplexityClassifier:
    """Request complexity classifier (route) + detector of the answer language."""

    def __init__(
        self, model_client: ModelClient, model_key: str, *, version: str,
        lang: str = "ru", task_type: bool = False,
        sampling: Optional[dict] = None,
        cot: CotMode = "off",
        tracer: Optional[Tracer] = None,
    ):
        self._model_client = model_client
        self._model_key = model_key
        self._version = version
        self._lang = lang
        self._task_type = task_type
        self._sampling = dict(sampling) if sampling else {}
        self._cot = cot
        self._tracer = tracer

    async def classify(self, messages, *, request_id: str = "") -> ComplexityClassifierResult:
        system_prompt = load_complexity_classifier_prompt(version=self._version, lang=self._lang)
        call_messages = build_stage_messages(messages, system_prompt, merge_roles=False)
        output_model = complexity_classifier_output_model(self._task_type)
        content = ""
        reasoning = None
        tokens = usage_fields(None)
        try:
            resp = await self._model_client.call(
                self._model_key,
                call_messages,
                sampling=self._sampling or None,
                cot=self._cot,
                guided_json=guided_json_schema(output_model),
                chat_template_kwargs={"enable_thinking": False},
            )
            tokens = usage_fields(resp)
            msg = resp.choices[0].message
            content = msg.content or ""
            reasoning = getattr(msg, "reasoning", None)   # vLLM 0.23: reasoning_content→reasoning
            data = parse_json_lenient(content)
            if data is None:
                raise ValueError(f"complexity_classifier returned unparseable content: {content!r}")
            parsed = output_model.model_validate(data)
            task_type = getattr(parsed, "task_type", None)
            self._trace(request_id, content, reasoning_content=reasoning,
                        route=parsed.route.value,
                        language=parsed.language.value, fallback=False,
                        task_type=task_type.value if task_type is not None else None,
                        **tokens)
            return ComplexityClassifierResult(
                route=parsed.route, language=parsed.language, task_type=task_type,
            )
        except ServerUnavailable as exc:
            logger.error("complexity_classifier: server unavailable (%s) → failing the request instead of falling back", exc)
            self._trace(request_id, content, reasoning_content=reasoning,
                        route=None, language=None, fallback=True, error=repr(exc), **tokens)
            raise
        except Exception as exc:
            logger.warning("complexity_classifier failed (%s) → fallback route=complex", exc)
            lang = _heuristic_lang(messages)
            self._trace(request_id, content, reasoning_content=reasoning,
                        route=Route.complex.value,
                        language=lang.value, fallback=True, error=repr(exc), **tokens)
            return ComplexityClassifierResult(route=Route.complex, language=lang)

    def _trace(self, request_id: str, content: str, **fields) -> None:
        if self._tracer is not None:
            self._tracer.complexity_classifier(
                request_id, model_key=self._model_key, response_content=content, **fields,
            )
