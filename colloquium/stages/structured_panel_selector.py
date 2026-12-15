"""StructuredPanelSelector: the LLM classifies the domain → models are looked up in JSON."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from ..configs.config import PanelMemberSpec, PanelSelectorSpec
from ..utils.prompts_loader import (
    format_domain_few_shots,
    load_domain_rankings,
    load_structured_panel_selector_prompt,
    load_structured_panel_selector_verifiable_prompt,
    render,
)
from ..utils.model_client import ModelClient
from ..utils.panel_selector_context import build_panel_selector_context_summary
from ..utils.server_gate import ServerUnavailable
from ..utils.schemas import (
    DomainVerifiabilityOutput,
    build_stage_messages,
    guided_json_schema,
    message_reasoning,
    parse_json_lenient,
    text_size_fields,
    usage_fields,
)
from ..utils.tracer import Tracer
from .complexity_classifier import ComplexityClassifierResult

logger = logging.getLogger(__name__)

_DOMAIN_TOKEN_RE = re.compile(r"[a-z_]+")


@dataclass
class PanelSelectorOutput:
    """Stage output; ``members`` is passed straight to PanelStage."""

    members: List[PanelMemberSpec]
    selected_aliases: List[str]
    fallback: bool = False
    domain: Optional[str] = None
    verifiable: Optional[bool] = None



class StructuredPanelSelectorStage:
    """Classifies the task type and picks the top-N models from domain_rankings."""

    def __init__(
        self,
        model_client: ModelClient,
        spec: PanelSelectorSpec,
        candidates: List[PanelMemberSpec],
        *,
        seed: int = 0,
        tracer: Optional[Tracer] = None,
    ):
        if spec.selector_class != "StructuredPanelSelector":
            raise ValueError(
                "StructuredPanelSelectorStage requires "
                "panel_selector.selector_class='StructuredPanelSelector'",
            )
        if len(candidates) != spec.candidate_count:
            raise ValueError(
                f"StructuredPanelSelectorStage expects {spec.candidate_count} "
                f"candidates, got {len(candidates)}",
            )
        candidate_keys = [member.model_key for member in candidates]
        if len(set(candidate_keys)) != len(candidate_keys):
            raise ValueError(
                "StructuredPanelSelectorStage candidates must have unique model_key values",
            )

        rankings = load_domain_rankings(spec.domain_rankings_file, prompts_dir=spec.prompts_dir)
        self._model_client = model_client
        self._spec = spec
        self._candidates = list(candidates)
        self._by_key = {member.model_key: member for member in self._candidates}
        self._domains: List[str] = list(rankings["domains"])
        self._rankings: Dict[str, Dict[str, List[Dict[str, str]]]] = rankings["rankings"]
        self._fallback_domain: str = rankings["fallback_domain"]
        self._verifiable_prior: Dict[str, bool] = rankings["verifiable_prior"]
        self._seed = seed
        self._tracer = tracer

        needed_ranks = {str(i) for i in range(1, spec.selected_count + 1)}
        short = sorted(d for d in self._domains if not needed_ranks <= set(self._rankings[d]))
        if short:
            raise ValueError(
                f"{spec.domain_rankings_file}: domains {short} list fewer than "
                f"selected_count={spec.selected_count} experts",
            )
        missing = sorted({
            item["model_key"]
            for domain in self._domains
            for rank in needed_ranks
            for item in self._rankings[domain][rank]
            if item["model_key"] not in self._by_key
        })
        if missing:
            raise ValueError(
                "StructuredPanelSelectorStage panel is missing models from "
                f"{spec.domain_rankings_file} ranks {sorted(needed_ranks)}: "
                f"{missing}",
            )

    async def run(
        self,
        complexity_classifier_result: ComplexityClassifierResult,
        user_query: str,
        *,
        request_id: str = "",
        selected_count: Optional[int] = None,
        messages: Optional[List[Dict[str, Any]]] = None,
        tools: Optional[List[Any]] = None,
    ) -> PanelSelectorOutput:
        """``selected_count`` overrides ``spec.selected_count`` (1 for expert-solo)."""
        lang = complexity_classifier_result.language.value
        count = self._resolve_selected_count(selected_count)
        prompt = self._render_prompt(
            user_query=user_query,
            lang=lang,
            messages=messages,
            tools=tools,
        )
        version = self._prompt_version()
        if version == "v3":
            source_messages = (
                list(messages)
                if messages is not None
                else [{"role": "user", "content": user_query}]
            )
            context_summary = build_panel_selector_context_summary(source_messages, tools, lang=lang)
            history_messages = list(source_messages)
            for index in range(len(history_messages) - 1, -1, -1):
                if history_messages[index].get("role") == "user":
                    history_messages.pop(index)
                    break
            task = (
                "# Routing task\n"
                "Classify the current request now. Use the full conversation above "
                "to resolve the latest user intent. Follow the output format exactly."
                if lang == "en"
                else
                "# Задача роутера\n"
                "Классифицируй текущий запрос. Используй весь диалог выше, чтобы "
                "понять последний запрос пользователя. Строго соблюдай формат ответа."
            )
            final_user_message = (
                f"{context_summary}\n\n"
                f"{task}\n\n"
                + (
                    f"# Current user request\n{user_query}"
                    if lang == "en"
                    else f"# Текущий запрос пользователя\n{user_query}"
                )
            )
            call_messages = build_stage_messages(
                [*history_messages, {"role": "user", "content": final_user_message}],
                prompt,
            )
        else:
            call_messages = [
                {"role": "system", "content": prompt},
                {
                    "role": "user",
                    "content": (
                        "Classify the request now. Follow the output format exactly."
                        if lang == "en"
                        else "Классифицируй запрос. Строго соблюдай формат ответа."
                    ),
                },
            ]

        content = ""
        reasoning = ""
        tokens = usage_fields(None)
        last_exc: Optional[Exception] = None
        max_attempts = 2
        guided = (
            guided_json_schema(DomainVerifiabilityOutput)
            if self._spec.emit_verifiability
            else None
        )
        for attempt in range(max_attempts):
            try:
                sampling = self._sampling_for_attempt(attempt)
                seed = self._seed if attempt == 0 else self._seed + attempt
                response = await self._model_client.call(
                    self._spec.model_key,
                    call_messages,
                    sampling=sampling or None,
                    cot="off",
                    seed=seed,
                    guided_json=guided,
                )
                tokens = usage_fields(response)
                msg = response.choices[0].message
                content = msg.content or ""
                # vLLM 0.23 openai_gptoss puts CoT into ``reasoning`` (see message_reasoning).
                reasoning = message_reasoning(msg)
                domain, verifiable, payload_source = self._extract_routing(
                    content, reasoning,
                )
                if domain is None:
                    raise ValueError(
                        "structured expert selector returned unknown domain: "
                        f"content={content!r}, reasoning={reasoning!r}",
                    )
                if verifiable is None:
                    verifiable = self._verifiable_prior.get(domain, False)

                members = self.members_for_domain(domain, count)
                selected_keys = [m.model_key for m in members]
                selected_cots = [m.cot for m in members]
                self._trace(
                    request_id,
                    content,
                    route=complexity_classifier_result.route.value,
                    language=lang,
                    domain=domain,
                    verifiable=verifiable,
                    selected_count=count,
                    selected_aliases=selected_keys,
                    selected_model_keys=selected_keys,
                    selected_cots=selected_cots,
                    reasoning_content=reasoning or None,
                    payload_source=payload_source,
                    attempts=attempt + 1,
                    fallback=False,
                    **tokens,
                )
                return PanelSelectorOutput(
                    members=members,
                    selected_aliases=selected_keys,
                    fallback=False,
                    domain=domain,
                    verifiable=verifiable,
                )
            except ServerUnavailable as exc:
                logger.error(
                    "[structured_panel_selector] server unavailable (%s) → failing the request "
                    "instead of using the fallback domain", exc,
                )
                self._trace(
                    request_id, content,
                    route=complexity_classifier_result.route.value, language=lang,
                    domain=None, verifiable=None, selected_count=count,
                    selected_aliases=[], selected_model_keys=[],
                    reasoning_content=reasoning or None,
                    attempts=attempt + 1, fallback=True, error=repr(exc), **tokens,
                )
                raise
            except Exception as exc:
                last_exc = exc
                if attempt < max_attempts - 1:
                    logger.info(
                        "[structured_panel_selector] classify failed "
                        "(attempt %d/%d: %s) → retry",
                        attempt + 1, max_attempts, exc,
                    )
                    continue
                logger.warning(
                    "structured expert selector classify failed (%s) → fallback domain %s",
                    exc, self._fallback_domain,
                )

        assert last_exc is not None
        domain = self._fallback_domain
        verifiable = False  # on failure: the safe full-colloquium path
        members = self.members_for_domain(domain, count)
        selected_keys = [m.model_key for m in members]
        self._trace(
            request_id,
            content,
            route=complexity_classifier_result.route.value,
            language=lang,
            domain=domain,
            verifiable=verifiable,
            selected_count=count,
            selected_aliases=selected_keys,
            selected_model_keys=selected_keys,
            selected_cots=[m.cot for m in members],
            reasoning_content=reasoning or None,
            attempts=max_attempts,
            fallback=True,
            error=repr(last_exc),
            **tokens,
        )
        return PanelSelectorOutput(
            members=members,
            selected_aliases=selected_keys,
            fallback=True,
            domain=domain,
            verifiable=verifiable,
        )

    def _resolve_selected_count(self, selected_count: Optional[int]) -> int:
        count = self._spec.selected_count if selected_count is None else int(selected_count)
        if count not in (1, 2, 3, 4):
            raise ValueError(
                f"selected_count must be in {{1,2,3,4}}, got {count}",
            )
        if count > self._spec.candidate_count:
            raise ValueError(
                f"selected_count={count} exceeds candidate_count="
                f"{self._spec.candidate_count}",
            )
        return count

    @property
    def fallback_domain(self) -> str:
        """Fallback domain from domain_rankings.json (for calling policies)."""
        return self._fallback_domain

    def members_for_domain(
        self,
        domain: str,
        selected_count: Optional[int] = None,
    ) -> List[PanelMemberSpec]:
        """Build PanelMemberSpec with the cot mode from domain_rankings."""
        count = self._resolve_selected_count(selected_count)
        # Expert list shorter than count (list format in domain_rankings) → take all of them.
        key = str(min(count, max(int(k) for k in self._rankings[domain])))
        members: List[PanelMemberSpec] = []
        for item in self._rankings[domain][key]:
            base = self._by_key[item["model_key"]]
            members.append(
                PanelMemberSpec(
                    model_key=item["model_key"],
                    cot=item["cot"],  # "on" | "off" from domain_rankings
                    seed_offset=base.seed_offset,
                ),
            )
        return members

    def _sampling_for_attempt(self, attempt: int) -> Dict[str, Any]:
        """Optional override on top of servers[].cot.off; on retry, raise temp=0→0.2."""
        sampling = dict(self._spec.sampling.as_dict())
        if attempt == 0:
            return sampling
        temp = sampling.get("temperature")
        if temp is None or float(temp) == 0.0:
            sampling["temperature"] = 0.2
        return sampling

    def _extract_routing(
        self,
        content: str,
        reasoning: str,
    ) -> Tuple[Optional[str], Optional[bool], Optional[str]]:
        if self._spec.emit_verifiability:
            for source, text in (("content", content), ("reasoning", reasoning)):
                domain, verifiable = self._parse_verifiable_payload(text)
                if domain is not None:
                    return domain, verifiable, source
            return None, None, None
        for source, text in (("content", content), ("reasoning", reasoning)):
            domain = self._parse_domain(text)
            if domain is not None:
                return domain, None, source
        return None, None, None

    def _parse_verifiable_payload(self, text: str) -> Tuple[Optional[str], Optional[bool]]:
        if not (text or "").strip():
            return None, None
        data = parse_json_lenient(text)
        if not data:
            # fallback: "math true" / "math\ntrue"
            domain = self._parse_domain(text)
            verifiable = self._parse_bool_token(text)
            return domain, verifiable
        domain_raw = str(data.get("domain") or "").strip().lower().replace("-", "_")
        domain = domain_raw if domain_raw in self._domains else self._parse_domain(domain_raw)
        verifiable = data.get("verifiable")
        if isinstance(verifiable, str):
            verifiable = self._parse_bool_token(verifiable)
        elif not isinstance(verifiable, bool):
            verifiable = None
        return domain, verifiable

    def _parse_bool_token(self, text: str) -> Optional[bool]:
        lowered = (text or "").strip().lower()
        for token in ("true", "yes", "verifiable", "1"):
            if re.search(rf"\b{token}\b", lowered):
                return True
        for token in ("false", "no", "non_verifiable", "unverifiable", "0"):
            if re.search(rf"\b{token}\b", lowered):
                return False
        return None

    def _extract_domain(
        self,
        content: str,
        reasoning: str,
    ) -> Tuple[Optional[str], Optional[str]]:
        for source, text in (("content", content), ("reasoning", reasoning)):
            domain = self._parse_domain(text)
            if domain is not None:
                return domain, source
        return None, None

    def _parse_domain(self, text: str) -> Optional[str]:
        if not (text or "").strip():
            return None
        # Normalize hyphens; spaces stay token separators.
        normalized = text.strip().lower().replace("-", "_")
        first_line = normalized.splitlines()[0].strip().strip("`\"'")
        if first_line in self._domains:
            return first_line
        # The first valid domain key in order of appearance in the text.
        for token in _DOMAIN_TOKEN_RE.findall(normalized):
            if token in self._domains:
                return token
        return None

    def _render_prompt(
        self,
        *,
        user_query: str,
        lang: str,
        messages: Optional[List[Dict[str, Any]]] = None,
        tools: Optional[List[Any]] = None,
    ) -> str:
        version = self._prompt_version()
        if self._spec.emit_verifiability:
            template = load_structured_panel_selector_verifiable_prompt(
                self._spec.model_key, lang, prompt_version=version,
                prompts_dir=self._spec.prompts_dir,
            )
        else:
            template = load_structured_panel_selector_prompt(
                self._spec.model_key, lang, prompt_version=version,
                prompts_dir=self._spec.prompts_dir,
            )
        domains_block = "\n".join(f"- {domain}" for domain in self._domains)
        few_shots = ""
        if self._spec.inject_domain_few_shots:
            few_shots = format_domain_few_shots(lang, self._domains, prompts_dir=self._spec.prompts_dir)
        kwargs = {
            "domains": domains_block,
            "few_shots": few_shots,
            "output_format": self._output_format_block(lang),
        }
        if version != "v3":
            kwargs.update({
                "user_query": user_query,
                "context_summary": build_panel_selector_context_summary(messages, tools, lang=lang),
            })
        return render(template, **kwargs)

    def _prompt_version(self) -> str:
        version = str(getattr(self._spec, "prompt_version", "v1") or "v1").strip().lower()
        if not version.startswith("v"):
            version = f"v{version}"
        return version

    def _output_format_block(self, lang: str) -> str:
        example = self._domains[0]
        if self._spec.emit_verifiability:
            if lang == "en":
                return (
                    "# Output format\n\n"
                    "Return ONLY a JSON object with keys `domain` and `verifiable`.\n"
                    f'Example:\n{{"domain": "{example}", "verifiable": true}}\n\n'
                    "No commentary, markdown, or extra keys."
                )
            return (
                "# Формат ответа\n\n"
                "Верни ТОЛЬКО JSON-объект с ключами `domain` и `verifiable`.\n"
                f'Пример:\n{{"domain": "{example}", "verifiable": true}}\n\n'
                "Без комментариев, markdown и лишних ключей."
            )
        if lang == "en":
            return (
                "# Output format\n\n"
                "Reply with exactly one line containing only the domain key.\n"
                f"Example:\n{example}\n\n"
                "No JSON, commentary, punctuation, or extra lines."
            )
        return (
            "# Формат ответа\n\n"
            "Ответь ровно одной строкой, в которой только ключ области.\n"
            f"Пример:\n{example}\n\n"
            "Без JSON, комментариев, пунктуации и лишних строк."
        )

    def _trace(self, request_id: str, content: str, **fields) -> None:
        if self._tracer is not None:
            reasoning = fields.get("reasoning_content")
            self._tracer.panel_selector(
                request_id,
                model_key=self._spec.model_key,
                selector_class=self._spec.selector_class,
                candidate_count=self._spec.candidate_count,
                selected_count=fields.pop("selected_count", self._spec.selected_count),
                response_content=content,
                **text_size_fields(content, reasoning if isinstance(reasoning, str) else None),
                **fields,
            )
