"""Pydantic config models for ColloquiumSwarm."""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Literal, Optional

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, model_validator

from ..utils.schemas import Route
from .legacy import canonical_config, config_env



_ENV_REF_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::([^}]*))?\}")


def _interpolate_env(value: Any) -> Any:
    """Рекурсивно подставить ${VAR}/${VAR:default} из os.environ в строки структуры."""
    if isinstance(value, str):
        def _sub(m: "re.Match[str]") -> str:
            var, default = m.group(1), m.group(2)
            env_val = config_env(var)
            if env_val is not None:
                return env_val
            if default is not None:
                return default
            raise ValueError(
                f"config references env var '${{{var}}}' which is unset and has no default "
                f"(use '${{{var}:<default>}}' to provide one)",
            )
        return _ENV_REF_RE.sub(_sub, value)
    if isinstance(value, dict):
        return {k: _interpolate_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_interpolate_env(v) for v in value]
    return value

# SwarmConfigBase — базовый pydantic-конфиг сварма (см. compat.py).
from ..compat import SwarmConfigBase




CotMode = Literal["on", "off"]


class CotCallOptions(BaseModel):
    """Per-call overrides for one CoT mode of a concrete server model."""

    model_config = ConfigDict(extra="forbid")

    sampling: Dict[str, Any] = Field(
        default_factory=dict,
        description="Sampling/extra sampling overrides applied when this CoT mode is selected.",
    )
    extra_body: Dict[str, Any] = Field(
        default_factory=dict,
        description="extra_body overrides for this CoT mode.",
    )
    chat_template_kwargs: Dict[str, Any] = Field(
        default_factory=dict,
        description="chat_template_kwargs overrides for this CoT mode.",
    )


class CotProfiles(BaseModel):
    """Model-specific CoT on/off profiles."""

    model_config = ConfigDict(extra="forbid")

    on: CotCallOptions = Field(default_factory=CotCallOptions)
    off: CotCallOptions = Field(default_factory=CotCallOptions)

    def get(self, mode: CotMode) -> CotCallOptions:
        return self.on if mode == "on" else self.off


class ServerSpec(BaseModel):
    """Один vLLM-сервер (``vllm serve``) или модель у провайдера (``model_backend: remote_api``)."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    model_path: str = Field(
        ...,
        description="HF-путь/локальный путь модели для `vllm serve`; при model_backend=remote_api — "
                    "id модели у провайдера (уходит в поле model запроса).",
    )
    model_key: Optional[str] = Field(
        None,
        description="Ключ модели в ModelClient/ролях. По умолчанию = model_path. "
                    "Задавать вручную нужно лишь при репликах одной модели.",
    )
    port: int = Field(..., description="Порт OpenAI-совместимого API сервера.")
    host: str = Field(
        "localhost",
        description="Хост сервера. ⚠️ В МУЛЬТИ-НОДОВОМ режиме ИГНОРИРУЕТСЯ: адрес для звонков "
                    "берётся из карты COLLOQUIUM_NODE_HOSTS по node_rank, а сам vLLM биндится на "
                    "0.0.0.0 (см. ServerManager._dial_host). Актуален только при одной ноде.",
    )
    node_rank: int = Field(
        0,
        description="Ранг ноды, на которой поднимается ЭТОТ сервер (NODE_RANK). 0 = мастер. "
                    "Каждая нода спавнит только свои серверы, к остальным обращается по сети. "
                    "Дефолт 0 → одно-нодовый конфиг.",
    )
    cuda_visible_devices: Optional[str] = Field(
        None, description="Значение CUDA_VISIBLE_DEVICES для процесса (напр. '0' или '1,2').",
    )
    tensor_parallel_size: int = Field(1, description="--tensor-parallel-size.")
    data_parallel_size: int = Field(
        1, description="--data-parallel-size (реплики модели; шардятся по GPU в cuda_visible_devices).",
    )
    dtype: str = Field("auto", description="--dtype.")
    gpu_memory_utilization: Optional[float] = Field(None, description="--gpu-memory-utilization.")
    max_model_len: Optional[int] = Field(None, description="--max-model-len.")
    trust_remote_code: bool = Field(False, description="--trust-remote-code.")
    reasoning_parser: Optional[str] = Field(
        None, description="--reasoning-parser (напр. 'openai_gptoss' для gpt-oss-судьи в vLLM 0.19).",
    )
    tool_call_parser: Optional[str] = Field(None, description="--tool-call-parser (для writer'а).")
    enable_auto_tool_choice: bool = Field(
        False, description="--enable-auto-tool-choice (нужно writer'у для нативных tool-calls).",
    )
    guided_backend_override: Optional[str] = Field(
        None,
        description="Переопределяет глобальный guided_backend ТОЛЬКО для этого сервера "
                    "(--structured-outputs-config backend). Нужно, напр., Mistral-токенайзеру: "
                    "xgrammar на нём падает Lark→EBNF на guided-запросах → ставим 'guidance'. "
                    "None → берётся глобальный SwarmConfig.guided_backend.",
    )
    extra_vllm_args: Dict[str, Any] = Field(
        default_factory=dict,
        description="Прочие флаги `vllm serve` как {'--flag': value} или {'flag': True}. "
                    "dict/list-значения сериализуются в JSON (напр. для --speculative-config).",
    )
    env: Dict[str, str] = Field(
        default_factory=dict,
        description="Доп. переменные окружения процесса vLLM (напр. VLLM_USE_DEEP_GEMM=0).",
    )
    default_extra_body: Dict[str, Any] = Field(
        default_factory=dict,
        description="extra_body, добавляемый в КАЖДЫЙ запрос к этому серверу (мёржится с per-call).",
    )
    default_chat_template_kwargs: Dict[str, Any] = Field(
        default_factory=dict,
        description="chat_template_kwargs по умолчанию (напр. {'enable_thinking': false} "
                    "для reasoning-off панельных моделей).",
    )
    cot: CotProfiles = Field(
        default_factory=CotProfiles,
        description="Per-call CoT profiles; selected by routes[*].writer_cot / panel[*].cot.",
    )

    @property
    def key(self) -> str:
        return self.model_key or self.model_path


class SamplingParams(BaseModel):
    """Sampling для не-writer ролей (writer наследует параметры запроса)."""

    model_config = ConfigDict(extra="forbid")

    temperature: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    min_p: Optional[float] = None
    presence_penalty: Optional[float] = None
    frequency_penalty: Optional[float] = None
    repetition_penalty: Optional[float] = None
    max_tokens: Optional[int] = None

    def as_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in self.model_dump().items() if v is not None}


class PanelMemberSpec(BaseModel):
    """Член панели: ключ модели + его sampling. Дубликаты model_key разрешены
    (приём «N одинаковых моделей с высокой temperature»). Промпт — общий на всю
    панель (из политики по языку), здесь его НЕТ."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    model_key: str = Field(..., description="Ключ модели (должен быть среди servers).")
    sampling: SamplingParams = Field(default_factory=SamplingParams)
    cot: Optional[CotMode] = Field(
        None,
        description="Per-call CoT profile for this panel member. None → server defaults only.",
    )
    seed_offset: int = Field(
        0, description="Сдвиг seed члена панели (model_client.seed + seed_offset); для дублей model_key.",
    )


class PanelSelectorSpec(BaseModel):
    """Конфигурация LLM-expert selector'а, выбирающего подмножество панели."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    selector_class: Literal["StructuredPanelSelector"] = "StructuredPanelSelector"
    model_key: str = Field(
        ..., description="Server model key and the model field in the structured expert selector prompts.",
    )
    candidate_count: int = Field(
        ..., ge=1, description="Ожидаемое число кандидатов в routes[*].panel.",
    )
    selected_count: int = Field(
        ..., ge=1, description="Сколько уникальных кандидатов должен выбрать expert selector.",
    )
    sampling: SamplingParams = Field(
        default_factory=SamplingParams,
        description="Опциональный override поверх servers[].cot.off для expert selector-вызова. "
                    "Пусто (дефолт) → только cot-профиль сервера (cot=off).",
    )
    inject_domain_few_shots: bool = Field(
        False,
        description="StructuredPanelSelector: подставить few-shot примеры областей в промпт.",
    )
    emit_verifiability: bool = Field(
        False,
        description="StructuredPanelSelector: вернуть domain + verifiable (JSON).",
    )
    prompt_version: str = Field(
        "v1",
        description="Версия expert selector prompt JSON (v1, v2, …); файлы не перезаписываются.",
    )
    prompts_dir: Literal["non_agentic", "agentic"] = Field(
        "non_agentic",
        description="Набор файлов expert selector'а: non_agentic | agentic.",
    )
    domain_rankings_file: str = Field(
        "domain_rankings.json",
        description="Рейтинг экспертов по доменам для StructuredPanelSelector: имя файла из "
                    "prompts/full_colloquium/panel_selector/<prompts_dir>/ или путь к своему JSON.",
    )

    @model_validator(mode="after")
    def _check_counts(self) -> "PanelSelectorSpec":
        if self.selected_count > self.candidate_count:
            raise ValueError(
                "panel_selector.selected_count cannot exceed candidate_count",
            )
        if self.selected_count not in (1, 2, 3, 4):
            raise ValueError(
                "StructuredPanelSelector requires selected_count in {1, 2, 3, 4} "
                "(keys in domain_rankings.json)",
            )
        version = (self.prompt_version or "v1").strip().lower()
        if not version:
            raise ValueError("panel_selector.prompt_version must be non-empty")
        self.prompt_version = version
        name = self.domain_rankings_file.strip()
        if not name or not name.endswith(".json"):
            raise ValueError(f"panel_selector.domain_rankings_file must be a *.json basename or a path, got {name!r}")
        self.domain_rankings_file = name
        return self


class RouteSpec(BaseModel):
    """Профиль одного маршрута: какая политика и с какими данными."""

    model_config = ConfigDict(extra="forbid")

    policy: str = Field(..., description="Имя класса политики, напр. 'FullColloquiumPolicy'.")
    prompt_version: Optional[str] = Field(
        None, description="Версия промптов панели+судьи (обязательна для не-trivial маршрутов).",
    )
    writer_prompt_version: Optional[str] = Field(
        None, description="Версия промпта writer'а (обязательна для full-colloquium; trivial → None = без промпта).",
    )
    agent_prompt_version: Optional[str] = Field(
        None,
        description="Версия промптов панели+судьи на agent/tool/multi-turn ходе. None = не переключать.",
    )
    agent_writer_prompt_version: Optional[str] = Field(
        None,
        description="Версия промпта writer'а на agent-ходе. None → agent_prompt_version.",
    )
    writer_cot: Optional[CotMode] = Field(
        None,
        description="CoT profile for writer calls on this route. None → server defaults only.",
    )
    writer_cot_without_tools: Optional[CotMode] = Field(
        None,
        description="TrivialPolicy / ModelInferencePolicy: cot-профиль writer'а на запросе без tools "
                    "(служебные вызовы агента: сжатие истории, сверка памяти, форматтер, finish-gate). "
                    "None → writer_cot на всех запросах.",
    )

    # --- поля full-colloquium (для trivial игнорируются) ---
    panel: List[PanelMemberSpec] = Field(
        default_factory=list, description="Состав панели (только для full-colloquium).",
    )
    panel_guided_json: bool = Field(
        True, description="Панель отдаёт structured JSON (complex) или plain text (simple).",
    )
    panel_tool_calls_as_text: bool = Field(
        False, description="Возвращать tool_calls панелиста (tool_choice=auto) и дописывать их в ответ текстом. False — выключено.",
    )
    judge_salvage_truncated_json: bool = Field(
        False, description="Достраивать оборванный JSON судьи. False — выключено.",
    )
    judge_guided_json: Optional[bool] = Field(
        None,
        description=(
            "vLLM guided_json for the judge. None → policy default "
            "(False on simple, True on complex). Explicit False keeps "
            "JSON parse + single_critique packing without grammar constraint."
        ),
    )
    panel_reasoning_fallback: bool = Field(
        False, description="Панелист: пустой content → извлекать final_answer из reasoning. False — выключено.",
    )
    judge_reasoning_fallback: bool = Field(
        False, description="Судья: пустой content → парсить ответ из reasoning. False — выключено.",
    )
    writer_strip_leading_newlines: bool = Field(
        False, description="Срезать ведущие переводы строк из content writer'а. False — выключено.",
    )
    writer_promote_reasoning_with_tools: bool = Field(
        True, description="Поднимать reasoning в content при пустом ответе writer'а, если в "
                          "запросе есть tools. Без tools подъём идёт всегда (stages/writer.py); "
                          "False → при tools не поднимать (агент получил бы прозу вместо tool call).",
    )
    judge_reasoning_effort: Optional[str] = Field(
        None, description="reasoning_effort судьи для этого маршрута ('low'|'medium'|'high').",
    )
    judge_sampling: SamplingParams = Field(
        default_factory=SamplingParams,
        description="Опциональный override поверх servers[].cot.on судьи. "
                    "Пусто (дефолт) → только cot-профиль (cot=on).",
    )
    writer_reasoning: Optional[bool] = Field(
        None,
        description="Управление thinking WRITER'а per-request (enable_thinking). Нужно, когда "
                    "writer делит vLLM-сервер с complexity_classifier/panelist, у которых thinking-режим "
                    "иной: True → writer ризонит, False → нет, None → не трогаем (наследует "
                    "серверный default_chat_template_kwargs). Классификатор глушит thinking сам. "
                    "Взаимоисключим с writer_cot (см. валидатор): один и тот же рубильник двумя "
                    "механизмами дал бы тихий конфликт.",
    )
    judge_max_tokens: Optional[int] = Field(
        None,
        description=(
            "Переопределить max_tokens судьи. None (по умолчанию) — sampling клиента при "
            "enforce_client_sampling, иначе judge_sampling. Если задано, судья всегда "
            "вызывается с этим max_tokens."
        ),
        ge=1,
    )
    complex_verifiable_judge_version: Literal["single_critique_v1", "v4"] = Field(
        "v4",
        description=(
            "Judge for complex+verifiable: "
            "'v4' hard review like structured complex (default), "
            "'single_critique_v1' soft critique."
        ),
    )
    simple_judge_version: str = Field(
        "simple_priority_v1",
        description=(
            "Judge prompt for simple+non-verifiable branch "
            "(VerifiableAdaptiveFullColloquium only)."
        ),
    )
    complex_judge_version: Optional[str] = Field(
        None,
        description=(
            "Judge prompt for complex+non-verifiable branch "
            "(VerifiableAdaptiveFullColloquium only). "
            "None (default) -> reuse prompt_version, same as structured hard review."
        ),
    )

    @model_validator(mode="after")
    def _check_writer_cot_exclusive(self) -> "RouteSpec":
        if self.writer_cot_without_tools is not None and self.writer_cot is None:
            raise ValueError(
                "writer_cot_without_tools задан без writer_cot — профиль ходов с tools тоже задай явно",
            )
        if self.writer_reasoning is not None and self.writer_cot is not None:
            raise ValueError(
                "writer_reasoning и writer_cot заданы одновременно — выбери один механизм "
                "управления thinking writer'а (writer_reasoning=enable_thinking per-request, "
                "writer_cot=cot-профиль сервера)",
            )
        return self

    def resolve_judge_sampling(
        self, enforced: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Optional override поверх servers[judge].cot.on (судья зовётся с cot=on)."""
        sampling = dict(self.judge_sampling.as_dict())
        if enforced is not None:
            sampling.update(enforced)
        if self.judge_max_tokens is not None:
            sampling["max_tokens"] = int(self.judge_max_tokens)
        return sampling




_MODEL_INFERENCE_FORBIDDEN_ROUTE_FIELDS = (
    "prompt_version", "agent_prompt_version", "writer_prompt_version", "agent_writer_prompt_version",
    "writer_reasoning", "writer_strip_leading_newlines", "writer_promote_reasoning_with_tools",
    "panel", "judge_reasoning_effort", "judge_sampling",
)


def _check_model_inference_route(route: str, spec: "RouteSpec", writer: ServerSpec) -> None:
    """ModelInferencePolicy: reasoning задаёт только конфиг (cot-профиль), лишние поля — ошибка."""
    forbidden = sorted(f for f in _MODEL_INFERENCE_FORBIDDEN_ROUTE_FIELDS if f in spec.model_fields_set)
    if forbidden:
        raise ValueError(
            f"routes['{route}']: ModelInferencePolicy отдаёт ответ модели как есть — убери {forbidden}",
        )
    if spec.writer_cot is None:
        raise ValueError(
            f"routes['{route}']: ModelInferencePolicy требует writer_cot — reasoning/sampling модели "
            "задаёт cot-профиль конфига, а не клиент",
        )
    for mode in {spec.writer_cot, spec.writer_cot_without_tools} - {None}:
        options = writer.cot.get(mode)
        if not options.chat_template_kwargs and not options.sampling:
            raise ValueError(
                f"routes['{route}']: у writer'а '{writer.key}' пустой cot.{mode} — "
                "задай effort/thinking (chat_template_kwargs) и sampling явно",
            )


def _check_node_ranks(servers: List[ServerSpec]) -> None:
    """Ранги нод должны быть непрерывны от 0: дыра означает, что запрошенной ноде не
    досталось ни одной модели и её карты простаивают — почти всегда опечатка в конфиге."""
    ranks = {s.node_rank for s in servers}
    if min(ranks) < 0:
        raise ValueError(f"node_rank must be >= 0 (got: {sorted(ranks)})")
    expected = set(range(max(ranks) + 1))
    if ranks != expected:
        raise ValueError(
            f"node_rank'и должны быть непрерывны от 0: не заняты {sorted(expected - ranks)} "
            f"(есть: {sorted(ranks)})",
        )
    seen: Dict[Any, str] = {}
    for s in servers:
        slot = (s.node_rank, s.host, s.port)
        if slot in seen:
            raise ValueError(
                f"серверы '{seen[slot]}' и '{s.key}' на одной ноде (node_rank={s.node_rank}) "
                f"с одним портом {s.port} — дай каждому свой",
            )
        seen[slot] = s.key


ModelBackend = Literal["vllm", "remote_api"]


class RemoteSessionSpec(BaseModel):
    """Как передать провайдеру id сеанса, чтобы ходы одной задачи попадали в его кэш."""

    model_config = ConfigDict(extra="forbid")

    headers: List[str] = Field(
        default_factory=lambda: ["X-Session-ID"],
        description="Заголовки, в которые кладётся id сеанса. [] — не слать.",
    )
    body_fields: List[str] = Field(
        default_factory=list,
        description="Поля тела запроса с id сеанса (session_id у OpenRouter, prompt_cache_key у "
                    "OpenAI). Только те, что провайдер знает.",
    )


class RemoteApiSpec(BaseModel):
    """Подключение к удалённому OpenAI-совместимому API (вендор модели, OpenRouter, …)."""

    model_config = ConfigDict(extra="forbid")

    base_url: str = Field(..., description="Base URL провайдера, напр. https://openrouter.ai/api/v1")
    api_key: str = Field(..., description="API-ключ; обычно ${OPENROUTER_API_KEY} из окружения")
    headers: Dict[str, str] = Field(
        default_factory=dict,
        description="Доп. HTTP-заголовки (OpenRouter: HTTP-Referer, X-Title). Пустые пропускаются.",
    )
    session: RemoteSessionSpec = Field(
        default_factory=RemoteSessionSpec,
        description="Передача id сеанса провайдеру (prompt cache между ходами задачи).",
    )

    @property
    def resolved_base_url(self) -> str:
        return self.base_url.rstrip("/")

    @property
    def resolved_headers(self) -> Dict[str, str]:
        return {k: v for k, v in self.headers.items() if v}


def _check_backend(config: "ColloquiumSwarmConfig") -> None:
    """remote_api ⇔ model_backend=remote_api; раскладка по нодам/портам — только у своих vLLM."""
    if config.model_backend == "remote_api":
        if config.remote_api is None:
            raise ValueError(
                "model_backend='remote_api' требует блок remote_api (base_url, api_key)",
            )
        if not config.remote_api.api_key.strip():
            raise ValueError("remote_api.api_key пуст после подстановки env")
        return
    if config.remote_api is not None:
        raise ValueError("remote_api задан, а model_backend='vllm' — поставь model_backend: remote_api")
    _check_node_ranks(config.servers)


class ColloquiumSwarmConfig(SwarmConfigBase):
    """Корневой конфиг ColloquiumSwarm (валидируется сервером поверх YAML)."""

    # extra='forbid'/frozen наследуются из SwarmConfigBase; swarm_class — тоже оттуда.

    model_backend: ModelBackend = Field(
        "vllm",
        description="vllm — свои vLLM-серверы (дефолт). remote_api — модели у провайдера: "
                    "model_path каждого ServerSpec = id модели, подключение в remote_api, GPU не нужны.",
    )
    remote_api: Optional[RemoteApiSpec] = Field(
        None, description="Подключение к удалённому API. Обязательно при model_backend=remote_api.",
    )
    servers: List[ServerSpec] = Field(
        ...,
        description="vLLM-серверы для подъёма в setup(); при remote_api — модели у провайдера "
                    "(port/GPU/TP/DP не используются).",
    )
    roles: Dict[str, str] = Field(
        ...,
        description="Роль -> model_key. Обязательные роли: complexity_classifier, judge, writer "
                    "(панель задаётся в routes[*].panel).",
    )
    routes: Dict[Route, RouteSpec] = Field(
        ..., description="Маршрут (выход классификатора) -> профиль политики.",
    )
    panel_selector: Optional[PanelSelectorSpec] = Field(
        None,
        description="LLM-expert selector панели. None сохраняет статический состав routes[*].panel.",
    )
    force_route: Optional[Route] = Field(
        None,
        description="Если задан — классификатор НЕ вызывается: каждый запрос идёт строго "
                    "этим маршрутом (одиночная модель/отладка). Напр. force_route=trivial + один "
                    "сервер writer'а = голый ответ writer'а без панели/судьи/классификатора. "
                    "Должен присутствовать среди routes.",
    )

    complexity_classifier_prompt_version: Optional[str] = Field(
        None,
        description="Версия промпта классификатора (prompts/complexity_classifier/prompt_<lang>_<ver>.md). "
                    "Обязательна, когда классификатор зовётся (force_route не задан); при "
                    "force_route классификатор не нужен → допускается None.",
    )
    complexity_classifier_prompt_lang: str = Field(
        "ru",
        description="Язык промпта классификатора (prompts/complexity_classifier/prompt_<lang>_<ver>.md). "
                    "Классификатор САМ определяет язык ответа пользователю (поле language в "
                    "выводе), поэтому язык его СОБСТВЕННОГО промпта не может зависеть от вывода — "
                    "задаётся статически здесь (дефолт 'ru'). Для англоязычных бенчмарков ("
                    "BFCL/IFBench) ставь 'en' → prompt_en_<ver>.md.",
    )
    complexity_classifier_task_type: bool = Field(
        False,
        description="Выдаёт ли промпт классификатора поле task_type (тогда guided_json-схема "
                    "включает его). Привязка к версии промпта — здесь, в YAML, а не в коде: "
                    "новый промпт с task_type не упадёт из-за забытого списка версий. "
                    "task_type сейчас routing-only (вниз по стадиям не пробрасывается, только "
                    "в трассу). Должен совпадать с тем, что описывает выбранный complexity_classifier_prompt_version.",
    )
    complexity_classifier_sampling: SamplingParams = Field(
        default_factory=lambda: SamplingParams(temperature=0.0, max_tokens=512),
        description="Override поверх servers[complexity_classifier].cot.off (классификатор зовётся с cot=off). "
                    "Дефолт {temperature: 0, max_tokens: 512}: маршрутизация детерминирована, "
                    "даже если поле забыли задать (иначе сэмплинг взялся бы из cot-профиля, "
                    "напр. temperature 0.7, и один запрос уходил бы то в simple, то в complex).",
    )

    writer_default_max_tokens: int = Field(
        8192,
        description="max_tokens writer'а, если клиент его не прислал. "
                    "Клиентский max_tokens всегда побеждает. Панель этот дефолт не использует "
                    "(у неё servers[].cot.sampling.max_tokens).",
    )

    forward_client_response_format: bool = Field(
        False,
        description="При False обычные запросы используют настроенный формат writer. При True writer получает response_format клиента. Служебный запрос без tools может задать response_format, если у стадии нет своей схемы.",
    )
    enforce_client_sampling: bool = Field(False, description="В однотерновом режиме разрешить sampling клиента. При false используются настройки YAML.")
    agentic_mode: bool = Field(
        False,
        validation_alias=AliasChoices("agentic_mode", "assume_tool_free_requests_are_service"),
        description="Агентный режим. В запросах без tools используются параметры клиента, в ходах с tools — sampling политики.",
    )

    @property
    def client_sampling_enabled(self) -> bool:
        return self.enforce_client_sampling and not self.agentic_mode

    guided_backend: str = Field("xgrammar", description="Бэкенд guided decoding vLLM.")
    log_dir: Optional[str] = Field(
        None,
        description="Каталог для логов. Внутри: vllm/ (логи vllm serve) и traces/ "
                    "(пер-стадийные JSONL при debug). None → временный каталог.",
    )
    debug: bool = Field(
        False,
        description="Включить пер-стадийную трассировку цепочки (complexity_classifier/panel/judge/"
                    "writer) в <log_dir>/traces/*.jsonl. По умолчанию выключено.",
    )
    request_timeout_sec: float = Field(600.0, description="Таймаут одного HTTP-запроса к модели.")
    startup_timeout_sec: float = Field(1800.0, description="Таймаут ожидания готовности серверов.")
    restart_wait_budget_sec: float = Field(
        900.0,
        description="Сколько запрос ждёт перезапуска упавшего сервера ПЕРЕД отправкой "
                    "(см. utils/server_gate.py). Замер: перезапуск крупной модели с тёплым "
                    "page cache — 4–6 минут, поэтому 900 с покрывает его с запасом. Ожидание "
                    "идёт до отправки и не съедает request_timeout_sec. 0 → гейт выключен: "
                    "запросы в окно перезапуска падают, панель идёт с k−1, судья деградирует "
                    "в writer-only, и метрика пишется как валидная — так делать не надо.",
    )
    watchdog_slow_health_strikes: Optional[int] = Field(
        None,
        description="Сколько подряд ТАЙМАУТОВ /health живого сервера терпит вотчдог до "
                    "перезапуска. Таймаут ≠ мёртвый движок: процесс принял соединение, но "
                    "event loop API-сервера занят (DeepSeek-V4 на длинном decode молчит "
                    "минутами и при этом отдаёт ответы). Отказ соединения и 5xx "
                    "идут под общий порог (8 проверок). None — таймаут считается "
                    "зависанием наравне с остальными отказами.",
    )
    seed: int = Field(42, description="Глобальный seed (per-request фиксирован).")

    # -- удобные представления ------------------------------------------------

    def servers_by_key(self) -> Dict[str, ServerSpec]:
        return {s.key: s for s in self.servers}

    @model_validator(mode="before")
    @classmethod
    def _resolve_env(cls, data: Any) -> Any:
        """Подставить ${VAR}/${VAR:default} из окружения во все значения ДО валидации
        (один конфиг → разные раскладки GPU через env, без второго YAML)."""
        return _interpolate_env(canonical_config(data)) if isinstance(data, dict) else data

    @model_validator(mode="after")
    def _check_keys_resolve(self) -> "ColloquiumSwarmConfig":
        keys = set(self.servers_by_key().keys())

        # force_route должен существовать среди routes.
        if self.force_route is not None and self.force_route not in self.routes:
            raise ValueError(
                f"force_route='{self.force_route.value}' not in routes "
                f"(have: {sorted(r.value for r in self.routes)})",
            )

        if self.force_route is None:
            required_roles = ("complexity_classifier", "judge", "writer")
        else:
            forced = self.routes[self.force_route]
            required_roles = (
                ("writer",) if forced.policy in ("TrivialPolicy", "ModelInferencePolicy")
                else ("judge", "writer")
            )
        for required in required_roles:
            if required not in self.roles:
                raise ValueError(f"roles must define '{required}' (required for this config)")
        for role, key in self.roles.items():
            if key not in keys:
                raise ValueError(f"roles['{role}']='{key}' has no matching server (keys: {sorted(keys)})")

        if self.panel_selector is not None and self.panel_selector.model_key not in keys:
            raise ValueError(
                f"panel_selector.model_key='{self.panel_selector.model_key}' has no matching "
                f"server (keys: {sorted(keys)})",
            )

        for route, spec in self.routes.items():
            for member in spec.panel:
                if member.model_key not in keys:
                    raise ValueError(
                        f"routes['{route.value}'].panel references unknown model_key "
                        f"'{member.model_key}' (keys: {sorted(keys)})",
                    )
            if self.panel_selector is not None and spec.policy not in ("TrivialPolicy", "ModelInferencePolicy"):
                if len(spec.panel) != self.panel_selector.candidate_count:
                    raise ValueError(
                        f"routes['{route.value}'].panel has {len(spec.panel)} candidates, "
                        f"panel_selector.candidate_count={self.panel_selector.candidate_count}",
                    )
                member_keys = [member.model_key for member in spec.panel]
                if len(set(member_keys)) != len(member_keys):
                    raise ValueError(
                        f"routes['{route.value}'].panel must contain unique model_key "
                        "values when panel_selector is enabled",
                    )

        for route, spec in self.routes.items():
            if spec.policy == "ModelInferencePolicy":
                _check_model_inference_route(route.value, spec, self.servers_by_key()[self.roles["writer"]])
                continue
            is_trivial = spec.policy == "TrivialPolicy"
            if not is_trivial:
                if not spec.prompt_version:
                    raise ValueError(
                        f"routes['{route.value}'].prompt_version is required for "
                        f"policy='{spec.policy}' (панель+судья; дефолтов в коде нет)",
                    )
                if not spec.writer_prompt_version:
                    raise ValueError(
                        f"routes['{route.value}'].writer_prompt_version is required for "
                        f"policy='{spec.policy}' (writer переизлагает анализ судьи)",
                    )
            if spec.policy in (
                "VerifiableAdaptiveFullColloquium",
                "VerifiableAdaptiveFullColloquiumLarge",
            ):
                if self.panel_selector is None:
                    raise ValueError(
                        f"routes['{route.value}'].policy={spec.policy} "
                        "requires panel_selector",
                    )
                if not self.panel_selector.emit_verifiability:
                    raise ValueError(
                        f"routes['{route.value}'].policy={spec.policy} "
                        "requires panel_selector.emit_verifiability=true",
                    )
                if not spec.panel:
                    raise ValueError(
                        f"routes['{route.value}'].panel must be non-empty for "
                        f"{spec.policy} (нужен пул доменных экспертов)",
                    )

        _check_backend(self)

        # Классификатор зовётся только без force_route → тогда его версия обязательна.
        if self.force_route is None and not self.complexity_classifier_prompt_version:
            raise ValueError(
                "complexity_classifier_prompt_version is required when force_route is not set "
                "(классификатор маршрутизирует каждый запрос; дефолтов в коде нет)",
            )
        return self



HARD_POLICIES = (
    "ColloquiumHardPolicy", "ColloquiumHardNativePolicy", "ColloquiumHardComboPolicy",
    "HardComboEconomyOptimized", "HardComboEconomyServiceNoCoT",
)
_HARD_NATIVE_POLICIES = (
    "ColloquiumHardNativePolicy", "ColloquiumHardComboPolicy",
    "HardComboEconomyOptimized", "HardComboEconomyServiceNoCoT",
)
# Политики с JSON-судьёй уровня 0 на длинных вызовах (combo_review_min_args_chars, agent_prompt_version).
_HARD_COMBO_POLICIES = ("ColloquiumHardComboPolicy", "HardComboEconomyOptimized", "HardComboEconomyServiceNoCoT")
# Значения пресета по умолчанию. HardComboEconomyOptimized допускает явную настройку выбора инструментов.
_ECONOMY_FLAGS = {
    "skip_judge_without_tools": True,
    "skip_judge_on_panel_agreement": True,
    "judge_tools_from_panel": True,
    "judge_panel_position": "tail",
}
HARD_POLICY_PRESETS: Dict[str, Dict[str, Any]] = {
    "HardComboEconomyOptimized": _ECONOMY_FLAGS,
    "HardComboEconomyServiceNoCoT": _ECONOMY_FLAGS,
}
# Версии судьи уровня 0 (JSON / plain text) — промптом нативного судьи они быть не могут.
_REVIEW_JSON_PREFIXES = ("simple", "agent", "single_critique")

_HARD_FORBIDDEN_FIELDS = (
    "force_route", "panel_selector",
    "complexity_classifier_prompt_version", "complexity_classifier_prompt_lang", "complexity_classifier_task_type",
    "complexity_classifier_sampling", "writer_default_max_tokens",
)
# То же для профиля маршрута: поля writer'а и веток VerifiableAdaptive* hard-политики не читают.
_HARD_FORBIDDEN_ROUTE_FIELDS = (
    "writer_prompt_version", "agent_writer_prompt_version", "writer_cot", "writer_cot_without_tools",
    "writer_reasoning", "writer_strip_leading_newlines", "writer_promote_reasoning_with_tools",
    "complex_verifiable_judge_version", "simple_judge_version", "complex_judge_version",
)


def _check_review_json_route(spec: RouteSpec) -> None:
    """Уровень 0 (ColloquiumHardPolicy): версии судьи, чей выход код превращает в ответ клиенту."""
    if not spec.prompt_version or spec.prompt_version.startswith("single_critique"):
        raise ValueError(
            f"routes['complex'].prompt_version='{spec.prompt_version}': нужна версия, где судья "
            "пишет ответ пользователю (v*/simple*); дефолтов в коде нет",
        )
    if spec.judge_reasoning_fallback and spec.prompt_version.startswith("simple"):
        raise ValueError(
            f"routes['complex']: judge_reasoning_fallback с prompt_version="
            f"'{spec.prompt_version}' отдал бы клиенту CoT судьи — выключи фолбэк",
        )
    # agent-pack: ответ клиенту собирается из JSON-ревью судьи (JudgeAgentOutput).
    if spec.agent_prompt_version and not spec.agent_prompt_version.startswith("agent"):
        raise ValueError(
            f"routes['complex'].agent_prompt_version='{spec.agent_prompt_version}': "
            "ожидается agent* (JSON-ревью вызовов, из него собираются tool_calls)",
        )


def _check_native_route(spec: RouteSpec, judge_server: ServerSpec, *, remote: bool = False) -> None:
    """Уровни 1 и combo: один промпт панели и нативного судьи (``prompt_version``) на все ходы."""
    if not spec.prompt_version or spec.prompt_version.startswith(_REVIEW_JSON_PREFIXES):
        raise ValueError(
            f"routes['complex'].prompt_version='{spec.prompt_version}': у {spec.policy} это промпт "
            "нативного судьи (hard_v*), а не JSON / plain-версия уровня 0",
        )
    # У провайдера парсер вызовов — его забота; у своего vLLM без парсера tool_choice=auto → 400.
    if not (judge_server.enable_auto_tool_choice and (remote or judge_server.tool_call_parser)):
        raise ValueError(
            f"{spec.policy}: судья '{judge_server.key}' отвечает клиенту нативными вызовами — его "
            "серверу нужны enable_auto_tool_choice: true и tool_call_parser (иначе vLLM ответит 400 "
            "на tool_choice=auto)",
        )
    ignored = []
    if spec.panel_guided_json and "panel_guided_json" in spec.model_fields_set:
        ignored.append("panel_guided_json: true")
    if not spec.panel_tool_calls_as_text and "panel_tool_calls_as_text" in spec.model_fields_set:
        ignored.append("panel_tool_calls_as_text: false")
    if spec.judge_guided_json is not None:
        ignored.append("judge_guided_json")
    if ignored:
        raise ValueError(f"routes['complex'] ({spec.policy}): не действует — убери {ignored}")
    if spec.policy in _HARD_COMBO_POLICIES:
        if not spec.agent_prompt_version or not spec.agent_prompt_version.startswith("agent"):
            raise ValueError(
                f"{spec.policy}: agent_prompt_version — JSON-судья уровня 0 (agent*) для "
                f"ходов с длинными вызовами (есть: {spec.agent_prompt_version!r})",
            )
        return
    if spec.agent_prompt_version:
        raise ValueError(
            f"{spec.policy}: JSON-судьи уровня 0 нет — agent_prompt_version не используется, убери",
        )
    if spec.judge_reasoning_fallback:
        raise ValueError(
            f"{spec.policy}: judge_reasoning_fallback не используется (судья не отдаёт CoT вместо "
            "ответа) — убери",
        )


class ColloquiumHardSwarmConfig(ColloquiumSwarmConfig):
    """Корневой конфиг ColloquiumHardSwarm: panel (все кандидаты) → judge, ответ клиенту отдаёт судья."""

    agentic_mode: bool = Field(
        True,
        validation_alias=AliasChoices("agentic_mode", "assume_tool_free_requests_are_service"),
        description="Агентный режим. В запросах без tools используются параметры клиента, в ходах с tools — sampling политики.",
    )
    max_tool_calls: Optional[int] = Field(
        None, ge=1,
        description="Сколько вызовов отдавать клиенту за ход (по порядку): из ревью судьи на уровне 0, "
                    "из нативного ответа судьи на уровне 1. None → все, что прошли проверку. Промпт "
                    "agent_v7 писался под writer'а: судья ставит keep на всё приемлемое, включая "
                    "альтернативы одного шага.",
    )
    combo_review_min_args_chars: int = Field(
        2000, ge=1,
        description="ColloquiumHardComboPolicy: ход уходит JSON-судье уровня 0, если хоть один вызов, "
                    "предложенный панелью, несёт аргументы не короче N символов (целый файл, патч, "
                    "длинный скрипт): при keep клиенту уходит исходный вызов панелиста, судья его "
                    "не перепечатывает. Остальные ходы — нативный судья уровня 1.",
    )
    skip_judge_without_tools: bool = Field(
        False,
        description="Запрос без tools (служебные запросы агента: сжатие истории, finish-gate, сверка "
                    "памяти) → отвечает только первый панелист (routes.complex.panel[0]), его ответ "
                    "уходит клиенту, судья не зовётся. Судья с CoT на таких запросах упирается в "
                    "max_tokens клиента и всё равно деградирует к первому панелисту. Пустой ответ → "
                    "обычный ход (вся панель + судья).",
    )
    skip_judge_on_panel_agreement: bool = Field(
        False,
        description="Все выжившие панелисты (≥ 2) предложили вызовы одного набора функций → клиенту "
                    "уходят вызовы первого из них как есть, судья не зовётся. Ходы без вызовов и "
                    "разногласия решает судья.",
    )
    judge_panel_position: Literal["head", "tail"] = Field(
        "head",
        description="Где судья видит ответы панели. head — в первом system-блоке вместе с ролью, перед "
                    "историей: ответы меняются каждый ход, поэтому prefix cache судьи "
                    "обрывается на них, и историю он считает заново. tail — в system только статичный "
                    "промпт, ответы панели — последним user-сообщением после истории: префикс совпадает "
                    "с прошлым ходом, кэш покрывает всю историю.",
    )
    judge_tools_from_panel: bool = Field(
        False,
        description="Судья выбирает только из функций, которые предложила панель. Уровень 1: ответ "
                    "судьи с функцией (или текстом), которой не было ни у одного панелиста, "
                    "заменяется ответом панелиста, ближайшего к выбору судьи. Уровень 0: такие "
                    "add/fix/keep отбрасываются.",
    )
    service_model: Optional[str] = Field(
        None,
        description="HardComboEconomyServiceNoCoT: model_key модели, которая без CoT и без stage-промпта "
                    "отвечает на запросы без tools (служебные вызовы агента). None → первый панелист. "
                    "Нужен непустой servers[].cot.off.",
    )

    @model_validator(mode="before")
    @classmethod
    def _apply_policy_preset(cls, data: Any) -> Any:
        """Применяет значения экономии по умолчанию и проверяет фиксированные флаги политики маршрута."""
        if not isinstance(data, dict) or not isinstance(data.get("routes"), dict):
            return data
        spec = data["routes"].get("complex")
        policy = spec.get("policy") if isinstance(spec, dict) else getattr(spec, "policy", None)
        preset = HARD_POLICY_PRESETS.get(policy)
        if not preset:
            return data
        if policy == "HardComboEconomyOptimized" and "judge_tools_from_panel" in data:
            preset = {k: v for k, v in preset.items() if k != "judge_tools_from_panel"}
        clash = sorted(k for k, v in preset.items() if k in data and data[k] != v)
        if clash:
            raise ValueError(
                f"{policy} включает {', '.join(f'{k}={preset[k]!r}' for k in clash)} сам — "
                "убери эти поля из YAML",
            )
        return {**data, **preset}

    @model_validator(mode="before")
    @classmethod
    def _default_panel_cot(cls, data: Any) -> Any:
        """cot: on членам панели, у которых cot не задан (см. docstring класса)."""
        if not isinstance(data, dict) or not isinstance(data.get("routes"), dict):
            return data
        routes = {}
        for name, spec in data["routes"].items():
            if isinstance(spec, dict) and isinstance(spec.get("panel"), list):
                spec = {**spec, "panel": [
                    {"cot": "on", **member} if isinstance(member, dict) else member
                    for member in spec["panel"]
                ]}
            routes[name] = spec
        return {**data, "routes": routes}

    @model_validator(mode="after")
    def _check_keys_resolve(self) -> "ColloquiumHardSwarmConfig":
        forbidden = sorted(f for f in _HARD_FORBIDDEN_FIELDS if f in self.model_fields_set)
        if forbidden:
            raise ValueError(
                f"ColloquiumHardSwarm не вызывает complexity_classifier / panel_selector / writer — убери {forbidden}",
            )
        if set(self.roles) != {"judge"}:
            raise ValueError(
                f"ColloquiumHardSwarm: roles — ровно одна роль 'judge' (есть: {sorted(self.roles)}); "
                "панель задаётся в routes.complex.panel",
            )
        servers = self.servers_by_key()
        if self.roles["judge"] not in servers:
            raise ValueError(
                f"roles['judge']='{self.roles['judge']}' has no matching server "
                f"(keys: {sorted(servers)})",
            )
        if set(self.routes) != {Route.complex}:
            raise ValueError(
                f"ColloquiumHardSwarm: routes — ровно один маршрут 'complex' "
                f"(есть: {sorted(r.value for r in self.routes)})",
            )

        spec = self.routes[Route.complex]
        if spec.policy not in HARD_POLICIES:
            raise ValueError(
                f"routes['complex'].policy='{spec.policy}' unknown for ColloquiumHardSwarm "
                f"(known: {list(HARD_POLICIES)})",
            )
        forbidden = sorted(f for f in _HARD_FORBIDDEN_ROUTE_FIELDS if f in spec.model_fields_set)
        if forbidden:
            raise ValueError(f"routes['complex']: у ColloquiumHardSwarm нет writer'а — убери {forbidden}")
        if not spec.panel:
            raise ValueError("routes['complex'].panel must be non-empty (панель = все кандидаты)")
        for member in spec.panel:
            if member.model_key not in servers:
                raise ValueError(
                    f"routes['complex'].panel references unknown model_key "
                    f"'{member.model_key}' (keys: {sorted(servers)})",
                )

        if spec.policy in _HARD_NATIVE_POLICIES:
            _check_native_route(spec, servers[self.roles["judge"]],
                                remote=self.model_backend == "remote_api")
        else:
            _check_review_json_route(spec)
        if ("combo_review_min_args_chars" in self.model_fields_set
                and spec.policy not in _HARD_COMBO_POLICIES):
            raise ValueError(
                f"combo_review_min_args_chars действует только у {list(_HARD_COMBO_POLICIES)} "
                f"(policy: {spec.policy}) — убери",
            )
        if spec.policy == "HardComboEconomyServiceNoCoT":
            service = self.service_model or spec.panel[0].model_key
            if service not in servers:
                raise ValueError(
                    f"service_model='{service}' has no matching server (keys: {sorted(servers)})",
                )
            off = servers[service].cot.off
            if not (off.chat_template_kwargs or off.extra_body):
                raise ValueError(
                    f"{spec.policy}: у service_model '{service}' пустой cot.off — задай выключение "
                    "thinking явно (chat_template_kwargs для vLLM, extra_body.reasoning для API)",
                )
        elif "service_model" in self.model_fields_set:
            raise ValueError(
                f"service_model действует только у HardComboEconomyServiceNoCoT (policy: {spec.policy}) — убери",
            )
        _check_backend(self)
        return self
