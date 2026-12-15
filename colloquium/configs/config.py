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
    """Recursively substitute ${VAR}/${VAR:default} from os.environ into the strings of a structure."""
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

# SwarmConfigBase: the base pydantic config of a swarm (see compat.py).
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
    """One vLLM server (``vllm serve``) or a provider model (``model_backend: remote_api``)."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    model_path: str = Field(
        ...,
        description="HF path / local path of the model for `vllm serve`; with model_backend=remote_api, "
                    "the provider's model id (goes into the request's model field).",
    )
    model_key: Optional[str] = Field(
        None,
        description="Model key in ModelClient/roles. Defaults to model_path. "
                    "Set it by hand only for replicas of the same model.",
    )
    port: int = Field(..., description="Port of the server's OpenAI-compatible API.")
    host: str = Field(
        "localhost",
        description="Server host. ⚠️ IGNORED in MULTI-NODE mode: the address to call "
                    "comes from the COLLOQUIUM_NODE_HOSTS map by node_rank, and vLLM itself binds "
                    "0.0.0.0 (see ServerManager._dial_host). Only matters on a single node.",
    )
    node_rank: int = Field(
        0,
        description="Rank of the node that starts THIS server (NODE_RANK). 0 = master. "
                    "Each node spawns only its own servers and reaches the rest over the network. "
                    "Default 0 → single-node config.",
    )
    cuda_visible_devices: Optional[str] = Field(
        None, description="CUDA_VISIBLE_DEVICES value for the process (e.g. '0' or '1,2').",
    )
    tensor_parallel_size: int = Field(1, description="--tensor-parallel-size.")
    data_parallel_size: int = Field(
        1, description="--data-parallel-size (model replicas; sharded over the GPUs in cuda_visible_devices).",
    )
    dtype: str = Field("auto", description="--dtype.")
    gpu_memory_utilization: Optional[float] = Field(None, description="--gpu-memory-utilization.")
    max_model_len: Optional[int] = Field(None, description="--max-model-len.")
    trust_remote_code: bool = Field(False, description="--trust-remote-code.")
    reasoning_parser: Optional[str] = Field(
        None, description="--reasoning-parser (e.g. 'openai_gptoss' for a gpt-oss judge in vLLM 0.19).",
    )
    tool_call_parser: Optional[str] = Field(None, description="--tool-call-parser (for the writer).")
    enable_auto_tool_choice: bool = Field(
        False, description="--enable-auto-tool-choice (the writer needs it for native tool calls).",
    )
    guided_backend_override: Optional[str] = Field(
        None,
        description="Overrides the global guided_backend ONLY for this server "
                    "(--structured-outputs-config backend). Needed e.g. for the Mistral tokenizer: "
                    "xgrammar fails on it with Lark→EBNF on guided requests → use 'guidance'. "
                    "None → the global SwarmConfig.guided_backend is used.",
    )
    extra_vllm_args: Dict[str, Any] = Field(
        default_factory=dict,
        description="Other `vllm serve` flags as {'--flag': value} or {'flag': True}. "
                    "dict/list values are serialized to JSON (e.g. for --speculative-config).",
    )
    env: Dict[str, str] = Field(
        default_factory=dict,
        description="Extra environment variables of the vLLM process (e.g. VLLM_USE_DEEP_GEMM=0).",
    )
    default_extra_body: Dict[str, Any] = Field(
        default_factory=dict,
        description="extra_body added to EVERY request to this server (merged with the per-call one).",
    )
    default_chat_template_kwargs: Dict[str, Any] = Field(
        default_factory=dict,
        description="Default chat_template_kwargs (e.g. {'enable_thinking': false} "
                    "for reasoning-off panel models).",
    )
    cot: CotProfiles = Field(
        default_factory=CotProfiles,
        description="Per-call CoT profiles; selected by routes[*].writer_cot / panel[*].cot.",
    )

    @property
    def key(self) -> str:
        return self.model_key or self.model_path


class SamplingParams(BaseModel):
    """Sampling for non-writer roles (the writer inherits the request parameters)."""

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
    """Panel member: model key + its sampling. Duplicate model_key values are allowed
    (the "N identical models at high temperature" trick). The prompt is shared by the whole
    panel (taken from the policy by language), it is NOT set here."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    model_key: str = Field(..., description="Model key (must be among servers).")
    sampling: SamplingParams = Field(default_factory=SamplingParams)
    cot: Optional[CotMode] = Field(
        None,
        description="Per-call CoT profile for this panel member. None → server defaults only.",
    )
    seed_offset: int = Field(
        0, description="Seed offset of the panel member (model_client.seed + seed_offset); for duplicate model_key values.",
    )


class PanelSelectorSpec(BaseModel):
    """Configuration of the LLM expert selector that picks a subset of the panel."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    selector_class: Literal["StructuredPanelSelector"] = "StructuredPanelSelector"
    model_key: str = Field(
        ..., description="Server model key and the model field in the structured expert selector prompts.",
    )
    candidate_count: int = Field(
        ..., ge=1, description="Expected number of candidates in routes[*].panel.",
    )
    selected_count: int = Field(
        ..., ge=1, description="How many unique candidates the expert selector must pick.",
    )
    sampling: SamplingParams = Field(
        default_factory=SamplingParams,
        description="Optional override on top of servers[].cot.off for the expert selector call. "
                    "Empty (default) → only the server cot profile (cot=off).",
    )
    inject_domain_few_shots: bool = Field(
        False,
        description="StructuredPanelSelector: insert few-shot domain examples into the prompt.",
    )
    emit_verifiability: bool = Field(
        False,
        description="StructuredPanelSelector: return domain + verifiable (JSON).",
    )
    prompt_version: str = Field(
        "v1",
        description="Panel selector prompt JSON version (v1, v2, …); files are never overwritten.",
    )
    prompts_dir: Literal["non_agentic", "agentic"] = Field(
        "non_agentic",
        description="Panel selector file set: non_agentic | agentic.",
    )
    domain_rankings_file: str = Field(
        "domain_rankings.json",
        description="Domain expert ranking for StructuredPanelSelector: a file name from "
                    "prompts/full_colloquium/panel_selector/<prompts_dir>/ or a path to your own JSON.",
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
    """Profile of one route: which policy and with what data."""

    model_config = ConfigDict(extra="forbid")

    policy: str = Field(..., description="Policy class name, e.g. 'FullColloquiumPolicy'.")
    prompt_version: Optional[str] = Field(
        None, description="Panel + judge prompt version (required for non-trivial routes).",
    )
    writer_prompt_version: Optional[str] = Field(
        None, description="Writer prompt version (required for full colloquium; trivial → None = no prompt).",
    )
    agent_prompt_version: Optional[str] = Field(
        None,
        description="Panel + judge prompt version on an agent/tool/multi-turn turn. None = do not switch.",
    )
    agent_writer_prompt_version: Optional[str] = Field(
        None,
        description="Writer prompt version on an agent turn. None → agent_prompt_version.",
    )
    writer_cot: Optional[CotMode] = Field(
        None,
        description="CoT profile for writer calls on this route. None → server defaults only.",
    )
    writer_cot_without_tools: Optional[CotMode] = Field(
        None,
        description="TrivialPolicy / ModelInferencePolicy: writer cot profile for a request without tools "
                    "(agent service calls: history compaction, memory check, formatter, finish gate). "
                    "None → writer_cot on all requests.",
    )

    # --- full-colloquium fields (ignored for trivial) ---
    panel: List[PanelMemberSpec] = Field(
        default_factory=list, description="Panel members (full colloquium only).",
    )
    panel_guided_json: bool = Field(
        True, description="The panel returns structured JSON (complex) or plain text (simple).",
    )
    panel_tool_calls_as_text: bool = Field(
        False, description="Return the panelist's tool_calls (tool_choice=auto) and append them to the answer as text. False: off.",
    )
    judge_salvage_truncated_json: bool = Field(
        False, description="Complete the judge's truncated JSON. False: off.",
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
        False, description="Panelist: empty content → extract final_answer from reasoning. False: off.",
    )
    judge_reasoning_fallback: bool = Field(
        False, description="Judge: empty content → parse the answer from reasoning. False: off.",
    )
    writer_strip_leading_newlines: bool = Field(
        False, description="Strip leading newlines from the writer's content. False: off.",
    )
    writer_promote_reasoning_with_tools: bool = Field(
        True, description="Lift reasoning into content when the writer's answer is empty and the "
                          "request has tools. Without tools it is always lifted (stages/writer.py); "
                          "False → do not lift with tools (the agent would get prose instead of a tool call).",
    )
    judge_reasoning_effort: Optional[str] = Field(
        None, description="Judge reasoning_effort for this route ('low'|'medium'|'high').",
    )
    judge_sampling: SamplingParams = Field(
        default_factory=SamplingParams,
        description="Optional override on top of the judge's servers[].cot.on. "
                    "Empty (default) → only the cot profile (cot=on).",
    )
    writer_reasoning: Optional[bool] = Field(
        None,
        description="Per-request control of the WRITER's thinking (enable_thinking). Needed when "
                    "the writer shares a vLLM server with a complexity_classifier/panelist whose thinking mode "
                    "differs: True → the writer reasons, False → it does not, None → untouched (inherits "
                    "the server's default_chat_template_kwargs). The complexity_classifier turns thinking off itself. "
                    "Mutually exclusive with writer_cot (see the validator): one switch controlled by two "
                    "mechanisms would be a silent conflict.",
    )
    judge_max_tokens: Optional[int] = Field(
        None,
        description=(
            "Override judge max_tokens. None (default): client sampling when "
            "enforce_client_sampling, else judge_sampling. "
            "If set, forces this max_tokens on the judge call."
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
                "writer_cot_without_tools is set without writer_cot: set the profile for turns with tools explicitly too",
            )
        if self.writer_reasoning is not None and self.writer_cot is not None:
            raise ValueError(
                "writer_reasoning and writer_cot are both set: pick one mechanism "
                "for controlling the writer's thinking (writer_reasoning=enable_thinking per-request, "
                "writer_cot=server cot profile)",
            )
        return self

    def resolve_judge_sampling(
        self, enforced: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Optional override on top of servers[judge].cot.on (the judge is called with cot=on)."""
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
    """ModelInferencePolicy: reasoning is set by the config alone (cot profile), extra fields are an error."""
    forbidden = sorted(f for f in _MODEL_INFERENCE_FORBIDDEN_ROUTE_FIELDS if f in spec.model_fields_set)
    if forbidden:
        raise ValueError(
            f"routes['{route}']: ModelInferencePolicy returns the model answer as is, remove {forbidden}",
        )
    if spec.writer_cot is None:
        raise ValueError(
            f"routes['{route}']: ModelInferencePolicy requires writer_cot: the model's reasoning/sampling "
            "comes from the config cot profile, not from the client",
        )
    for mode in {spec.writer_cot, spec.writer_cot_without_tools} - {None}:
        options = writer.cot.get(mode)
        if not options.chat_template_kwargs and not options.sampling:
            raise ValueError(
                f"routes['{route}']: writer '{writer.key}' has an empty cot.{mode}: "
                "set effort/thinking (chat_template_kwargs) and sampling explicitly",
            )


def _check_node_ranks(servers: List[ServerSpec]) -> None:
    """Node ranks must be contiguous from 0: a gap means the requested node got no
    model and its GPUs sit idle, which is almost always a config typo."""
    ranks = {s.node_rank for s in servers}
    if min(ranks) < 0:
        raise ValueError(f"node_rank must be >= 0 (got: {sorted(ranks)})")
    expected = set(range(max(ranks) + 1))
    if ranks != expected:
        raise ValueError(
            f"node_rank values must be contiguous from 0: unused {sorted(expected - ranks)} "
            f"(present: {sorted(ranks)})",
        )
    seen: Dict[Any, str] = {}
    for s in servers:
        slot = (s.node_rank, s.host, s.port)
        if slot in seen:
            raise ValueError(
                f"servers '{seen[slot]}' and '{s.key}' on the same node (node_rank={s.node_rank}) "
                f"share port {s.port}: give each its own",
            )
        seen[slot] = s.key


ModelBackend = Literal["vllm", "remote_api"]


class RemoteSessionSpec(BaseModel):
    """How to pass a session id to the provider so that turns of one task hit its cache."""

    model_config = ConfigDict(extra="forbid")

    headers: List[str] = Field(
        default_factory=lambda: ["X-Session-ID"],
        description="Headers that carry the session id. []: do not send.",
    )
    body_fields: List[str] = Field(
        default_factory=list,
        description="Request body fields with the session id (session_id for OpenRouter, prompt_cache_key for "
                    "OpenAI). Only the ones the provider knows.",
    )


class RemoteApiSpec(BaseModel):
    """Connection to a remote OpenAI-compatible API (model vendor, OpenRouter, …)."""

    model_config = ConfigDict(extra="forbid")

    base_url: str = Field(..., description="Provider base URL, e.g. https://openrouter.ai/api/v1")
    api_key: str = Field(..., description="API key; usually ${OPENROUTER_API_KEY} from .env")
    headers: Dict[str, str] = Field(
        default_factory=dict,
        description="Extra HTTP headers (OpenRouter: HTTP-Referer, X-Title). Empty ones are skipped.",
    )
    session: RemoteSessionSpec = Field(
        default_factory=RemoteSessionSpec,
        description="Passing the session id to the provider (prompt cache across task turns).",
    )

    @property
    def resolved_base_url(self) -> str:
        return self.base_url.rstrip("/")

    @property
    def resolved_headers(self) -> Dict[str, str]:
        return {k: v for k, v in self.headers.items() if v}


def _check_backend(config: "ColloquiumSwarmConfig") -> None:
    """remote_api ⇔ model_backend=remote_api; node/port layout applies only to your own vLLM."""
    if config.model_backend == "remote_api":
        if config.remote_api is None:
            raise ValueError(
                "model_backend='remote_api' requires a remote_api block (base_url, api_key)",
            )
        if not config.remote_api.api_key.strip():
            raise ValueError("remote_api.api_key is empty after env substitution")
        return
    if config.remote_api is not None:
        raise ValueError("remote_api is set but model_backend='vllm': set model_backend: remote_api")
    _check_node_ranks(config.servers)


class ColloquiumSwarmConfig(SwarmConfigBase):
    """Root ColloquiumSwarm config (the server validates it on top of the YAML)."""

    # extra='forbid'/frozen are inherited from SwarmConfigBase; so is swarm_class.

    model_backend: ModelBackend = Field(
        "vllm",
        description="vllm: your own vLLM servers (default). remote_api: provider models: "
                    "model_path of each ServerSpec = model id, connection in remote_api, no GPUs needed.",
    )
    remote_api: Optional[RemoteApiSpec] = Field(
        None, description="Connection to the remote API. Required with model_backend=remote_api.",
    )
    servers: List[ServerSpec] = Field(
        ...,
        description="vLLM servers started in setup(); with remote_api, provider models "
                    "(port/GPU/TP/DP are not used).",
    )
    roles: Dict[str, str] = Field(
        ...,
        description="Role -> model_key. Required roles: complexity_classifier, judge, writer "
                    "(the panel is set in routes[*].panel).",
    )
    routes: Dict[Route, RouteSpec] = Field(
        ..., description="Route (complexity_classifier output) -> policy profile.",
    )
    panel_selector: Optional[PanelSelectorSpec] = Field(
        None,
        description="Panel LLM expert selector. None keeps the static routes[*].panel.",
    )
    force_route: Optional[Route] = Field(
        None,
        description="If set, the complexity_classifier is NOT called: every request goes strictly "
                    "down this route (single model / debugging). E.g. force_route=trivial + one "
                    "writer server = the bare writer answer without panel/judge/complexity_classifier. "
                    "Must be present among routes.",
    )

    complexity_classifier_prompt_version: Optional[str] = Field(
        None,
        description="ComplexityClassifier prompt version (prompts/complexity_classifier/prompt_<lang>_<ver>.md). "
                    "Required when the complexity_classifier is called (force_route not set); with "
                    "force_route no complexity_classifier is needed → None is allowed.",
    )
    complexity_classifier_prompt_lang: str = Field(
        "ru",
        description="ComplexityClassifier prompt language (prompts/complexity_classifier/prompt_<lang>_<ver>.md). "
                    "The complexity_classifier ITSELF detects the language of the user answer (the language field in "
                    "its output), so the language of its OWN prompt cannot depend on that output: "
                    "it is set statically here (default 'ru'). For English benchmarks ("
                    "BFCL/IFBench) use 'en' → prompt_en_<ver>.md.",
    )
    complexity_classifier_task_type: bool = Field(
        False,
        description="Whether the complexity_classifier prompt emits a task_type field (then the guided_json schema "
                    "includes it). The binding to the prompt version lives here, in YAML, not in code: "
                    "a new prompt with task_type will not break because of a forgotten version list. "
                    "task_type is routing-only for now (not passed down the stages, only "
                    "into the trace). Must match what the chosen complexity_classifier_prompt_version describes.",
    )
    complexity_classifier_sampling: SamplingParams = Field(
        default_factory=lambda: SamplingParams(temperature=0.0, max_tokens=512),
        description="Override on top of servers[complexity_classifier].cot.off (the complexity_classifier is called with cot=off). "
                    "Default {temperature: 0, max_tokens: 512}: routing is deterministic "
                    "even if the field is forgotten (otherwise sampling would come from the cot profile, "
                    "e.g. temperature 0.7, and the same request would go to simple one time and complex the next).",
    )

    writer_default_max_tokens: int = Field(
        8192,
        description="Writer max_tokens when the client did not send one. "
                    "The client's max_tokens always wins. The panel does not use this default "
                    "(it has servers[].cot.sampling.max_tokens).",
    )

    forward_client_response_format: bool = Field(
        False,
        description="False (default) lets the writer use its configured format for ordinary calls. True applies the client response_format to the writer. Tool-free service calls can set response_format when a stage has no internal schema.",
    )
    enforce_client_sampling: bool = Field(False, description="In one-turn mode, allow client sampling. The YAML settings apply when false.")
    agentic_mode: bool = Field(
        False,
        validation_alias=AliasChoices("agentic_mode", "assume_tool_free_requests_are_service"),
        description="Enable agent mode. The client supplies generation options on tool-free calls. Tool calls use policy sampling.",
    )

    @property
    def client_sampling_enabled(self) -> bool:
        return self.enforce_client_sampling and not self.agentic_mode

    guided_backend: str = Field("xgrammar", description="vLLM guided decoding backend.")
    log_dir: Optional[str] = Field(
        None,
        description="Log directory. Inside: vllm/ (vllm serve logs) and traces/ "
                    "(per-stage JSONL with debug). None → a temporary directory.",
    )
    debug: bool = Field(
        False,
        description="Enable per-stage chain tracing (complexity_classifier/panel/judge/"
                    "writer) into <log_dir>/traces/*.jsonl. Off by default.",
    )
    request_timeout_sec: float = Field(600.0, description="Timeout of one HTTP request to a model.")
    startup_timeout_sec: float = Field(1800.0, description="Timeout for servers to become ready.")
    restart_wait_budget_sec: float = Field(
        900.0,
        description="How long a request waits for a crashed server to restart BEFORE it is sent "
                    "(see utils/server_gate.py). Measured: restarting a large model with a warm "
                    "page cache takes 4–6 minutes, so 900 s covers it with margin. The wait "
                    "happens before sending and does not eat request_timeout_sec. 0 → gate off: "
                    "requests during the restart window fail, the panel runs with k−1, the judge degrades "
                    "to writer-only, and the metric is recorded as valid. Do not do that.",
    )
    watchdog_slow_health_strikes: Optional[int] = Field(
        None,
        description="How many consecutive /health TIMEOUTS of a live server the watchdog tolerates before "
                    "a restart. A timeout ≠ a dead engine: the process accepted the connection, but "
                    "the API server event loop is busy (DeepSeek-V4 stays silent for minutes on a long decode "
                    "while still returning answers). Connection refusals and 5xx "
                    "fall under the common threshold (8 checks). None → a timeout counts "
                    "as a hang, like any other failure.",
    )
    seed: int = Field(42, description="Global seed (fixed per request).")

    # -- convenience views ------------------------------------------------------

    def servers_by_key(self) -> Dict[str, ServerSpec]:
        return {s.key: s for s in self.servers}

    @model_validator(mode="before")
    @classmethod
    def _resolve_env(cls, data: Any) -> Any:
        """Substitute ${VAR}/${VAR:default} from the environment into all values BEFORE validation
        (one config → different GPU layouts via env, without a second YAML)."""
        return _interpolate_env(canonical_config(data)) if isinstance(data, dict) else data

    @model_validator(mode="after")
    def _check_keys_resolve(self) -> "ColloquiumSwarmConfig":
        keys = set(self.servers_by_key().keys())

        # force_route must exist among routes.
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
                        f"policy='{spec.policy}' (panel + judge; there are no defaults in code)",
                    )
                if not spec.writer_prompt_version:
                    raise ValueError(
                        f"routes['{route.value}'].writer_prompt_version is required for "
                        f"policy='{spec.policy}' (the writer restates the judge's analysis)",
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
                        f"{spec.policy} (needs a pool of domain experts)",
                    )

        _check_backend(self)

        # The complexity_classifier is called only without force_route → then its version is required.
        if self.force_route is None and not self.complexity_classifier_prompt_version:
            raise ValueError(
                "complexity_classifier_prompt_version is required when force_route is not set "
                "(the complexity_classifier routes every request; there are no defaults in code)",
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
# Policies with a level 0 JSON judge on long calls (combo_review_min_args_chars, agent_prompt_version).
_HARD_COMBO_POLICIES = ("ColloquiumHardComboPolicy", "HardComboEconomyOptimized", "HardComboEconomyServiceNoCoT")
# Preset defaults. HardComboEconomyOptimized allows an explicit tool-choice override.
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
# Level 0 judge versions (JSON / plain text) cannot be the native judge prompt.
_REVIEW_JSON_PREFIXES = ("simple", "agent", "single_critique")

_HARD_FORBIDDEN_FIELDS = (
    "force_route", "panel_selector",
    "complexity_classifier_prompt_version", "complexity_classifier_prompt_lang", "complexity_classifier_task_type",
    "complexity_classifier_sampling", "writer_default_max_tokens",
)
# Same for the route profile: hard policies do not read writer fields or VerifiableAdaptive* branches.
_HARD_FORBIDDEN_ROUTE_FIELDS = (
    "writer_prompt_version", "agent_writer_prompt_version", "writer_cot", "writer_cot_without_tools",
    "writer_reasoning", "writer_strip_leading_newlines", "writer_promote_reasoning_with_tools",
    "complex_verifiable_judge_version", "simple_judge_version", "complex_judge_version",
)


def _check_review_json_route(spec: RouteSpec) -> None:
    """Level 0 (ColloquiumHardPolicy): judge versions whose output code turns into the client answer."""
    if not spec.prompt_version or spec.prompt_version.startswith("single_critique"):
        raise ValueError(
            f"routes['complex'].prompt_version='{spec.prompt_version}': needs a version where the judge "
            "writes the user answer (v*/simple*); there are no defaults in code",
        )
    if spec.judge_reasoning_fallback and spec.prompt_version.startswith("simple"):
        raise ValueError(
            f"routes['complex']: judge_reasoning_fallback with prompt_version="
            f"'{spec.prompt_version}' would return the judge's CoT to the client: turn the fallback off",
        )
    # agent pack: the client answer is assembled from the judge's JSON review (JudgeAgentOutput).
    if spec.agent_prompt_version and not spec.agent_prompt_version.startswith("agent"):
        raise ValueError(
            f"routes['complex'].agent_prompt_version='{spec.agent_prompt_version}': "
            "expected agent* (a JSON review of calls, tool_calls are assembled from it)",
        )


def _check_native_route(spec: RouteSpec, judge_server: ServerSpec, *, remote: bool = False) -> None:
    """Level 1 and combo: one panel and native judge prompt (``prompt_version``) for all turns."""
    if not spec.prompt_version or spec.prompt_version.startswith(_REVIEW_JSON_PREFIXES):
        raise ValueError(
            f"routes['complex'].prompt_version='{spec.prompt_version}': for {spec.policy} this is the prompt "
            "of the native judge (hard_v*), not a level 0 JSON / plain version",
        )
    # A provider handles call parsing itself; your own vLLM without a parser answers tool_choice=auto with 400.
    if not (judge_server.enable_auto_tool_choice and (remote or judge_server.tool_call_parser)):
        raise ValueError(
            f"{spec.policy}: judge '{judge_server.key}' answers the client with native calls, so its "
            "server needs enable_auto_tool_choice: true and tool_call_parser (otherwise vLLM answers 400 "
            "to tool_choice=auto)",
        )
    ignored = []
    if spec.panel_guided_json and "panel_guided_json" in spec.model_fields_set:
        ignored.append("panel_guided_json: true")
    if not spec.panel_tool_calls_as_text and "panel_tool_calls_as_text" in spec.model_fields_set:
        ignored.append("panel_tool_calls_as_text: false")
    if spec.judge_guided_json is not None:
        ignored.append("judge_guided_json")
    if ignored:
        raise ValueError(f"routes['complex'] ({spec.policy}): has no effect, remove {ignored}")
    if spec.policy in _HARD_COMBO_POLICIES:
        if not spec.agent_prompt_version or not spec.agent_prompt_version.startswith("agent"):
            raise ValueError(
                f"{spec.policy}: agent_prompt_version is the level 0 JSON judge (agent*) for "
                f"turns with long calls (got: {spec.agent_prompt_version!r})",
            )
        return
    if spec.agent_prompt_version:
        raise ValueError(
            f"{spec.policy}: there is no level 0 JSON judge, agent_prompt_version is unused, remove it",
        )
    if spec.judge_reasoning_fallback:
        raise ValueError(
            f"{spec.policy}: judge_reasoning_fallback is unused (the judge does not return CoT instead of "
            "an answer), remove it",
        )


class ColloquiumHardSwarmConfig(ColloquiumSwarmConfig):
    """Root ColloquiumHardSwarm config: panel (all candidates) → judge, the judge answers the client."""

    agentic_mode: bool = Field(
        True,
        validation_alias=AliasChoices("agentic_mode", "assume_tool_free_requests_are_service"),
        description="Enable agent mode. The client supplies generation options on tool-free calls. Tool calls use policy sampling.",
    )
    max_tool_calls: Optional[int] = Field(
        None, ge=1,
        description="How many calls to return to the client per turn (in order): from the judge review at level 0, "
                    "from the judge's native answer at level 1. None → all that passed the checks. The "
                    "agent_v7 prompt was written for a writer: the judge marks keep on everything acceptable, including "
                    "alternatives for the same step.",
    )
    combo_review_min_args_chars: int = Field(
        2000, ge=1,
        description="ColloquiumHardComboPolicy: the turn goes to the level 0 JSON judge if at least one call "
                    "proposed by the panel carries arguments of at least N characters (a whole file, a patch, "
                    "a long script): on keep the client gets the panelist's original call, the judge does "
                    "not retype it. All other turns go to the level 1 native judge.",
    )
    skip_judge_without_tools: bool = Field(
        False,
        description="Request without tools (agent service requests: history compaction, finish gate, memory "
                    "check) → only the first panelist answers (routes.complex.panel[0]), its answer "
                    "goes to the client, the judge is not called. A judge with CoT on such requests hits "
                    "the client's max_tokens and degrades to the first panelist anyway. Empty answer → "
                    "regular turn (whole panel + judge).",
    )
    skip_judge_on_panel_agreement: bool = Field(
        False,
        description="All surviving panelists (≥ 2) proposed calls to the same set of functions → the client "
                    "gets the first one's calls as is, the judge is not called. Turns without calls and "
                    "disagreements are decided by the judge.",
    )
    judge_panel_position: Literal["head", "tail"] = Field(
        "head",
        description="Where the judge sees the panel answers. head: in the first system block together with the role, before "
                    "the history: the answers change every turn, so the judge's prefix cache "
                    "breaks on them and it recomputes the history. tail: only the static prompt in system, "
                    "panel answers as the last user message after the history: the prefix matches "
                    "the previous turn, the cache covers the whole history.",
    )
    judge_tools_from_panel: bool = Field(
        False,
        description="The judge chooses only among functions proposed by the panel. Level 1: a judge answer "
                    "with a function (or text) that no panelist had "
                    "is replaced by the answer of the panelist closest to the judge's choice. Level 0: such "
                    "add/fix/keep are dropped.",
    )
    service_model: Optional[str] = Field(
        None,
        description="HardComboEconomyServiceNoCoT: model_key of the model that, without CoT and without a stage prompt, "
                    "answers requests without tools (agent service calls). None → the first panelist. "
                    "Needs a non-empty servers[].cot.off.",
    )

    @model_validator(mode="before")
    @classmethod
    def _apply_policy_preset(cls, data: Any) -> Any:
        """Apply economy defaults and enforce the fixed flags for the route policy."""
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
                f"{policy} enables {', '.join(f'{k}={preset[k]!r}' for k in clash)} itself: "
                "remove these fields from the YAML",
            )
        return {**data, **preset}

    @model_validator(mode="before")
    @classmethod
    def _default_panel_cot(cls, data: Any) -> Any:
        """cot: on for panel members that have no cot set (see the class docstring)."""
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
                f"ColloquiumHardSwarm does not call complexity_classifier / panel_selector / writer, remove {forbidden}",
            )
        if set(self.roles) != {"judge"}:
            raise ValueError(
                f"ColloquiumHardSwarm: roles must hold exactly one role 'judge' (got: {sorted(self.roles)}); "
                "the panel is set in routes.complex.panel",
            )
        servers = self.servers_by_key()
        if self.roles["judge"] not in servers:
            raise ValueError(
                f"roles['judge']='{self.roles['judge']}' has no matching server "
                f"(keys: {sorted(servers)})",
            )
        if set(self.routes) != {Route.complex}:
            raise ValueError(
                f"ColloquiumHardSwarm: routes must hold exactly one route 'complex' "
                f"(got: {sorted(r.value for r in self.routes)})",
            )

        spec = self.routes[Route.complex]
        if spec.policy not in HARD_POLICIES:
            raise ValueError(
                f"routes['complex'].policy='{spec.policy}' unknown for ColloquiumHardSwarm "
                f"(known: {list(HARD_POLICIES)})",
            )
        forbidden = sorted(f for f in _HARD_FORBIDDEN_ROUTE_FIELDS if f in spec.model_fields_set)
        if forbidden:
            raise ValueError(f"routes['complex']: ColloquiumHardSwarm has no writer, remove {forbidden}")
        if not spec.panel:
            raise ValueError("routes['complex'].panel must be non-empty (the panel = all candidates)")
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
                f"combo_review_min_args_chars only applies to {list(_HARD_COMBO_POLICIES)} "
                f"(policy: {spec.policy}), remove it",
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
                    f"{spec.policy}: service_model '{service}' has an empty cot.off: turn "
                    "thinking off explicitly (chat_template_kwargs for vLLM, extra_body.reasoning for an API)",
                )
        elif "service_model" in self.model_fields_set:
            raise ValueError(
                f"service_model only applies to HardComboEconomyServiceNoCoT (policy: {spec.policy}), remove it",
            )
        _check_backend(self)
        return self
