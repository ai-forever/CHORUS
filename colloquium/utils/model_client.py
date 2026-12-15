"""ModelClient: the single entry point for calling any model by its key."""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

import httpx
from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI

from ..configs.config import CotMode, RemoteApiSpec, ServerSpec
from .server_gate import ServerGate
from .service_generation import apply_service_generation
from .session_affinity import DP_RANK_HEADER, dp_rank, provider_session_id

logger = logging.getLogger(__name__)

_MAX_INFRA_RETRIES = 2

_INFRA_STATUS = frozenset({502, 503, 504})

_OPENAI_NATIVE_SAMPLING = frozenset({
    "temperature", "top_p", "max_tokens", "max_completion_tokens",
    "presence_penalty", "frequency_penalty", "stop", "n", "logprobs",
    "top_logprobs", "logit_bias",
})


def _infra_failure_reason(exc: Exception) -> Optional[str]:
    """Tell "the server is not there right now" from "the model answered badly/slowly". None: not infrastructure."""
    if isinstance(exc, APITimeoutError):
        return None
    if isinstance(exc, APIConnectionError):
        return f"no connection to the server ({type(exc).__name__})"
    if isinstance(exc, APIStatusError) and exc.status_code in _INFRA_STATUS:
        return f"HTTP {exc.status_code}: server unavailable"
    return None


class ModelClient:
    """Routes requests to vLLM servers by model key."""

    def __init__(
        self,
        endpoints: Dict[str, str],
        servers_by_key: Dict[str, ServerSpec],
        *,
        seed: int,
        request_timeout_sec: float,
        gate: Optional[ServerGate] = None,
        restart_wait_budget_sec: float = 0.0,
        remote_api: Optional[RemoteApiSpec] = None,
    ):
        """``remote_api`` is set → endpoints lead to the provider: ``model`` carries
        ``model_path`` (the provider's id), guided JSON goes through ``response_format``, and
        instead of a DP rank there is a session id (``remote_api.session``)."""
        self._servers = servers_by_key
        self._remote_api = remote_api
        self._seed = seed
        self._gate = gate
        self._restart_wait_budget_sec = restart_wait_budget_sec

        limits = httpx.Limits(
            max_keepalive_connections=512, max_connections=2048, keepalive_expiry=300.0,
        )
        timeout = httpx.Timeout(connect=10.0, read=request_timeout_sec,
                                write=request_timeout_sec, pool=10.0)
        self._clients: Dict[str, AsyncOpenAI] = {}
        self._http_clients: List[httpx.AsyncClient] = []
        api_key = remote_api.api_key if remote_api is not None else "EMPTY"
        default_headers = remote_api.resolved_headers if remote_api is not None else {}
        for key, base_url in endpoints.items():
            http_client = httpx.AsyncClient(
                limits=limits, timeout=timeout, headers=default_headers or None,
            )
            self._http_clients.append(http_client)
            self._clients[key] = AsyncOpenAI(
                base_url=base_url, api_key=api_key, http_client=http_client,
                max_retries=0,
            )

    @property
    def seed(self) -> int:
        """Global seed (needed by stages that vary the seed on retry)."""
        return self._seed

    def supports_auto_tool_choice(self, model_key: str) -> bool:
        """Whether this model's server accepts ``tool_choice="auto"``."""
        spec = self._servers.get(model_key)
        if self._remote_api is not None:  # call parsing is on the provider side
            return bool(spec and spec.enable_auto_tool_choice)
        return bool(spec and spec.enable_auto_tool_choice and spec.tool_call_parser)

    async def call(
        self,
        model_key: str,
        messages: List[Dict[str, Any]],
        *,
        sampling: Optional[Dict[str, Any]] = None,
        guided_json: Optional[Dict[str, Any]] = None,
        chat_template_kwargs: Optional[Dict[str, Any]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        extra_body: Optional[Dict[str, Any]] = None,
        cot: Optional[CotMode] = None,
        seed: Optional[int] = None,
    ) -> Any:
        """One chat-completions call. Returns the full openai SDK response object."""
        if model_key not in self._clients:
            raise KeyError(f"unknown model_key '{model_key}' (known: {sorted(self._clients)})")
        spec = self._servers[model_key]
        cot_options = spec.cot.get(cot) if cot is not None else None

        body: Dict[str, Any] = {
            "model": spec.model_path if self._remote_api is not None else model_key,
            "messages": messages,
            "seed": self._seed if seed is None else seed,
            "stream": False,
        }
        effective_sampling: Dict[str, Any] = {}
        if cot_options is not None:
            effective_sampling.update(cot_options.sampling)
        if sampling:
            effective_sampling.update(sampling)

        ext_sampling: Dict[str, Any] = {}
        if effective_sampling:
            for k, v in effective_sampling.items():
                if k in _OPENAI_NATIVE_SAMPLING:
                    body[k] = v
                else:
                    ext_sampling[k] = v
        if tools is not None:
            body["tools"] = tools
        if tool_choice is not None:
            body["tool_choice"] = tool_choice

        merged_extra: Dict[str, Any] = dict(spec.default_extra_body)
        if cot_options is not None:
            merged_extra.update(cot_options.extra_body)
        if ext_sampling:
            merged_extra.update(ext_sampling)
        if guided_json is not None:
            if self._remote_api is not None:  # structured_outputs is a vLLM extension
                body["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": "colloquium_guided", "strict": True, "schema": guided_json},
                }
            else:
                merged_extra["structured_outputs"] = {"json": guided_json}

        merged_ctk: Dict[str, Any] = dict(spec.default_chat_template_kwargs)
        if cot_options is not None:
            merged_ctk.update(cot_options.chat_template_kwargs)
        if chat_template_kwargs:
            merged_ctk.update(chat_template_kwargs)
        if merged_ctk:
            merged_extra["chat_template_kwargs"] = merged_ctk

        if extra_body:
            merged_extra.update(extra_body)

        apply_service_generation(
            body, merged_extra, remote=self._remote_api is not None, internal_schema=guided_json is not None,
        )

        if self._remote_api is not None:
            sid = provider_session_id()
            if sid is not None:
                session = self._remote_api.session
                if session.headers:
                    body["extra_headers"] = {h: sid for h in session.headers}
                for field in session.body_fields:
                    merged_extra[field] = sid
        else:
            rank = dp_rank(spec.data_parallel_size)
            if rank is not None:
                body["extra_headers"] = {DP_RANK_HEADER: str(rank)}

        if merged_extra:
            body["extra_body"] = merged_extra

        return await self._send(model_key, body)

    async def _send(self, model_key: str, body: Dict[str, Any]) -> Any:
        """Send the request, honestly waiting out a server restart if one is in progress."""
        if self._gate is None:
            return await self._clients[model_key].chat.completions.create(**body)

        # One deadline for all attempts of this call: otherwise N retries would multiply the budget by N.
        deadline = time.monotonic() + self._restart_wait_budget_sec
        attempt = 0
        while True:
            await self._gate.wait_ready(model_key, deadline=deadline)
            try:
                return await self._clients[model_key].chat.completions.create(**body)
            except Exception as exc:
                reason = _infra_failure_reason(exc)
                if reason is None or attempt >= _MAX_INFRA_RETRIES:
                    raise
                if not self._gate.note_failure(model_key, reason):
                    raise
                attempt += 1
                logger.warning("[model_client:%s] infrastructure failure (%s) → waiting for the server and "
                               "retrying the request (attempt %d/%d)",
                               model_key, reason, attempt, _MAX_INFRA_RETRIES)

    async def aclose(self) -> None:
        for http_client in self._http_clients:
            try:
                await http_client.aclose()
            except Exception:
                pass
