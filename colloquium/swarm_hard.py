"""ColloquiumHardSwarm: реализация SwarmBase для panel → judge — colloquium под сложный домен."""

from __future__ import annotations

import asyncio
import atexit
import logging
import os
import signal
import tempfile
from typing import Any, Dict, Type

from .configs.legacy import config_env
from .compat import SwarmBase
from .configs.config import ColloquiumHardSwarmConfig
from .policies.base import PipelinePolicy, PolicyDeps
from .policies.colloquium_hard import ColloquiumHardPolicy
from .policies.colloquium_hard_combo import ColloquiumHardComboPolicy
from .policies.colloquium_hard_economy import (
    HardComboEconomyOptimized,
    HardComboEconomyServiceNoCoT,
)
from .policies.colloquium_hard_native import ColloquiumHardNativePolicy
from .stages.complexity_classifier import _heuristic_lang
from .utils.remote_api_manager import RemoteApiManager
from .utils.model_client import ModelClient
from .utils.schemas import Route, get_request_id, get_request_sampling
from .utils.server_manager import ServerManager
from .utils.service_generation import bind_service_generation
from .utils.session_affinity import bind_session, current_session_key, reset_session
from .utils.tracer import Tracer

logger = logging.getLogger(__name__)

_POLICY_REGISTRY: Dict[str, Type[PipelinePolicy]] = {
    "ColloquiumHardPolicy": ColloquiumHardPolicy,              # уровень 0: JSON-ревью судьи, ответ собирает код
    "ColloquiumHardNativePolicy": ColloquiumHardNativePolicy,  # уровень 1: судья сам отдаёт нативный ответ
    "ColloquiumHardComboPolicy": ColloquiumHardComboPolicy,    # уровень 0 на длинных вызовах, иначе уровень 1
    "HardComboEconomyOptimized": HardComboEconomyOptimized,      # combo + флаги экономии всегда
    "HardComboEconomyServiceNoCoT": HardComboEconomyServiceNoCoT,  # + служебные без CoT, судья со своим мнением
}


class ColloquiumHardSwarm(SwarmBase):
    """Ансамбль panel → judge за одним OpenAI-эндпоинтом (без complexity_classifier / expert selector / writer)."""

    @classmethod
    def get_config_model(cls) -> Type[ColloquiumHardSwarmConfig]:
        return ColloquiumHardSwarmConfig

    def setup(self) -> None:
        config: ColloquiumHardSwarmConfig = self.config

        log_dir = config_env("COLLOQUIUM_LOG_DIR") or config.log_dir or tempfile.mkdtemp(prefix="colloquium_logs_")
        os.makedirs(log_dir, exist_ok=True)
        self._tracer = Tracer(os.path.join(log_dir, "traces"), enabled=config.debug)

        if config.model_backend == "remote_api":
            self._server_manager = RemoteApiManager(config.servers, config.remote_api)
        else:
            node_hosts = [h for h in config_env("COLLOQUIUM_NODE_HOSTS", "").split(",") if h]
            self._server_manager = ServerManager(
                config.servers, startup_timeout_sec=config.startup_timeout_sec,
                log_dir=os.path.join(log_dir, "vllm"),
                structured_backend=config.guided_backend,  # vLLM 0.23: backend задаётся на сервере
                node_rank=int(os.environ.get("NODE_RANK") or "0"),
                node_hosts=node_hosts,
                restart_wait_budget_sec=config.restart_wait_budget_sec,
                slow_health_strikes=config.watchdog_slow_health_strikes,
            )
        endpoints = self._server_manager.start_all()

        # teardown: atexit + сигналы (хост-процесс может не вызвать shutdown сам).
        atexit.register(self.shutdown)
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, self._signal_handler)
            except (OSError, ValueError):
                pass

        self._model_client = ModelClient(
            endpoints, config.servers_by_key(),
            seed=config.seed,
            request_timeout_sec=config.request_timeout_sec,
            gate=self._server_manager.gate,
            restart_wait_budget_sec=config.restart_wait_budget_sec,
            remote_api=config.remote_api,
        )

        route_spec = config.routes[Route.complex]
        logger.info("ColloquiumHardSwarm setup done: %d servers, policy=%s, panel=%s",
                    len(config.servers), route_spec.policy,
                    [m.model_key for m in route_spec.panel])

    async def generate(self, request: Dict[str, Any]) -> Dict[str, Any]:
        # Ключ сеанса — на весь запрос: по нему ModelClient шлёт вызовы в один DP-движок сервера.
        token = bind_session(request)
        try:
            with bind_service_generation(request, agentic_mode=self.config.agentic_mode):
                return await self._generate(request)
        finally:
            reset_session(token)

    async def _generate(self, request: Dict[str, Any]) -> Dict[str, Any]:
        config: ColloquiumHardSwarmConfig = self.config
        messages = request.get("messages") or []
        if not messages:
            raise ValueError("request has no messages")

        request_id = get_request_id(request)
        # Классификатора нет: маршрут один, язык промптов — эвристикой (доля кириллицы ≥ 10% → ru).
        language = _heuristic_lang(messages)
        route_spec = config.routes[Route.complex]
        policy_cls = _POLICY_REGISTRY[route_spec.policy]
        client_sampling = get_request_sampling(request)
        length_keys = ("max_tokens", "stop") if config.client_sampling_enabled else ("max_tokens",)
        client_length = {k: client_sampling[k] for k in length_keys if k in client_sampling}
        if config.client_sampling_enabled:
            enforced_sampling = {
                k: v
                for k, v in client_sampling.items()
                if k not in ("max_tokens", "stop")
            } or None
        else:
            enforced_sampling = None
        deps = PolicyDeps(
            model_client=self._model_client, config=config,
            route_spec=route_spec, complexity_classifier_result=None, language=language,
            tracer=self._tracer, request_id=request_id,
            enforced_sampling=enforced_sampling,
            client_length=client_length or None,
        )
        logger.info("language=%s policy=%s", language.value, route_spec.policy)

        # Якорь цепочки: входные messages/tools (вердикта маршрутизации нет — маршрут один).
        self._tracer.request(
            request_id, messages=messages, tools=request.get("tools"),
            language=language.value, policy=route_spec.policy,
            session=current_session_key(),
        )

        response = await policy_cls(deps).run(request)
        # Стабильный OpenAI model id для клиентов/nginx: agentic proxy.
        response["model"] = "colloquium"
        return response

    # -- teardown -------------------------------------------------------------

    def shutdown(self) -> None:
        manager = getattr(self, "_server_manager", None)
        if manager is not None:
            manager.shutdown()
        tracer = getattr(self, "_tracer", None)
        if tracer is not None:
            tracer.close()
        model_client = getattr(self, "_model_client", None)
        if model_client is not None:
            self._close_model_client(model_client)

    @staticmethod
    def _close_model_client(model_client: ModelClient) -> None:
        """Закрыть httpx-пул ModelClient'а. Корутину обязательно либо await'им, либо
        явно close() — иначе 'coroutine was never awaited' при shutdown."""
        coro = model_client.aclose()
        try:
            asyncio.run(coro)
        except RuntimeError:
            coro.close()
        except Exception:
            coro.close()

    def _signal_handler(self, signum: int, _frame: Any) -> None:
        logger.info("ColloquiumHardSwarm: signal %s → shutdown", signum)
        self.shutdown()
        raise KeyboardInterrupt
