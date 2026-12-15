"""ColloquiumSwarm: SwarmBase implementation for panel → judge → writer."""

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
from .configs.config import ColloquiumSwarmConfig
from .policies.base import PipelinePolicy, PolicyDeps
from .policies.full_colloquium import FullColloquiumPolicy
from .policies.model_inference import ModelInferencePolicy
from .policies.trivial import TrivialPolicy
from .policies.verifiable_adaptive_full_colloquium import VerifiableAdaptiveFullColloquium
from .policies.verifiable_adaptive_full_colloquium_large import VerifiableAdaptiveFullColloquiumLarge
from .stages.complexity_classifier import ComplexityClassifier, ComplexityClassifierResult, _heuristic_lang
from .utils.remote_api_manager import RemoteApiManager
from .utils.model_client import ModelClient
from .utils.schemas import get_request_id, get_request_sampling
from .utils.server_manager import ServerManager
from .utils.service_generation import bind_service_generation
from .utils.session_affinity import bind_session, current_session_key, reset_session
from .utils.tracer import Tracer

logger = logging.getLogger(__name__)

# Policy name registry (from RouteSpec.policy) → class.
_POLICY_REGISTRY: Dict[str, Type[PipelinePolicy]] = {
    "FullColloquiumPolicy": FullColloquiumPolicy,
    "TrivialPolicy": TrivialPolicy,
    "ModelInferencePolicy": ModelInferencePolicy,   # a single model as is, the answer is not edited
    "VerifiableAdaptiveFullColloquium": VerifiableAdaptiveFullColloquium,
    "VerifiableAdaptiveFullColloquiumLarge": VerifiableAdaptiveFullColloquiumLarge,
    "DomainCouncilFullColloquium": FullColloquiumPolicy,
}


class ColloquiumSwarm(SwarmBase):
    """panel → judge → writer ensemble behind one OpenAI endpoint."""

    @classmethod
    def get_config_model(cls) -> Type[ColloquiumSwarmConfig]:
        return ColloquiumSwarmConfig

    def setup(self) -> None:
        config: ColloquiumSwarmConfig = self.config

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
                structured_backend=config.guided_backend,  # vLLM 0.23: the backend is set on the server
                node_rank=int(os.environ.get("NODE_RANK") or "0"),
                node_hosts=node_hosts,
                restart_wait_budget_sec=config.restart_wait_budget_sec,
                slow_health_strikes=config.watchdog_slow_health_strikes,
            )
        endpoints = self._server_manager.start_all()

        # teardown: atexit + signals (the host process may not call shutdown itself).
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

        self._complexity_classifier = (
            None if config.force_route is not None
            else ComplexityClassifier(
                self._model_client, config.roles["complexity_classifier"],
                version=config.complexity_classifier_prompt_version,
                lang=config.complexity_classifier_prompt_lang,
                task_type=config.complexity_classifier_task_type,
                sampling=config.complexity_classifier_sampling.as_dict() or None,
                cot="off",
                tracer=self._tracer,
            )
        )

        # 4. Validation: every policy in routes is known to the registry.
        for route, spec in config.routes.items():
            if spec.policy not in _POLICY_REGISTRY:
                raise ValueError(
                    f"routes['{route.value}'].policy='{spec.policy}' unknown "
                    f"(known: {sorted(_POLICY_REGISTRY)})",
                )

        if config.panel_selector is not None:
            self._warmup_panel_selector(config)

        logger.info("ColloquiumSwarm setup done: %d servers, routes=%s",
                    len(config.servers), sorted(r.value for r in config.routes))

    def _warmup_panel_selector(self, config: ColloquiumSwarmConfig) -> None:
        """Builds the expert selector stage for every non-trivial route and loads its prompts."""
        from .stages.structured_panel_selector import StructuredPanelSelectorStage
        from .utils import prompts_loader

        spec = config.panel_selector
        for route, route_spec in config.routes.items():
            if route_spec.policy == "TrivialPolicy":
                continue
            StructuredPanelSelectorStage(self._model_client, spec, route_spec.panel, seed=config.seed)
        for lang in ("ru", "en"):
            if spec.emit_verifiability:
                prompts_loader.load_structured_panel_selector_verifiable_prompt(
                    spec.model_key, lang, prompt_version=spec.prompt_version,
                    prompts_dir=spec.prompts_dir,
                )
            else:
                prompts_loader.load_structured_panel_selector_prompt(
                    spec.model_key, lang, prompt_version=spec.prompt_version,
                    prompts_dir=spec.prompts_dir,
                )
            if spec.inject_domain_few_shots:
                prompts_loader.format_domain_few_shots(lang, prompts_dir=spec.prompts_dir)

    async def generate(self, request: Dict[str, Any]) -> Dict[str, Any]:
        token = bind_session(request)
        try:
            with bind_service_generation(request, agentic_mode=self.config.agentic_mode):
                return await self._generate(request)
        finally:
            reset_session(token)

    async def _generate(self, request: Dict[str, Any]) -> Dict[str, Any]:
        config: ColloquiumSwarmConfig = self.config
        messages = request.get("messages") or []
        if not messages:
            raise ValueError("request has no messages")

        request_id = get_request_id(request)
        if config.force_route is not None:
            result = ComplexityClassifierResult(route=config.force_route, language=_heuristic_lang(messages))
        else:
            result = await self._complexity_classifier.classify(messages, request_id=request_id)
        route_spec = config.routes.get(result.route)
        if route_spec is None:
            raise ValueError(f"no route config for '{result.route.value}'")

        policy_cls = _POLICY_REGISTRY[route_spec.policy]
        client_sampling = get_request_sampling(request)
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
            route_spec=route_spec, complexity_classifier_result=result, language=result.language,
            tracer=self._tracer, request_id=request_id,
            enforced_sampling=enforced_sampling,
        )
        logger.info("route=%s language=%s policy=%s",
                    result.route.value, result.language.value, route_spec.policy)

        # Chain anchor: incoming messages/tools + the routing verdict.
        self._tracer.request(
            request_id, messages=messages, tools=request.get("tools"),
            route=result.route.value, language=result.language.value,
            policy=route_spec.policy, session=current_session_key(),
        )

        response = await policy_cls(deps).run(request)
        # Stable OpenAI model id for clients/nginx (not the writer): agentic proxy.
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
        """Close the ModelClient's httpx pool. The coroutine must be either awaited or
        explicitly close()d, otherwise shutdown reports 'coroutine was never awaited'."""
        coro = model_client.aclose()
        try:
            asyncio.run(coro)
        except RuntimeError:
            coro.close()
        except Exception:
            coro.close()

    def _signal_handler(self, signum: int, _frame: Any) -> None:
        logger.info("ColloquiumSwarm: signal %s → shutdown", signum)
        self.shutdown()
        raise KeyboardInterrupt
