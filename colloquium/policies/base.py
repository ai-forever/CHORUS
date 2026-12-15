"""PipelinePolicy: интерфейс политики пайплайна."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Optional

from ..configs.config import ColloquiumSwarmConfig, RouteSpec
from ..stages.complexity_classifier import ComplexityClassifierResult
from ..utils.model_client import ModelClient
from ..utils.schemas import Lang
from ..utils.tracer import Tracer


@dataclass
class PolicyDeps:
    """Общие зависимости, прокидываемые в политику на каждый запрос."""

    model_client: ModelClient
    config: ColloquiumSwarmConfig
    route_spec: RouteSpec
    # None — свёрм без классификатора (ColloquiumHardSwarm): маршрут один, task_type нет.
    complexity_classifier_result: Optional[ComplexityClassifierResult]
    language: Lang
    tracer: Tracer
    request_id: str
    enforced_sampling: Optional[Dict[str, Any]] = None
    client_length: Optional[Dict[str, Any]] = None

    @property
    def lang(self) -> str:
        return self.language.value

    def role_key(self, role: str) -> str:
        return self.config.roles[role]


class PipelinePolicy(ABC):
    """Базовый класс политики. Реестр имён → классов — в swarm.py (и swarm_hard.py)."""

    def __init__(self, deps: PolicyDeps):
        self.deps = deps

    @abstractmethod
    async def run(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Выполнить пайплайн и вернуть OpenAI-ответ (как dict)."""
        raise NotImplementedError
