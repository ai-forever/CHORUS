"""PipelinePolicy: the pipeline policy interface."""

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
    """Shared dependencies passed to the policy on every request."""

    model_client: ModelClient
    config: ColloquiumSwarmConfig
    route_spec: RouteSpec
    # None: a swarm without a complexity_classifier (ColloquiumHardSwarm): one route, no task_type.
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
    """Policy base class. The name → class registry lives in swarm.py (and swarm_hard.py)."""

    def __init__(self, deps: PolicyDeps):
        self.deps = deps

    @abstractmethod
    async def run(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Run the pipeline and return the OpenAI response (as a dict)."""
        raise NotImplementedError
