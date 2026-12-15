"""PipelinePolicy：流水线策略接口。"""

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
    """每个请求传给策略的公共依赖。"""

    model_client: ModelClient
    config: ColloquiumSwarmConfig
    route_spec: RouteSpec
    # None：没有 complexity_classifier 的 swarm（ColloquiumHardSwarm）：只有一个路由，没有 task_type。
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
    """策略基类。名称 → 类的注册表在 swarm.py（以及 swarm_hard.py）中。"""

    def __init__(self, deps: PolicyDeps):
        self.deps = deps

    @abstractmethod
    async def run(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """运行流水线并返回 OpenAI 响应（dict）。"""
        raise NotImplementedError
