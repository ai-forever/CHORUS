"""colloquium — ансамбль языковых моделей за одним OpenAI-совместимым эндпоинтом."""

from .configs.config import ColloquiumHardSwarmConfig, ColloquiumSwarmConfig
from .swarm import ColloquiumSwarm
from .swarm_hard import ColloquiumHardSwarm

__all__ = ["ColloquiumHardSwarm", "ColloquiumHardSwarmConfig", "ColloquiumSwarm", "ColloquiumSwarmConfig"]
