"""colloquium: an ensemble of language models behind one OpenAI-compatible endpoint."""

from .configs.config import ColloquiumHardSwarmConfig, ColloquiumSwarmConfig
from .swarm import ColloquiumSwarm
from .swarm_hard import ColloquiumHardSwarm

__all__ = ["ColloquiumHardSwarm", "ColloquiumHardSwarmConfig", "ColloquiumSwarm", "ColloquiumSwarmConfig"]
