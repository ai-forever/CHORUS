"""colloquium：一个 OpenAI 兼容端点背后的语言模型集成。"""

from .configs.config import ColloquiumHardSwarmConfig, ColloquiumSwarmConfig
from .swarm import ColloquiumSwarm
from .swarm_hard import ColloquiumHardSwarm

__all__ = ["ColloquiumHardSwarm", "ColloquiumHardSwarmConfig", "ColloquiumSwarm", "ColloquiumSwarmConfig"]
