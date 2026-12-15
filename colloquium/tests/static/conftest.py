"""静态测试的公共 fixture。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# 仓库根目录（其中包含 colloquium 包）。
REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIGS = REPO_ROOT / "colloquium" / "configs"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from colloquium import compat  # noqa: E402


def _init_without_setup(self, *args, **kwargs):
    pass


compat.SwarmBase.__init__ = _init_without_setup

_TOPOLOGY_ENV = ("NODE_RANK", "COLLOQUIUM_NODE_HOSTS")


@pytest.fixture(autouse=True)
def clean_topology_env(monkeypatch):
    """每个测试都从单节点拓扑开始。"""
    for var in _TOPOLOGY_ENV:
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def single_node_configs():
    """configs/local/ 中的单节点 ColloquiumSwarm 配置：单节点测试的输入。"""
    import yaml

    out = []
    for path in sorted(CONFIGS.glob("local/*/*.yaml")):
        data = yaml.safe_load(path.read_text())
        if data["swarm_class"].endswith("ColloquiumSwarm") and all(
                s.get("node_rank", 0) == 0 for s in data["servers"]):
            out.append(path)
    return out
