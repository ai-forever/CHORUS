"""Общая обвязка статических тестов."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Корень репозитория (в нём лежит пакет colloquium).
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
    """Каждый тест начинает с одно-нодовой топологии."""
    for var in _TOPOLOGY_ENV:
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def single_node_configs():
    """Одно-нодовые ColloquiumSwarm-конфиги из configs/local/ — вход одноузловых тестов."""
    import yaml

    out = []
    for path in sorted(CONFIGS.glob("local/*/*.yaml")):
        data = yaml.safe_load(path.read_text())
        if data["swarm_class"].endswith("ColloquiumSwarm") and all(
                s.get("node_rank", 0) == 0 for s in data["servers"]):
            out.append(path)
    return out
