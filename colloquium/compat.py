"""Базовые классы сварма: ``SwarmConfigBase`` (pydantic-конфиг) и ``SwarmBase``."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict

from pydantic import BaseModel, ConfigDict, Field


class SwarmConfigBase(BaseModel):
    swarm_class: str = Field(..., description="Класс сварма: colloquium.ColloquiumSwarm или colloquium.ColloquiumHardSwarm")
    model_config = ConfigDict(extra="forbid", frozen=True)


class SwarmBase(ABC):
    def __init__(self, config: SwarmConfigBase):
        self.config = config
        self.setup()

    @classmethod
    @abstractmethod
    def get_config_model(cls) -> type: ...

    @abstractmethod
    def setup(self) -> None: ...

    @abstractmethod
    async def generate(self, request: Dict[str, Any]) -> Dict[str, Any]: ...


__all__ = ["SwarmBase", "SwarmConfigBase"]
