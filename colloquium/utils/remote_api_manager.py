"""RemoteApiManager: models from a remote OpenAI-compatible API instead of your own vLLM."""

from __future__ import annotations

import logging
from typing import Dict, List

from ..configs.config import RemoteApiSpec, ServerSpec

logger = logging.getLogger(__name__)


class RemoteApiManager:
    gate = None  # ModelClient without a gate: there is no restart to wait for

    def __init__(self, servers: List[ServerSpec], remote_api: RemoteApiSpec):
        self._specs = servers
        self._remote_api = remote_api
        self._endpoints: Dict[str, str] = {s.key: remote_api.resolved_base_url for s in servers}

    @property
    def endpoints(self) -> Dict[str, str]:
        return dict(self._endpoints)

    def start_all(self) -> Dict[str, str]:
        session = self._remote_api.session
        logger.info("Remote API base=%s, session → headers=%s body=%s",
                    self._remote_api.resolved_base_url, session.headers, session.body_fields)
        for spec in self._specs:
            logger.info("  %s → %s", spec.key, spec.model_path)
        return self.endpoints

    def shutdown(self) -> None:
        return
