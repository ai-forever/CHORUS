"""节省型 hard 策略：HardComboEconomyOptimized、HardComboEconomyServiceNoCoT。"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from ..stages.writer import WriterStage
from ..utils.agentic import ResolvedRoutePrompts
from ..utils.schemas import usage_fields
from ..utils.server_gate import ServerUnavailable
from .colloquium_hard_combo import ColloquiumHardComboPolicy

logger = logging.getLogger(__name__)


class HardComboEconomyOptimized(ColloquiumHardComboPolicy):
    """ColloquiumHardComboPolicy + 由策略开启的节省开关（见 HARD_POLICY_PRESETS）。"""


class HardComboEconomyServiceNoCoT(HardComboEconomyOptimized):
    """HardComboEconomyOptimized + 服务性请求（不带 tools）交给一个不用 CoT 的模型。"""

    async def _first_panelist_turn(
        self, messages: List[Dict[str, Any]], resolved: ResolvedRoutePrompts,
    ) -> Optional[Dict[str, Any]]:
        """不带 tools 的请求 → 不用 CoT 的 ``service_model``，历史原样传入。为空 → None（普通回合）。"""
        config = self.deps.config
        model_key = config.service_model or self.deps.route_spec.panel[0].model_key
        writer = WriterStage(
            self.deps.model_client, model_key, policy=None, version=None, cot="off",
            strip_leading_newlines=True, promote_reasoning_with_tools=False,
            tracer=self.deps.tracer, request_id=self.deps.request_id,
        )
        try:
            resp = await writer.run(messages, request_sampling=dict(self.deps.client_length or {}))
        except ServerUnavailable:
            raise
        except Exception as exc:
            logger.warning("[hard_economy] service call to %s failed (%s) → regular turn", model_key, exc)
            return None
        content = resp.choices[0].message.content
        if not isinstance(content, str) or not content.strip():
            return None
        self._trace_extra["judge_skipped"] = "service"
        return self._respond(
            source=f"service:{model_key}", judge_mode=None, resolved=resolved,
            content=content, tool_calls=[], usage=usage_fields(resp),
        )
