"""Tracer：把回答链路按阶段追踪写入 JSONL（仅在 debug=true 时）。"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from typing import Any, Dict, Optional, TextIO

logger = logging.getLogger(__name__)

_STAGES = ("request", "complexity_classifier", "panel_selector", "panel", "judge", "writer", "response")


class Tracer:
    """写入各阶段的 JSONL trace。关闭时（debug=false）不做任何事。"""

    def __init__(self, traces_dir: str, *, enabled: bool):
        self._enabled = enabled
        self._dir = traces_dir
        self._handles: Dict[str, TextIO] = {}
        if enabled:
            os.makedirs(traces_dir, exist_ok=True)
            logger.info("tracing enabled → %s", traces_dir)
            self._compact_previous_attempt()

    def _compact_previous_attempt(self) -> None:
        """从日志中删除上一次（被中断的）尝试的残留：启动时执行一次。"""
        if os.environ.get("NODE_RANK", "0") != "0":
            return
        try:
            from .traces_compact import compact_traces

            compact_traces(self._dir)
        except Exception as exc:  # pragma: no cover（清理对运行并不关键）
            logger.warning("traces compact failed: %s", exc)

    @property
    def enabled(self) -> bool:
        return self._enabled

    def _write(self, stage: str, request_id: str, record: Dict[str, Any]) -> None:
        if not self._enabled:
            return
        fh = self._handles.get(stage)
        if fh is None:
            fh = open(os.path.join(self._dir, f"{stage}.jsonl"), "a", encoding="utf-8")
            self._handles[stage] = fh
        # ts/request_id/stage 放在最前面：合并时的统一锚点。
        row = {"request_id": request_id, "ts": datetime.now().isoformat(),
               "stage": stage, **record}
        try:
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            fh.flush()  # 持久性：即使进程被杀，数据也已写入
        except Exception as exc:  # 追踪不能导致请求失败
            logger.warning("tracer write failed (stage=%s): %s", stage, exc)

    # -- 按阶段（薄封装，使调用在代码中更易读）---------

    def request(self, request_id: str, **fields: Any) -> None:
        self._write("request", request_id, fields)

    def complexity_classifier(self, request_id: str, **fields: Any) -> None:
        self._write("complexity_classifier", request_id, fields)

    def panel_selector(self, request_id: str, **fields: Any) -> None:
        self._write("panel_selector", request_id, fields)

    def panel(self, request_id: str, **fields: Any) -> None:
        self._write("panel", request_id, fields)

    def judge(self, request_id: str, **fields: Any) -> None:
        self._write("judge", request_id, fields)

    def writer(self, request_id: str, **fields: Any) -> None:
        self._write("writer", request_id, fields)

    def response(self, request_id: str, **fields: Any) -> None:
        self._write("response", request_id, fields)

    def close(self) -> None:
        for fh in self._handles.values():
            try:
                fh.close()
            except Exception:
                pass
        self._handles = {}
