"""Tracer: per-stage tracing of the answer chain into JSONL (only with debug=true)."""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from typing import Any, Dict, Optional, TextIO

logger = logging.getLogger(__name__)

_STAGES = ("request", "complexity_classifier", "panel_selector", "panel", "judge", "writer", "response")


class Tracer:
    """Writes per-stage JSONL traces. No-op when disabled (debug=false)."""

    def __init__(self, traces_dir: str, *, enabled: bool):
        self._enabled = enabled
        self._dir = traces_dir
        self._handles: Dict[str, TextIO] = {}
        if enabled:
            os.makedirs(traces_dir, exist_ok=True)
            logger.info("tracing enabled → %s", traces_dir)
            self._compact_previous_attempt()

    def _compact_previous_attempt(self) -> None:
        """Remove leftovers of a previous (interrupted) attempt from the logs: once, at startup."""
        if os.environ.get("NODE_RANK", "0") != "0":
            return
        try:
            from .traces_compact import compact_traces

            compact_traces(self._dir)
        except Exception as exc:  # pragma: no cover (cleanup is not critical for a run)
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
        # ts/request_id/stage go first: a single anchor for merging.
        row = {"request_id": request_id, "ts": datetime.now().isoformat(),
               "stage": stage, **record}
        try:
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            fh.flush()  # durability: the data is there even if the process is killed
        except Exception as exc:  # tracing must not fail the request
            logger.warning("tracer write failed (stage=%s): %s", stage, exc)

    # -- per stage (thin wrappers so that the calls read well in code) ---------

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
