"""Чистка traces/ при старте: выкинуть обрывки цепочек прошлого запуска."""

from __future__ import annotations

import bisect
import glob
import json
import logging
import os
from datetime import datetime
from typing import Any, Dict, Iterator, List, Optional

logger = logging.getLogger(__name__)

ANCHOR_STAGES = ("writer", "response")


def _parse_ts(value: Any) -> Optional[datetime]:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value))
    except ValueError:
        return None


def _iter_rows(path: str) -> Iterator[Dict[str, Any]]:
    """Строки журнала; битые пропускаются (недописанная последняя — норма после SIGKILL)."""
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def _stage_stamps(traces_dir: str, stage: str) -> Dict[str, List[datetime]]:
    """request_id -> отсортированные ts записей стадии (записи без ts пропускаем)."""
    stamps: Dict[str, List[datetime]] = {}
    path = os.path.join(traces_dir, f"{stage}.jsonl")
    if not os.path.exists(path):
        return stamps
    for row in _iter_rows(path):
        rid = str(row.get("request_id"))
        stamps.setdefault(rid, [])
        ts = _parse_ts(row.get("ts"))
        if ts is not None:
            stamps[rid].append(ts)
    for ts_list in stamps.values():
        ts_list.sort()
    return stamps


def _attempt_starts(traces_dir: str) -> Dict[str, Optional[List[datetime]]]:
    """request_id -> начала окон попыток, ВОЗРАСТАЮЩИЕ. None = разложить не удалось."""
    requests = _stage_stamps(traces_dir, "request")
    complexity_classifiers = _stage_stamps(traces_dir, "complexity_classifier")
    for rid, stamps in _stage_stamps(traces_dir, "classifier").items():
        complexity_classifiers[rid] = sorted(stamps + complexity_classifiers.get(rid, []))
    starts: Dict[str, Optional[List[datetime]]] = {}
    for rid, req_ts in requests.items():
        cls_ts = complexity_classifiers.get(rid, [])
        window: List[datetime] = []
        used = 0
        ok = True
        for req in req_ts:
            # complexity_classifier'ы этой попытки: всё, что не старше её request и новее прошлой границы.
            take = 0
            while used + take < len(cls_ts) and cls_ts[used + take] <= req:
                take += 1
            if take > 1:
                ok = False  # на одну попытку больше одного классификатора — не наш случай
                break
            start = min(req, cls_ts[used]) if take else req
            if window and start <= window[-1]:
                ok = False  # окна не возрастают: попытки наложились, судить нельзя
                break
            window.append(start)
            used += take
        if not ok or used != len(cls_ts):
            starts[rid] = None  # остались неразложенные complexity_classifier-записи
        else:
            starts[rid] = window
    return starts


def _window(ts: Optional[datetime], starts: List[datetime]) -> Optional[int]:
    """Номер окна попытки для записи; None — судить нельзя (нет ts)."""
    if len(starts) <= 1:
        return 0
    if ts is None:
        return None
    return max(0, bisect.bisect_right(starts, ts) - 1)


def _completed_windows(
    traces_dir: str, starts: Dict[str, Optional[List[datetime]]],
) -> Dict[str, int]:
    """request_id -> номер ПОСЛЕДНЕГО окна, в котором есть запись стадии-якоря (writer/response)."""
    completed: Dict[str, int] = {}
    for stage in ANCHOR_STAGES:
        path = os.path.join(traces_dir, f"{stage}.jsonl")
        if not os.path.exists(path):
            continue
        for row in _iter_rows(path):
            rid = str(row.get("request_id"))
            window = starts.get(rid) or []
            idx = _window(_parse_ts(row.get("ts")), window)
            if idx is None:
                idx = max(0, len(window) - 1)
            if idx > completed.get(rid, -1):
                completed[rid] = idx
    return completed


def compact_traces(traces_dir: str) -> Dict[str, int]:
    """Переписать журналы traces/, оставив только завершённые цепочки последней попытки."""
    stats = {"requests_total": 0, "requests_dropped": 0, "rows_dropped": 0}
    if not os.path.isdir(traces_dir):
        return stats

    starts = _attempt_starts(traces_dir)
    if not starts:
        return stats
    completed = _completed_windows(traces_dir, starts)
    ambiguous = {rid for rid, window in starts.items() if window is None}
    stats["requests_total"] = len(starts)
    # Брошенные = ни одной writer-записи И попытки разложились (иначе запрос не трогаем).
    stats["requests_dropped"] = len(
        set(starts) - set(completed) - ambiguous,
    )
    if ambiguous:
        logger.warning(
            "traces compact: %d запросов с неразложимыми попытками — оставлены как есть",
            len(ambiguous),
        )

    def keep(row: Dict[str, Any]) -> bool:
        if "request_id" not in row:
            return True  # запись не про конкретный запрос (напр. сводка стадии)
        rid = str(row.get("request_id"))
        if rid not in starts:
            return True  # request.jsonl про такой запрос не знает — судить не можем
        window = starts[rid]
        if window is None:
            return True  # попытки не разложились — не трогаем запрос вовсе
        if rid not in completed:
            return False  # запрос известен и НИ ОДНА попытка не доехала до writer — обрывок
        idx = _window(_parse_ts(row.get("ts")), window)
        if idx is None:
            return True  # без ts попытку не определить — оставляем
        return idx == completed[rid]  # иначе это запись другой (брошенной) попытки

    for path in sorted(glob.glob(os.path.join(traces_dir, "*.jsonl"))):
        kept_rows = []
        dropped = 0
        for row in _iter_rows(path):
            if keep(row):
                kept_rows.append(row)
            else:
                dropped += 1
        if not dropped:
            continue
        tmp_path = f"{path}.compact.tmp"
        with open(tmp_path, "w", encoding="utf-8") as fh:
            for row in kept_rows:
                fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
        stats["rows_dropped"] += dropped
        logger.info("traces compact: %s — выкинуто %d строк", os.path.basename(path), dropped)

    if stats["rows_dropped"]:
        logger.warning(
            "traces compact: убраны обрывки прошлой попытки — запросов брошено %d из %d, строк удалено %d",
            stats["requests_dropped"], stats["requests_total"], stats["rows_dropped"],
        )
    return stats
