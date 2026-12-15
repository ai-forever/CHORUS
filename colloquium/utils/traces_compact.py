"""启动时清理 traces/：丢弃上一次运行残留的链路。"""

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
    """日志行；损坏的行会被跳过（SIGKILL 后最后一行不完整是正常的）。"""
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
    """request_id -> 各阶段记录排序后的 ts（没有 ts 的记录被跳过）。"""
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
    """request_id -> 各尝试窗口的起点，升序。None = 无法拆分。"""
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
            # 本次尝试的 complexity_classifier：不早于其 request、且晚于上一个边界的所有记录。
            take = 0
            while used + take < len(cls_ts) and cls_ts[used + take] <= req:
                take += 1
            if take > 1:
                ok = False  # 每次尝试有多个 complexity_classifier 不属于我们的情形
                break
            start = min(req, cls_ts[used]) if take else req
            if window and start <= window[-1]:
                ok = False  # 窗口不是升序：尝试之间有重叠，无法判断
                break
            window.append(start)
            used += take
        if not ok or used != len(cls_ts):
            starts[rid] = None  # 还剩下未分配的 complexity_classifier 记录
        else:
            starts[rid] = window
    return starts


def _window(ts: Optional[datetime], starts: List[datetime]) -> Optional[int]:
    """记录所属的尝试窗口编号；None：无法判断（没有 ts）。"""
    if len(starts) <= 1:
        return 0
    if ts is None:
        return None
    return max(0, bisect.bisect_right(starts, ts) - 1)


def _completed_windows(
    traces_dir: str, starts: Dict[str, Optional[List[datetime]]],
) -> Dict[str, int]:
    """request_id -> 含有锚点阶段（writer/response）记录的最后一个窗口的编号。"""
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
    """重写 traces/ 日志，只保留最后一次尝试中已完成的链路。"""
    stats = {"requests_total": 0, "requests_dropped": 0, "rows_dropped": 0}
    if not os.path.isdir(traces_dir):
        return stats

    starts = _attempt_starts(traces_dir)
    if not starts:
        return stats
    completed = _completed_windows(traces_dir, starts)
    ambiguous = {rid for rid, window in starts.items() if window is None}
    stats["requests_total"] = len(starts)
    # 被放弃 = 没有 writer 记录，并且尝试可以拆分（否则不动该请求）。
    stats["requests_dropped"] = len(
        set(starts) - set(completed) - ambiguous,
    )
    if ambiguous:
        logger.warning(
            "traces compact: %d requests with attempts that cannot be split, left as is",
            len(ambiguous),
        )

    def keep(row: Dict[str, Any]) -> bool:
        if "request_id" not in row:
            return True  # 不针对具体请求的记录（例如阶段汇总）
        rid = str(row.get("request_id"))
        if rid not in starts:
            return True  # request.jsonl 中没有这个请求：无法判断
        window = starts[rid]
        if window is None:
            return True  # 尝试无法拆分：不动该请求
        if rid not in completed:
            return False  # 请求已知，且没有任何一次尝试到达 writer：属于残留
        idx = _window(_parse_ts(row.get("ts")), window)
        if idx is None:
            return True  # 没有 ts 就无法确定属于哪次尝试：保留
        return idx == completed[rid]  # 否则就是另一次（被放弃的）尝试的记录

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
        logger.info("traces compact: %s: dropped %d lines", os.path.basename(path), dropped)

    if stats["rows_dropped"]:
        logger.warning(
            "traces compact: removed leftovers of the previous attempt: %d of %d requests abandoned, %d lines removed",
            stats["requests_dropped"], stats["requests_total"], stats["rows_dropped"],
        )
    return stats
