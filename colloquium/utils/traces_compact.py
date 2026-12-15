"""Cleaning traces/ at startup: drop leftover chains of the previous run."""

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
    """Log lines; broken ones are skipped (an unfinished last line is normal after SIGKILL)."""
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
    """request_id -> sorted ts of the stage records (records without ts are skipped)."""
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
    """request_id -> starts of attempt windows, ASCENDING. None = could not be split."""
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
            # complexity_classifiers of this attempt: everything not older than its request and newer than the previous boundary.
            take = 0
            while used + take < len(cls_ts) and cls_ts[used + take] <= req:
                take += 1
            if take > 1:
                ok = False  # more than one complexity_classifier per attempt is not our case
                break
            start = min(req, cls_ts[used]) if take else req
            if window and start <= window[-1]:
                ok = False  # windows do not ascend: attempts overlap, cannot judge
                break
            window.append(start)
            used += take
        if not ok or used != len(cls_ts):
            starts[rid] = None  # unassigned complexity_classifier records remain
        else:
            starts[rid] = window
    return starts


def _window(ts: Optional[datetime], starts: List[datetime]) -> Optional[int]:
    """Attempt window number for a record; None: cannot judge (no ts)."""
    if len(starts) <= 1:
        return 0
    if ts is None:
        return None
    return max(0, bisect.bisect_right(starts, ts) - 1)


def _completed_windows(
    traces_dir: str, starts: Dict[str, Optional[List[datetime]]],
) -> Dict[str, int]:
    """request_id -> number of the LAST window that has a record of the anchor stage (writer/response)."""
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
    """Rewrite the traces/ logs keeping only finished chains of the last attempt."""
    stats = {"requests_total": 0, "requests_dropped": 0, "rows_dropped": 0}
    if not os.path.isdir(traces_dir):
        return stats

    starts = _attempt_starts(traces_dir)
    if not starts:
        return stats
    completed = _completed_windows(traces_dir, starts)
    ambiguous = {rid for rid, window in starts.items() if window is None}
    stats["requests_total"] = len(starts)
    # Abandoned = no writer record AND the attempts could be split (otherwise the request is left alone).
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
            return True  # a record not about a specific request (e.g. a stage summary)
        rid = str(row.get("request_id"))
        if rid not in starts:
            return True  # request.jsonl does not know this request: cannot judge
        window = starts[rid]
        if window is None:
            return True  # attempts could not be split: leave the request alone
        if rid not in completed:
            return False  # the request is known and NO attempt reached the writer: a leftover
        idx = _window(_parse_ts(row.get("ts")), window)
        if idx is None:
            return True  # without ts the attempt cannot be determined: keep it
        return idx == completed[rid]  # otherwise it is a record of another (abandoned) attempt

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
