"""启动时清理 traces/：残留被丢弃，当前存活尝试的记录保留。"""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta

from colloquium.utils.traces_compact import compact_traces

T0 = datetime(2026, 7, 1, 12, 0, 0)


def _write(traces_dir: str, stage: str, rows) -> None:
    with open(os.path.join(traces_dir, f"{stage}.jsonl"), "w", encoding="utf-8") as fh:
        for rid, ts, extra in rows:
            row = {"request_id": rid, "ts": ts.isoformat(), "stage": stage}
            row.update(extra or {})
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read(traces_dir: str, stage: str):
    path = os.path.join(traces_dir, f"{stage}.jsonl")
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _one_attempt(rid: str, base: datetime, *, writer: bool):
    """一次尝试：complexity_classifier -> request（正是这个顺序！）-> panel -> writer。"""
    return {
        "complexity_classifier": [(rid, base, None)],
        "request": [(rid, base + timedelta(milliseconds=1), None)],
        "panel": [(rid, base + timedelta(seconds=1), {"model_key": "m/a"}),
                  (rid, base + timedelta(seconds=1), {"model_key": "m/b"})],
        "writer": [(rid, base + timedelta(seconds=3), None)] if writer else [],
    }


def _build(tmp_path, attempts) -> str:
    traces_dir = str(tmp_path)
    merged: dict = {}
    for attempt in attempts:
        for stage, rows in attempt.items():
            merged.setdefault(stage, []).extend(rows)
    for stage, rows in merged.items():
        _write(traces_dir, stage, sorted(rows, key=lambda r: r[1]))
    return traces_dir


def test_complexity_classifier_of_live_attempt_survives(tmp_path):
    """只有一次尝试：什么都不丢，文件根本不会被重写。"""
    traces = _build(tmp_path, [_one_attempt("a", T0, writer=True)])
    stats = compact_traces(traces)
    assert stats["rows_dropped"] == 0
    assert len(_read(traces, "complexity_classifier")) == 1


def test_second_attempt_keeps_its_complexity_classifier(tmp_path):
    """重启：【最后】一次尝试连同其 complexity_classifier 完整保留。"""
    later = T0 + timedelta(hours=2)
    traces = _build(tmp_path, [
        _one_attempt("a", T0, writer=False),          # 在 writer 之前中断
        _one_attempt("a", later, writer=True),        # 已完成
    ])
    stats = compact_traces(traces)
    assert stats["requests_dropped"] == 0
    complexity_classifier = _read(traces, "complexity_classifier")
    assert len(complexity_classifier) == 1
    assert complexity_classifier[0]["ts"] == later.isoformat()
    assert len(_read(traces, "panel")) == 2          # 双份 panel 不会被裁剪
    assert stats["rows_dropped"] == 4                # 第一次尝试的 complexity_classifier+request+2 条 panel


def test_orphan_request_dropped_entirely(tmp_path):
    """任何一次尝试都没有到达 writer 的请求会被整体丢弃。"""
    traces = _build(tmp_path, [
        _one_attempt("a", T0, writer=True),
        _one_attempt("b", T0 + timedelta(seconds=5), writer=False),
    ])
    compact_traces(traces)
    assert [r["request_id"] for r in _read(traces, "complexity_classifier")] == ["a"]
    assert [r["request_id"] for r in _read(traces, "request")] == ["a"]


def test_completed_first_attempt_wins_over_broken_retry(tmp_path):
    """客户端重新询问了已回答的请求，重复的那次被中断：完整的回答保留。"""
    traces = _build(tmp_path, [
        _one_attempt("a", T0, writer=True),
        _one_attempt("a", T0 + timedelta(hours=2), writer=False),
    ])
    compact_traces(traces)
    writer = _read(traces, "writer")
    assert len(writer) == 1
    complexity_classifier = _read(traces, "complexity_classifier")
    assert len(complexity_classifier) == 1 and complexity_classifier[0]["ts"] == T0.isoformat()


def test_fast_client_retry_keeps_its_complexity_classifier(tmp_path):
    """0.1 秒后的重复请求，complexity_classifier 比其 request 记录早 0.5 秒。"""
    slow = {
        "complexity_classifier": [("a", T0, None), ("a", T0 + timedelta(milliseconds=600), None)],
        "request": [("a", T0 + timedelta(milliseconds=500), None),
                    ("a", T0 + timedelta(milliseconds=600 + 500), None)],
        "panel": [("a", T0 + timedelta(seconds=2), {"model_key": "m/a"})],
        "writer": [("a", T0 + timedelta(seconds=3), None)],
    }
    traces = _build(tmp_path, [slow])
    compact_traces(traces)
    complexity_classifier = _read(traces, "complexity_classifier")
    assert len(complexity_classifier) == 1
    assert complexity_classifier[0]["ts"] == (T0 + timedelta(milliseconds=600)).isoformat()


def test_overlapping_attempts_left_untouched(tmp_path):
    """各次尝试在时间上重叠：无法拆分，因此什么都不丢弃。"""
    traces = _build(tmp_path, [{
        # 两个 complexity_classifier 都在两条 request 记录之前：不知道属于哪次尝试
        "complexity_classifier": [("a", T0, None), ("a", T0 + timedelta(milliseconds=10), None)],
        "request": [("a", T0 + timedelta(seconds=1), None),
                    ("a", T0 + timedelta(seconds=1, milliseconds=100), None)],
        "writer": [("a", T0 + timedelta(seconds=4), None)],
    }])
    stats = compact_traces(traces)
    assert stats["rows_dropped"] == 0
    assert len(_read(traces, "complexity_classifier")) == 2
    assert len(_read(traces, "request")) == 2


def test_rows_without_request_id_untouched(tmp_path):
    """未知的行（阶段汇总、未来的文件）不能被破坏。"""
    traces = _build(tmp_path, [_one_attempt("a", T0, writer=False)])
    with open(os.path.join(traces, "panel_selector.jsonl"), "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"stage": "summary", "n": 1}) + "\n")
    compact_traces(traces)
    assert _read(traces, "panel_selector") == [{"stage": "summary", "n": 1}]


def _hard_attempt(rid: str, base: datetime, *, response: bool):
    """ColloquiumHardPolicy 的一次尝试：没有 complexity_classifier 和 writer，结果是一条 response 记录。"""
    return {
        "request": [(rid, base, None)],
        "panel": [(rid, base + timedelta(seconds=1), {"model_key": "m/a"})],
        "judge": [(rid, base + timedelta(seconds=2), None)],
        "response": [(rid, base + timedelta(seconds=2), {"source": "judge"})] if response else [],
    }


def test_response_anchors_writerless_chain(tmp_path):
    """没有 writer 时链路以 response 记录结束：否则清理会抹掉 ColloquiumHardSwarm 的全部 trace。"""
    later = T0 + timedelta(hours=2)
    traces = _build(tmp_path, [
        _hard_attempt("a", T0, response=True),
        _hard_attempt("b", T0 + timedelta(seconds=5), response=False),   # 残留
        _hard_attempt("c", T0 + timedelta(seconds=9), response=False),   # 被中断……
        _hard_attempt("c", later, response=True),                        # ……并在恢复后完成
    ])
    compact_traces(traces)
    assert [r["request_id"] for r in _read(traces, "request")] == ["a", "c"]
    assert [r["request_id"] for r in _read(traces, "judge")] == ["a", "c"]
    judge_c = [r for r in _read(traces, "judge") if r["request_id"] == "c"]
    assert judge_c[0]["ts"] == (later + timedelta(seconds=2)).isoformat()


def test_completed_legacy_attempt_survives_new_retry(tmp_path):
    old = _one_attempt("a", T0, writer=True)
    old["classifier"] = old.pop("complexity_classifier")
    traces = _build(tmp_path, [old, _one_attempt("a", T0 + timedelta(hours=1), writer=False)])
    compact_traces(traces)
    assert len(_read(traces, "classifier")) == 1
    assert not _read(traces, "complexity_classifier")
