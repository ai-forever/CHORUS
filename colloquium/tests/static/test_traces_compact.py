"""Cleaning traces/ at startup: leftovers are dropped, records of the live attempt are not."""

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
    """One attempt: complexity_classifier -> request (exactly in this order!) -> panel -> writer."""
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
    """A single attempt: nothing is lost, the files are not rewritten at all."""
    traces = _build(tmp_path, [_one_attempt("a", T0, writer=True)])
    stats = compact_traces(traces)
    assert stats["rows_dropped"] == 0
    assert len(_read(traces, "complexity_classifier")) == 1


def test_second_attempt_keeps_its_complexity_classifier(tmp_path):
    """Restart: the LAST attempt stays whole, together with its complexity_classifier."""
    later = T0 + timedelta(hours=2)
    traces = _build(tmp_path, [
        _one_attempt("a", T0, writer=False),          # cut before the writer
        _one_attempt("a", later, writer=True),        # finished
    ])
    stats = compact_traces(traces)
    assert stats["requests_dropped"] == 0
    complexity_classifier = _read(traces, "complexity_classifier")
    assert len(complexity_classifier) == 1
    assert complexity_classifier[0]["ts"] == later.isoformat()
    assert len(_read(traces, "panel")) == 2          # the double panel is not trimmed
    assert stats["rows_dropped"] == 4                # complexity_classifier+request+2 panel of the first attempt


def test_orphan_request_dropped_entirely(tmp_path):
    """A request that reached the writer in no attempt is dropped entirely."""
    traces = _build(tmp_path, [
        _one_attempt("a", T0, writer=True),
        _one_attempt("b", T0 + timedelta(seconds=5), writer=False),
    ])
    compact_traces(traces)
    assert [r["request_id"] for r in _read(traces, "complexity_classifier")] == ["a"]
    assert [r["request_id"] for r in _read(traces, "request")] == ["a"]


def test_completed_first_attempt_wins_over_broken_retry(tmp_path):
    """The client re-asked an already answered request, the repeat was cut: the full answer stays."""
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
    """A repeat after 0.1 s, with the complexity_classifier 0.5 s before its request record."""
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
    """The attempts overlap in time: they cannot be split, so nothing is dropped."""
    traces = _build(tmp_path, [{
        # two complexity_classifiers before BOTH request records: whose attempt it is, is unknown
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
    """An unknown line (a stage summary, a future file) must not be harmed."""
    traces = _build(tmp_path, [_one_attempt("a", T0, writer=False)])
    with open(os.path.join(traces, "panel_selector.jsonl"), "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"stage": "summary", "n": 1}) + "\n")
    compact_traces(traces)
    assert _read(traces, "panel_selector") == [{"stage": "summary", "n": 1}]


def _hard_attempt(rid: str, base: datetime, *, response: bool):
    """A ColloquiumHardPolicy attempt: no complexity_classifier and writer, the result is a response record."""
    return {
        "request": [(rid, base, None)],
        "panel": [(rid, base + timedelta(seconds=1), {"model_key": "m/a"})],
        "judge": [(rid, base + timedelta(seconds=2), None)],
        "response": [(rid, base + timedelta(seconds=2), {"source": "judge"})] if response else [],
    }


def test_response_anchors_writerless_chain(tmp_path):
    """Without a writer the chain ends with a response record: otherwise cleaning would erase all ColloquiumHardSwarm traces."""
    later = T0 + timedelta(hours=2)
    traces = _build(tmp_path, [
        _hard_attempt("a", T0, response=True),
        _hard_attempt("b", T0 + timedelta(seconds=5), response=False),   # leftover
        _hard_attempt("c", T0 + timedelta(seconds=9), response=False),   # cut…
        _hard_attempt("c", later, response=True),                        # …and finished on resume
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
