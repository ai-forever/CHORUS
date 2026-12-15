"""The router without a server: one task, a jsonl file, or a check against the reference.

    python -m router.cli --check
    python -m router.cli --text "..."
    python -m router.cli --input tasks.jsonl --output routes.jsonl
"""
import argparse
import json
import sys
from pathlib import Path

from .hf.model import RouterModel
from .route import Router, task_text

EXAMPLES = Path(__file__).resolve().parent / "examples"
TOL = 0.03  # tolerance on p for the check: bf16 and different attention kernels (GPU / CPU) differ by ~1e-2


def main():
    ap = argparse.ArgumentParser(description="lite / hard for tasks, without an HTTP server")
    ap.add_argument("--text", help="a single task")
    ap.add_argument("--input", type=Path, help="jsonl: {id, text | messages}")
    ap.add_argument("--output", type=Path, help="where to write jsonl (stdout by default)")
    ap.add_argument("--check", action="store_true", help=f"check against examples/reference.jsonl (tolerance {TOL} on p)")
    a = ap.parse_args()
    model = RouterModel()
    router = Router(model.threshold)

    def run(rows):
        texts = [r.get("text") if r.get("text") is not None else task_text(r.get("messages") or []) for r in rows]
        out = []
        for r, s in zip(rows, model.score_many(texts)):
            if s["truncated"]:
                print(f"[{r.get('id')}] warning: {s['warning']}", file=sys.stderr)
            out.append(dict(id=r.get("id"), **s, **router.decide(s["p_small_solves"])))
        return out

    if a.check:
        ref = [json.loads(l) for l in open(EXAMPLES / "reference.jsonl")]
        bad = 0
        for r, got in zip(ref, run(ref)):
            d = abs(got["p_small_solves"] - r["p_small_solves"])
            ok = d < TOL and got["route"] == r["route"]
            bad += not ok
            print(f"{r['id']}: p {got['p_small_solves']:.4f} (expected {r['p_small_solves']:.4f}, |Δ| {d:.4f}) "
                  f"route {got['route']} (expected {r['route']}) {'OK' if ok else 'FAIL'}")
        sys.exit(1 if bad else 0)
    if not a.text and not a.input:
        ap.error("one of --text, --input or --check is required")
    rows = [dict(id=0, text=a.text)] if a.text else [json.loads(l) for l in open(a.input) if l.strip()]
    out = open(a.output, "w") if a.output else sys.stdout
    for r in run(rows):
        out.write(json.dumps(r, ensure_ascii=False) + "\n")
    out.flush()


if __name__ == "__main__":
    main()
