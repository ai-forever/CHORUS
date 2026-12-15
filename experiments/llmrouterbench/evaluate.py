"""Evaluate the CHORUS-Router Qwen3-235B / GPT-5 operating points on LLMRouterBench."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_THRESHOLD = 0.531209409236908
MODELS = ("qwen3-235b-a22b-2507", "gpt-5")


def read_records(root, dataset, split, model):
    for path in sorted((root / dataset).glob("**/" + model + "/*.json")):
        export = json.loads(path.read_text())
        if export["split"] == split:
            return {str(row["index"]): row for row in export["records"]}
    raise FileNotFoundError(f"Missing {dataset}/{split}/{model} in {root}")


def evaluate(bench, manifest, predictions=None):
    scores = {}
    if predictions:
        with predictions.open() as stream:
            for line in stream:
                row = json.loads(line)
                if row["id"] in scores:
                    raise ValueError(f"Duplicate prediction: {row['id']}")
                scores[row["id"]] = float(row["p_small_solves"])
    datasets = defaultdict(list)
    excluded = 0
    with manifest.open() as stream:
        for row in csv.DictReader(stream):
            if row["overlap"]:
                excluded += 1
                continue
            dataset, split, index = row["id"].split("/")
            probability = scores[row["id"]] if predictions else float(row["p_small_solves"])
            if not 0 <= probability <= 1:
                raise ValueError(f"Invalid probability for {row['id']}")
            datasets[dataset, split].append((index, probability))
    arrays = []
    for (dataset, split), queries in datasets.items():
        weak, strong = [read_records(bench, dataset, split, model) for model in MODELS]
        rows = []
        for idx, p in queries:
            w, s = weak[idx], strong[idx]
            rows.append([p, w["score"] or 0, s["score"] or 0, w["cost"] or 0, s["cost"] or 0])
        arrays.append(np.array(rows, dtype=float).T)

    def point(tau):
        scores, cost, lite = [], 0.0, 0
        for p, ws, ss, wc, sc in arrays:
            mask = p >= tau
            scores.append(np.where(mask, ws, ss).mean())
            cost += np.where(mask, wc, sc).sum()
            lite += int(mask.sum())
        return dict(tau=tau, macro_acc=float(np.mean(scores)*100), total_cost=float(cost),
                    avg_cost_per_1k=float(cost*1000/n), pct_weak=100*lite/n)

    n = sum(len(a[0]) for a in arrays)
    probabilities = np.unique(np.concatenate([a[0] for a in arrays]))
    thresholds = np.unique(np.r_[np.quantile(probabilities, np.linspace(0, 1, 501)),
                                 np.linspace(0, 1, 201), DEFAULT_THRESHOLD, 1.000001])
    return dict(n_samples=n, excluded=excluded, datasets=sorted(d for d, _ in datasets),
                weak=point(0), strong=point(1.000001), default=point(DEFAULT_THRESHOLD),
                curve=[point(float(t)) for t in thresholds])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bench", type=Path, help="LLMRouterBench/results/bench directory")
    parser.add_argument("--manifest", type=Path, default=HERE / "queries.csv")
    parser.add_argument("--predictions", type=Path, help="JSONL output from the CHORUS-Router CLI")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.bench, args.manifest, args.predictions), indent=2))
