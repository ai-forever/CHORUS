"""Compare CHORUS-Router with the LLMRouterBench routers on the paper test splits (six benchmarks).

CHORUS-Router and OpenRouter are scored per query on the 30% test split of each seed; the splits come from the
LLMRouterBench loader (split_by_dataset_then_prompt, train_ratio=0.7). The other routers come from tables 12-13
of arXiv:2601.07206v1 (paper_table12_perf.csv, paper_table13_cost.csv). For every benchmark the score and the
test-split cost are averaged over the five seeds; quality and savings are relative to GPT-5 summed over benchmarks.
"""
import argparse
import csv
import json
import sys
import types
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
SEEDS = (42, 999, 2024, 2025, 3407)
WEAK, STRONG = "qwen3-235b-a22b-2507", "gpt-5"
THRESHOLD = 0.531209409236908
# GPQA-Diamond, SWE-bench Verified and MMLU-Pro overlap with the router training data; tau2-bench has no OpenRouter.
DATASETS = {"aime": "AIME", "livemathbench": "LMB.", "livecodebench": "LCB.", "hle": "HLE", "simpleqa": "SQA.",
            "arenahard": "AHARD."}
ROUTERS = ["FrugalGPT", "HybridLLM", "RouteLLM", "GraphRouter (BL)", "Avengers (alpha=0.40)", "Random Router"]


def load_paper(name):
    rows = list(csv.reader((HERE / name).open(encoding="utf-8")))
    header = rows[0][1:]
    return {r[0]: {b: None if v == "-" else float(v) for b, v in zip(header, r[1:])}
            for r in rows[1:]}


def read_openrouter(bench, dataset, split):
    for path in sorted((bench / dataset).glob("**/openrouter/*.json")):
        export = json.loads(path.read_text())
        if export["split"] == split:
            return {int(row["index"]): row for row in export["records"]}
    return {}


def per_query(lrb, bench, manifest):
    # Register the baselines packages empty so that only the loader is imported (no torch or pandas).
    sys.path.insert(0, str(lrb))
    for name, sub in (("baselines", "baselines"), ("baselines.adaptors", "baselines/adaptors")):
        module = types.ModuleType(name)
        module.__path__ = [str(lrb / sub)]
        sys.modules[name] = module
    from baselines.data_loader import BaselineDataLoader

    config = yaml.safe_load((lrb / "config" / "baseline_config_performance_cost.yaml").read_text())["baseline"]
    config["results_dir"] = str(bench)
    loader = BaselineDataLoader(config=config)
    records = loader.load_all_records()
    with manifest.open() as stream:
        p = {r["id"]: float(r["p_small_solves"]) for r in csv.DictReader(stream)}

    totals = defaultdict(lambda: np.zeros(2))  # (router, dataset) -> sum over seeds of (mean score, cost)
    openrouter = {}
    for seed in SEEDS:
        _, test = loader.split_by_dataset_then_prompt(records, train_ratio=0.7, random_seed=seed)
        table = defaultdict(dict)
        for r in test:
            if r.dataset_id in DATASETS and r.model_name in (WEAK, STRONG):
                table[r.dataset_id, r.split, r.record_index][r.model_name] = (float(r.score or 0), float(r.cost or 0))
        scores, costs = defaultdict(list), defaultdict(float)
        for (dataset, split, index), m in table.items():
            if len(m) < 2:
                continue
            (ws, wc), (ss, sc) = m[WEAK], m[STRONG]
            weak = p[f"{dataset}/{split}/{index}"] >= THRESHOLD
            if (dataset, split) not in openrouter:
                openrouter[dataset, split] = read_openrouter(bench, dataset, split)
            o = openrouter[dataset, split][index]
            for name, s, c in (("CHORUS-Router", ws if weak else ss, wc if weak else sc), ("GPT-5", ss, sc),
                               ("OpenRouter", float(o["score"] or 0), float(o["cost"] or 0))):
                scores[name, dataset].append(s)
                costs[name, dataset] += c
        for key, values in scores.items():
            totals[key] += (100 * np.mean(values), costs[key])
    return {key: value / len(SEEDS) for key, value in totals.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bench", type=Path, help="unpacked bench-release directory")
    parser.add_argument("--lrb", type=Path, required=True, help="clone of github.com/ynulihao/LLMRouterBench")
    parser.add_argument("--manifest", type=Path, default=HERE / "queries.csv")
    args = parser.parse_args()

    ours = per_query(args.lrb, args.bench, args.manifest)
    perf, cost = load_paper("paper_table12_perf.csv"), load_paper("paper_table13_cost.csv")
    rows = []
    gpt_s, gpt_c = (sum(ours["GPT-5", d][i] for d in DATASETS) for i in (0, 1))
    for name in ("CHORUS-Router", "OpenRouter"):
        s, c = (sum(ours[name, d][i] for d in DATASETS) for i in (0, 1))
        rows.append((name, "per query", 100 * s / gpt_s, 100 * (1 - c / gpt_c)))
    paper_s = sum(perf["GPT-5"][col] for col in DATASETS.values())
    paper_c = sum(cost["GPT-5"][col] for col in DATASETS.values())
    for name in ROUTERS:
        s = sum(perf[name][col] for col in DATASETS.values())
        c = sum(cost[name][col] for col in DATASETS.values())
        rows.append((name, "paper tables 12-13", 100 * s / paper_s, 100 * (1 - c / paper_c)))

    writer = csv.writer(sys.stdout)
    writer.writerow(["router", "source", "quality_pct_of_gpt5", "savings_pct"])
    for name, source, q, s in rows:
        writer.writerow([name, source, f"{q:.2f}", f"{s:.2f}"])


if __name__ == "__main__":
    main()
