# CHORUS-Router · LLMRouterBench

Download and unpack the published LLMRouterBench results ([bench-release.tar.gz](https://huggingface.co/datasets/NPULH/LLMRouterBench), 1.3 GB) and pass the unpacked directory to the scripts. The scripts read model scores and costs from the benchmark results. `queries.csv` contains query IDs, router probabilities and flags for overlap with the router’s training and validation data. [Benchmark report](../../BENCHMARKS.md#llmrouterbench)

## Eight benchmarks, all queries

```bash
python -m pip install numpy
python experiments/llmrouterbench/evaluate.py /path/to/bench-release > summary.json
```

The script excludes 1,056 queries that overlap with the router’s training data and scores the remaining 11,390. Expected output: `strong` (GPT-5) — 69.44 points and $33.52 per 1,000 queries; `default` (threshold 0.5312) — 64.34 points, $13.94 and 81% of queries sent to Qwen, that is 92.7% of GPT-5’s quality at a 58% saving. `curve` is the threshold sweep. Threshold 0.9061, the cheapest within 0.5 points of GPT-5, gives 99.3% of the quality and a 7% saving.

## Six benchmarks, paper test splits

The script needs a clone of the [LLMRouterBench repository](https://github.com/ynulihao/LLMRouterBench): its loader builds the 70/30 splits. The other routers’ results come from Tables 12–13 of the paper (`paper_table12_perf.csv`, `paper_table13_cost.csv`).

```bash
python -m pip install numpy pyyaml loguru
git clone https://github.com/ynulihao/LLMRouterBench /path/to/LLMRouterBench
python experiments/llmrouterbench/compare_routers.py /path/to/bench-release --lrb /path/to/LLMRouterBench
```

Expected output: CHORUS-Router — 93.57% of GPT-5’s quality at a 61.30% saving; OpenRouter — 68.23% and 33.44%.

## Router inference

To repeat inference, install the router dependencies, download the weights and run these commands from the repository root.

```bash
python experiments/llmrouterbench/prepare_queries.py /path/to/bench-release > questions.jsonl
python -m router.cli --input questions.jsonl --output predictions.jsonl
python experiments/llmrouterbench/evaluate.py /path/to/bench-release --predictions predictions.jsonl
```

Check the exclusion mask against local train and validation files (`instruction` field):

`python experiments/llmrouterbench/prepare_queries.py /path/to/bench-release --training-files train/*.jsonl val/*.jsonl`
