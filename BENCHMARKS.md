# Benchmark performance

[Back to the README](README.md)

## Overview

To measure the quality gain from Colloquium, we compared each configuration with its constituent models running individually.

| Policy | Panel and purpose | Metric | Colloquium | Best single model from the panel |
|---|---|---|---|---|
| Full Colloquium | All 4 models. Best scores on single-step benchmarks. | Mean over 7 benchmarks¹ | 0.869 | 0.845 Qwen3.5-397B |
| Structured | Domain experts. Selecting models by domain saves compute. | 1 expert, mean over 8² | 0.680 | Full pool unavailable |
| Verifiable | Domain experts. Best single-step scores with small models (up to 4B active parameters). | Mean over 8 benchmarks² | 0.726 | 0.662 Qwen3.5-4B |
| Hard | All models at maximum reasoning effort. Best results on agentic tasks. | CoworkBench tasks solved³ | 79.2% | 77.7% both models |

Other formats: [PNG](docs/assets/table_policy_results.png) · [CSV](docs/data/table_policy_results.csv)

¹ GPQA-Diamond, HumanEval+, MATH-500, MMLU-Pro-EN, MMLU-RU, BFCL-v4, IFBench.<br>
² The same plus τ²-bench.<br>

³ CoworkBench used [Universal Agent 0.3.0](https://gitverse.ru/gigacode-ai/universal-agent). [Task IDs](docs/data/agent_tasks.json).

## Full Colloquium

<img src="docs/assets/chart_full_colloquium.png" alt="Full Colloquium against single models" width="720">

Average over 7 open benchmarks (GPQA-Diamond, HumanEval+, MATH-500, MMLU-Pro-EN, MMLU-RU, BFCL-v4, IFBench), reasoning
mode. Writer: GLM-5.2, judge: Qwen3.5-397B. Gain over the best single model: +2.4 pts on average, +6.6 pts on
GPQA-Diamond, +8.7 pts on IFBench.

| Benchmark | Colloquium (GLM-5.2, Qwen3.5-397B, Kimi-K2.6, Hy3) | Qwen3.5-397B | GLM-5.2 |
|---|---|---|---|
| GPQA-Diamond | **0.914** | 0.848 | 0.803 |
| HumanEval+ | **0.951** | 0.945 | **0.951** |
| MATH-500 | **0.966** | 0.952 | 0.752 |
| MMLU-Pro-EN | **0.882** | 0.876 | 0.872 |
| MMLU-RU | 0.907 | **0.919** | 0.917 |
| BFCL-v4 | 0.745 | 0.746 | **0.762** |
| IFBench | **0.717** | 0.630 | 0.703 |
| **average of 7** | **0.869** | 0.845 | 0.823 |

Other formats: [PNG](docs/assets/table_full-colloquium.png) · [CSV](docs/data/table_full-colloquium.csv)

## Structured

<img src="docs/assets/chart_structured.png" alt="Domain experts on small models" width="720">

The two Structured variants select one or two experts for the domain from the same pool: `Qwen3.5-4B`, `Qwen3-4B-Instruct-2507`, `Qwen3-4B-Thinking-2507`, `Mellum2-12B-A2.5B-Instruct`, `Mellum2-12B-A2.5B-Thinking`, `gemma-4-E4B-it`, `VibeThinker-3B`. The Full Colloquium comparison uses a four-model panel: `Qwen3.5-4B`, `Qwen3-4B-Instruct-2507`, `gemma-3-4b-it`, `Mellum2-12B-A2.5B-Instruct`.

One expert scored 0.680 on average across eight benchmarks, two experts scored 0.662, and standalone Qwen3.5-4B scored 0.662.

## Verifiable

<img src="docs/assets/chart_verifiable.png" alt="Verifiable on small and large models" width="100%">

* **Small models** (up to 4B active): 0.726 on average over 8 open benchmarks (GPQA-Diamond, HumanEval+, MATH-500, MMLU-Pro-EN, MMLU-RU, BFCL-v4, IFBench, τ²-bench), +6.4 pts over the best small model
  (Qwen3.5-4B, 0.662). IFBench doubled: 0.613 against 0.303.
* **Large models**: 0.864 on average over 7 open benchmarks (GPQA-Diamond, HumanEval+, MATH-500, MMLU-Pro-EN, MMLU-RU, BFCL-v4, IFBench) with one model in the panel, 0.5 pts below full Colloquium of
  four. The best IFBench (0.740) and BFCL-v4 (0.770) among all our configurations.

Small models, all 8 open benchmarks (best in each row in bold):

| Benchmark | Verifiable, small models | Base Colloquium, 4 models | Qwen3.5-4B | gpt-oss-20b |
|---|---|---|---|---|
| GPQA-Diamond | 0.702 | **0.742** | 0.677 | 0.631 |
| HumanEval+ | 0.902 | **0.933** | 0.793 | **0.933** |
| MATH-500 | **0.928** | 0.914 | 0.892 | 0.814 |
| MMLU-Pro-EN | 0.761 | 0.761 | **0.781** | 0.778 |
| MMLU-RU | **0.796** | 0.735 | 0.742 | 0.789 |
| BFCL-v4 | **0.596** | 0.515 | 0.565 | 0.509 |
| IFBench | **0.613** | 0.327 | 0.303 | 0.523 |
| τ²-bench | 0.509 | 0.525 | **0.540** | 0.279 |
| **average of 8** | **0.726** | 0.682 | 0.662 | 0.657 |

Verifiable · small-model expert pool: Qwen/Qwen3.5-4B, Qwen/Qwen3-4B-Instruct-2507, Qwen/Qwen3-4B-Thinking-2507, JetBrains/Mellum2-12B-A2.5B-Instruct, JetBrains/Mellum2-12B-A2.5B-Thinking, google/gemma-4-E4B-it, WeiboAI/VibeThinker-3B. Complexity classifier and writer — Qwen3.5-4B. Judge and expert selector — gpt-oss-20b.

Other formats: [PNG](docs/assets/table_verifiable-small.png) · [CSV](docs/data/table_verifiable-small.csv)

Large models, 7 open benchmarks in reasoning mode. The verifiable expert pool is GLM-5.2, Qwen3.5-397B, Kimi-K2.6, MiniMax-M3; the full Colloquium panel is GLM-5.2, Qwen3.5-397B, Kimi-K2.6, Hy3.

| Benchmark | Verifiable, 1 in the panel | Verifiable, 3 in the panel | Full Colloquium, 4 in the panel | Qwen3.5-397B | GLM-5.2 |
|---|---|---|---|---|---|
| GPQA-Diamond | 0.854 | 0.889 | **0.914** | 0.848 | 0.803 |
| HumanEval+ | 0.945 | **0.957** | 0.951 | 0.945 | 0.951 |
| MATH-500 | 0.960 | 0.934 | **0.966** | 0.952 | 0.752 |
| MMLU-Pro-EN | 0.866 | 0.867 | **0.882** | 0.876 | 0.872 |
| MMLU-RU | 0.911 | 0.905 | 0.907 | **0.919** | 0.917 |
| BFCL-v4 | **0.770** | 0.757 | 0.745 | 0.746 | 0.762 |
| IFBench | **0.740** | 0.690 | 0.717 | 0.630 | 0.703 |
| **average of 7** | 0.864 | 0.857 | **0.869** | 0.845 | 0.823 |

Verifiable · large-model expert pool: QuantTrio/GLM-5.2-Int4-Int8Mix, Qwen/Qwen3.5-397B-A17B-FP8, moonshotai/Kimi-K2.6, MiniMaxAI/MiniMax-M3-MXFP8. Complexity classifier and writer: GLM-5.2. Judge and expert selector: Qwen3.5-397B.

Other formats: [PNG](docs/assets/table_verifiable-large.png) · [CSV](docs/data/table_verifiable-large.csv)

## Hard

The CoworkBench evaluation covered 467 of 496 tasks. The other 29 lacked a reference solution. [CoworkBench and SWE-bench Verified task IDs](docs/data/agent_tasks.json).

Measured on CoworkBench³: office agentic tasks with reference solutions (documents, spreadsheets, files). The
metric is the share of solved tasks; an unfinished task counts as unsolved.


<img src="docs/assets/chart_hard_cowork.png" alt="CoworkBench: Colloquium of Qwen3.8-Flash-Next and DeepSeek-V4.1-Flash" width="100%">

Colloquium of Qwen3.8-Flash-Next and DeepSeek-V4.1-Flash solves 79.2% of tasks against 77.7% for each model alone and lies on
the Pareto front in both compute and time per task.

Compute per CoworkBench task was about 21 PFLOPs for Colloquium, 8.1 PFLOPs for Qwen3.8-Flash-Next, and 20 PFLOPs for DeepSeek-V4.1-Flash.

<img src="docs/assets/chart_hard_kimi_dsv4pro.png" alt="CoworkBench: Colloquium of Kimi-K2.6 and DeepSeek-V4-Pro" width="720">

Colloquium solves tasks that neither model solved: on the Kimi-K2.6 and DeepSeek-V4-Pro pair it solved 22 of the 163 tasks
that neither of the two solved.
For comparison: if we knew in advance which of the two models would solve each task, the result would be 65.1%.

On CoworkBench the Qwen3.8-Flash-Next / DeepSeek-V4.1-Flash pair averaged 42 turns per task versus 74 and 61 individually. The Kimi-K2.6 / DeepSeek-V4-Pro pair averaged 55 versus 77 and 71.

## SkillsBench

**Qwen3.8-Flash-Next + DeepSeek-V4.1-Flash solved 47 of 87 tasks (54.02%)** on SkillsBench Without Skills. The two Big models ran in Universal Agent 0.3.0 with `HardComboEconomyOptimized` and DeepSeek-V4.1-Flash as judge.

| Configuration | Tasks solved | Mean reward (partial credit) | Mean agent time per task |
|---|---:|---:|---:|
| CHORUS pair | 47/87 (54.02%) | 52.44% | 28.19 min |
| DeepSeek-V4.1-Flash alone | 44/87 (50.57%) | 48.54% | 18.59 min |

Both quality metrics cover all 87 tasks. Agent time is averaged over the same 50 tasks for both configurations. The charts compare the local runs with the Without Skills leaderboard snapshot. The highest public score in that snapshot was 51.5% for GPT-5.5 with OpenHands. [SkillsBench leaderboard](https://www.skillsbench.ai/leaderboard)

<img src="docs/assets/skillsbench_quality_speed_pareto.png" alt="Local SkillsBench runs and the top seven public results, by score and mean agent time" width="100%">

<img src="docs/assets/skillsbench_open_weights_pareto.png" alt="SkillsBench quality and time for open-weight models" width="100%">

## LLMRouterBench

**LLMRouterBench is an open-source benchmark for LLM routers. The comparisons below use GPT-5 as the reference model.** Our router, CHORUS-Router, chooses between Qwen3-235B-A22B-2507 and GPT-5. In the LLMRouterBench paper, HybridLLM, FrugalGPT and RouteLLM use the same pair. [arXiv](https://arxiv.org/abs/2601.07206) · [GitHub](https://github.com/ynulihao/LLMRouterBench)

The weights and the full model description with evaluations are in the [CHORUS-Router model card on Hugging Face](https://huggingface.co/ai-forever/CHORUS-router).

The router learned to predict success for Qwen3.6-35B-A3B. We applied it to Qwen3-235B-A22B-2507 / GPT-5 without retraining. [CSV](experiments/llmrouterbench/queries.csv) · [Python](experiments/llmrouterbench/evaluate.py)

CHORUS used its default threshold of 0.5312, selected on the validation split when the router was trained. Each benchmark contributes equally to the mean score. Savings are computed from total model-call costs relative to GPT-5 on the same requests.

### Eight benchmarks, all queries

Of the 12,446 LLMRouterBench queries, we excluded 1,056 that overlap with the router’s training or validation data: GPQA-Diamond, SWE-bench Verified and part of MMLU-Pro. Near-duplicates also counted as overlaps, for example the same question with different whitespace, letter case or answer order. On the remaining 11,390 queries from eight benchmarks, the router sent 81% of queries to Qwen and retained **92.7%** of GPT-5’s quality (64.34 points versus 69.44). The model-call cost per 1,000 queries fell from $33.52 to $13.94, a **58%** saving.

At threshold 0.91 the router retains 99.3% of GPT-5’s quality and saves 7%. This threshold was selected on the LLMRouterBench queries themselves, so the result is an upper bound.

### Six benchmarks, paper test splits

For the comparison with other routers we used the paper’s test splits: the authors trained routers on 70% of the queries of each benchmark, tested them on the remaining 30% and averaged the results over five seeds (42, 999, 2024, 2025, 3407). CHORUS-Router ran on the same 30% without retraining. Of the paper’s ten benchmarks we kept six: GPQA-Diamond, SWE-bench Verified and MMLU-Pro overlap with the router’s training data, and the paper has no OpenRouter result for τ²-bench. Results of the other routers are computed from Tables 12–13 of the paper. [LLMRouterBench experimental protocol](https://arxiv.org/html/2601.07206v1#A2.SS2)

| Router | Chooses from | Trained on LLMRouterBench data | Quality, % of GPT-5 | Savings |
|---|---|---|---|---|
| **CHORUS-Router, threshold 0.53** | 2 models | no | **93.6%** | **61.3%** |
| FrugalGPT | 2 models | on 70% of queries | 97.6% | 47.8% |
| HybridLLM | 2 models | on 70% of queries | 90.5% | 90.9% |
| RouteLLM (MF) | 2 models | on 70% of queries | 104.3% | 16.7% |
| GraphRouter (BL) | 13 models | on 70% of queries | 97.3% | 59.6% |
| Avengers-Pro, α = 0.40 | 13 models | on 70% of queries | 95.4% | 59.3% |
| OpenRouter Auto Router | not disclosed | not disclosed | 68.2% | 33.4% |

No router beats CHORUS-Router on both quality and savings at once. GraphRouter and Avengers-Pro come closest: their quality is 2–4 percentage points higher and their savings 2 points lower, but they choose from 13 models rather than two.

### Reproduction

Both evaluations are reproduced by the scripts in [`experiments/llmrouterbench`](experiments/llmrouterbench/README.md): `evaluate.py` for the eight benchmarks and `compare_routers.py` for the six-benchmark table.
