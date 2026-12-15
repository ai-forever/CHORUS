# 基准测试表现

[返回 README](README.md)

## 结果概览

为衡量 Colloquium 带来的质量提升，我们将每种配置与其中各模型单独运行时的表现进行了比较。

| 策略 | 面板与特点 | 指标 | Colloquium | 面板中的最佳单模型 |
|---|---|---|---|---|
| Full colloquium | 全部四个模型。单步基准得分最高。 | 7 个基准的平均分¹ | 0.869 | 0.845 Qwen3.5-397B |
| Structured | 领域专家。按领域选择模型，节省算力。 | 1 位专家，8 项平均² | 0.680 | 未测完整模型池 |
| Verifiable | 领域专家。使用小模型（激活参数不超过 40 亿）时，单步基准得分最高。 | 8 个基准的平均分² | 0.726 | 0.662 Qwen3.5-4B |
| Hard | 所有模型均使用最高推理强度。智能体任务表现最佳。 | CoworkBench 任务完成率³ | 79.2% | 77.7% 两个模型均为此值 |

其他格式：[PNG](docs/assets/table_policy_results.png) · [CSV](docs/data/table_policy_results.csv)

¹ GPQA-Diamond、HumanEval+、MATH-500、MMLU-Pro-EN、MMLU-RU、BFCL-v4、IFBench。<br>
² 以上各项再加 τ²-bench。<br>

³ CoworkBench 使用 [Universal Agent 0.3.0](https://gitverse.ru/gigacode-ai/universal-agent). [任务清单](docs/data/agent_tasks.json).

## Full colloquium

<img src="docs/assets/chart_full_colloquium.png" alt="Full colloquium 与单个模型的对比" width="720">

7 个公开基准（GPQA-Diamond、HumanEval+、MATH-500、MMLU-Pro-EN、MMLU-RU、BFCL-v4、IFBench）的平均分，推理模式。
writer：GLM-5.2，judge：Qwen3.5-397B。相对最佳单模型的提升：平均 +2.4 分，GPQA-Diamond +6.6 分，
IFBench +8.7 分。

| 基准测试 | Colloquium（GLM-5.2、Qwen3.5-397B、Kimi-K2.6、Hy3） | Qwen3.5-397B | GLM-5.2 |
|---|---|---|---|
| GPQA-Diamond | **0.914** | 0.848 | 0.803 |
| HumanEval+ | **0.951** | 0.945 | **0.951** |
| MATH-500 | **0.966** | 0.952 | 0.752 |
| MMLU-Pro-EN | **0.882** | 0.876 | 0.872 |
| MMLU-RU | 0.907 | **0.919** | 0.917 |
| BFCL-v4 | 0.745 | 0.746 | **0.762** |
| IFBench | **0.717** | 0.630 | 0.703 |
| **7 项平均** | **0.869** | 0.845 | 0.823 |

其他格式：[PNG](docs/assets/table_full-colloquium.png) · [CSV](docs/data/table_full-colloquium.csv)

## Structured

<img src="docs/assets/chart_structured.png" alt="小模型上的领域专家" width="720">

图中的两个 Structured 配置从同一候选池中为该领域选择一位或两位专家：`Qwen3.5-4B`, `Qwen3-4B-Instruct-2507`, `Qwen3-4B-Thinking-2507`, `Mellum2-12B-A2.5B-Instruct`, `Mellum2-12B-A2.5B-Thinking`, `gemma-4-E4B-it`, `VibeThinker-3B`。 作为对照，Full colloquium 的面板包含四个模型：`Qwen3.5-4B`, `Qwen3-4B-Instruct-2507`, `gemma-3-4b-it`, `Mellum2-12B-A2.5B-Instruct`。

八项基准平均分：一位专家为 0.680，两位专家为 0.662，单独运行的 Qwen3.5-4B 为 0.662。

## Verifiable

<img src="docs/assets/chart_verifiable.png" alt="小模型和大模型上的 Verifiable" width="100%">

* **小模型**（激活参数不超过 4B）：8 个公开基准（GPQA-Diamond、HumanEval+、MATH-500、MMLU-Pro-EN、MMLU-RU、BFCL-v4、IFBench、τ²-bench）平均 0.726，比最好的小模型（Qwen3.5-4B，0.662）高 6.4 分。
  IFBench 翻倍：0.613 对 0.303。
* **大模型**：面板中只有一个模型，7 个公开基准（GPQA-Diamond、HumanEval+、MATH-500、MMLU-Pro-EN、MMLU-RU、BFCL-v4、IFBench）平均 0.864，比四个模型的完整 colloquium 低 0.5 分。
  IFBench（0.740）和 BFCL-v4（0.770）为我们所有配置中最佳。

小模型，全部 8 个公开基准（粗体为每行最佳）：

| 基准测试 | Verifiable，小模型 | 基础 colloquium，4 个模型 | Qwen3.5-4B | gpt-oss-20b |
|---|---|---|---|---|
| GPQA-Diamond | 0.702 | **0.742** | 0.677 | 0.631 |
| HumanEval+ | 0.902 | **0.933** | 0.793 | **0.933** |
| MATH-500 | **0.928** | 0.914 | 0.892 | 0.814 |
| MMLU-Pro-EN | 0.761 | 0.761 | **0.781** | 0.778 |
| MMLU-RU | **0.796** | 0.735 | 0.742 | 0.789 |
| BFCL-v4 | **0.596** | 0.515 | 0.565 | 0.509 |
| IFBench | **0.613** | 0.327 | 0.303 | 0.523 |
| τ²-bench | 0.509 | 0.525 | **0.540** | 0.279 |
| **8 项平均** | **0.726** | 0.682 | 0.662 | 0.657 |

Verifiable · 小模型专家池: Qwen/Qwen3.5-4B, Qwen/Qwen3-4B-Instruct-2507, Qwen/Qwen3-4B-Thinking-2507, JetBrains/Mellum2-12B-A2.5B-Instruct, JetBrains/Mellum2-12B-A2.5B-Thinking, google/gemma-4-E4B-it, WeiboAI/VibeThinker-3B. 复杂度分类器与撰写者 — Qwen3.5-4B. 评审与专家选择器 — gpt-oss-20b。

其他格式：[PNG](docs/assets/table_verifiable-small.png) · [CSV](docs/data/table_verifiable-small.csv)

大模型，7 个公开基准，推理模式。verifiable 的专家池为 GLM-5.2、Qwen3.5-397B、Kimi-K2.6、MiniMax-M3；完整 colloquium 的面板为 GLM-5.2、Qwen3.5-397B、Kimi-K2.6、Hy3。

| 基准测试 | Verifiable，面板 1 个 | Verifiable，面板 3 个 | Full colloquium，面板 4 个 | Qwen3.5-397B | GLM-5.2 |
|---|---|---|---|---|---|
| GPQA-Diamond | 0.854 | 0.889 | **0.914** | 0.848 | 0.803 |
| HumanEval+ | 0.945 | **0.957** | 0.951 | 0.945 | 0.951 |
| MATH-500 | 0.960 | 0.934 | **0.966** | 0.952 | 0.752 |
| MMLU-Pro-EN | 0.866 | 0.867 | **0.882** | 0.876 | 0.872 |
| MMLU-RU | 0.911 | 0.905 | 0.907 | **0.919** | 0.917 |
| BFCL-v4 | **0.770** | 0.757 | 0.745 | 0.746 | 0.762 |
| IFBench | **0.740** | 0.690 | 0.717 | 0.630 | 0.703 |
| **7 项平均** | 0.864 | 0.857 | **0.869** | 0.845 | 0.823 |

Verifiable · 大模型专家池：QuantTrio/GLM-5.2-Int4-Int8Mix, Qwen/Qwen3.5-397B-A17B-FP8, moonshotai/Kimi-K2.6, MiniMaxAI/MiniMax-M3-MXFP8。 复杂度分类器与撰写者：GLM-5.2。评审与专家选择器：Qwen3.5-397B。

其他格式：[PNG](docs/assets/table_verifiable-large.png) · [CSV](docs/data/table_verifiable-large.csv)

## Hard

CoworkBench 共 496 项任务，其中 467 项纳入评测，其余 29 项缺少参考解。 [CoworkBench 与 SWE-bench Verified 任务清单](docs/data/agent_tasks.json).

在 CoworkBench³ 上评测：带参考解的办公智能体任务（文档、表格、文件）。指标是解决的任务占比；
未完成的任务计为未解决。


<img src="docs/assets/chart_hard_cowork.png" alt="CoworkBench：Qwen3.8-Flash-Next 与 DeepSeek-V4.1-Flash 的 colloquium" width="100%">

Qwen3.8-Flash-Next 与 DeepSeek-V4.1-Flash 的 colloquium 解决了 79.2% 的任务，每个模型单独为 77.7%，并且在每个任务的
算力和时间上都位于帕累托前沿。

在 CoworkBench 上，每项任务的计算量约为：Colloquium 21 PFLOPs，Qwen3.8-Flash-Next 8.1 PFLOPs，DeepSeek-V4.1-Flash 20 PFLOPs。

<img src="docs/assets/chart_hard_kimi_dsv4pro.png" alt="CoworkBench：Kimi-K2.6 与 DeepSeek-V4-Pro 的 colloquium" width="720">

colloquium 能解决两个模型都没解决的任务：在 Kimi-K2.6 与 DeepSeek-V4-Pro 的组合上，它解决了两者都没解决的 163 个任务中的
22 个。作为对比：如果事先知道两个模型中哪一个能解决每个任务，
结果将是 65.1%。

在 CoworkBench 上，Qwen3.8-Flash-Next / DeepSeek-V4.1-Flash 组合平均每项任务 42 轮，两模型单独运行分别为 74 和 61 轮。Kimi-K2.6 / DeepSeek-V4-Pro 组合为 55 轮，单独运行分别为 77 和 71 轮。

## SkillsBench

**Qwen3.8-Flash-Next 与 DeepSeek-V4.1-Flash 在 SkillsBench 的 Without Skills 设置下完成了 87 项任务中的 47 项（54.02%）。** 两个 Big 档模型在 Universal Agent 0.3.0 中使用 `HardComboEconomyOptimized` 策略，由 DeepSeek-V4.1-Flash 担任评审。

| 配置 | 完成任务数 | 平均奖励（含部分得分） | 每项任务的平均智能体用时 |
|---|---:|---:|---:|
| CHORUS 组合 | 47/87（54.02%） | 52.44% | 28.19 分钟 |
| 单独使用 DeepSeek-V4.1-Flash | 44/87（50.57%） | 48.54% | 18.59 分钟 |

两项质量指标均按全部 87 项任务计算。两种配置的平均用时取自相同的 50 项任务。图中对比了本地 运行与 Without Skills 公开榜单快照。快照中最高的公开成绩为 GPT-5.5 搭配 OpenHands 的 51.5%。[SkillsBench 排行榜](https://www.skillsbench.ai/leaderboard)

<img src="docs/assets/skillsbench_quality_speed_pareto.png" alt="SkillsBench 本地运行及公开榜单前七项的成绩和平均用时" width="100%">

<img src="docs/assets/skillsbench_open_weights_pareto.png" alt="SkillsBench 开放权重模型的成绩和平均用时" width="100%">

## LLMRouterBench

**LLMRouterBench 是用于评估 LLM 路由器的开源基准。** 我们的路由器 CHORUS-Router 在 Qwen3-235B-A22B-2507 与 GPT-5 之间选择。在 LLMRouterBench 论文中，HybridLLM、FrugalGPT 和 RouteLLM 使用相同的模型对。 [arXiv](https://arxiv.org/abs/2601.07206) · [GitHub](https://github.com/ynulihao/LLMRouterBench)

权重以及包含评测结果的完整模型说明见 [Hugging Face 上的 CHORUS-Router 模型卡片](https://huggingface.co/ai-forever/CHORUS-router)。

路由器训练时预测 Qwen3.6-35B-A3B 的成功率，在此直接应用于 Qwen3-235B-A22B-2507 / GPT-5。 [CSV](experiments/llmrouterbench/queries.csv) · [Python](experiments/llmrouterbench/evaluate.py)

CHORUS 使用默认阈值 0.5312，该阈值在训练路由器时于验证集上选定。各基准在平均得分中权重相同；成本节省比例以 GPT-5 在相同请求上的总调用成本为基准。

### 八项基准，全部请求

在 LLMRouterBench 的 12,446 条请求中，我们排除了与路由器训练集或验证集重合的 1,056 条：GPQA-Diamond、SWE-bench Verified 以及部分 MMLU-Pro。几乎相同的文本也算作重合，例如空格、大小写或选项顺序不同的同一问题。在其余八项基准的 11,390 条请求上，路由器把 81% 的请求交给 Qwen，保留了 GPT-5 **92.7%** 的质量（64.34 分对 69.44 分）。每 1,000 条请求的模型调用成本从 $33.52 降至 $13.94，降低 **58%**。

阈值为 0.91 时，路由器保留 GPT-5 99.3% 的质量，成本降低 7%。该阈值是在 LLMRouterBench 的请求上选定的，因此这一结果是上界估计。

### 六项基准，论文测试划分

与其他路由器比较时，我们使用论文的测试划分：作者在每项基准 70% 的请求上训练路由器，在其余 30% 上测试，并对五个随机种子（42、999、2024、2025、3407）取平均。CHORUS-Router 在相同的 30% 请求上运行，未经再训练。论文的十项基准中保留了六项：GPQA-Diamond、SWE-bench Verified 和 MMLU-Pro 与路由器训练数据重合，τ²-bench 在论文中没有 OpenRouter 的结果。其他路由器的结果根据论文表 12 和表 13 计算。[LLMRouterBench 实验设置](https://arxiv.org/html/2601.07206v1#A2.SS2)

| 路由器 | 候选模型数 | 是否使用 LLMRouterBench 数据训练 | 质量（相对 GPT-5） | 成本节省 |
|---|---|---|---|---|
| **CHORUS-Router，阈值 0.53** | 2 | 否 | **93.6%** | **61.3%** |
| FrugalGPT | 2 | 使用 70% 的请求 | 97.6% | 47.8% |
| HybridLLM | 2 | 使用 70% 的请求 | 90.5% | 90.9% |
| RouteLLM (MF) | 2 | 使用 70% 的请求 | 104.3% | 16.7% |
| GraphRouter (BL) | 13 | 使用 70% 的请求 | 97.3% | 59.6% |
| Avengers-Pro，α = 0.40 | 13 | 使用 70% 的请求 | 95.4% | 59.3% |
| OpenRouter Auto Router | 未公开 | 未公开 | 68.2% | 33.4% |

没有任何路由器在质量和成本节省上同时优于 CHORUS-Router。最接近的是 GraphRouter 和 Avengers-Pro：它们的质量高 2–4 个百分点，成本节省低 2 个百分点，但它们从 13 个模型中选择，而不是两个。

### 复现

两项评测均可用 [`experiments/llmrouterbench`](experiments/llmrouterbench/README.md) 中的脚本复现：八项基准用 `evaluate.py`，六项基准的表格用 `compare_routers.py`。
