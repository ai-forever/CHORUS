# 模型选择指南

## 生成参数

- **普通请求使用策略配置。** 推荐设置 `enforce_client_sampling: false`，由配置决定面板、judge 和 writer 的采样与推理参数。客户端可以通过 `max_tokens` 覆盖负责回答的阶段的输出预算。
- **Agent 使用标准 OpenAI 请求。** 在 Agent 模式下，带工具的请求使用策略设置的采样和推理参数。无工具的请求视为辅助调用，Agent 显式传入的生成参数覆盖策略设置，包括输出上限、停止序列和 thinking。Hard 默认启用 Agent 模式。对于 Verifiable、ModelInference 等通用策略，在 Agent 专用服务的 YAML 中设置 `agentic_mode: true`。GPQA 等普通无工具任务应发送到单轮服务。
- **为推理预留充足预算。** 建议为面板、judge 和 writer（如有）启用 `cot: 'on'` 并使用模型支持的最高推理强度（支持时用 `reasoning_effort: max`）。在模型和上下文窗口允许时，每个阶段至少分配 **65,536** 个输出 token。普通请求显式传入的 `max_tokens` 建议不低于配置中的 `writer_default_max_tokens`。辅助请求可以指定较小的预算。

开放权重模型推荐 · 2026 年 12 月 4 日

[策略选择](POLICY.md) · [模型选择](MODELS.md) · [比较数据](models.json)

混合流量可先看 `average_quality`。如果任务类型明确，请看对应领域。点击模型名称可查看比较来源；JSON 包含得分、对照模型和权重链接。

## 规模档位

单位为十亿参数。激活参数采用每个解码 token 的公布值，稠密模型采用文本主干的标称规模。Device 按包含嵌入层的完整权重计算。部署前应按实际量化精度、上下文长度及并发数核算内存。

| | A = active · T = total (B) |
|---|---|
| On-device | T ≤ 4 |
| Small | A ≤ 4, T > 4 |
| Medium | A > 4, T ≤ 12 |
| Big | 4 < A < 17, T > 12 |
| Large | 17 ≤ A ≤ 27 |
| Huge | A > 27 |
| Frontier | 各规模开放权重模型中的领先者 |

## CHORUS 实测覆盖的规模档位

| 实测档位 | 实验 | 结果 |
|---|---|---|
| Small | Full Colloquium 组合 Qwen3.5-4B、Qwen3-4B-Instruct、Gemma-3-4B 和 Mellum2-12B-A2.5B | 八项基准平均 68.2%。 |
| On-device + Small | Structured 和 Verifiable 的候选池包括 VibeThinker-3B（On-device）和 Mellum2-12B-A2.5B（Small） | 八项基准平均分分别为单专家 Structured 68.0%、Verifiable 72.6%、单模型 Qwen3.5-4B 66.2%。 |
| Big + Big | Hard 在 CoworkBench 上组合 Qwen3.8-Flash-Next 与 DeepSeek-V4.1-Flash | 组合完成 79.2% 的任务，两款单模型均为 77.7%。 |
| Huge + Huge | Hard（ServiceNoCoT）在 CoworkBench 上组合 Kimi-K2.6 与 DeepSeek-V4-Pro | 组合完成 57.6% 的任务，单模型分别为 56.1% 和 53.5%。 |
| Large + Huge | Full 和 Verifiable 均使用 Qwen3.5-397B-A17B（Large）、GLM-5.2 和 Kimi-K2.6（Huge）。第四款模型分别为 Hy3（Large）和 MiniMax-M3（Large）。 | 七项基准平均分分别为 Full 86.9%、单专家 Verifiable 86.4%、单模型 Qwen3.5-397B-A17B 84.5%。 |
| Big + Big | SkillsBench Without Skills 使用 Qwen3.8-Flash-Next 和 DeepSeek-V4.1-Flash，由 DeepSeek-V4.1-Flash 担任评审 | 组合完成 47/87 项（54.02%），单独使用 DeepSeek 完成 44/87 项（50.57%）。 |
| Large + GPT-5 | 在 LLMRouterBench 上，路由器在 Qwen3-235B-A22B-2507（Large）与参数规模未公开的 GPT-5 之间选择 | 八项基准上保留了 GPT-5 平均分的 92.7%，模型调用成本降低了 58%。 |

下表的 Medium 推荐来自外部评测。Frontier 汇集不同规模的领先模型。[CHORUS 评测结果](../../BENCHMARKS.md)

## 各领域的领先模型

每格列出所引评测中的领先模型。横线表示现有证据不足。不同单元格的任务、代理框架及推理预算可能不同，得分只宜在同一项评测内比较。

综合质量采用已发表的综合指数，或对所列基准的完整结果取等权平均。八个通用领域和四个代理领域与面板一致。`average_quality` 仅用于本指南。

| 领域 | On-device | Small | Medium |
|---|---|---|---|
| `average_quality` | [granite-4.2-3b](https://huggingface.co/IFM/K2-Horizon-3.7B/blob/364e884e27fad049a325b9246902a28d25f2da11/README.md "mean: GPQA Diamond Graduate-level science QA / HMMT Feb 2026 Competition mathematics / SciCode Scientific coding / BFCL v4 Function calling / SWE-bench Verified Software engineering / Terminal-Bench 2.1 Agentic terminal use · 39.15") | [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/345d467b117d1fd5eda9b879a5988de9ae5f47a7/README.md "mean: GPQA / LiveCodeBench v6 / AIME26 / MMLU-Pro / TAU3-Bench / SWE-bench Verified / Terminal-Bench 2.0 / SkillsBench Avg5 / Claw-Eval Avg · 70.422") | [K2-Horizon-7B](https://arxiv.org/pdf/2611.21003v1#page=108 "mean: BFCL v4 / SWE-bench Verified / Terminal-Bench 2.1 / SciCode / LiveCodeBench v6 / HLE (without tools) / GPQA Diamond / AA-LCR / AIME 2026 / HMMT Feb 2026 · 62.14") |
| `science_qa` | [granite-4.2-3b](https://huggingface.co/IFM/K2-Horizon-3.7B/blob/364e884e27fad049a325b9246902a28d25f2da11/README.md "GPQA Diamond Graduate-level science QA · 55.9") | [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/345d467b117d1fd5eda9b879a5988de9ae5f47a7/README.md "GPQA · 86.0") | [Qwen3.5-9B](https://huggingface.co/llm-jp/llm-jp-4-vl-9b/blob/c96a6b156bb6087c04f192fb2a6bdb2889aff30b/README.md "GPQA (198) · 82.8") |
| `code` | [granite-4.2-3b](https://huggingface.co/IFM/K2-Horizon-3.7B/blob/364e884e27fad049a325b9246902a28d25f2da11/README.md "SciCode Scientific coding · 24.9") | [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/345d467b117d1fd5eda9b879a5988de9ae5f47a7/README.md "LiveCodeBench v6 · 80.4") | [granite-4.2-8b](https://arxiv.org/pdf/2611.21003v1#page=108 "LiveCodeBench v6 · 73.2") |
| `math` | [granite-4.2-3b](https://huggingface.co/IFM/K2-Horizon-3.7B/blob/364e884e27fad049a325b9246902a28d25f2da11/README.md "HMMT Feb 2026 Competition mathematics · 57.2") | [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/345d467b117d1fd5eda9b879a5988de9ae5f47a7/README.md "AIME26 · 92.7") | [K2-Horizon-7B](https://huggingface.co/IFM/K2-Horizon-7B/blob/4e551ff236eed827690a6804b6d360135347a835/README.md "HMMT Feb 2026 Competition mathematics · 77.8") |
| `english_knowledge` | [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B/blob/15852e8c16360a2fea060d615a32b45270f8a8fc/README.md "MMLU-Pro (thinking) · 66.5") | [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/345d467b117d1fd5eda9b879a5988de9ae5f47a7/README.md "MMLU-Pro · 85.3") | [Qwen3.5-9B](https://huggingface.co/llm-jp/llm-jp-4-vl-9b/blob/c96a6b156bb6087c04f192fb2a6bdb2889aff30b/README.md "MMLU-Redux · 92.1") |
| `russian_knowledge` | [ruadapt_qwen2.5_3B_ext_u48_instruct_v4](https://mera.a-ai.ru/ru/text/submits/11852 "MERA ruMMLU (generative scoring) · 53.3") | [Qwen3.6-35B-A3B](https://mera.a-ai.ru/ru/text/submits/16144 "MERA ruMMLU (generative scoring) · 87.2") | [Qwen3.5-9B](https://mera.a-ai.ru/ru/text/submits/16169 "MERA ruMMLU (generative scoring) · 82.7") |
| `function_calling` | [granite-4.2-3b](https://huggingface.co/IFM/K2-Horizon-3.7B/blob/364e884e27fad049a325b9246902a28d25f2da11/README.md "BFCL v4 Function calling · 50.8") | [K2-Horizon-3.7B](https://huggingface.co/IFM/K2-Horizon-3.7B/blob/364e884e27fad049a325b9246902a28d25f2da11/README.md "BFCL v4 · 64.6") | [K2-Horizon-7B](https://arxiv.org/pdf/2611.21003v1#page=108 "BFCL v4 · 67") |
| `instructive_task` | [LFM2.5-2.6B](https://huggingface.co/LiquidAI/LFM2.5-2.6B/blob/7141b56cd4650af95c7c7b86983443aed050c96a/README.md "IFBench · 59.17") | [Nemotron 3.5 Bolt E4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16/blob/49843eed8db1f1c616c47af75cfd36e07aec0667/README.md "IFBench BF16 · 63.79") | [granite-4.2-8b](https://huggingface.co/ibm-granite/granite-4.2-8b/blob/a7042144125ce5ae64f89610e8289647fc000b9a/README.md "IFBench (prompt) · 79.33") |
| `multi_turn_agents` | [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B/blob/15852e8c16360a2fea060d615a32b45270f8a8fc/README.md "TAU2-Bench · 48.8") | [K2-Horizon-MoVA-36B-A4B](https://arxiv.org/pdf/2611.21003v1#page=106 "τ³-Banking · 26.8") | [K2-Horizon-7B](https://huggingface.co/IFM/K2-Horizon-7B/blob/4e551ff236eed827690a6804b6d360135347a835/README.md "tau3-Banking Agentic tool use · 25.8") |
| `software_engineering` | [granite-4.2-3b](https://huggingface.co/IFM/K2-Horizon-3.7B/blob/364e884e27fad049a325b9246902a28d25f2da11/README.md "SWE-bench Verified Software engineering · 32.2") | [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/345d467b117d1fd5eda9b879a5988de9ae5f47a7/README.md "SWE-bench Verified · 73.4") | [K2-Horizon-7B](https://huggingface.co/IFM/K2-Horizon-7B/blob/4e551ff236eed827690a6804b6d360135347a835/README.md "SWE-bench Verified Software engineering · 72.4") |
| `terminal_tasks` | [granite-4.2-3b](https://huggingface.co/IFM/K2-Horizon-3.7B/blob/364e884e27fad049a325b9246902a28d25f2da11/README.md "Terminal-Bench 2.1 Agentic terminal use · 13.9") | [K2-Horizon-MoVA-36B-A4B](https://arxiv.org/pdf/2611.21003v1#page=106 "Terminal-Bench 2.1 · 58.6") | [K2-Horizon-7B](https://huggingface.co/IFM/K2-Horizon-7B/blob/4e551ff236eed827690a6804b6d360135347a835/README.md "Terminal-Bench 2.1 Agentic terminal use · 44.6") |
| `skills_workflows` | [sqlforge-3b](https://huggingface.co/ay2r/sqlforge-3b/blob/c50d928df42c19d3d3d991503645177e2f3ab7ea/README.md "Spider dev execution accuracy (SQLite, BF16) · 78.5") | [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/345d467b117d1fd5eda9b879a5988de9ae5f47a7/README.md "SkillsBench Avg5 · 28.7") | [Spreadsheet-RL-8B](https://huggingface.co/Spreadsheet-RL/Spreadsheet-RL-8B/blob/bf4b3fcf4e0445635e8a206bcd5a0a14a480f146/README.md "SpreadsheetBench pass@1 (Excel, step 35) · 22.3") |
| `general_agentic` | [SearchQwen2.5-3B](https://huggingface.co/alibaba-pai/SearchQwen2.5-3B/blob/b24058c615338f899ee24d04b0465c0a0fa11aea/README.md "Deep Search average (structured search/browse tools) · 21.4") | [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/345d467b117d1fd5eda9b879a5988de9ae5f47a7/README.md "Claw-Eval Avg · 68.7") | [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B/blob/3770784d47152821ff8b46455b3abc794854235b/README.md "DeepPlanning · 18") |

| 领域 | Big | Large | Huge | Frontier |
|---|---|---|---|---|
| `average_quality` | [DeepSeek-V4.1-Flash-1017](https://artificialanalysis.ai/models/comparisons/deepseek-v4-1-flash-1017-vs-qwen3-8-flash-next "Artificial Analysis Intelligence Index v5.0.2 (index points) · 32") | [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B/blob/37561816e66b5b9153b1b64c10968c18c1e6f4a0/README.md "mean: Scientific reasoning GPQA Diamond / Instruction following IFBench / Competitive coding LiveCodeBench v6 / Long-horizon office work CoWorkBench / Agentic coding SWE-bench Pro / Agentic terminal coding Terminal Bench 2.1 (Terminus) / Multidisciplinary reasoning HLE · 70.743") | [Kimi-K3.1-Pro](https://artificialanalysis.ai/models/comparisons/kimi-k3-1-pro-vs-glm-5-3 "Artificial Analysis Intelligence Index v5.0.2 (index points) · 47") | [Kimi-K3.1-Pro](https://artificialanalysis.ai/models/comparisons/kimi-k3-1-pro-vs-glm-5-3 "Artificial Analysis Intelligence Index v5.0.2 (index points) · 47") |
| `science_qa` | [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/812d96e10a0dd82b69d749e68693698cf6c36daa/README.md "Scientific reasoning GPQA Diamond · 91.7") | [MiniMax-M3](https://huggingface.co/IFM/K2-Horizon-375B-A23B/blob/7a17b47a74b9371e71ed64b4080192e01caa6174/README.md "GPQA Diamond Graduate-level science QA · 92.9") | [Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/README.md "GPQA-Diamond · 94.2") | [Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/README.md "GPQA-Diamond · 94.2") |
| `code` | [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/812d96e10a0dd82b69d749e68693698cf6c36daa/README.md "Competitive coding LiveCodeBench v6 · 91.9") | [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B/blob/37561816e66b5b9153b1b64c10968c18c1e6f4a0/README.md "Competitive coding LiveCodeBench v6 · 90.3") | [GLM-5.2](https://huggingface.co/IFM/K2-Horizon-375B-A23B/blob/7a17b47a74b9371e71ed64b4080192e01caa6174/README.md "SciCode · 50.5") | [GLM-5.2](https://huggingface.co/IFM/K2-Horizon-375B-A23B/blob/7a17b47a74b9371e71ed64b4080192e01caa6174/README.md "SciCode · 50.5") |
| `math` | [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/README.md "MathArena Apex pass@1 · 65.6") | [Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B/blob/1cda14dd71a3f47115850eb790f416f165da1cb5/README.md "AIME26 · 94.1") | [GLM-5.2](https://huggingface.co/zai-org/GLM-5.2/blob/cf457fa734ab149ffef225f80893eb38c6ff5cdc/README.md "AIME 2026 · 99.2") | [GLM-5.2](https://huggingface.co/zai-org/GLM-5.2/blob/cf457fa734ab149ffef225f80893eb38c6ff5cdc/README.md "AIME 2026 · 99.2") |
| `english_knowledge` | [Qwen3.5-122B-A10B](https://huggingface.co/Qwen/Qwen3.5-122B-A10B/blob/dc4d348443bc740c68e2d77492492c11606384d5/README.md "MMLU-Pro · 86.7") | [Qwen3.5-397B-A17B](https://huggingface.co/Qwen/Qwen3.6-27B/blob/1cda14dd71a3f47115850eb790f416f165da1cb5/README.md "MMLU-Pro · 87.8") | [Inkling](https://huggingface.co/IFM/K2-Horizon-375B-A23B/blob/7a17b47a74b9371e71ed64b4080192e01caa6174/README.md "AA-Omniscience Accuracy · 42") | [Inkling](https://huggingface.co/IFM/K2-Horizon-375B-A23B/blob/7a17b47a74b9371e71ed64b4080192e01caa6174/README.md "AA-Omniscience Accuracy · 42") |
| `russian_knowledge` | [Qwen3.5-122B-A10B](https://mera.a-ai.ru/ru/text/submits/16173 "MERA ruMMLU (generative scoring) · 88.7") | [Qwen3.5-27B](https://mera.a-ai.ru/ru/text/submits/16171 "MERA ruMMLU (generative scoring) · 89.0") | [GLM-5.1](https://mera.a-ai.ru/ru/text/submits/16044 "MERA ruMMLU (generative scoring) · 90.7") | [GLM-5.1](https://mera.a-ai.ru/ru/text/submits/16044 "MERA ruMMLU (generative scoring) · 90.7") |
| `function_calling` | [Qwen3.5-122B-A10B](https://huggingface.co/Qwen/Qwen3.5-122B-A10B/blob/dc4d348443bc740c68e2d77492492c11606384d5/README.md "BFCL-V4 · 72.2") | [Qwen3-235B-A22B-Instruct-2507](https://gorilla.cs.berkeley.edu/data_overall.csv "BFCL V4 overall (Prompt) · 52.15") | [GLM-4.6](https://gorilla.cs.berkeley.edu/data_overall.csv "BFCL V4 overall · GLM-4.6 (FC thinking) · 72.38") | [GLM-4.6](https://gorilla.cs.berkeley.edu/data_overall.csv "BFCL V4 overall · GLM-4.6 (FC thinking) · 72.38") |
| `instructive_task` | [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/812d96e10a0dd82b69d749e68693698cf6c36daa/README.md "Instruction following IFBench · 81.3") | [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B/blob/37561816e66b5b9153b1b64c10968c18c1e6f4a0/README.md "Instruction following IFBench · 79.5") | [Qwen3.8-2.4T-A95B](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B/blob/4f885e51d6bbfee5866446d56d3f96f336c39723/README.md "IFBench · 82.8") | [Qwen3.8-2.4T-A95B](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B/blob/4f885e51d6bbfee5866446d56d3f96f336c39723/README.md "IFBench · 82.8") |
| `multi_turn_agents` | [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/812d96e10a0dd82b69d749e68693698cf6c36daa/README.md "Real-world tool use Toolathlon Verified (Pass@1) · 73.5") | [K2-Horizon-375B-A23B](https://huggingface.co/IFM/K2-Horizon-375B-A23B/blob/7a17b47a74b9371e71ed64b4080192e01caa6174/README.md "tau3-Banking Agentic tool use · 34.0") | [Kimi-K3](https://huggingface.co/zai-org/GLM-5.3/blob/ba32f8c19c8738e2c57c71798c601d477a7bf844/README.md "Toolathlon Verified · 76.5") | [Kimi-K3](https://huggingface.co/zai-org/GLM-5.3/blob/ba32f8c19c8738e2c57c71798c601d477a7bf844/README.md "Toolathlon Verified · 76.5") |
| `software_engineering` | [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/README.md "DeepSWE v1.1 · 77") | [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B/blob/37561816e66b5b9153b1b64c10968c18c1e6f4a0/README.md "Agentic coding SWE-bench Pro · 61.7") | [Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/README.md "SWE Marathon v1.1 · 51.7") | [DeepSeek-V4.1-Flash-1017](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/README.md "DeepSWE v1.1 · 77") |
| `terminal_tasks` | [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/README.md "Terminal-Bench 4.0 · 42.3") | [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B/blob/37561816e66b5b9153b1b64c10968c18c1e6f4a0/README.md "Agentic terminal coding Terminal Bench 2.1 (Terminus) · 73.0") | [Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/README.md "Terminal-Bench 4.0 · 65.7") | [Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/README.md "Terminal-Bench 4.0 · 65.7") |
| `skills_workflows` | [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/812d96e10a0dd82b69d749e68693698cf6c36daa/README.md "Long-horizon office work CoWorkBench · 73.9") | [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B/blob/37561816e66b5b9153b1b64c10968c18c1e6f4a0/README.md "Long-horizon office work CoWorkBench · 70.7") | [Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/README.md "OfficeQA Pro v2 · 64.4") | [Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/README.md "OfficeQA Pro v2 · 64.4") |
| `general_agentic` | [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/README.md "Automation-Bench v1.0.6 · 60.5") | [MiniMax-M3](https://huggingface.co/IFM/K2-Horizon-375B-A23B/blob/7a17b47a74b9371e71ed64b4080192e01caa6174/README.md "WildClawBench In-the-wild agentic tasks · 56.4") | [Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/README.md "Agents' Last Exam (ALL) · 43.2") | [Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/README.md "Agents' Last Exam (ALL) · 43.2") |

较小规模模型的工作流评测覆盖 SQLite 查询生成和 Excel 工作簿编辑。通用智能体评测覆盖使用搜索和浏览工具进行调研，以及满足多项约束的规划。各档位的俄语知识分数均来自采用生成式评分的 MERA ruMMLU。

## 在实际流量上验证

对专家和评审使用同一留出集。测量第二位专家能解决多少第一位专家答错的题，以及评审保留正确答案的比例。对路由器，在多个阈值下比较两个单模型与路由结果的质量，以及每项成功任务的成本。

构建 Fusion 时，先在同一档位中选择能解决不同样例的专家，再将组合与最强单模型比较。构建路由器时，用较低档位的廉价模型处理简单请求，并将难题交给更强的模型。在留出集上调节阈值，衡量质量与成本。 [基准评测结果](../../BENCHMARKS.md)
