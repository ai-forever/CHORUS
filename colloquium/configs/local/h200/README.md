# H200（141 GB）配置

适用于 8×H200 141 GB 节点的模型布局：与 H100 相比，每个模型占用的 GPU 更少，并发请求更多。智能体配置
（hard、`verifiable_large_agentic`）以及用于对比的单模型配置也在这里。

| 配置 | 策略 | 模型 | 结果 | 硬件 |
|---|---|---|---|---|
| [`full_colloquium_large`](full_colloquium_large.yaml) | 大模型上的完整 Colloquium（FullColloquiumPolicy），公开基准上质量最佳 | 面板：GLM-5.2、Qwen3.5-397B、Kimi-K2.6、Hy3。复杂度分类器 与 writer：GLM-5.2；judge：Qwen3.5-397B。 | 7 个公开基准（GPQA-Diamond、HumanEval+、MATH-500、MMLU-Pro-EN、MMLU-RU、BFCL-v4、IFBench），推理模式：平均 0.869（最佳单模型 Qwen3.5-397B 为 0.845）。 | 4 个节点 × 8 张 GPU（每个节点一个模型，node_rank 0–3） |
| [`full_colloquium_small`](full_colloquium_small.yaml) | 小模型上的完整 Colloquium（FullColloquiumPolicy） | 面板：Qwen3.5-4B、Qwen3-4B-Instruct、Gemma-3-4B、Mellum2-12B-A2.5B。复杂度分类器 与 writer：Qwen3.5-4B；judge：gpt-oss-20b。 | 8 个公开基准（GPQA-Diamond、HumanEval+、MATH-500、MMLU-Pro-EN、MMLU-RU、BFCL-v4、IFBench、τ²-bench）：平均 0.682。 | 单节点，8 张 GPU |
| [`structured_large`](structured_large.yaml) | 大模型上的领域专家（StructuredPanelSelector + FullColloquiumPolicy） | 面板：GLM-5.2、Qwen3.5-397B、Kimi-K2.6、MiniMax-M3。复杂度分类器 与 writer：GLM-5.2；judge 与路由：Qwen3.5-397B。 | 7 个公开基准（GPQA-Diamond、HumanEval+、MATH-500、MMLU-Pro-EN、MMLU-RU、BFCL-v4、IFBench），推理模式：平均 0.855。 | 4 个节点 × 8 张 GPU（每个节点一个模型，node_rank 0–3） |
| [`structured_small`](structured_small.yaml) | 小模型上的领域专家（StructuredPanelSelector + FullColloquiumPolicy） | 面板：Qwen3.5-4B、Qwen3-4B Instruct/Thinking、Mellum2-12B-A2.5B Instruct/Thinking、Gemma-4-E4B、VibeThinker-3B。复杂度分类器 与 writer：Qwen3.5-4B；judge 与路由：gpt-oss-20b。 | 8 个公开基准（GPQA-Diamond、HumanEval+、MATH-500、MMLU-Pro-EN、MMLU-RU、BFCL-v4、IFBench、τ²-bench）：平均 0.680（4 模型基础 colloquium 为 0.682）。 | 单节点，8 张 GPU |
| [`verifiable_large`](verifiable_large.yaml) | 大模型上的可验证回答（VerifiableAdaptiveFullColloquiumLarge），面板仅 1 个模型，采样参数采用模型厂商推荐值 | 面板：GLM-5.2、Qwen3.5-397B、Kimi-K2.6、MiniMax-M3。复杂度分类器 与 writer：GLM-5.2；judge 与路由：Qwen3.5-397B。 | 7 个公开基准（GPQA-Diamond、HumanEval+、MATH-500、MMLU-Pro-EN、MMLU-RU、BFCL-v4、IFBench），推理模式：平均 0.864，比完整 Colloquium 低 0.5 分，但只有 1 个模型作答而非 4 个；IFBench（0.740）与 BFCL-v4（0.770）为我们所有配置中最佳。 | 4 个节点 × 8 张 GPU（每个节点一个模型，node_rank 0–3） |
| [`verifiable_small`](verifiable_small.yaml) | 小模型上的可验证回答（VerifiableAdaptiveFullColloquium） | 面板：Qwen3.5-4B、Qwen3-4B Instruct/Thinking、Mellum2-12B-A2.5B Instruct/Thinking、Gemma-4-E4B、VibeThinker-3B。复杂度分类器 与 writer：Qwen3.5-4B；judge 与路由：gpt-oss-20b。 | 8 个公开基准（GPQA-Diamond、HumanEval+、MATH-500、MMLU-Pro-EN、MMLU-RU、BFCL-v4、IFBench、τ²-bench）：平均 0.726，小模型上的最佳策略：比 Qwen3.5-4B 高 6.4 分，IFBench 0.613 对 0.303。 | 单节点，8 张 GPU |
| [`verifiable_large_agentic`](verifiable_large_agentic.yaml) | 面向智能体的可验证回答（VerifiableAdaptiveFullColloquiumLarge，专家选择器使用智能体领域） | 面板：GLM-5.1、Kimi-K2.6、Qwen3.5-397B、MiniMax-M3。复杂度分类器 与 writer：GLM-5.1；judge 与路由：Qwen3.5-397B。 | [SWE-bench Verified](../../../../docs/data/agent_tasks.json)（100 个任务）：77.0%，每个任务约 52 PFLOPs。 | 4 个节点 × 8 张 GPU（每个节点一个模型，node_rank 0–3） |
| [`hard_economy_optimized`](hard_economy_optimized.yaml) | 智能体 colloquium，最佳结果（HardComboEconomyOptimized） | 面板：Qwen3.8-Flash-Next（推理 xhigh）与 DeepSeek-V4.1-Flash（推理 high）；judge：Qwen3.8-Flash-Next。对不带 tools 的服务性请求以及面板意见一致时不调用 judge；面板回答放在 judge 提示词末尾（前缀缓存）。 | CoworkBench³：79.2%（单个模型均为 77.7%），每个任务约 21 PFLOPs。 | 单节点 8×H200（每个模型 4 张 GPU） |
| [`hard_economy_optimized_medium`](hard_economy_optimized_medium.yaml) | Medium 面板，每个模型总参数不超过 9B | K2-Horizon-7B 担任 judge 并在面板中，另一名面板成员为 Granite 4.2 8B。复核时 judge 可以选择客户端提供的其他工具。 | — | 2×H200 |
| [`hard_combo`](hard_combo.yaml) | 每一轮都调用 judge 的智能体 colloquium（ColloquiumHardComboPolicy） | 面板：Qwen3.8-Flash-Next（推理 xhigh）与 DeepSeek-V4.1-Flash（推理 high）；judge：Qwen3.8-Flash-Next。 | CoworkBench³：79.0%，每个任务约 33 PFLOPs。 | 单节点 8×H200（每个模型 4 张 GPU） |
| [`hard_economy_service_nocot`](hard_economy_service_nocot.yaml) | 服务性请求不使用 CoT 的智能体 colloquium（HardComboEconomyServiceNoCoT） | 面板：Kimi-K2.6 与 DeepSeek-V4-Pro（推理 high）；judge 与 service_model：Kimi-K2.6。 | CoworkBench³：57.6%（Kimi-K2.6 为 56.1%，DeepSeek-V4-Pro 为 53.5%）。 | 2 个节点 × 8×H200（每个节点一个模型） |
| [`hard_level0`](hard_level0.yaml) | 智能体 colloquium，0 级（ColloquiumHardPolicy） | 面板：Qwen3.8-Flash-Next（推理 xhigh）与 DeepSeek-V4.1-Flash（推理 high）；judge：Qwen3.8-Flash-Next。 | 未单独评测，它在 ColloquiumHardComboPolicy 内部运行。用于实验。 | 单节点 8×H200（每个模型 4 张 GPU） |
| [`hard_level1`](hard_level1.yaml) | 智能体 colloquium，1 级（ColloquiumHardNativePolicy） | 面板：Qwen3.8-Flash-Next（推理 xhigh）与 DeepSeek-V4.1-Flash（推理 high）；judge：Qwen3.8-Flash-Next。 | 未单独评测，它在 ColloquiumHardComboPolicy 内部运行。用于实验。 | 单节点 8×H200（每个模型 4 张 GPU） |
| [`single_qwen35_4b`](single_qwen35_4b.yaml) | 单模型（TrivialPolicy，force_route: trivial） | — | 8 个公开基准（GPQA-Diamond、HumanEval+、MATH-500、MMLU-Pro-EN、MMLU-RU、BFCL-v4、IFBench、τ²-bench）：平均 0.662。 | 单节点，1–2 张 GPU |
| [`single_qwen38_flash_next`](single_qwen38_flash_next.yaml) | 原样使用单模型（ModelInferencePolicy） | — | CoworkBench³（办公智能体任务）：77.7%，每个任务约 8.1 PFLOPs。 | 单节点，8×H200 |


单节点启动：

```bash
python -m colloquium.serve --config colloquium/configs/local/h200/hard_economy_optimized.yaml --port 8000
```

多节点配置见[多节点启动](../README.md#多节点)和 [vLLM 补丁](../vllm_patches/README.md)。

³ CoworkBench 使用 [Universal Agent 0.3.0](https://gitverse.ru/gigacode-ai/universal-agent). [任务清单](../../../../docs/data/agent_tasks.json).
