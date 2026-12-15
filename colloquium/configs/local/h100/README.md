# H100（80 GB）配置

适用于 8×H100 80 GB 节点的模型布局。这里没有智能体配置：它们需要较长的上下文，在 H100 上与大模型权重放不下；
它们在 [`../h200/`](../h200/README.md) 中。

| 配置 | 策略 | 模型 | 结果 | 硬件 |
|---|---|---|---|---|
| [`full_colloquium_large`](full_colloquium_large.yaml) | 大模型上的完整 Colloquium（FullColloquiumPolicy），公开基准上质量最佳 | 面板：GLM-5.2、Qwen3.5-397B、Kimi-K2.6、Hy3。复杂度分类器 与 writer：GLM-5.2；judge：Qwen3.5-397B。 | 7 个公开基准（GPQA-Diamond、HumanEval+、MATH-500、MMLU-Pro-EN、MMLU-RU、BFCL-v4、IFBench），推理模式：平均 0.869（最佳单模型 Qwen3.5-397B 为 0.845）。 | 4 个节点 × 8 张 GPU（每个节点一个模型，node_rank 0–3） |
| [`full_colloquium_small`](full_colloquium_small.yaml) | 小模型上的完整 Colloquium（FullColloquiumPolicy） | 面板：Qwen3.5-4B、Qwen3-4B-Instruct、Gemma-3-4B、Mellum2-12B-A2.5B。复杂度分类器 与 writer：Qwen3.5-4B；judge：gpt-oss-20b。 | 8 个公开基准（GPQA-Diamond、HumanEval+、MATH-500、MMLU-Pro-EN、MMLU-RU、BFCL-v4、IFBench、τ²-bench）：平均 0.682。 | 单节点，8 张 GPU |
| [`structured_large`](structured_large.yaml) | 大模型上的领域专家（StructuredPanelSelector + FullColloquiumPolicy） | 面板：GLM-5.2、Qwen3.5-397B、Kimi-K2.6、MiniMax-M3。复杂度分类器 与 writer：GLM-5.2；judge 与路由：Qwen3.5-397B。 | 7 个公开基准（GPQA-Diamond、HumanEval+、MATH-500、MMLU-Pro-EN、MMLU-RU、BFCL-v4、IFBench），推理模式：平均 0.855。 | 4 个节点 × 8 张 GPU（每个节点一个模型，node_rank 0–3） |
| [`structured_small`](structured_small.yaml) | 小模型上的领域专家（StructuredPanelSelector + FullColloquiumPolicy） | 面板：Qwen3.5-4B、Qwen3-4B Instruct/Thinking、Mellum2-12B-A2.5B Instruct/Thinking、Gemma-4-E4B、VibeThinker-3B。复杂度分类器 与 writer：Qwen3.5-4B；judge 与路由：gpt-oss-20b。 | 8 个公开基准（GPQA-Diamond、HumanEval+、MATH-500、MMLU-Pro-EN、MMLU-RU、BFCL-v4、IFBench、τ²-bench）：平均 0.680（4 模型基础 colloquium 为 0.682）。 | 单节点，8 张 GPU |
| [`verifiable_large`](verifiable_large.yaml) | 大模型上的可验证回答（VerifiableAdaptiveFullColloquiumLarge），面板仅 1 个模型，采样参数采用模型厂商推荐值 | 面板：GLM-5.2、Qwen3.5-397B、Kimi-K2.6、MiniMax-M3。复杂度分类器 与 writer：GLM-5.2；judge 与路由：Qwen3.5-397B。 | 7 个公开基准（GPQA-Diamond、HumanEval+、MATH-500、MMLU-Pro-EN、MMLU-RU、BFCL-v4、IFBench），推理模式：平均 0.864，比完整 Colloquium 低 0.5 分，但只有 1 个模型作答而非 4 个；IFBench（0.740）与 BFCL-v4（0.770）为我们所有配置中最佳。 | 4 个节点 × 8 张 GPU（每个节点一个模型，node_rank 0–3） |
| [`verifiable_small`](verifiable_small.yaml) | 小模型上的可验证回答（VerifiableAdaptiveFullColloquium） | 面板：Qwen3.5-4B、Qwen3-4B Instruct/Thinking、Mellum2-12B-A2.5B Instruct/Thinking、Gemma-4-E4B、VibeThinker-3B。复杂度分类器 与 writer：Qwen3.5-4B；judge 与路由：gpt-oss-20b。 | 8 个公开基准（GPQA-Diamond、HumanEval+、MATH-500、MMLU-Pro-EN、MMLU-RU、BFCL-v4、IFBench、τ²-bench）：平均 0.726，小模型上的最佳策略：比 Qwen3.5-4B 高 6.4 分，IFBench 0.613 对 0.303。 | 单节点，8 张 GPU |
| [`single_qwen35_4b`](single_qwen35_4b.yaml) | 单模型（TrivialPolicy，force_route: trivial） | — | 8 个公开基准（GPQA-Diamond、HumanEval+、MATH-500、MMLU-Pro-EN、MMLU-RU、BFCL-v4、IFBench、τ²-bench）：平均 0.662。 | 单节点，1–2 张 GPU |

单节点启动：

```bash
python -m colloquium.serve --config colloquium/configs/local/h100/verifiable_small.yaml --port 8000
```

`*_large` 配置需要 4 个节点；见[多节点启动](../README.md#多节点)和 [vLLM 补丁](../vllm_patches/README.md)。
