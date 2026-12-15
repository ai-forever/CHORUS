# 外部 API 配置

`model_backend: remote_api`：通过 OpenAI 兼容 API 调用模型，不需要 GPU。所有配置都针对
[OpenRouter](https://openrouter.ai) 设置，与大模型的本地配置一一对应：策略、角色和提示词都相同。

```bash
export OPENROUTER_API_KEY=...
python -m colloquium.serve --config colloquium/configs/remote/hard_economy_optimized.yaml --port 8000
```

| 配置 | 策略 | 模型 | 结果 |
|---|---|---|---|
| [`full_colloquium_large`](full_colloquium_large.yaml) | 大模型上的完整 Colloquium（FullColloquiumPolicy），公开基准上质量最佳 | 面板：GLM-5.2、Qwen3.5-397B、Kimi-K2.6、Hy3。复杂度分类器 与 writer：GLM-5.2；judge：Qwen3.5-397B。 | 7 个公开基准（GPQA-Diamond、HumanEval+、MATH-500、MMLU-Pro-EN、MMLU-RU、BFCL-v4、IFBench），推理模式：平均 0.869（最佳单模型 Qwen3.5-397B 为 0.845）。 |
| [`structured_large`](structured_large.yaml) | 大模型上的领域专家（StructuredPanelSelector + FullColloquiumPolicy） | 面板：GLM-5.2、Qwen3.5-397B、Kimi-K2.6、MiniMax-M3。复杂度分类器 与 writer：GLM-5.2；judge 与路由：Qwen3.5-397B。 | 7 个公开基准（GPQA-Diamond、HumanEval+、MATH-500、MMLU-Pro-EN、MMLU-RU、BFCL-v4、IFBench），推理模式：平均 0.855。 |
| [`structured_custom`](structured_custom.yaml) | 模板：自定义领域专家（StructuredPanelSelector + FullColloquiumPolicy），通过 OpenRouter 调用 | — | — |
| [`verifiable_large`](verifiable_large.yaml) | 大模型上的可验证回答（VerifiableAdaptiveFullColloquiumLarge），面板仅 1 个模型，采样参数采用模型厂商推荐值 | 面板：GLM-5.2、Qwen3.5-397B、Kimi-K2.6、MiniMax-M3。复杂度分类器 与 writer：GLM-5.2；judge 与路由：Qwen3.5-397B。 | 7 个公开基准（GPQA-Diamond、HumanEval+、MATH-500、MMLU-Pro-EN、MMLU-RU、BFCL-v4、IFBench），推理模式：平均 0.864，比完整 Colloquium 低 0.5 分，但只有 1 个模型作答而非 4 个；IFBench（0.740）与 BFCL-v4（0.770）为我们所有配置中最佳。 |
| [`verifiable_large_agentic`](verifiable_large_agentic.yaml) | 面向智能体的可验证回答（VerifiableAdaptiveFullColloquiumLarge，专家选择器使用智能体领域） | 面板：GLM-5.1、Kimi-K2.6、Qwen3.5-397B、MiniMax-M3。复杂度分类器 与 writer：GLM-5.1；judge 与路由：Qwen3.5-397B。 | [SWE-bench Verified](../../../docs/data/agent_tasks.json)（100 个任务）：77.0%，每个任务约 52 PFLOPs。 |
| [`hard_economy_optimized`](hard_economy_optimized.yaml) | 智能体 colloquium，最佳结果（HardComboEconomyOptimized） | 面板：Qwen3.8-Flash-Next（推理 xhigh）与 DeepSeek-V4.1-Flash（推理 high）；judge：Qwen3.8-Flash-Next。对不带 tools 的服务性请求以及面板意见一致时不调用 judge；面板回答放在 judge 提示词末尾（前缀缓存）。 | CoworkBench³：79.2%（单个模型均为 77.7%），每个任务约 21 PFLOPs。 |
| [`hard_combo`](hard_combo.yaml) | 每一轮都调用 judge 的智能体 colloquium（ColloquiumHardComboPolicy） | 面板：Qwen3.8-Flash-Next（推理 xhigh）与 DeepSeek-V4.1-Flash（推理 high）；judge：Qwen3.8-Flash-Next。 | CoworkBench³：79.0%，每个任务约 33 PFLOPs。 |
| [`hard_economy_service_nocot`](hard_economy_service_nocot.yaml) | 服务性请求不使用 CoT 的智能体 colloquium（HardComboEconomyServiceNoCoT） | 面板：Kimi-K2.6 与 DeepSeek-V4-Pro（推理 high）；judge 与 service_model：Kimi-K2.6。 | CoworkBench³：57.6%（Kimi-K2.6 为 56.1%，DeepSeek-V4-Pro 为 53.5%）。 |
| [`hard_level0`](hard_level0.yaml) | 智能体 colloquium，0 级（ColloquiumHardPolicy） | 面板：Qwen3.8-Flash-Next（推理 xhigh）与 DeepSeek-V4.1-Flash（推理 high）；judge：Qwen3.8-Flash-Next。 | 未单独评测，它在 ColloquiumHardComboPolicy 内部运行。用于实验。 |
| [`hard_level1`](hard_level1.yaml) | 智能体 colloquium，1 级（ColloquiumHardNativePolicy） | 面板：Qwen3.8-Flash-Next（推理 xhigh）与 DeepSeek-V4.1-Flash（推理 high）；judge：Qwen3.8-Flash-Next。 | 未单独评测，它在 ColloquiumHardComboPolicy 内部运行。用于实验。 |
| [`single_qwen38_flash_next`](single_qwen38_flash_next.yaml) | 原样使用单模型（ModelInferencePolicy） | — | CoworkBench³（办公智能体任务）：77.7%，每个任务约 8.1 PFLOPs。 |


评测是在我们自己的 GPU（vLLM）上完成的。通过 API 调用时，服务商可能使用不同的量化和服务器参数，
因此结果可能略有差异。

## 工作原理

```yaml
model_backend: remote_api
remote_api:
  base_url: https://openrouter.ai/api/v1
  api_key: ${OPENROUTER_API_KEY}       # 密钥取自环境变量；不要写进文件
  headers: {X-Title: chorus}
  session:                             # 客户端的会话 id 会转发给服务商（前缀缓存）
    headers: [x-session-id]
    body_fields: [session_id]

servers:
- model_path: z-ai/glm-5.2             # 服务商处的模型 id
  model_key: QuantTrio/GLM-5.2-Int4-Int8Mix   # 配置其余部分中的模型键（与本地版本相同）
  port: 1                              # 不使用，但该字段是必需的
  cot:
    'on':  {extra_body: {reasoning: {enabled: true}}}
    'off': {extra_body: {reasoning: {enabled: false}}}
```

* 通过 `extra_body.reasoning` 开启推理：`{enabled: true}` 或 `{effort: high}`。
* 换用其他服务商：修改 `base_url`、`api_key` 和模型的 `model_path`；`model_key` 可以保持不变。
* `structured_custom.yaml` 是使用自己的模型和自己的专家排名的模板；见
  [“自定义专家排名”](../../../README.md#自定义专家排名)。

³ CoworkBench 使用 [Universal Agent 0.3.0](https://gitverse.ru/gigacode-ai/universal-agent). [任务清单](../../../docs/data/agent_tasks.json).

Hard 配置中的 Qwen3.8-Flash-Next 对应本地 FP8 权重 `Qwen/Qwen3.8-Flash-Next-FP8`。OpenRouter API 使用标识符 `qwen/qwen3.8-flash`。
