# 专家选择器：普通请求

默认的一套（`panel_selector.prompts_dir: non_agentic`）。文件格式见 [`../README.md`](../README.md)。

| 文件 | 用途 | 模型 |
|---|---|---|
| `domain_rankings.json` | `structured_small`、`verifiable_small` 的排名 | 小模型 |
| `domain_rankings_large_structured.json` | `structured_large` 的排名 | GLM-5.2、Qwen3.5-397B、Kimi-K2.6、MiniMax-M3 |
| `domain_rankings_large_verifiable.json` | `verifiable_large` 的排名 | 同上 |
| `domain_rankings_large_agentic.json` | 智能体配置 `verifiable_large_agentic` 的排名 | GLM-5.1、Qwen3.5-397B、Kimi-K2.6、MiniMax-M3 |
| `domain_experts_custom.json` | 自定义排名的模板：按质量从高到低排列的列表 | 外部 API 模型 |
| `prompts_structured_panel_selector.json` | `StructuredPanelSelector` 的提示词，`prompt_version: v1` | — |
| `prompts_structured_panel_selector_v3.json` | 同上，作用于整个对话 | — |
| `prompts_structured_panel_selector_verifiable_v3.json` | 领域以及“回答是否可验证”，作用于整个对话 | — |
| `domain_few_shots.json` | 各领域的请求示例 | — |

排名依据模型在各领域公开基准上的评测结果构建：`science_qa`：GPQA-Diamond，`code`：HumanEval+，
`math`：MATH-500，`english_knowledge`：MMLU-Pro-EN，`russian_knowledge`：MMLU-RU，
`function_calling`：BFCL-v4，`instructive_task`：IFBench，`multi_turn_agents`：τ²-bench。
