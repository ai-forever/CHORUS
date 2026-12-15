# Expert selector: regular requests

The default set (`panel_selector.prompts_dir: non_agentic`). File formats are described in [`../README.md`](../README.md).

| File | Used for | Models |
|---|---|---|
| `domain_rankings.json` | ranking for `structured_small`, `verifiable_small` | small models |
| `domain_rankings_large_structured.json` | ranking for `structured_large` | GLM-5.2, Qwen3.5-397B, Kimi-K2.6, MiniMax-M3 |
| `domain_rankings_large_verifiable.json` | ranking for `verifiable_large` | the same |
| `domain_rankings_large_agentic.json` | rankings for the agentic configs `verifiable_large_agentic` | GLM-5.1, Qwen3.5-397B, Kimi-K2.6, MiniMax-M3 |
| `domain_experts_custom.json` | template for your own ranking: lists in descending order of quality | external API models |
| `prompts_structured_panel_selector.json` | `StructuredPanelSelector` prompt, `prompt_version: v1` | — |
| `prompts_structured_panel_selector_v3.json` | the same, the whole dialog | — |
| `prompts_structured_panel_selector_verifiable_v3.json` | domain and "the answer is verifiable", the whole dialog | — |
| `domain_few_shots.json` | per-domain request examples | — |

The rankings are built from model measurements on the public benchmarks of each domain: `science_qa`: GPQA-Diamond,
`code`: HumanEval+, `math`: MATH-500, `english_knowledge`: MMLU-Pro-EN, `russian_knowledge`: MMLU-RU,
`function_calling`: BFCL-v4, `instructive_task`: IFBench, `multi_turn_agents`: τ²-bench.
