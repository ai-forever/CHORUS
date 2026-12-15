# Селектор экспертов: обычные запросы

Набор по умолчанию (`panel_selector.prompts_dir: non_agentic`). Форматы файлов — в [`../README.md`](../README.md).

| Файл | Для чего | Модели |
|---|---|---|
| `domain_rankings.json` | рейтинг для `structured_small`, `verifiable_small` | малые модели |
| `domain_rankings_large_structured.json` | рейтинг для `structured_large` | GLM-5.2, Qwen3.5-397B, Kimi-K2.6, MiniMax-M3 |
| `domain_rankings_large_verifiable.json` | рейтинг для `verifiable_large` | те же |
| `domain_rankings_large_agentic.json` | рейтинги для агентных конфигов `verifiable_large_agentic` | GLM-5.1, Qwen3.5-397B, Kimi-K2.6, MiniMax-M3 |
| `domain_experts_custom.json` | шаблон своего рейтинга: списки по убыванию качества | модели внешнего API |
| `prompts_structured_panel_selector.json` | промпт `StructuredPanelSelector`, `prompt_version: v1` | — |
| `prompts_structured_panel_selector_v3.json` | то же, весь диалог | — |
| `prompts_structured_panel_selector_verifiable_v3.json` | домен и «ответ верифицируем», весь диалог | — |
| `domain_few_shots.json` | примеры запросов по доменам | — |

Рейтинги построены по замерам моделей на открытых бенчмарках каждого домена: `science_qa` — GPQA-Diamond,
`code` — HumanEval+, `math` — MATH-500, `english_knowledge` — MMLU-Pro-EN, `russian_knowledge` — MMLU-RU,
`function_calling` — BFCL-v4, `instructive_task` — IFBench, `multi_turn_agents` — τ²-bench.
