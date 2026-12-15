# Expert selector: agentic domains

An alternative set (`panel_selector.prompts_dir: agentic`) with agentic task domains. The formats and file selection are
the same as in [`../README.md`](../README.md). The configs in `configs/` do not use it: it is useful if you want to
tell experts apart by the type of agentic task.

| Domain | Tasks | Benchmark the ranking is built from |
|---|---|---|
| `software_engineering` | fixing bugs in an existing repository | SWE-bench Verified |
| `terminal_tasks` | builds, environment setup, system tasks, data processing in the CLI | Terminal-Bench 2.1 |
| `skills_workflows` | domain tasks with an artifact: documents, spreadsheets, data analysis, calculations | SkillsBench |
| `general_agentic` | everything else; the default domain | average of the three |

| File | Used for |
|---|---|
| `domain_rankings_large_agentic.json` | ranking for the GLM-5.1, Qwen3.5-397B, Kimi-K2.6, MiniMax-M3 panel |
| `prompts_structured_panel_selector_v3.json`, `prompts_structured_panel_selector_verifiable_v3.json` | expert selector prompts, the whole dialog |
| `domain_few_shots.json` | per-domain examples |
