# 专家选择器：智能体领域

另一套提示词（`panel_selector.prompts_dir: agentic`），使用智能体任务的领域划分。格式和文件选择方式与
[`../README.md`](../README.md) 中相同。`configs/` 中的配置没有使用它：如果想按智能体任务类型区分专家，它会很有用。

| 领域 | 任务 | 排名所依据的基准 |
|---|---|---|
| `software_engineering` | 修复现有仓库中的 bug | SWE-bench Verified |
| `terminal_tasks` | 构建、环境配置、系统任务、命令行中的数据处理 | Terminal-Bench 2.1 |
| `skills_workflows` | 产出制品的领域任务：文档、表格、数据分析、计算 | SkillsBench |
| `general_agentic` | 其余所有任务；默认领域 | 三者的平均 |

| 文件 | 用途 |
|---|---|
| `domain_rankings_large_agentic.json` | GLM-5.1、Qwen3.5-397B、Kimi-K2.6、MiniMax-M3 面板的排名 |
| `prompts_structured_panel_selector_v3.json`、`prompts_structured_panel_selector_verifiable_v3.json` | 专家选择器提示词，作用于整个对话 |
| `domain_few_shots.json` | 各领域的示例 |
