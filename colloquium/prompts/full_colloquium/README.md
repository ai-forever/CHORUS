# colloquium 提示词：面板、judge、writer

一个提示词版本是面板、judge 和 writer 的一套相互匹配的提示词：面板的回答格式与 judge 的预期一致，
judge 的评审格式与 writer 的预期一致。

| 版本 | 使用位置 | 面板 | judge | writer |
|---|---|---|---|---|
| `v4`、`v6` | `complex` 路由 | 结构化 JSON | JSON 格式的完整评审 | 根据评审写出回答 |
| `v7` | `complex` 上的 writer | — | — | 根据评审写回答，更注意格式 |
| `simple_v4`、`simple_v6` | `simple` 路由 | 文本 | 简短的文本评审 | 写出回答 |
| `simple_v7` | `simple` 上的 writer | — | — | |
| `agent_v7` | ColloquiumSwarm 中的工具回合 | 回答和工具调用 | 对调用的 JSON 评审 | 返回 `tool_calls` 或文本 |
| `simple_priority_v1` | verifiable 中不可验证的 `simple` 请求的 judge | — | 优先采用最佳专家 | — |
| `single_critique_v1` | verifiable 中可验证的 `complex` 请求的 judge | — | 只在专家回答中找错误 | — |
| `hard_v1`、`hard_v2` | hard，级别 1 和 combo | 智能体回答 | 原生 judge：选择或修正这一步 | — |
| `simple_hard_v1` | hard，级别 0，不带工具 | 回答 | 文本评审 | — |
| `agent_hard_v1` | hard，级别 0，工具回合 | 调用 | JSON 评审 `keep` / `fix` / `drop` / `add` | — |

| 目录 | 内容 |
|---|---|
| [`panel/`](panel/README.md) | 面板提示词 |
| [`judge/`](judge/README.md) | judge 提示词 |
| [`writer/`](writer/README.md) | writer 提示词 |
| [`panel_selector/`](panel_selector/README.md) | 专家选择器 |
