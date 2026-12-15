# 提示词

各阶段的提示词是 Markdown 文件 `prompt_<lang>_<version>.md`。阶段根据配置中的版本和请求语言选择文件
（`ru` 或 `en`，按最后一条用户消息中西里尔字母的占比判断）。这些是实际使用的提示词：其文本会影响质量，
因此两种语言的提示词在仓库的每个分支中都保持不变。

| 目录 | 阶段 | 配置中的版本 |
|---|---|---|
| [`complexity_classifier/`](complexity_classifier/README.md) | 路由 复杂度分类器 | `complexity_classifier_prompt_version`，语言：`complexity_classifier_prompt_lang` |
| [`trivial/writer/`](trivial/README.md) | `trivial` 路由上的 writer | `routes.trivial.writer_prompt_version` |
| [`full_colloquium/panel/`](full_colloquium/README.md) | 面板 | `routes.*.prompt_version`、`agent_prompt_version` |
| [`full_colloquium/judge/`](full_colloquium/README.md) | judge | `routes.*.prompt_version`、`agent_prompt_version`、`*_judge_version`、`judge_select_prompt_version` |
| [`full_colloquium/writer/`](full_colloquium/README.md) | writer | `routes.*.writer_prompt_version`、`agent_writer_prompt_version` |
| [`full_colloquium/panel_selector/`](full_colloquium/panel_selector/README.md) | 专家选择器：提示词、专家排名、模型档案 | `panel_selector.*` |

自定义提示词：把 `prompt_ru_<version>.md` 和 `prompt_en_<version>.md` 放进阶段目录，并在配置中设置 `<version>`。
占位符（`{answers}`、`{few_shots}` 等）必须与相邻版本中的一致。
