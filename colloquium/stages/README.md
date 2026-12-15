# 阶段

阶段是流水线中的一步，通常是一次模型调用。策略（`../policies/`）用阶段组装自己的流程。

| 模块 | 类 | 作用 |
|---|---|---|
| [`complexity_classifier.py`](complexity_classifier.py) | `ComplexityClassifier` | 一次带结构化回答的 复杂度分类器 调用：路由（`trivial` / `simple` / `complex`）、任务类型、语言 |
| [`structured_panel_selector.py`](structured_panel_selector.py) | `StructuredPanelSelectorStage` | LLM 判断领域（以及可验证标志），面板取自该领域的排名；`members_for_domain` 返回用于补充的专家“阶梯” |
| [`panel.py`](panel.py) | `PanelStage` | 并行询问面板；JSON 或文本；面板成员的工具调用以文本形式附加到其回答中 |
| [`judge.py`](judge.py) | `JudgeStage` | 评审面板回答：完整评审（`v4`、`v6`）、宽松评审（`simple_*`）、找错（`single_critique_v1`）、对调用的 JSON 评审（`agent_*`）；补全被截断的 JSON |
| [`judge_native.py`](judge_native.py) | `JudgeNativeStage` | judge 是最后一步：它看到面板回答，自己返回 `tool_calls` 或文本（hard，级别 1） |
| [`writer.py`](writer.py) | `WriterStage` | 最终回答，也是客户端唯一能看到的回答 |

每个阶段的提示词按配置中的版本（`prompt_version`、`writer_prompt_version` 等）和请求语言选择；
见 [`../prompts/`](../prompts/README.md)。
