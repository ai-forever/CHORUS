# 专家选择器

配置中 `panel_selector` 块所用的数据：它决定对某个请求调用 `routes.*.panel` 中的哪些专家。
专家选择器按领域排名选取专家。

| `selector_class` | 如何选择 | 读取的文件 |
|---|---|---|
| `StructuredPanelSelector` | LLM 把请求归入某个领域（对于 verifiable 策略，还会判断回答是否可验证）；面板是该领域排名中的前 `selected_count` 个专家 | `prompts_structured_panel_selector*.json`、`domain_rankings_file` 排名，可选 `domain_few_shots.json` |

文件集合由 `panel_selector.prompts_dir` 选择：

| `prompts_dir` | 目录 | 领域 |
|---|---|---|
| `non_agentic`（默认） | [`non_agentic/`](non_agentic/README.md) | `science_qa`、`code`、`math`、`english_knowledge`、`russian_knowledge`、`function_calling`、`instructive_task`、`multi_turn_agents` |
| `agentic` | [`agentic/`](agentic/README.md) | `software_engineering`、`terminal_tasks`、`skills_workflows`、`general_agentic` |

## 提示词文件

| `emit_verifiability` | `prompt_version: v1`（默认） | `prompt_version: v3` |
|---|---|---|
| `false` | `prompts_structured_panel_selector.json` | `prompts_structured_panel_selector_v3.json` |
| `true` | — | `prompts_structured_panel_selector_verifiable_v3.json` |

`v1` 只看最后一条用户请求（`{user_query}`），`v3` 看整个对话，因此也适用于智能体回合。文件是
`{"model": ..., "lang": ..., "prompt": ...}` 条目的列表；使用 `model == panel_selector.model_key` 且语言与请求一致的条目，
`"model": "*"` 匹配任意模型。

## 专家排名

`domain_rankings_file` 保存各领域的专家。支持两种格式。

**按质量从高到低排列的列表**，最适合自定义排名。k 个模型的面板就是前 k 个元素：

```json
{
  "domains": ["science_qa", "code", "math", "..."],
  "fallback_domain": "english_knowledge",
  "verifiable_prior": {"science_qa": true, "code": true, "english_knowledge": false},
  "rankings": {
    "math": ["moonshotai/kimi-k2.6", "qwen/qwen3.5-397b-a17b", {"model_key": "z-ai/glm-5.2", "cot": "off"}]
  }
}
```

元素可以是 `model_key` 字符串（开启推理），也可以是 `{"model_key": ..., "cot": "on" | "off"}`。

**为每种面板大小显式指定阵容**，适用于最佳的两个模型并不是“最佳三个中的前两个”的情况：

```json
"math": {
  "1": [{"model_key": "moonshotai/Kimi-K2.6", "cot": "on"}],
  "2": [{"model_key": "moonshotai/Kimi-K2.6", "cot": "on"}, {"model_key": "Qwen/Qwen3.5-397B-A17B-FP8", "cot": "on"}]
}
```

字段：

- `domains`：专家选择器 LLM 从中选择的领域；
- `fallback_domain`：LLM 没有给出有效回答时使用的领域；
- `verifiable_prior`：当 LLM 没有回答“回答是否可验证”这个问题时，verifiable 策略使用的默认值。

自定义排名的模板是 [`non_agentic/domain_experts_custom.json`](non_agentic/domain_experts_custom.json)；
示例配置是 `configs/remote/structured_custom.yaml`。`domain_rankings_file` 接受本目录中的文件名，
或指向你自己 JSON 文件的路径。排名中的每个 `model_key` 都必须出现在 `routes.*.panel` 中。

## 领域 few-shot

`domain_few_shots.json` 中每个领域有一个示例请求（`en` 和 `ru`）。设置 `inject_domain_few_shots: true`
时会插入提示词。
