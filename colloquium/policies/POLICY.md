# 策略

## 推荐的采样设置

单轮策略建议设置 `enforce_client_sampling: false`，由配置管理采样和推理。客户端可以覆盖回复阶段的 `max_tokens`。启用 `enforce_client_sampling: true` 后，客户端也可控制采样。在 Agent 模式下，带工具的请求使用策略采样设置，无工具的辅助调用采用 Agent 通过标准 OpenAI 请求传入的生成参数。Hard 默认启用该模式。其他策略用于 Agent 专用服务时，请设置 `agentic_mode: true`。[生成参数与推理预算](MODELS.md#生成参数)

### 单轮基准测试

在 GPQA 等单轮基准测试中，若要使用 YAML 中的采样设置，请在服务端配置的顶层设置以下两个字段。

```yaml
agentic_mode: false
enforce_client_sampling: false
```

以 Hard 配置为基础时，需要显式设置 `agentic_mode: false`。请求中省略 `max_tokens` 即可使用服务端配置的输出上限。如果策略包含 writer，其默认上限由 `writer_default_max_tokens` 设置。

要测试客户端的采样设置，请保留 `agentic_mode: false`，将 `enforce_client_sampling` 设为 `true`，并在请求中传入所需的采样参数。

[策略选择](POLICY.md) · [模型选择](MODELS.md) · [比较数据](models.json)

策略决定如何用各模型的回答组装出给客户端的回答：面板里有谁、judge 做什么、由谁写出结果。
策略按 复杂度分类器 的每个路由分别设置：

```yaml
routes:
  trivial: {policy: TrivialPolicy, ...}
  simple:  {policy: VerifiableAdaptiveFullColloquium, ...}
  complex: {policy: VerifiableAdaptiveFullColloquium, ...}
```

智能体 swarm（`swarm_class: colloquium.ColloquiumHardSwarm`）没有 复杂度分类器，所有请求都进入 `routes.complex`。

## 模块

| 文件 | 类 | Swarm |
|---|---|---|
| [`base.py`](base.py) | `PipelinePolicy`、`PolicyDeps`：策略接口和公共依赖（调用路由、阶段、追踪） | — |
| [`trivial.py`](trivial.py) | `TrivialPolicy` | ColloquiumSwarm |
| [`model_inference.py`](model_inference.py) | `ModelInferencePolicy` | ColloquiumSwarm |
| [`full_colloquium.py`](full_colloquium.py) | `FullColloquiumPolicy` | ColloquiumSwarm |
| [`verifiable_adaptive_full_colloquium.py`](verifiable_adaptive_full_colloquium.py) | `VerifiableAdaptiveFullColloquium` | ColloquiumSwarm |
| [`verifiable_adaptive_full_colloquium_large.py`](verifiable_adaptive_full_colloquium_large.py) | `VerifiableAdaptiveFullColloquiumLarge` | ColloquiumSwarm |
| [`colloquium_hard.py`](colloquium_hard.py) | `ColloquiumHardPolicy`（级别 0） | ColloquiumHardSwarm |
| [`colloquium_hard_native.py`](colloquium_hard_native.py) | `ColloquiumHardNativePolicy`（级别 1） | ColloquiumHardSwarm |
| [`colloquium_hard_combo.py`](colloquium_hard_combo.py) | `ColloquiumHardComboPolicy` | ColloquiumHardSwarm |
| [`colloquium_hard_economy.py`](colloquium_hard_economy.py) | `HardComboEconomyOptimized`、`HardComboEconomyServiceNoCoT` | ColloquiumHardSwarm |

“名称 → 类”的注册表在 [`../swarm.py`](../swarm.py) 和 [`../swarm_hard.py`](../swarm_hard.py) 中。新策略就是
`PipelinePolicy` 的子类（依赖通过构造函数传入，请求传入 `async run(request)`），并加入注册表。

## 策略选择最佳实践

| 任务 | 策略 | 示例配置 |
|---|---|---|
| 问答、代码、数学上的最高质量；算力不是主要考虑 | Full colloquium | `full_colloquium_large` |
| 请求类型混杂的聊天助手 | Verifiable | `verifiable_large`、`verifiable_small` |
| 专家池来自 On-device 和 Small 档，希望超过各单模型 | Verifiable | `verifiable_small` |
| 精确遵循指令和函数调用很重要 | Verifiable | `verifiable_large` |
| 模型池很大，各领域均有基准排名 | Structured | `structured_large`、`structured_custom` |
| 自己的模型和自己的专家排名 | Structured | `structured_custom` |
| 带工具的智能体：编程、办公任务、文件 | Hard（economy） | `hard_economy_optimized` |
| 在同一个端点后评测单个模型 | ModelInference / Trivial | `single_qwen38_flash_next`、`single_qwen35_4b` |

通用规则：

* **面板中的模型应该犯不同的错误。** 在同一规模档位内选择不同家族的专家，检查一个模型能否解决另一个模型出错的任务。
* **按识别正确答案的准确率选择 judge。** 使用支持推理的模型。如果它也能准确遵循指令，可以同时担任 writer。
* **`trivial` 路由始终要便宜。** 通常是 `TrivialPolicy`：问候或简单事实不需要面板。
* **在自己的任务上评测。** 下面的数字来自公开基准和 CoworkBench。在自己的任务上，至少比较两种策略和最佳单模型。

---

## TrivialPolicy

**做什么。** 对 writer 模型（`roles.writer`）调用一次，带上对话历史；如果设置了 `writer_prompt_version`，
还会带上 writer 提示词。没有面板，也没有 judge。

**为什么。** `trivial` 路由：问候、简短事实、改写。为它们动用面板毫无意义。它也是“单模型”基线。

**路由参数。** `writer_prompt_version`（`null` 表示不使用提示词），`writer_cot`：推理档位（`on` / `off`），
`writer_cot_without_tools`：不带 `tools` 的请求所用的档位。

**推荐配置。** 在任何 ColloquiumSwarm 策略中把它放在 `routes.trivial` 上。用作基线时，设置 `force_route: trivial`，
让所有请求都走这里（`single_qwen35_4b` 配置）。

## ModelInferencePolicy

**做什么。** 单个模型“原样”运行：vLLM 的回答不加改动地交给客户端。推理内容不会被提到 `content` 中，
开头的换行不会被去掉，也不会添加阶段提示词。推理和采样只由配置决定：客户端中可能改变它们的字段
（`chat_template_kwargs`、`reasoning_effort`、`extra_body`）不会传到模型。

**为什么。** 在与 colloquium 相同的端点之后、用相同的智能体，公平地评测单个模型。

**推荐配置。** 只通过这个策略把 colloquium 与单个模型作比较：这样双方的推理设置相同。
`single_qwen38_flash_next` 配置（CoworkBench³ 77.7%）。


## FullColloquiumPolicy

**做什么。** `[专家选择器] → 面板 → judge → writer`。

1. 如果配置中有 `panel_selector`，由它从 `routes.<route>.panel` 中选出参与者（见[阶段](../stages/README.md)）。
   否则面板中的所有模型都作答。
2. 面板并行作答。`panel_guided_json: true` 表示面板返回结构化 JSON（通常用于 `complex`），`false` 表示纯文本
   （用于 `simple`）。
3. judge 以匿名标签拿到所有回答并进行评审：一致之处、矛盾之处、遗漏之处、最终结论。
4. writer 根据评审写出给客户端的回答；在工具回合中，writer 可以返回 `tool_calls`。

同一个类同时服务 `simple` 和 `complex`；区别在于路由参数：提示词版本（`prompt_version`、
`writer_prompt_version`）、面板和 judge 是否用 JSON、`judge_reasoning_effort`。

**降级。** 所有面板成员都失败，或 judge 没有给出有效回答 → writer 像 `TrivialPolicy` 一样根据历史自行作答。
没有 judge 的 colloquium 毫无意义，而把面板回答直接拼接起来还不如单个模型的回答。

**为什么。** 最高质量：每个模型都解每个任务。GLM-5.2、Qwen3.5-397B、Kimi-K2.6 和 Hy3 的完整 Colloquium
在 7 个公开基准（GPQA-Diamond、HumanEval+、MATH-500、MMLU-Pro-EN、MMLU-RU、BFCL-v4、IFBench）上平均 0.869，最佳单模型为 0.845。

**推荐配置。**
* 选择 3–4 个来自不同家族的模型。按推理任务表现选择 judge，按指令遵循表现选择 writer。实测使用 Qwen3.5-397B（Large）担任 judge，GLM-5.2（Huge）担任 writer。
* `simple`：`prompt_version: simple_v6`，面板用文本作答；`complex`：`prompt_version: v6`，面板和 judge 使用 JSON。
* 如果在意算力，换成 verifiable：面板中 1 个模型而不是 4 个，只低 0.5 分。

## Structured：FullColloquiumPolicy + StructuredPanelSelector

**做什么。** `panel_selector.selector_class: StructuredPanelSelector`。LLM 专家选择器只判断请求的领域（`science_qa`、
`code`、`math`、`english_knowledge`、`russian_knowledge`、`function_calling`、`instructive_task`、
`multi_turn_agents`）。面板是 `domain_rankings_file` 中该领域的前 `selected_count` 个专家。之后就是普通的
FullColloquiumPolicy。

**为什么。** 从 On-device 和 Small 专家池中选择一位专家，平均得分为 0.680。由四个 Small 模型组成的 Full 面板平均得分为 0.682。

**弱点。** judge 和 writer 会改写专家的回答，偏离指令：IFBench 约为 0.3，而擅长指令遵循的专家单独作答约为 0.7。
Verifiable 解决了这个问题。

**推荐配置。**
* On-device 和 Small 专家池使用 `selected_count: 1`：第二个专家会冲淡第一个专家的回答（0.662 对 0.680）。
* 在 Large 和 Huge 专家池中，`structured_large` 按领域设定的顺序取 4 个，得分 0.855。
* 自定义排名就是一个按质量从高到低列出专家的文件；见[专家选择器数据 README](../prompts/full_colloquium/panel_selector/non_agentic/README.md)。
* `inject_domain_few_shots: true` 会把各领域的示例请求插入专家选择器提示词，帮助专家选择器判断领域。

## VerifiableAdaptiveFullColloquium

**做什么。** 专家选择器（设置了 `emit_verifiability: true` 的 `StructuredPanelSelector`）返回领域和 `verifiable`
标志：回答能否被验证。之后的路径取决于 复杂度分类器 路由和该标志：

| 路由 | `verifiable` | 面板 | judge | 给客户端的回答 |
|---|---|---|---|---|
| trivial | 任意 | 领域 top-1 专家 | — | 专家回答原样返回 |
| simple | true | top-1 专家 | — | 专家回答原样返回 |
| simple | false | top-k 专家 | `simple_judge_version`（默认 `simple_priority_v1`） | writer |
| complex | true | top-1 专家 | `complex_verifiable_judge_version`：`v4` 为完整评审，`single_critique_v1` 只找错误 | writer |
| complex | false | top-k 专家 | `complex_judge_version`（默认为 `prompt_version`） | writer |

k 即 `panel_selector.selected_count`。如果专家选择器没有作答，该标志取自排名文件中该领域的 `verifiable_prior`。

**为什么。** 领域排名第一的专家给出的可验证回答最好不要改动：改写引入错误的次数多于修正错误的次数。在 On-device 和 Small 专家池中，
它在 8 个公开基准（GPQA-Diamond、HumanEval+、MATH-500、MMLU-Pro-EN、MMLU-RU、BFCL-v4、IFBench、τ²-bench）上平均 0.726（比 Qwen3.5-4B 高 6.4 分），IFBench 0.613 对 0.303。

**推荐配置。**
* 聊天助手的默认策略，尤其适合使用 On-device、Small 或 Medium 档模型的场景。
* 专家排名比什么都重要：检查 `instructive_task` 领域排在首位的是 IFBench 最好的模型，`function_calling`
  排在首位的是 BFCL 最好的模型。
* 不可验证分支用 `selected_count: 2–3`；judge 用带推理的模型（实测使用 Small 档的 gpt-oss-20b）。

## VerifiableAdaptiveFullColloquiumLarge

**做什么。** 与 FullColloquiumPolicy 相同，但面板阵容取决于标志：`verifiable: true` → top-1 专家，
`false` → top-k。专家的回答**总是**经过 judge 和 writer。

**为什么。** Large 和 Huge 专家池在可验证任务上也使用评审，而面板中 1 个模型代替 4 个可以节省算力。
`verifiable_large`：7 个公开基准（GPQA-Diamond、HumanEval+、MATH-500、MMLU-Pro-EN、MMLU-RU、BFCL-v4、IFBench）上 0.864（完整 Colloquium 为 0.869），IFBench（0.740）和 BFCL-v4（0.770）
为我们所有配置中最佳。`verifiable_large_agentic` 把同样的原则用于智能体回合：100 个 [SWE-bench Verified](../../docs/data/agent_tasks.json)
任务上 77.0%。


**推荐配置。** 适合使用 Large 或 Huge 档模型、需要节省算力的混合请求流。面向智能体时，使用 `verifiable_large_agentic` 和智能体版本的提示词
（`agent_prompt_version: agent_v7`）。

---

## Hard：智能体 colloquium

`colloquium.ColloquiumHardSwarm` 只运行 `面板 → judge`，没有 复杂度分类器、专家选择器和 writer。智能体的每个回合都由完整面板
以最大推理强度求解，由 judge 把回答返回给客户端（如果不需要 judge，则由某个面板成员返回）。

所有 hard 策略的共同点：

* **降级。** judge 失败、回答被截断，或既没有给出调用也没有文本 → 返回第一个仍然可用的面板成员的回答
  （按 `routes.complex.panel` 的顺序）。面板为空 → judge 像单个模型一样根据历史自行作答。
* **工具调用。** 调用请求 `tools` 中不存在的函数，或参数无法解析为 JSON 对象的调用会被丢弃；两个面板成员的
  相同调用只发出一次。

### ColloquiumHardPolicy：级别 0

judge 对提出的调用写一份 JSON 评审：`keep` 表示原样使用面板成员的调用，`fix` 表示参数经过修正的调用，
`drop` 表示丢弃，`add` 表示新增调用。给客户端的回答由代码组装。工具回合上 judge 的提示词是
`agent_prompt_version`，不带工具时是 `prompt_version`。

优点：使用 `keep` 时，长参数（补丁、整个文件、脚本）无需重新键入即可发出，judge 无法篡改它们。缺点：
JSON 包装限制了 judge；它有时会在字段中写缩写而不是实际内容。

### ColloquiumHardNativePolicy：级别 1

judge 以 “Model N” 标签看到面板的回答和调用，拿到客户端的 `tools`，自己返回原生 `tool_calls` 或文本。
它的回答原样交给客户端。所有回合共用一个提示词（`prompt_version`，例如 `hard_v2`）。

优点：judge 很自由：可以采用某个面板成员的步骤、修正它，或提出自己的步骤。缺点：judge 需要重新键入长参数，
可能在其中出错。

### ColloquiumHardComboPolicy

每个回合都选择 judge 的模式：只要有一个提出的调用携带不少于 `combo_review_min_args_chars` 个字符的参数
（默认 2000），就用级别 0，否则用级别 1。它兼取两个级别之长。CoworkBench³ 79.0%
（Qwen3.8-Flash-Next + DeepSeek-V4.1-Flash），每个任务 33 PFLOPs。


### HardComboEconomyOptimized：主要的智能体策略

在 CoworkBench 分析中，约 40% 的步骤调用评审。服务请求占所有请求的 14%，在带工具的步骤中，面板有 53–54% 的步骤选择相同的函数集合。在 78 对连续回合中，将面板回答放到历史末尾后，评审提示词共享前缀的比例从 0.65 增至 0.99。评审推翻面板一致选择时，工具出错率为 6.5%，保留该选择时为 5.7%。

ColloquiumHardComboPolicy 加上始终开启的节省开关：

* 不带 `tools` 的请求（智能体的服务性调用）直接使用第一个面板成员的回答，不调用 judge；
* 面板在调用的函数集合上意见一致 → 使用第一个面板成员的调用，不调用 judge；
* 面板回答放在 judge 提示词的末尾，使公共前缀命中 vLLM 缓存。

CoworkBench³ 79.2%，每个任务 21 PFLOPs：比 combo 更高也更便宜；单个模型各自为 77.7%。

在 SkillsBench 的 Without Skills 设置下，Qwen3.8-Flash-Next 和 DeepSeek-V4.1-Flash 组成 Big + Big 组合，由 DeepSeek 担任评审。组合完成 47/87 项任务（54.02%），单独使用 DeepSeek 完成 44/87 项（50.57%）。[成绩和智能体用时](../../BENCHMARKS.md#skillsbench)

#### 是否将 judge 的选择限制在面板提出的函数内

面板成员能力相近时，可从以下设置开始。参见[模型规模档位](MODELS.md#规模档位)。

| 面板规模档位 | 初始值 | 原因 |
|---|---|---|
| On-device · Small · Medium | `false` | 让 judge 在复核时有机会补上遗漏的操作：它可以从客户端提供的工具中选择其他函数。 |
| Big | `true` / `false` | 面板能可靠地选出正确工具时用 `true`；面板的工具选择不够可靠时，在留出任务上比较两种设置。 |
| Large · Huge · Frontier | `true` | 将 judge 的选择限制在面板提出的函数内。对于 Frontier，当面板的工具选择可靠时以此为起点。 |

`HardComboEconomyOptimized` 的默认值为 `true`。设为 `false` 时，judge 在进入复核的回合中有更宽的选择范围。

**CoworkBench 实测。** 由 Qwen3.8-Flash-Next 和 DeepSeek-V4.1-Flash 组成的 Big 面板使用 `true`，完成 79.2% 的任务，单个模型均为 77.7%。我们没有用同一对模型和同一个 judge 运行 `false`，因此请在自己的任务上评估该开关。

#### 总参数不超过 9B 的模型的本地方案

以 K2-Horizon-7B 作为第一个面板成员和 judge，Granite 4.2 8B 作为第二个面板成员。两者都属于 Medium。在同规模模型的比较中，K2-Horizon 在 SWE-bench Verified、Terminal-Bench 2.1 和 BFCL v4 上领先，Granite 在 LiveCodeBench v6 上领先。该预设使用 `judge_tools_from_panel: false`。在把上面的 CoworkBench 结果当作质量目标之前，请先在自己的任务上评估这对模型。[原始比较](https://arxiv.org/pdf/2611.21003v1#page=108)

该预设使用两张 H200 GPU，每个模型一张。vLLM 构建需要将 `k2_horizon` 同时注册为推理解析器和工具调用解析器。[K2-Horizon-7B](https://huggingface.co/IFM/K2-Horizon-7B) · [Granite 4.2 8B](https://huggingface.co/ibm-granite/granite-4.2-8b)

[`hard_economy_optimized_medium.yaml`](../configs/local/h200/hard_economy_optimized_medium.yaml)

```bash
python -m colloquium.serve --config colloquium/configs/local/h200/hard_economy_optimized_medium.yaml --port 8000
```

### HardComboEconomyServiceNoCoT

与 HardComboEconomyOptimized 相同，但不带 `tools` 的请求（历史压缩、记忆整理、格式化）由单个
`service_model` 回答，不使用推理，也不加阶段提示词。工具回合与 Optimized 相同。Kimi-K2.6 与
DeepSeek-V4-Pro 的组合：CoworkBench³ 57.6%（单独分别为 56.1% 和 53.5%）。


### Hard 策略最佳实践

* **从 `hard_economy_optimized` 开始。** 选择同一规模档位中来自不同家族的两个模型。CoworkBench 实测组合为 Big + Big。按代表性智能体任务的完成率选择 judge。
* **面板使用最大推理强度。** colloquium 的收益来自模型在困难步骤上提出不同的动作；没有推理时，它们更常犯同样的错误。
* **使用 ServiceNoCoT 降低服务调用成本。** CoworkBench 实测组合为 Huge + Huge。 智能体的服务性请求在调用中占比不小，而且不需要推理。
* **单独的级别 0 和级别 1**（`hard_level0`、`hard_level1`）用于 judge 提示词的实验。
* **超时。** colloquium 的一步比单模型的一步更慢：提高智能体对每次模型调用（我们用 30 分钟）和每个任务的超时。

³ CoworkBench 使用 [Universal Agent 0.3.0](https://gitverse.ru/gigacode-ai/universal-agent). [任务清单](../../docs/data/agent_tasks.json).
