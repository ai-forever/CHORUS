# 配置

[`config.py`](config.py) 是 pydantic 配置 schema：它在服务器启动时校验配置，并替换环境变量
（`${VAR}` 和 `${VAR:默认值}`）。

| 目录 | 模型的运行方式 |
|---|---|
| [`local/h100/`](local/h100/README.md) | 通过 vLLM 在自己的 GPU 上运行，H100 80 GB 布局 |
| [`local/h200/`](local/h200/README.md) | 通过 vLLM 在自己的 GPU 上运行，H200 141 GB 布局 |
| [`local/vllm_patches/`](local/vllm_patches/README.md) | 针对 GLM-5.2 Int4 和 MiniMax-M3 的 vLLM 补丁 |
| [`remote/`](remote/README.md) | 通过外部 OpenAI 兼容 API（OpenRouter），不需要 GPU |

## 配置与结果

每种策略只保留了评测结果最好的配置。每个文件的头部注明了策略、模型、结果、硬件和启动命令。

公开基准上的平均分：“7 个基准”指 GPQA-Diamond、HumanEval+、MATH-500、MMLU-Pro-EN、MMLU-RU、BFCL-v4、IFBench（推理模式）；“8 个基准”指以上各项再加 τ²-bench。

| 配置 | 策略 | 结果 | h100 | h200 | remote |
|---|---|---|:-:|:-:|:-:|
| `full_colloquium_large` | Full colloquium，4 个大模型 | 7 个基准上 0.869 | ✓ | ✓ | ✓ |
| `full_colloquium_small` | Full colloquium，4 个小模型 | 8 个基准上 0.682 | ✓ | ✓ | |
| `structured_large` | Structured，4 个领域专家 | 7 个基准上 0.855 | ✓ | ✓ | ✓ |
| `structured_small` | Structured，1 个领域专家 | 8 个基准上 0.680 | ✓ | ✓ | |
| `structured_custom` | Structured，自定义专家排名（模板） | — | | | ✓ |
| `verifiable_large` | VerifiableAdaptiveFullColloquiumLarge | 7 个基准上 0.864 | ✓ | ✓ | ✓ |
| `verifiable_small` | VerifiableAdaptiveFullColloquium | **8 个基准上 0.726** | ✓ | ✓ | |
| `verifiable_large_agentic` | 面向智能体的 VerifiableAdaptiveFullColloquiumLarge | [SWE-bench Verified](../../docs/data/agent_tasks.json)（100 个任务）77.0% | | ✓ | ✓ |
| `hard_economy_optimized` | HardComboEconomyOptimized | **CoworkBench³ 79.2%**，每个任务 21 PFLOPs | | ✓ | ✓ |
| [`hard_economy_optimized_medium`](local/h200/hard_economy_optimized_medium.yaml) | HardComboEconomyOptimized | Medium 面板，每个模型总参数不超过 9B | | ✓ | |
| `hard_combo` | ColloquiumHardComboPolicy | CoworkBench³ 79.0%，33 PFLOPs | | ✓ | ✓ |
| `hard_economy_service_nocot` | HardComboEconomyServiceNoCoT | CoworkBench³ 57.6%（Kimi-K2.6 + DeepSeek-V4-Pro） | | ✓ | ✓ |
| `hard_level0`、`hard_level1` | ColloquiumHardPolicy、ColloquiumHardNativePolicy | 用于实验 | | ✓ | ✓ |
| `single_qwen35_4b` | TrivialPolicy，单个模型 | 8 个基准上 0.662 | ✓ | ✓ | |
| `single_qwen38_flash_next` | ModelInferencePolicy，单个模型 | CoworkBench³ 77.7% | | ✓ | ✓ |


小模型（激活参数不超过 4B）无法通过外部 API 使用，因此 `remote/` 中
没有它们的配置。

## 配置结构

```yaml
swarm_class: colloquium.ColloquiumSwarm        # 面向智能体时为 colloquium.ColloquiumHardSwarm
model_backend: vllm                    # vllm（local/）或 remote_api（remote/）

servers:                               # 模型：一项对应一台 vLLM 服务器或一个 API 模型
- model_path: Qwen/Qwen3.5-4B          # 模型路径或 id；也是配置其余部分中的模型键
  port: 8103
  node_rank: 0                         # 启动该服务器的节点（默认 0）
  cuda_visible_devices: 1,2,3,4
  tensor_parallel_size: 1
  data_parallel_size: 4
  reasoning_parser: qwen3
  tool_call_parser: qwen3_xml
  extra_vllm_args: {max-num-seqs: 128} # 其他任意 `vllm serve` 参数
  cot:                                 # 推理档位：on / off
    'on':  {chat_template_kwargs: {enable_thinking: true},  sampling: {temperature: 0.6, ...}}
    'off': {chat_template_kwargs: {enable_thinking: false}, sampling: {...}}

roles:                                 # 由谁担任服务角色
  complexity_classifier: Qwen/Qwen3.5-4B
  judge: openai/gpt-oss-20b
  writer: Qwen/Qwen3.5-4B

panel_selector:                          # 可选：决定面板中调用哪些模型
  selector_class: StructuredPanelSelector
  model_key: openai/gpt-oss-20b
  candidate_count: 7                   # routes.*.panel 中有多少个模型
  selected_count: 1                    # 调用其中多少个
  emit_verifiability: true             # 用于 verifiable 策略
  domain_rankings_file: domain_rankings.json

routes:                                # 每个 复杂度分类器 路由对应一个策略
  trivial: {policy: TrivialPolicy, writer_prompt_version: v6, panel: []}
  simple:  {policy: VerifiableAdaptiveFullColloquium, prompt_version: simple_v6, panel: [...]}
  complex: {policy: VerifiableAdaptiveFullColloquium, prompt_version: v6, panel: [...]}

debug: false                           # true：各阶段 trace 写入 <log_dir>/traces/
```

完整的字段列表及说明见 [`config.py`](config.py)（`ColloquiumSwarmConfig`、`ColloquiumHardSwarmConfig`、
`ServerSpec`、`RouteSpec`、`PanelSelectorSpec`）。

³ CoworkBench 使用 [Universal Agent 0.3.0](https://gitverse.ru/gigacode-ai/universal-agent). [任务清单](../../docs/data/agent_tasks.json).
