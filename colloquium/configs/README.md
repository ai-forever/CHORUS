# Configs

[`config.py`](config.py) is the pydantic config schema: it validates the config at server startup and substitutes
environment variables (`${VAR}` and `${VAR:default_value}`).

| Directory | How the models run |
|---|---|
| [`local/h100/`](local/h100/README.md) | on your own GPUs via vLLM, layout for H100 80 GB |
| [`local/h200/`](local/h200/README.md) | on your own GPUs via vLLM, layout for H200 141 GB |
| [`local/vllm_patches/`](local/vllm_patches/README.md) | vLLM patches for GLM-5.2 Int4 and MiniMax-M3 |
| [`remote/`](remote/README.md) | through an external OpenAI-compatible API (OpenRouter), no GPUs needed |

## Configs and results

For each policy we kept the configs with the best measurements. The header of each file lists the policy, the models,
the result, the hardware and the launch command.

Averages over open benchmarks: "on 7" means GPQA-Diamond, HumanEval+, MATH-500, MMLU-Pro-EN, MMLU-RU, BFCL-v4, IFBench (reasoning mode); "on 8" means the same plus τ²-bench.

| Config | Policy | Result | h100 | h200 | remote |
|---|---|---|:-:|:-:|:-:|
| `full_colloquium_large` | Full Colloquium, 4 large models | 0.869 on 7 | ✓ | ✓ | ✓ |
| `full_colloquium_small` | Full Colloquium, 4 small models | 0.682 on 8 | ✓ | ✓ | |
| `structured_large` | Structured, 4 domain experts | 0.855 on 7 | ✓ | ✓ | ✓ |
| `structured_small` | Structured, 1 domain expert | 0.680 on 8 | ✓ | ✓ | |
| `structured_custom` | Structured, your own expert ranking (template) | — | | | ✓ |
| `verifiable_large` | VerifiableAdaptiveFullColloquiumLarge | 0.864 on 7 | ✓ | ✓ | ✓ |
| `verifiable_small` | VerifiableAdaptiveFullColloquium | **0.726 on 8** | ✓ | ✓ | |
| `verifiable_large_agentic` | VerifiableAdaptiveFullColloquiumLarge for agents | 77.0% [SWE-bench Verified](../../docs/data/agent_tasks.json) (100 tasks) | | ✓ | ✓ |
| `hard_economy_optimized` | HardComboEconomyOptimized | **79.2% CoworkBench**³, 21 PFLOPs per task | | ✓ | ✓ |
| [`hard_economy_optimized_medium`](local/h200/hard_economy_optimized_medium.yaml) | HardComboEconomyOptimized | Medium panel, up to 9B total per model | | ✓ | |
| `hard_combo` | ColloquiumHardComboPolicy | 79.0% CoworkBench³, 33 PFLOPs | | ✓ | ✓ |
| `hard_economy_service_nocot` | HardComboEconomyServiceNoCoT | 57.6% CoworkBench³ (Kimi-K2.6 + DeepSeek-V4-Pro) | | ✓ | ✓ |
| `hard_level0`, `hard_level1` | ColloquiumHardPolicy, ColloquiumHardNativePolicy | for experiments | | ✓ | ✓ |
| `single_qwen35_4b` | TrivialPolicy, a single model | 0.662 on 8 | ✓ | ✓ | |
| `single_qwen38_flash_next` | ModelInferencePolicy, a single model | 77.7% CoworkBench³ | | ✓ | ✓ |


Small models (up to 4B active parameters) are not available through the external API, so there
are no configs for them in `remote/`.

## Config structure

```yaml
swarm_class: colloquium.ColloquiumSwarm        # or colloquium.ColloquiumHardSwarm for agents
model_backend: vllm                    # vllm (local/) or remote_api (remote/)

servers:                               # models: one entry is one vLLM server or one API model
- model_path: Qwen/Qwen3.5-4B          # model path or id; also the model key in the rest of the config
  port: 8103
  node_rank: 0                         # the node that starts the server (0 by default)
  cuda_visible_devices: 1,2,3,4
  tensor_parallel_size: 1
  data_parallel_size: 4
  reasoning_parser: qwen3
  tool_call_parser: qwen3_xml
  extra_vllm_args: {max-num-seqs: 128} # any other `vllm serve` flags
  cot:                                 # reasoning profiles: on / off
    'on':  {chat_template_kwargs: {enable_thinking: true},  sampling: {temperature: 0.6, ...}}
    'off': {chat_template_kwargs: {enable_thinking: false}, sampling: {...}}

roles:                                 # who plays the service roles
  complexity_classifier: Qwen/Qwen3.5-4B
  judge: openai/gpt-oss-20b
  writer: Qwen/Qwen3.5-4B

panel_selector:                          # optional: whom to call to the panel
  selector_class: StructuredPanelSelector
  model_key: openai/gpt-oss-20b
  candidate_count: 7                   # how many models are in routes.*.panel
  selected_count: 1                    # how many of them to call
  emit_verifiability: true             # for the verifiable policies
  domain_rankings_file: domain_rankings.json

routes:                                # a policy for each complexity classifier route
  trivial: {policy: TrivialPolicy, writer_prompt_version: v6, panel: []}
  simple:  {policy: VerifiableAdaptiveFullColloquium, prompt_version: simple_v6, panel: [...]}
  complex: {policy: VerifiableAdaptiveFullColloquium, prompt_version: v6, panel: [...]}

debug: false                           # true: stage traces in <log_dir>/traces/
```

The full list of fields with descriptions is in [`config.py`](config.py) (`ColloquiumSwarmConfig`, `ColloquiumHardSwarmConfig`,
`ServerSpec`, `RouteSpec`, `PanelSelectorSpec`).

³ CoworkBench used [Universal Agent 0.3.0](https://gitverse.ru/gigacode-ai/universal-agent). [Task IDs](../../docs/data/agent_tasks.json).
