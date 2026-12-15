# Конфиги

[`config.py`](config.py) — pydantic-схема конфига: проверяет его при старте сервера и подставляет переменные
окружения (`${VAR}` и `${VAR:значение_по_умолчанию}`).

| Каталог | Как запускаются модели |
|---|---|
| [`local/h100/`](local/h100/README.md) | на своих GPU через vLLM, раскладка под H100 80 ГБ |
| [`local/h200/`](local/h200/README.md) | на своих GPU через vLLM, раскладка под H200 141 ГБ |
| [`local/vllm_patches/`](local/vllm_patches/README.md) | патчи vLLM для GLM-5.2 Int4 и MiniMax-M3 |
| [`remote/`](remote/README.md) | через внешний OpenAI-совместимый API (OpenRouter), GPU не нужны |

## Конфиги и замеры

Для каждой политики оставлены конфиги с лучшими замерами. В шапке каждого файла — политика, модели, замер,
железо и команда запуска.

Средние по открытым бенчмаркам: «по 7» — GPQA-Diamond, HumanEval+, MATH-500, MMLU-Pro-EN, MMLU-RU, BFCL-v4, IFBench (режим рассуждений); «по 8» — те же плюс τ²-bench.

| Конфиг | Политика | Замер | h100 | h200 | remote |
|---|---|---|:-:|:-:|:-:|
| `full_colloquium_large` | Full colloquium, 4 большие модели | 0.869 по 7 | ✓ | ✓ | ✓ |
| `full_colloquium_small` | Full colloquium, 4 малые модели | 0.682 по 8 | ✓ | ✓ | |
| `structured_large` | Structured, 4 эксперта домена | 0.855 по 7 | ✓ | ✓ | ✓ |
| `structured_small` | Structured, 1 эксперт домена | 0.680 по 8 | ✓ | ✓ | |
| `structured_custom` | Structured, свой рейтинг экспертов (шаблон) | — | | | ✓ |
| `verifiable_large` | VerifiableAdaptiveFullColloquiumLarge | 0.864 по 7 | ✓ | ✓ | ✓ |
| `verifiable_small` | VerifiableAdaptiveFullColloquium | **0.726 по 8** | ✓ | ✓ | |
| `verifiable_large_agentic` | VerifiableAdaptiveFullColloquiumLarge для агентов | 77.0% [SWE-bench Verified](../../docs/data/agent_tasks.json) (100 задач) | | ✓ | ✓ |
| `hard_economy_optimized` | HardComboEconomyOptimized | **79.2% CoworkBench**³, 21 PFLOPs на задачу | | ✓ | ✓ |
| [`hard_economy_optimized_medium`](local/h200/hard_economy_optimized_medium.yaml) | HardComboEconomyOptimized | Панель Medium, до 9 млрд параметров на модель | | ✓ | |
| `hard_combo` | ColloquiumHardComboPolicy | 79.0% CoworkBench³, 33 PFLOPs | | ✓ | ✓ |
| `hard_economy_service_nocot` | HardComboEconomyServiceNoCoT | 57.6% CoworkBench³ (Kimi-K2.6 + DeepSeek-V4-Pro) | | ✓ | ✓ |
| `hard_level0`, `hard_level1` | ColloquiumHardPolicy, ColloquiumHardNativePolicy | для экспериментов | | ✓ | ✓ |
| `single_qwen35_4b` | TrivialPolicy, одна модель | 0.662 по 8 | ✓ | ✓ | |
| `single_qwen38_flash_next` | ModelInferencePolicy, одна модель | 77.7% CoworkBench³ | | ✓ | ✓ |


Малые модели (до 4B активных параметров) недоступны во внешнем API, поэтому их
конфигов нет в `remote/`.

## Устройство конфига

```yaml
swarm_class: colloquium.ColloquiumSwarm        # или colloquium.ColloquiumHardSwarm для агентов
model_backend: vllm                    # vllm (local/) или remote_api (remote/)

servers:                               # модели: одна запись — один сервер vLLM или одна модель API
- model_path: Qwen/Qwen3.5-4B          # путь или id модели; он же ключ модели в остальном конфиге
  port: 8103
  node_rank: 0                         # нода, на которой поднимается сервер (по умолчанию 0)
  cuda_visible_devices: 1,2,3,4
  tensor_parallel_size: 1
  data_parallel_size: 4
  reasoning_parser: qwen3
  tool_call_parser: qwen3_xml
  extra_vllm_args: {max-num-seqs: 128} # любые другие флаги `vllm serve`
  cot:                                 # профили рассуждений: on / off
    'on':  {chat_template_kwargs: {enable_thinking: true},  sampling: {temperature: 0.6, ...}}
    'off': {chat_template_kwargs: {enable_thinking: false}, sampling: {...}}

roles:                                 # кто играет служебные роли
  complexity_classifier: Qwen/Qwen3.5-4B
  judge: openai/gpt-oss-20b
  writer: Qwen/Qwen3.5-4B

panel_selector:                          # необязательно: кого звать в панель
  selector_class: StructuredPanelSelector
  model_key: openai/gpt-oss-20b
  candidate_count: 7                   # сколько моделей в routes.*.panel
  selected_count: 1                    # сколько из них звать
  emit_verifiability: true             # для verifiable-политик
  domain_rankings_file: domain_rankings.json

routes:                                # политика на каждый маршрут классификатора сложности
  trivial: {policy: TrivialPolicy, writer_prompt_version: v6, panel: []}
  simple:  {policy: VerifiableAdaptiveFullColloquium, prompt_version: simple_v6, panel: [...]}
  complex: {policy: VerifiableAdaptiveFullColloquium, prompt_version: v6, panel: [...]}

debug: false                           # true — трассы стадий в <log_dir>/traces/
```

Полный список полей и их описания — в [`config.py`](config.py) (`ColloquiumSwarmConfig`, `ColloquiumHardSwarmConfig`,
`ServerSpec`, `RouteSpec`, `PanelSelectorSpec`).

³ CoworkBench — [Universal Agent 0.3.0](https://gitverse.ru/gigacode-ai/universal-agent). [Список задач](../../docs/data/agent_tasks.json).
