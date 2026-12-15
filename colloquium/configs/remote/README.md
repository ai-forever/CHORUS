# Конфиги для внешнего API

`model_backend: remote_api`: модели вызываются через OpenAI-совместимый API, GPU не нужны. Все конфиги настроены на
[OpenRouter](https://openrouter.ai) и повторяют локальные конфиги на больших моделях: те же политики, роли и промпты.

```bash
export OPENROUTER_API_KEY=...
python -m colloquium.serve --config colloquium/configs/remote/hard_economy_optimized.yaml --port 8000
```

| Конфиг | Политика | Модели | Замер |
|---|---|---|---|
| [`full_colloquium_large`](full_colloquium_large.yaml) | Полный Colloquium на больших моделях (FullColloquiumPolicy), лучшее качество на открытых бенчмарках | Панель: GLM-5.2, Qwen3.5-397B, Kimi-K2.6, Hy3. Классификатор сложности и writer — GLM-5.2, судья — Qwen3.5-397B. | 7 открытых бенчмарков (GPQA-Diamond, HumanEval+, MATH-500, MMLU-Pro-EN, MMLU-RU, BFCL-v4, IFBench), режим рассуждений: среднее 0.869 (лучшая одиночная модель, Qwen3.5-397B, — 0.845). |
| [`structured_large`](structured_large.yaml) | Эксперты домена на больших моделях (StructuredPanelSelector + FullColloquiumPolicy) | Панель: GLM-5.2, Qwen3.5-397B, Kimi-K2.6, MiniMax-M3. Классификатор сложности и writer — GLM-5.2, судья и роутер — Qwen3.5-397B. | 7 открытых бенчмарков (GPQA-Diamond, HumanEval+, MATH-500, MMLU-Pro-EN, MMLU-RU, BFCL-v4, IFBench), режим рассуждений: среднее 0.855. |
| [`structured_custom`](structured_custom.yaml) | Шаблон: свои эксперты по доменам (StructuredPanelSelector + FullColloquiumPolicy) через OpenRouter | — | — |
| [`verifiable_large`](verifiable_large.yaml) | Верифицируемые ответы на больших моделях (VerifiableAdaptiveFullColloquiumLarge), одна модель в панели, sampling — рекомендованный разработчиками моделей | Панель: GLM-5.2, Qwen3.5-397B, Kimi-K2.6, MiniMax-M3. Классификатор сложности и writer — GLM-5.2, судья и роутер — Qwen3.5-397B. | 7 открытых бенчмарков (GPQA-Diamond, HumanEval+, MATH-500, MMLU-Pro-EN, MMLU-RU, BFCL-v4, IFBench), режим рассуждений: среднее 0.864 — на 0.5 п. ниже полного colloquium, но отвечает 1 модель вместо 4; лучшие IFBench (0.740) и BFCL-v4 (0.770) среди наших конфигураций. |
| [`verifiable_large_agentic`](verifiable_large_agentic.yaml) | Верифицируемые ответы для агентов (VerifiableAdaptiveFullColloquiumLarge, агентные домены роутера) | Панель: GLM-5.1, Kimi-K2.6, Qwen3.5-397B, MiniMax-M3. Классификатор сложности и writer — GLM-5.1, судья и роутер — Qwen3.5-397B. | [SWE-bench Verified](../../../docs/data/agent_tasks.json) (100 задач): 77.0%, ~52 PFLOPs на задачу. |
| [`hard_economy_optimized`](hard_economy_optimized.yaml) | Агентный colloquium, лучший результат (HardComboEconomyOptimized) | Панель: Qwen3.8-Flash-Next (reasoning xhigh) и DeepSeek-V4.1-Flash (reasoning high), судья — Qwen3.8-Flash-Next. Судья не вызывается на служебных запросах без tools и когда панель согласна; ответы панели стоят в конце промпта судьи (кэш префикса). | CoworkBench³: 79.2% (каждая модель отдельно — 77.7%), ~21 PFLOPs на задачу. |
| [`hard_combo`](hard_combo.yaml) | Агентный colloquium, судья на каждом ходе (ColloquiumHardComboPolicy) | Панель: Qwen3.8-Flash-Next (reasoning xhigh) и DeepSeek-V4.1-Flash (reasoning high), судья — Qwen3.8-Flash-Next. | CoworkBench³: 79.0%, ~33 PFLOPs на задачу. |
| [`hard_economy_service_nocot`](hard_economy_service_nocot.yaml) | Агентный colloquium, служебные запросы без CoT (HardComboEconomyServiceNoCoT) | Панель: Kimi-K2.6 и DeepSeek-V4-Pro (reasoning high), судья и service_model — Kimi-K2.6. | CoworkBench³: 57.6% (Kimi-K2.6 — 56.1%, DeepSeek-V4-Pro — 53.5%). |
| [`hard_level0`](hard_level0.yaml) | Агентный colloquium, уровень 0 (ColloquiumHardPolicy) | Панель: Qwen3.8-Flash-Next (reasoning xhigh) и DeepSeek-V4.1-Flash (reasoning high), судья — Qwen3.8-Flash-Next. | отдельно не замерялась, работает внутри ColloquiumHardComboPolicy. Для экспериментов. |
| [`hard_level1`](hard_level1.yaml) | Агентный colloquium, уровень 1 (ColloquiumHardNativePolicy) | Панель: Qwen3.8-Flash-Next (reasoning xhigh) и DeepSeek-V4.1-Flash (reasoning high), судья — Qwen3.8-Flash-Next. | отдельно не замерялась, работает внутри ColloquiumHardComboPolicy. Для экспериментов. |
| [`single_qwen38_flash_next`](single_qwen38_flash_next.yaml) | Одиночная модель как есть (ModelInferencePolicy) | — | CoworkBench³ (офисные агентные задачи): 77.7%, ~8.1 PFLOPs на задачу. |


Замеры сняты на своих GPU (vLLM). Через API у провайдера могут отличаться квантизация и параметры сервера, поэтому
результаты могут немного отличаться.

## Как это устроено

```yaml
model_backend: remote_api
remote_api:
  base_url: https://openrouter.ai/api/v1
  api_key: ${OPENROUTER_API_KEY}       # ключ берётся из окружения, в файл его не пишите
  headers: {X-Title: chorus}
  session:                             # id сеанса клиента пробрасывается провайдеру (кэш префикса)
    headers: [x-session-id]
    body_fields: [session_id]

servers:
- model_path: z-ai/glm-5.2             # id модели у провайдера
  model_key: QuantTrio/GLM-5.2-Int4-Int8Mix   # ключ модели в остальном конфиге (как в локальной версии)
  port: 1                              # не используется, поле обязательное
  cot:
    'on':  {extra_body: {reasoning: {enabled: true}}}
    'off': {extra_body: {reasoning: {enabled: false}}}
```

* Рассуждения включаются через `extra_body.reasoning` — `{enabled: true}` или `{effort: high}`.
* Другой провайдер: поменяйте `base_url`, `api_key` и `model_path` моделей; `model_key` можно оставить.
* `structured_custom.yaml` — шаблон под свои модели и свой рейтинг экспертов, см.
  [«Свой рейтинг экспертов»](../../../README.md#свой-рейтинг-экспертов).

³ CoworkBench — [Universal Agent 0.3.0](https://gitverse.ru/gigacode-ai/universal-agent). [Список задач](../../../docs/data/agent_tasks.json).

В конфигурациях Hard имя модели Qwen3.8-Flash-Next соответствует локальному FP8-чекпойнту `Qwen/Qwen3.8-Flash-Next-FP8`. OpenRouter принимает API-идентификатор `qwen/qwen3.8-flash`.
