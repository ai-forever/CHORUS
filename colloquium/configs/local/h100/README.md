# Конфиги для H100 (80 ГБ)

Раскладка моделей под ноды с 8×H100 80 ГБ. Агентных конфигов здесь нет: им нужен длинный контекст, который на
H100 не помещается вместе с весами больших моделей, — они в [`../h200/`](../h200/README.md).

| Конфиг | Политика | Модели | Замер | Железо |
|---|---|---|---|---|
| [`full_colloquium_large`](full_colloquium_large.yaml) | Полный Colloquium на больших моделях (FullColloquiumPolicy), лучшее качество на открытых бенчмарках | Панель: GLM-5.2, Qwen3.5-397B, Kimi-K2.6, Hy3. Классификатор сложности и writer — GLM-5.2, судья — Qwen3.5-397B. | 7 открытых бенчмарков (GPQA-Diamond, HumanEval+, MATH-500, MMLU-Pro-EN, MMLU-RU, BFCL-v4, IFBench), режим рассуждений: среднее 0.869 (лучшая одиночная модель, Qwen3.5-397B, — 0.845). | 4 ноды по 8 GPU (по одной модели на ноду, node_rank 0–3) |
| [`full_colloquium_small`](full_colloquium_small.yaml) | Полный Colloquium на малых моделях (FullColloquiumPolicy) | Панель: Qwen3.5-4B, Qwen3-4B-Instruct, Gemma-3-4B, Mellum2-12B-A2.5B. Классификатор сложности и writer — Qwen3.5-4B, судья — gpt-oss-20b. | 8 открытых бенчмарков (GPQA-Diamond, HumanEval+, MATH-500, MMLU-Pro-EN, MMLU-RU, BFCL-v4, IFBench, τ²-bench): среднее 0.682. | одна нода, 8 GPU |
| [`structured_large`](structured_large.yaml) | Эксперты домена на больших моделях (StructuredPanelSelector + FullColloquiumPolicy) | Панель: GLM-5.2, Qwen3.5-397B, Kimi-K2.6, MiniMax-M3. Классификатор сложности и writer — GLM-5.2, судья и роутер — Qwen3.5-397B. | 7 открытых бенчмарков (GPQA-Diamond, HumanEval+, MATH-500, MMLU-Pro-EN, MMLU-RU, BFCL-v4, IFBench), режим рассуждений: среднее 0.855. | 4 ноды по 8 GPU (по одной модели на ноду, node_rank 0–3) |
| [`structured_small`](structured_small.yaml) | Эксперты домена на малых моделях (StructuredPanelSelector + FullColloquiumPolicy) | Панель: Qwen3.5-4B, Qwen3-4B Instruct/Thinking, Mellum2-12B-A2.5B Instruct/Thinking, Gemma-4-E4B, VibeThinker-3B. Классификатор сложности и writer — Qwen3.5-4B, судья и роутер — gpt-oss-20b. | 8 открытых бенчмарков (GPQA-Diamond, HumanEval+, MATH-500, MMLU-Pro-EN, MMLU-RU, BFCL-v4, IFBench, τ²-bench): среднее 0.680 (базовый colloquium из 4 моделей — 0.682). | одна нода, 8 GPU |
| [`verifiable_large`](verifiable_large.yaml) | Верифицируемые ответы на больших моделях (VerifiableAdaptiveFullColloquiumLarge), одна модель в панели, sampling — рекомендованный разработчиками моделей | Панель: GLM-5.2, Qwen3.5-397B, Kimi-K2.6, MiniMax-M3. Классификатор сложности и writer — GLM-5.2, судья и роутер — Qwen3.5-397B. | 7 открытых бенчмарков (GPQA-Diamond, HumanEval+, MATH-500, MMLU-Pro-EN, MMLU-RU, BFCL-v4, IFBench), режим рассуждений: среднее 0.864 — на 0.5 п. ниже полного colloquium, но отвечает 1 модель вместо 4; лучшие IFBench (0.740) и BFCL-v4 (0.770) среди наших конфигураций. | 4 ноды по 8 GPU (по одной модели на ноду, node_rank 0–3) |
| [`verifiable_small`](verifiable_small.yaml) | Верифицируемые ответы на малых моделях (VerifiableAdaptiveFullColloquium) | Панель: Qwen3.5-4B, Qwen3-4B Instruct/Thinking, Mellum2-12B-A2.5B Instruct/Thinking, Gemma-4-E4B, VibeThinker-3B. Классификатор сложности и writer — Qwen3.5-4B, судья и роутер — gpt-oss-20b. | 8 открытых бенчмарков (GPQA-Diamond, HumanEval+, MATH-500, MMLU-Pro-EN, MMLU-RU, BFCL-v4, IFBench, τ²-bench): среднее 0.726 — лучшая политика на малых моделях, +6.4 п. к Qwen3.5-4B, IFBench 0.613 против 0.303. | одна нода, 8 GPU |
| [`single_qwen35_4b`](single_qwen35_4b.yaml) | Одиночная модель (TrivialPolicy, force_route: trivial) | — | 8 открытых бенчмарков (GPQA-Diamond, HumanEval+, MATH-500, MMLU-Pro-EN, MMLU-RU, BFCL-v4, IFBench, τ²-bench): среднее 0.662. | одна нода, 1–2 GPU |

Запуск на одной ноде:

```bash
python -m colloquium.serve --config colloquium/configs/local/h100/verifiable_small.yaml --port 8000
```

Конфиги `*_large` занимают 4 ноды — см. [запуск на нескольких нодах](../README.md#несколько-нод) и
[патчи vLLM](../vllm_patches/README.md).
