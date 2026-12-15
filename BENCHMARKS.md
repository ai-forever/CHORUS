# Качество на бенчмарках

[К README](README.md)

## Сводные результаты

Чтобы оценить прирост качества от Colloquium, мы сравнили каждую конфигурацию с моделями из её состава, запущенными по отдельности.

| Политика | Панель и назначение | Метрика | Colloquium | Лучшая одиночная модель из панели |
|---|---|---|---|---|
| Full colloquium | Все 4 модели. Лучшее качество на одношаговых бенчмарках. | Среднее по 7 бенчмаркам¹ | 0.869 | 0.845 Qwen3.5-397B |
| Structured | Эксперты домена. Подбор моделей под запрос экономит вычисления. | 1 эксперт, среднее по 8² | 0.680 | Нет замера всего пула |
| Verifiable | Эксперты домена. Лучшее одношаговое качество на малых моделях (до 4 млрд активных параметров). | Среднее по 8 бенчмаркам² | 0.726 | 0.662 Qwen3.5-4B |
| Hard | Все модели с максимальным рассуждением. Лучший результат на агентных задачах. | Доля решённых задач CoworkBench³ | 79.2% | 77.7% обе модели |

Другие форматы: [PNG](docs/assets/table_policy_results.png) · [CSV](docs/data/table_policy_results.csv)

¹ GPQA-Diamond, HumanEval+, MATH-500, MMLU-Pro-EN, MMLU-RU, BFCL-v4, IFBench.<br>
² Те же плюс τ²-bench.<br>

³ CoworkBench — [Universal Agent 0.3.0](https://gitverse.ru/gigacode-ai/universal-agent). [Список задач](docs/data/agent_tasks.json).

## Full colloquium

<img src="docs/assets/chart_full_colloquium.png" alt="Полный colloquium против одиночных моделей" width="720">

Среднее по 7 открытым бенчмаркам (GPQA-Diamond, HumanEval+, MATH-500, MMLU-Pro-EN, MMLU-RU, BFCL-v4, IFBench),
режим рассуждений. Писатель — GLM-5.2, судья — Qwen3.5-397B. Прирост к лучшей одиночной модели: +2.4 п. в среднем,
+6.6 п. на GPQA-Diamond, +8.7 п. на IFBench.

| Бенчмарк | Colloquium (GLM-5.2, Qwen3.5-397B, Kimi-K2.6, Hy3) | Qwen3.5-397B | GLM-5.2 |
|---|---|---|---|
| GPQA-Diamond | **0.914** | 0.848 | 0.803 |
| HumanEval+ | **0.951** | 0.945 | **0.951** |
| MATH-500 | **0.966** | 0.952 | 0.752 |
| MMLU-Pro-EN | **0.882** | 0.876 | 0.872 |
| MMLU-RU | 0.907 | **0.919** | 0.917 |
| BFCL-v4 | 0.745 | 0.746 | **0.762** |
| IFBench | **0.717** | 0.630 | 0.703 |
| **среднее по 7** | **0.869** | 0.845 | 0.823 |

Другие форматы: [PNG](docs/assets/table_full-colloquium.png) · [CSV](docs/data/table_full-colloquium.csv)

## Structured

<img src="docs/assets/chart_structured.png" alt="Эксперты домена на малых моделях" width="720">

В двух вариантах Structured селектор экспертов выбирает одного или двух экспертов для домена из одного пула: `Qwen3.5-4B`, `Qwen3-4B-Instruct-2507`, `Qwen3-4B-Thinking-2507`, `Mellum2-12B-A2.5B-Instruct`, `Mellum2-12B-A2.5B-Thinking`, `gemma-4-E4B-it`, `VibeThinker-3B`. Для сравнения, в панели Full colloquium четыре модели: `Qwen3.5-4B`, `Qwen3-4B-Instruct-2507`, `gemma-3-4b-it`, `Mellum2-12B-A2.5B-Instruct`.

Один эксперт набрал 0.680 в среднем по восьми бенчмаркам, два эксперта — 0.662. Одиночная Qwen3.5-4B набрала 0.662.

## Verifiable

<img src="docs/assets/chart_verifiable.png" alt="Verifiable на малых и больших моделях" width="100%">

* **Малые модели** (до 4B активных): 0.726 в среднем по 8 открытым бенчмаркам (GPQA-Diamond, HumanEval+, MATH-500, MMLU-Pro-EN, MMLU-RU, BFCL-v4, IFBench, τ²-bench) — +6.4 п. к лучшей малой модели
  (Qwen3.5-4B, 0.662). IFBench вырос вдвое: 0.613 против 0.303.
* **Большие модели**: 0.864 в среднем по 7 открытым бенчмаркам (GPQA-Diamond, HumanEval+, MATH-500, MMLU-Pro-EN, MMLU-RU, BFCL-v4, IFBench) при одной модели в панели — на 0.5 п. ниже
  полного colloquium из четырёх. Лучшие IFBench (0.740) и BFCL-v4 (0.770) среди всех наших конфигураций.

Малые модели, все 8 открытых бенчмарков (жирным — лучшее в строке):

| Бенчмарк | Verifiable, малые модели | Базовый colloquium, 4 модели | Qwen3.5-4B | gpt-oss-20b |
|---|---|---|---|---|
| GPQA-Diamond | 0.702 | **0.742** | 0.677 | 0.631 |
| HumanEval+ | 0.902 | **0.933** | 0.793 | **0.933** |
| MATH-500 | **0.928** | 0.914 | 0.892 | 0.814 |
| MMLU-Pro-EN | 0.761 | 0.761 | **0.781** | 0.778 |
| MMLU-RU | **0.796** | 0.735 | 0.742 | 0.789 |
| BFCL-v4 | **0.596** | 0.515 | 0.565 | 0.509 |
| IFBench | **0.613** | 0.327 | 0.303 | 0.523 |
| τ²-bench | 0.509 | 0.525 | **0.540** | 0.279 |
| **среднее по 8** | **0.726** | 0.682 | 0.662 | 0.657 |

Verifiable · пул экспертов малых моделей: Qwen/Qwen3.5-4B, Qwen/Qwen3-4B-Instruct-2507, Qwen/Qwen3-4B-Thinking-2507, JetBrains/Mellum2-12B-A2.5B-Instruct, JetBrains/Mellum2-12B-A2.5B-Thinking, google/gemma-4-E4B-it, WeiboAI/VibeThinker-3B. Классификатор сложности и писатель — Qwen3.5-4B. Судья и селектор экспертов — gpt-oss-20b.

Другие форматы: [PNG](docs/assets/table_verifiable-small.png) · [CSV](docs/data/table_verifiable-small.csv)

Большие модели, 7 открытых бенчмарков в режиме рассуждений. Пул экспертов verifiable — GLM-5.2, Qwen3.5-397B, Kimi-K2.6, MiniMax-M3; панель полного colloquium — GLM-5.2, Qwen3.5-397B, Kimi-K2.6, Hy3.

| Бенчмарк | Verifiable, 1 в панели | Verifiable, 3 в панели | Full colloquium, 4 в панели | Qwen3.5-397B | GLM-5.2 |
|---|---|---|---|---|---|
| GPQA-Diamond | 0.854 | 0.889 | **0.914** | 0.848 | 0.803 |
| HumanEval+ | 0.945 | **0.957** | 0.951 | 0.945 | 0.951 |
| MATH-500 | 0.960 | 0.934 | **0.966** | 0.952 | 0.752 |
| MMLU-Pro-EN | 0.866 | 0.867 | **0.882** | 0.876 | 0.872 |
| MMLU-RU | 0.911 | 0.905 | 0.907 | **0.919** | 0.917 |
| BFCL-v4 | **0.770** | 0.757 | 0.745 | 0.746 | 0.762 |
| IFBench | **0.740** | 0.690 | 0.717 | 0.630 | 0.703 |
| **среднее по 7** | 0.864 | 0.857 | **0.869** | 0.845 | 0.823 |

Verifiable · пул экспертов больших моделей: QuantTrio/GLM-5.2-Int4-Int8Mix, Qwen/Qwen3.5-397B-A17B-FP8, moonshotai/Kimi-K2.6, MiniMaxAI/MiniMax-M3-MXFP8. Классификатор сложности и писатель — GLM-5.2. Судья и селектор экспертов — Qwen3.5-397B.

Другие форматы: [PNG](docs/assets/table_verifiable-large.png) · [CSV](docs/data/table_verifiable-large.csv)

## Hard

Из 496 задач CoworkBench в замер вошли 467. Для остальных 29 отсутствовало эталонное решение. [Идентификаторы задач CoworkBench и SWE-bench Verified](docs/data/agent_tasks.json).

Замер на CoworkBench³ — офисных агентных задачах с эталонными решениями (документы, таблицы, файлы).
Метрика — доля решённых задач; незавершённая задача считается нерешённой.


<img src="docs/assets/chart_hard_cowork.png" alt="CoworkBench: colloquium из Qwen3.8-Flash-Next и DeepSeek-V4.1-Flash" width="100%">

Colloquium из Qwen3.8-Flash-Next и DeepSeek-V4.1-Flash решает 79.2% задач против 77.7% у каждой модели по отдельности и
лежит на Парето-фронте и по вычислениям, и по времени на задачу.

На одну задачу CoworkBench Colloquium тратит около 21 PFLOPs, Qwen3.8-Flash-Next — 8,1 PFLOPs, а DeepSeek-V4.1-Flash — 20 PFLOPs.

<img src="docs/assets/chart_hard_kimi_dsv4pro.png" alt="CoworkBench: colloquium из Kimi-K2.6 и DeepSeek-V4-Pro" width="720">

Colloquium решает задачи, которые не решила ни одна из моделей: на паре Kimi-K2.6 и DeepSeek-V4-Pro он решил 22 из
163 задач, которые не решила ни одна из двух. Для сравнения: если бы для каждой задачи заранее было известно, какая из двух моделей её решит,
получилось бы 65.1%.

В среднем на задачу CoworkBench пара Qwen3.8-Flash-Next / DeepSeek-V4.1-Flash сделала 42 хода против 74 и 61 у одиночных моделей. У пары Kimi-K2.6 / DeepSeek-V4-Pro — 55 против 77 и 71.

## SkillsBench

**Qwen3.8-Flash-Next и DeepSeek-V4.1-Flash решили 47 из 87 задач (54,02%)** на SkillsBench в режиме Without Skills. Обе модели класса Big работали в Universal Agent 0.3.0 с политикой `HardComboEconomyOptimized`. Судьёй выступала DeepSeek-V4.1-Flash.

| Конфигурация | Решено задач | Средний балл с частичным зачётом | Среднее время агента на задачу |
|---|---:|---:|---:|
| Пара CHORUS | 47/87 (54,02%) | 52,44% | 28,19 мин |
| Одиночная DeepSeek-V4.1-Flash | 44/87 (50,57%) | 48,54% | 18,59 мин |

Обе метрики качества рассчитаны по всем 87 задачам. Время агента усреднено по одним и тем же 50 задачам для обеих конфигураций. На графиках локальные прогоны сопоставлены со снимком публичного лидерборда в режиме Without Skills. На момент сравнения его лучший результат составлял 51,5% у GPT-5.5 с OpenHands. [Лидерборд SkillsBench](https://www.skillsbench.ai/leaderboard)

<img src="docs/assets/skillsbench_quality_speed_pareto.png" alt="Локальные прогоны SkillsBench и семь лучших публичных результатов по качеству и времени агента" width="100%">

<img src="docs/assets/skillsbench_open_weights_pareto.png" alt="Качество и время на SkillsBench у моделей с открытыми весами" width="100%">

## LLMRouterBench

**LLMRouterBench — открытый бенчмарк для оценки LLM-роутеров.** Наш роутер CHORUS-Router выбирает между Qwen3-235B-A22B-2507 и GPT-5. В статье LLMRouterBench та же пара используется для HybridLLM, FrugalGPT и RouteLLM. [arXiv](https://arxiv.org/abs/2601.07206) · [GitHub](https://github.com/ynulihao/LLMRouterBench)

Веса и полное описание модели с замерами — в [карточке CHORUS-Router на Hugging Face](https://huggingface.co/ai-forever/CHORUS-router).

Роутер обучался оценивать успех Qwen3.6-35B-A3B. Здесь его применили к паре Qwen3-235B-A22B-2507 / GPT-5 без дообучения. [CSV](experiments/llmrouterbench/queries.csv) · [Python](experiments/llmrouterbench/evaluate.py)

Порог CHORUS — 0,5312 (штатный, выбран на валидации при обучении роутера). Каждый бенчмарк имеет одинаковый вес в среднем балле. Экономия рассчитана по суммарной стоимости вызовов моделей относительно GPT-5 на тех же запросах.

### Восемь бенчмарков, все запросы

Из 12 446 запросов LLMRouterBench исключены 1 056, совпавшие с обучающей или валидационной выборкой роутера: GPQA-Diamond, SWE-bench Verified и часть MMLU-Pro. Совпадением считался и почти одинаковый текст, например тот же вопрос с другими пробелами, регистром или порядком вариантов ответа. На оставшихся 11 390 запросах восьми бенчмарков роутер отправил в Qwen 81% запросов и сохранил **92,7%** качества GPT-5 (64,34 балла против 69,44). Стоимость вызовов на 1 000 запросов снизилась с $33,52 до $13,94, то есть на **58%**.

При пороге 0,91 роутер сохраняет 99,3% качества GPT-5 и экономит 7%. Этот порог подобран уже на запросах LLMRouterBench, поэтому результат — оценка сверху.

### Шесть бенчмарков, тестовые разбиения статьи

Для сравнения с другими роутерами взяты тестовые разбиения статьи: авторы обучали роутеры на 70% запросов каждого бенчмарка, проверяли на оставшихся 30% и усредняли результат по пяти сидам (42, 999, 2024, 2025, 3407). CHORUS-Router запускался на тех же 30% без дообучения. Из десяти бенчмарков статьи оставлены шесть: GPQA-Diamond, SWE-bench Verified и MMLU-Pro пересекаются с обучением роутера, а для τ²-bench в статье нет результата OpenRouter. Результаты других роутеров рассчитаны по таблицам 12–13 статьи. [Методика LLMRouterBench](https://arxiv.org/html/2601.07206v1#A2.SS2)

| Роутер | Выбирает из моделей | Обучение на данных LLMRouterBench | Качество, % от GPT-5 | Экономия |
|---|---|---|---|---|
| **CHORUS-Router, порог 0,53** | 2 | нет | **93,6%** | **61,3%** |
| FrugalGPT | 2 | на 70% запросов | 97,6% | 47,8% |
| HybridLLM | 2 | на 70% запросов | 90,5% | 90,9% |
| RouteLLM (MF) | 2 | на 70% запросов | 104,3% | 16,7% |
| GraphRouter (BL) | 13 | на 70% запросов | 97,3% | 59,6% |
| Avengers-Pro, α = 0,40 | 13 | на 70% запросов | 95,4% | 59,3% |
| OpenRouter Auto Router | не раскрыто | не раскрыто | 68,2% | 33,4% |

Ни один роутер не превосходит CHORUS-Router одновременно и по качеству, и по экономии. Ближе всех GraphRouter и Avengers-Pro: качество у них выше на 2–4 процентных пункта, а экономия на 2 пункта ниже, но они выбирают из 13 моделей, а не из двух.

### Воспроизведение

Оба замера воспроизводятся скриптами из [`experiments/llmrouterbench`](experiments/llmrouterbench/README.md): восемь бенчмарков — `evaluate.py`, таблица на шести — `compare_routers.py`.
