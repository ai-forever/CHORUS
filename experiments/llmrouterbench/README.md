# CHORUS-Router · LLMRouterBench

Скачайте и распакуйте опубликованные результаты LLMRouterBench ([bench-release.tar.gz](https://huggingface.co/datasets/NPULH/LLMRouterBench), 1,3 ГБ) и передайте скриптам распакованный каталог. Стоимость и баллы моделей скрипты читают из результатов бенчмарка. `queries.csv` содержит идентификаторы запросов, оценки роутера и отметку о пересечении с его обучающей и валидационной выборкой. [Результаты](../../BENCHMARKS.md#llmrouterbench)

## Восемь бенчмарков, все запросы

```bash
python -m pip install numpy
python experiments/llmrouterbench/evaluate.py /path/to/bench-release > summary.json
```

Скрипт исключает 1 056 запросов, пересекающихся с обучением роутера, и считает 11 390 оставшихся. Ожидаемый результат: `strong` (GPT-5) — 69,44 балла и $33,52 на 1 000 запросов, `default` (порог 0,5312) — 64,34 балла, $13,94 и 81% запросов в Qwen, то есть 92,7% качества GPT-5 при экономии 58%. `curve` — кривая по порогам. Порог 0,9061 — самый дешёвый в пределах 0,5 балла от GPT-5 — даёт 99,3% качества и экономию 7%.

## Шесть бенчмарков, тестовые разбиения статьи

Скрипту нужен клон [репозитория LLMRouterBench](https://github.com/ynulihao/LLMRouterBench): разбиения на 70/30 строит его загрузчик. Результаты других роутеров берутся из таблиц 12–13 статьи (`paper_table12_perf.csv`, `paper_table13_cost.csv`).

```bash
python -m pip install numpy pyyaml loguru
git clone https://github.com/ynulihao/LLMRouterBench /path/to/LLMRouterBench
python experiments/llmrouterbench/compare_routers.py /path/to/bench-release --lrb /path/to/LLMRouterBench
```

Ожидаемый результат: CHORUS-Router — 93,57% качества GPT-5 при экономии 61,30%, OpenRouter — 68,23% и 33,44%.

## Инференс роутера

Чтобы повторить инференс, установите зависимости роутера, скачайте веса и выполните команды из корня репозитория.

```bash
python experiments/llmrouterbench/prepare_queries.py /path/to/bench-release > questions.jsonl
python -m router.cli --input questions.jsonl --output predictions.jsonl
python experiments/llmrouterbench/evaluate.py /path/to/bench-release --predictions predictions.jsonl
```

Проверка маски исключений по локальным train и val (поле `instruction`):

`python experiments/llmrouterbench/prepare_queries.py /path/to/bench-release --training-files train/*.jsonl val/*.jsonl`
