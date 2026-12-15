# CHORUS-Router

Роутер lite / hard. По тексту задачи модель предсказывает `p_small_solves` — вероятность того, что малая модель
решит задачу с первой попытки. Если `p_small_solves ≥ threshold`, задача уходит в малую модель (lite), иначе — в
большую (hard). Порог по умолчанию 0.5312.

За маршрутами lite и hard могут стоять любые модели: их имена и порог задаются в
[`config/router.json`](config/README.md). Сам роутер модели не вызывает, а только возвращает решение.

## Веса

**Веса в репозиторий не входят — скачайте их с Hugging Face: [ai-forever/CHORUS-router](https://huggingface.co/ai-forever/CHORUS-router)**. Там же карточка модели: обучение, порог и полные замеры на LLMRouterBench.

```bash
hf download ai-forever/CHORUS-router --local-dir checkpoints/chorus-router
```

Путь к скачанным весам можно задать через `ROUTER_CHECKPOINT`.

## Развёртывание

- **vLLM (рекомендуется)** объединяет параллельные запросы в батчи и позволяет настроить бюджет памяти GPU. Совместная голова Clef-Flash доступна через `POST /v1/systemone`. Клиент применяет порог CHORUS и возвращает маршрут и имя модели. [Запуск vLLM](vllm/README.md)
- **Hugging Face Transformers** загружает веса, скачанные через API Hugging Face Hub, и обслуживает их локально через FastAPI на `POST /route`. [Запуск HF](hf/README.md)

## HTTP API

Ниже описан API сервиса HF. Нативный эндпоинт vLLM и клиент описаны в инструкции по запуску vLLM.

`POST /route` принимает задачу одним из трёх способов:

- `{"text": "..."}` — текст задачи;
- `{"messages": [...]}` — диалог в формате OpenAI. Задача — сообщения user до первого ответа ассистента;
  системный промпт и схемы инструментов не учитываются, как и на обучении;
- `{"items": [{"id": ..., "text" | "messages": ...}, ...]}` — пакет задач; ответ — список в том же порядке.

Ответ:

```json
{
  "p_small_solves": 0.91,
  "n_tokens": 32,
  "n_tokens_used": 32,
  "max_task_tokens": 12288,
  "truncated": false,
  "route": "lite",
  "model": "Qwen3.6-35B-A3B",
  "threshold": 0.531209409236908,
  "latency_s": 0.15
}
```

| Поле | Что это |
|---|---|
| `route`, `model` | решение и имя модели из `config/router.json` |
| `p_small_solves` | вероятность того, что малая модель решит задачу с первой попытки |
| `threshold` | порог: `p_small_solves ≥ threshold` → lite |
| `n_tokens`, `n_tokens_used` | длина задачи в токенах: исходная и прочитанная моделью |
| `max_task_tokens`, `truncated`, `warning` | предел длины, признак укорачивания и предупреждение (только при укорачивании) |
| `latency_s` | время обработки запроса (для `items` — всего пакета) |

`GET /health` возвращает статус (`ok` или `loading`), устройство, модели, порог и откуда он взят.

**Длинные задачи.** Модель читает до 12 288 токенов задачи (около 43 тыс. символов русского текста). Более
длинную задачу сервис не отклоняет, а укорачивает так же, как на обучении: оставляет первые 8 192 и последние
4 096 токенов, середину заменяет строкой `[... N tokens omitted ...]`. В ответе тогда `"truncated": true` и
`warning`, в логе сервера — предупреждение с id задачи.

## Переменные окружения

| Переменная | По умолчанию | Что задаёт |
|---|---|---|
| `ROUTER_CHECKPOINT` | `checkpoints/chorus-router` | каталог с весами |
| `ROUTER_CONFIG` | `router/config/router.json` | имена моделей и порог |
| `ROUTER_DEVICE` | `cuda`, если доступна, иначе `cpu` | устройство |
| `ROUTER_DTYPE` | `bfloat16` | тип весов |
| `ROUTER_BATCH_SIZE` | `8` | размер батча для пакетных запросов |
| `ROUTER_ATTN` | `sdpa` | реализация внимания в transformers |

## Качество на открытых бенчмарках

[LLMRouterBench](../BENCHMARKS.md#llmrouterbench) · [Воспроизвести замер](../experiments/llmrouterbench/README.md) · [Карточка модели на Hugging Face](https://huggingface.co/ai-forever/CHORUS-router)
