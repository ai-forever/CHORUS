# CHORUS-Colloquium

**Пакет оркестрации LLM в составе CHORUS.** Политика определяет, какие модели отвечают на запрос и как из их ответов формируется итоговый. К приложению пакет можно подключить через OpenAI-совместимый API.

[Обзор политик](../README.md#основные-политики) · [Качество на бенчмарках](../BENCHMARKS.md) · [Реализация политик](policies/POLICY.md)

## Как проходит запрос

```text
POST /v1/chat/completions
  └─ serve.py ─ ColloquiumSwarm.generate(request)
       ├─ классификатор сложности            маршрут trivial / simple / complex   (stages/complexity_classifier.py)
       └─ policy маршрута       (policies/)
            ├─ селектор экспертов     кого звать в панель                  (stages/panel_selector.py, structured_panel_selector.py)
            ├─ panel            ответы моделей параллельно           (stages/panel.py)
            ├─ judge            разбор ответов                       (stages/judge*.py)
            └─ writer           ответ клиенту                        (stages/writer.py)
```

Агентный сварм `ColloquiumHardSwarm` (`swarm_hard.py`) пропускает классификатор сложности, селектор экспертов и писателя: каждый ход
идёт в `routes.complex`, ответ клиенту отдаёт судья.

Все вызовы моделей идут через `utils/model_client.py`: он знает адрес каждой модели, её профиль рассуждений и sampling.
Модели либо поднимаются локально (`model_backend: vllm`, `utils/server_manager.py`), либо вызываются через внешний
API (`model_backend: remote_api`, `utils/remote_api_manager.py`).

## Модули

| Модуль | Что делает |
|---|---|
| [`serve.py`](serve.py) | HTTP-сервер: `POST /v1/chat/completions` (и `/chat/completions`), `GET /v1/models`, `GET /health` |
| [`swarm.py`](swarm.py) | `ColloquiumSwarm`: классификатор сложности → политика маршрута; реестр политик |
| [`swarm_hard.py`](swarm_hard.py) | `ColloquiumHardSwarm`: панель → судья для агентов; реестр hard-политик |
| [`compat.py`](compat.py) | базовые классы `SwarmBase` и `SwarmConfigBase` |
| [`policies/`](policies/POLICY.md) | политики: как собирается ответ |
| [`stages/`](stages/README.md) | стадии: классификатор сложности, селектор экспертов, панель, судья, писатель |
| [`configs/`](configs/README.md) | схема конфига (pydantic) и готовые конфиги |
| [`prompts/`](prompts/README.md) | промпты стадий и данные селектора экспертов |
| [`utils/`](utils/README.md) | вызов моделей, запуск vLLM, сеансы, трассировка, JSON-схемы |
| [`tests/`](tests/README.md) | тесты без GPU и сети |

## Запуск

```bash
python -m colloquium.serve --config <конфиг>.yaml [--host 0.0.0.0] [--port 8000] [--served-model-name NAME]
```

| Переменная окружения | Зачем |
|---|---|
| `OPENROUTER_API_KEY` | ключ внешнего API для конфигов `configs/remote/` |
| `NODE_RANK`, `COLLOQUIUM_NODE_HOSTS` | запуск на нескольких нодах, см. [configs/local](configs/local/README.md#несколько-нод) |
| `COLLOQUIUM_LOG_DIR` | каталог логов vLLM и трасс (по умолчанию — временный каталог) |
| `COLLOQUIUM_LOG_LEVEL` | уровень логирования (`INFO` по умолчанию) |

В конфиге `debug: true` включает трассы: каждая стадия пишет вход и выход в `<log_dir>/traces/*.jsonl`. Удобно
разбирать, почему colloquium ответил так, а не иначе.
