# Утилиты

| Модуль | Что делает |
|---|---|
| [`model_client.py`](model_client.py) | `ModelClient` — единая точка вызова любой модели по ключу: адрес, профиль рассуждений (`cot`), sampling, structured output, повторы |
| [`server_manager.py`](server_manager.py) | `ServerManager` — поднимает `vllm serve` для каждой модели из `servers`, ждёт готовности, следит за здоровьем и перезапускает упавшие; знает раскладку по нодам |
| [`remote_api_manager.py`](remote_api_manager.py) | `RemoteApiManager` — замена `ServerManager` для внешнего OpenAI-совместимого API (`model_backend: remote_api`) |
| [`server_gate.py`](server_gate.py) | `ServerGate` — «можно ли сейчас звонить в сервер»: запросы ждут перезапуска, а не падают сразу |
| [`session_affinity.py`](session_affinity.py) | запросы одного сеанса идут на одну реплику vLLM, чтобы работал кэш префикса |
| [`prompts_loader.py`](prompts_loader.py) | загрузка промптов стадий и данных селектора экспертов: рейтингов доменов, профилей моделей, few-shot примеров |
| [`panel_selector_context.py`](panel_selector_context.py) | короткая детерминированная сводка диалога для селектора экспертов |
| [`agentic.py`](agentic.py) | на ходах с инструментами и в многоходовых диалогах переключает промпты на агентные версии |
| [`schemas.py`](schemas.py) | JSON-схемы ответов классификатора сложности, селектора экспертов, панели и судьи; перечисления маршрутов и языков |
| [`tracer.py`](tracer.py) | трассы стадий в `<log_dir>/traces/*.jsonl` (при `debug: true`) |
| [`traces_compact.py`](traces_compact.py) | при старте убирает из трасс обрывки цепочек прошлого запуска |
