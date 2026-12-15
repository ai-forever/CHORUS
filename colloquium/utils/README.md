# Utilities

| Module | What it does |
|---|---|
| [`model_client.py`](model_client.py) | `ModelClient`: the single entry point for calling any model by key: address, reasoning profile (`cot`), sampling, structured output, retries |
| [`server_manager.py`](server_manager.py) | `ServerManager`: starts `vllm serve` for every model in `servers`, waits until they are ready, watches their health and restarts the ones that crash; knows the layout across nodes |
| [`remote_api_manager.py`](remote_api_manager.py) | `RemoteApiManager`: a replacement for `ServerManager` for an external OpenAI-compatible API (`model_backend: remote_api`) |
| [`server_gate.py`](server_gate.py) | `ServerGate`: "can this server be called right now"; requests wait for a restart instead of failing at once |
| [`session_affinity.py`](session_affinity.py) | requests of one session go to the same vLLM replica so that the prefix cache works |
| [`prompts_loader.py`](prompts_loader.py) | loads stage prompts and expert selector data: domain rankings, model profiles, few-shot examples |
| [`panel_selector_context.py`](panel_selector_context.py) | a short deterministic dialog summary for the expert selector |
| [`agentic.py`](agentic.py) | switches prompts to the agentic versions on tool turns and in multi-turn dialogs |
| [`schemas.py`](schemas.py) | JSON schemas of the complexity classifier, expert selector, panel and judge answers; route and language enums |
| [`tracer.py`](tracer.py) | stage traces in `<log_dir>/traces/*.jsonl` (with `debug: true`) |
| [`traces_compact.py`](traces_compact.py) | at startup, removes leftover chains of the previous run from the traces |
