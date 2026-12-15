# CHORUS-Colloquium

**The LLM orchestration package in CHORUS.** A policy determines which models respond to a request and how their responses form the final answer. Applications can access the package through an OpenAI-compatible API.

[Policy overview](../README.md#main-policies) · [Benchmark performance](../BENCHMARKS.md) · [Policy implementations](policies/POLICY.md)

## How a request flows

```text
POST /v1/chat/completions
  └─ serve.py ─ ColloquiumSwarm.generate(request)
       ├─ complexity classifier            trivial / simple / complex route     (stages/complexity_classifier.py)
       └─ route policy          (policies/)
            ├─ expert selector     whom to call to the panel            (stages/panel_selector.py, structured_panel_selector.py)
            ├─ panel            model answers in parallel            (stages/panel.py)
            ├─ judge            review of the answers                (stages/judge*.py)
            └─ writer           answer to the client                 (stages/writer.py)
```

The agentic swarm `ColloquiumHardSwarm` (`swarm_hard.py`) skips the complexity classifier, the expert selector and the writer: every turn goes
to `routes.complex`, and the judge returns the answer to the client.

All model calls go through `utils/model_client.py`: it knows each model's address, reasoning profile and sampling. Models are
either started locally (`model_backend: vllm`, `utils/server_manager.py`) or called through an external API
(`model_backend: remote_api`, `utils/remote_api_manager.py`).

## Modules

| Module | What it does |
|---|---|
| [`serve.py`](serve.py) | HTTP server: `POST /v1/chat/completions` (and `/chat/completions`), `GET /v1/models`, `GET /health` |
| [`swarm.py`](swarm.py) | `ColloquiumSwarm`: complexity classifier → route policy; the policy registry |
| [`swarm_hard.py`](swarm_hard.py) | `ColloquiumHardSwarm`: panel → judge for agents; the hard policy registry |
| [`compat.py`](compat.py) | base classes `SwarmBase` and `SwarmConfigBase` |
| [`policies/`](policies/POLICY.md) | policies: how the answer is assembled |
| [`stages/`](stages/README.md) | stages: complexity classifier, expert selector, panel, judge, writer |
| [`configs/`](configs/README.md) | config schema (pydantic) and ready-made configs |
| [`prompts/`](prompts/README.md) | stage prompts and expert selector data |
| [`utils/`](utils/README.md) | model calls, vLLM startup, sessions, tracing, JSON schemas |
| [`tests/`](tests/README.md) | tests without GPU or network |

## Launch

```bash
python -m colloquium.serve --config <config>.yaml [--host 0.0.0.0] [--port 8000] [--served-model-name NAME]
```

| Environment variable | Purpose |
|---|---|
| `OPENROUTER_API_KEY` | external API key for the `configs/remote/` configs |
| `NODE_RANK`, `COLLOQUIUM_NODE_HOSTS` | multi-node launch, see [configs/local](configs/local/README.md#multiple-nodes) |
| `COLLOQUIUM_LOG_DIR` | directory for vLLM logs and traces (a temporary directory by default) |
| `COLLOQUIUM_LOG_LEVEL` | logging level (`INFO` by default) |

`debug: true` in the config enables traces: each stage writes its input and output to `<log_dir>/traces/*.jsonl`.
This helps to see why Colloquium answered the way it did.
