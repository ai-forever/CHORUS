# CHORUS-Router

A lite / hard router. From the task text the model predicts `p_small_solves`, the probability that the small model
solves the task on the first try. If `p_small_solves ≥ threshold`, the task goes to the small model (lite), otherwise to
the large one (hard). The default threshold of 0.5312.

The lite and hard routes can point to any models: their names and the threshold are set in
[`config/router.json`](config/README.md). The router does not call the models itself, it only returns the decision.

## Weights

**The weights are not included in this repository; download them from Hugging Face: [ai-forever/CHORUS-router](https://huggingface.co/ai-forever/CHORUS-router)**. The model card there covers training, the threshold and the full LLMRouterBench evaluation.

```bash
hf download ai-forever/CHORUS-router --local-dir checkpoints/chorus-router
```

Override the checkpoint directory with `ROUTER_CHECKPOINT`.

## Serving

- **vLLM (recommended)** batches concurrent requests and lets you tune the GPU memory budget. It serves the Clef-Flash joint head at `POST /v1/systemone`. The client applies the CHORUS threshold and returns the route and model name. [vLLM setup](vllm/README.md)
- **Hugging Face Transformers** loads weights downloaded through the Hugging Face Hub API and serves them locally through FastAPI at `POST /route`. [HF setup](hf/README.md)

## HTTP API

**API below:** `POST /route` is the HF service contract. The vLLM setup describes its native endpoint and routing client.

`POST /route` accepts a task in one of three ways:

- `{"text": "..."}`: the task text;
- `{"messages": [...]}`: a dialog in the OpenAI format. The task is the user messages before the first assistant answer;
  the system prompt and tool schemas are not taken into account, as in training;
- `{"items": [{"id": ..., "text" | "messages": ...}, ...]}`: a batch of tasks; the answer is a list in the same order.

Answer:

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

| Field | Meaning |
|---|---|
| `route`, `model` | the decision and the model name from `config/router.json` |
| `p_small_solves` | the probability that the small model solves the task on the first try |
| `threshold` | the threshold: `p_small_solves ≥ threshold` → lite |
| `n_tokens`, `n_tokens_used` | task length in tokens: original and read by the model |
| `max_task_tokens`, `truncated`, `warning` | the length limit, the truncation flag and a warning (only when truncated) |
| `latency_s` | request processing time (for `items`, the whole batch) |

`GET /health` returns the status (`ok` or `loading`), the device, the models, the threshold and where it came from.

**Long tasks.** The model reads up to 12,288 tokens of a task (about 43K characters of Russian text). The service does
not reject a longer task; it shortens it the same way as in training: it keeps the first 8,192 and the last 4,096
tokens and replaces the middle with `[... N tokens omitted ...]`. The answer then has `"truncated": true` and a
`warning`, and the server log has a warning with the task id.

## Environment variables

| Variable | Default | What it sets |
|---|---|---|
| `ROUTER_CHECKPOINT` | `checkpoints/chorus-router` | weights directory |
| `ROUTER_CONFIG` | `router/config/router.json` | model names and threshold |
| `ROUTER_DEVICE` | `cuda` if available, otherwise `cpu` | device |
| `ROUTER_DTYPE` | `bfloat16` | weights dtype |
| `ROUTER_BATCH_SIZE` | `8` | batch size for batch requests |
| `ROUTER_ATTN` | `sdpa` | attention implementation in transformers |

## Open benchmark performance

[LLMRouterBench](../BENCHMARKS.md#llmrouterbench) · [Reproduce the evaluation](../experiments/llmrouterbench/README.md) · [Model card on Hugging Face](https://huggingface.co/ai-forever/CHORUS-router)
