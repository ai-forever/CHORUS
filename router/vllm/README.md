# vLLM backend

Use vLLM for concurrent GPU serving. It batches requests and lets you tune the GPU memory budget. The backend requires a vLLM build with [Clef-Flash joint-head support](https://docs.vllm.ai/en/v0.33.0/models/structured_decisions_models/).

Download the CHORUS-Router checkpoint using the weight instructions in the [router README](../README.md). Run from the repository root.

## Docker Compose

Install Docker Compose and NVIDIA Container Toolkit on the GPU host. Compose builds `chorus-router-vllm:latest` from the official vLLM 0.33.0 image and mounts the checkpoint read-only.

```bash
docker compose -f router/vllm/docker-compose.yml up -d --build
docker compose -f router/vllm/docker-compose.yml logs -f router
curl -fsS http://localhost:8001/health
```

Set `ROUTER_CHECKPOINT_HOST` to an absolute path for a custom checkpoint. Use `ROUTER_PORT` to change the host port, `GPU_MEMORY_UTILIZATION` to tune GPU memory, or `VLLM_IMAGE` to select another compatible base image. For a custom checkpoint, pass the same host directory to the client with `--checkpoint`. For a custom port, set the client's `--base-url` accordingly.

## Run directly

Install vLLM in a local environment and start the same launcher used in Docker.

```bash
bash router/vllm/serve_vllm.sh
# Example with a dedicated environment and a custom checkpoint
VLLM_BIN=/path/to/bin/vllm ROUTER_CHECKPOINT=/path/to/chorus-router GPUS=0 \
    bash router/vllm/serve_vllm.sh
```

The launcher defaults to port 8001, served name `chorus-router`, BF16 and a 16,384-token context. Set `PORT`, `SERVED_MODEL_NAME`, `MAX_MODEL_LEN` or `GPU_MEMORY_UTILIZATION` to change the defaults. Pass extra flags directly to the script for vLLM options such as tensor parallelism.

```bash
python -m router.vllm.infer_vllm --text "What is 15% of 2400?"
python -m router.vllm.infer_vllm --base-url http://127.0.0.1:8001 \
    --messages-json '[{"role":"user","content":"Summarize last quarter sales"}]'
```

The client sends the checkpoint's training question from `decision_model.json` as `questions`, with the task as `state`, to `POST /v1/systemone`. It reads `answers["0"].probabilities["true"]` and uses `router/config/router.json` to return `p_small_solves`, `threshold`, `route` and `model`. Set `--checkpoint` or `ROUTER_CHECKPOINT` to read metadata for a custom checkpoint. Set `VLLM_API_KEY` for an authenticated server.

A Clef response has `usage.output_tokens = 0`. The client rejects responses that lack this marker or a valid probability. vLLM handles the context limit for long inputs. Clients that need the HF backend's training-time head-and-tail truncation or its `POST /route` contract can use the [HF backend](../hf/README.md).
