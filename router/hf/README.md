# Hugging Face Transformers backend

Download the checkpoint from Hugging Face Hub using the [weight instructions](../README.md). The service loads the downloaded backbone and Clef joint head locally with Transformers and PyTorch.

Run with Docker and NVIDIA Container Toolkit from the repository root.

```bash
docker compose -f router/hf/docker-compose.yml up -d --build
curl -fsS http://localhost:8001/health
curl -fsS http://localhost:8001/route -H 'Content-Type: application/json' \
    -d '{"text":"What is 15% of 2400?"}'
```

Set `ROUTER_CHECKPOINT_HOST` to an absolute path to mount another checkpoint and `ROUTER_PORT` to change the host port. The default container build uses CUDA 13.0 and requires NVIDIA driver 580 or newer.

Run directly from a Python environment with the router dependencies.

```bash
pip install -e '.[router]'
uvicorn router.hf.server:app --host 0.0.0.0 --port 8001
```

Set `ROUTER_CHECKPOINT` to load a different local directory or `ROUTER_DEVICE=cpu` to run a slow CPU check. The original CLI works with the same backend.

```bash
python -m router.cli --check
python -m router.cli --text "What is 15% of 2400?"
```

For batch inference, run `python -m router.cli --input tasks.jsonl --output routes.jsonl`. Each input line contains `id` and either `text` or `messages`. The `--check` option compares the model scores with [the reference examples](../examples/README.md) using a tolerance of 0.03.
