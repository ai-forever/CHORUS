# Local launch on GPUs (vLLM)

With `model_backend: vllm`, `utils/server_manager.py` starts `vllm serve` for each model in `servers`, waits for readiness, monitors the processes and restarts them after failures.

| Directory | What |
|---|---|
| [`h100/`](h100/README.md) | layout for H100 80 GB |
| [`h200/`](h200/README.md) | layout for H200 141 GB; the agentic configs are here too |
| [`vllm_patches/`](vllm_patches/README.md) | vLLM patches for GLM-5.2 Int4 and MiniMax-M3 |

The layouts differ in the number of GPUs per model (`tensor_parallel_size`, `data_parallel_size`,
`cuda_visible_devices`), the memory share (`gpu_memory_utilization`) and the number of concurrent requests
(`max-num-seqs`). The model sets and policies are the same.

## Preparation

```bash
pip install -e ".[local]"            # vLLM
huggingface-cli download <model_path> # weights of all models in servers (or point HF_HOME to a shared disk)
```

Models are downloaded by `model_path` on the first start if they are not in the Hugging Face cache yet. For large
models it is better to download them in advance: server startup is limited by `startup_timeout_sec`.

## Single node

```bash
python -m colloquium.serve --config colloquium/configs/local/h200/verifiable_small.yaml --port 8000
```

The server starts all models on this machine, waits until they are ready and starts accepting requests on `:8000`.
vLLM logs go to `$COLLOQUIUM_LOG_DIR/vllm/` (a temporary directory by default; the path is printed to the log at startup).

## Multiple nodes

Configs on large models (`*_large`, `hard_economy_service_nocot`, …) spread the models across
nodes: every `servers` entry has a `node_rank`. Run **the same command on every node**, changing only `NODE_RANK`:

```bash
export COLLOQUIUM_NODE_HOSTS=node0,node1,node2,node3   # node addresses in rank order, the same on all nodes
export COLLOQUIUM_LOG_DIR=/shared/colloquium-logs          # a shared directory visible from all nodes
export NODE_RANK=0                                 # 0 on the first node, 1 on the second, etc.
python -m colloquium.serve --config colloquium/configs/local/h200/full_colloquium_large.yaml --port 8000
```

* Each node starts only its own servers (`node_rank` = its `NODE_RANK`) and listens on `0.0.0.0`.
* Node 0 accepts requests; the other nodes only host their vLLM servers. Clients use `http://node0:8000/v1`.
* Node 0 calls the models of other nodes at the addresses from `COLLOQUIUM_NODE_HOSTS`; the `host` field in the config is
  not used in this case.
* `COLLOQUIUM_LOG_DIR` must be shared: through it the nodes see the state of each other's servers (`<log_dir>/state`).
* `COLLOQUIUM_NODE_HOSTS` must have at least as many addresses as there are ranks in the config. An empty variable means a
  single-node launch.

## vLLM patches

Two models of the large configs need vLLM fixes that are not in a release yet:

| Model | Configs | Patch |
|---|---|---|
| GLM-5.2 Int4 (`QuantTrio/GLM-5.2-Int4-Int8Mix`) | `full_colloquium_large`, `structured_large`, `verifiable_large` | `vllm_patches/glm52_int4_mla.py` |
| MiniMax-M3 on H100 / H200 | `structured_large`, `verifiable_large`, `verifiable_large_agentic` | `vllm_patches/minimax_m3_topk.py` |

Apply them to the vLLM environment on every node before the launch; see [`vllm_patches/README.md`](vllm_patches/README.md).
