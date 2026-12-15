# 在 GPU 上本地启动（vLLM）

使用 `model_backend: vllm` 时，`utils/server_manager.py` 为 `servers` 中的每个模型启动 `vllm serve`，等待进程就绪，监控其状态，并在进程异常退出后重启。

| 目录 | 内容 |
|---|---|
| [`h100/`](h100/README.md) | H100 80 GB 的布局 |
| [`h200/`](h200/README.md) | H200 141 GB 的布局；智能体配置也在这里 |
| [`vllm_patches/`](vllm_patches/README.md) | 针对 GLM-5.2 Int4 和 MiniMax-M3 的 vLLM 补丁 |

两种布局的区别在于每个模型的 GPU 数量（`tensor_parallel_size`、`data_parallel_size`、
`cuda_visible_devices`）、显存占比（`gpu_memory_utilization`）和并发请求数（`max-num-seqs`）。
模型组合和策略相同。

## 准备

```bash
pip install -e ".[local]"            # vLLM
huggingface-cli download <model_path> # servers 中所有模型的权重（或把 HF_HOME 指向共享磁盘）
```

如果模型还不在 Hugging Face 缓存中，首次启动时会按 `model_path` 下载。大模型最好提前下载：服务器启动时间
受 `startup_timeout_sec` 限制。

## 单节点

```bash
python -m colloquium.serve --config colloquium/configs/local/h200/verifiable_small.yaml --port 8000
```

服务器在本机启动所有模型，等待它们就绪，然后开始在 `:8000` 上接收请求。vLLM 日志写入
`$COLLOQUIUM_LOG_DIR/vllm/`（默认为临时目录；启动时路径会打印到日志中）。

## 多节点

基于大模型的配置（`*_large`、`hard_economy_service_nocot` 等）把模型分布到多个节点上：
`servers` 中的每一项都有 `node_rank`。在**每个节点上运行同一条命令**，只修改 `NODE_RANK`：

```bash
export COLLOQUIUM_NODE_HOSTS=node0,node1,node2,node3   # 按 rank 顺序排列的节点地址，所有节点上相同
export COLLOQUIUM_LOG_DIR=/shared/colloquium-logs          # 所有节点都能访问的共享目录
export NODE_RANK=0                                 # 第一个节点为 0，第二个为 1，依此类推
python -m colloquium.serve --config colloquium/configs/local/h200/full_colloquium_large.yaml --port 8000
```

* 每个节点只启动自己的服务器（`node_rank` = 该节点的 `NODE_RANK`），并监听 `0.0.0.0`。
* 节点 0 接收请求；其他节点只承载自己的 vLLM 服务器。客户端使用 `http://node0:8000/v1`。
* 节点 0 按 `COLLOQUIUM_NODE_HOSTS` 中的地址调用其他节点的模型；此时配置中的 `host` 字段不起作用。
* `COLLOQUIUM_LOG_DIR` 必须是共享的：节点通过它了解彼此服务器的状态（`<log_dir>/state`）。
* `COLLOQUIUM_NODE_HOSTS` 中的地址数量不能少于配置中的 rank 数量。变量为空表示单节点启动。

## vLLM 补丁

大型配置中有两个模型需要尚未进入正式版本的 vLLM 修复：

| 模型 | 配置 | 补丁 |
|---|---|---|
| GLM-5.2 Int4（`QuantTrio/GLM-5.2-Int4-Int8Mix`） | `full_colloquium_large`、`structured_large`、`verifiable_large` | `vllm_patches/glm52_int4_mla.py` |
| H100 / H200 上的 MiniMax-M3 | `structured_large`、`verifiable_large`、`verifiable_large_agentic` | `vllm_patches/minimax_m3_topk.py` |

启动前在每个节点的 vLLM 环境中应用它们；见 [`vllm_patches/README.md`](vllm_patches/README.md)。
