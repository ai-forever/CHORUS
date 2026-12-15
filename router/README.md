# CHORUS-Router

lite / hard 路由器。模型根据任务文本预测 `p_small_solves`，即小模型一次解决该任务的概率。
若 `p_small_solves ≥ threshold`，任务交给小模型（lite），否则交给大模型（hard）。默认阈值 0.5312。

lite 和 hard 路由可以对应任意模型，模型名称和阈值在 [`config/router.json`](config/README.md) 中设置。路由器本身不调用这些模型，只返回决策。

## 权重

**权重不包含在本仓库中，请从 Hugging Face 下载：[ai-forever/CHORUS-router](https://huggingface.co/ai-forever/CHORUS-router)**。该模型卡片介绍了训练过程、阈值以及完整的 LLMRouterBench 评测结果。

```bash
hf download ai-forever/CHORUS-router --local-dir checkpoints/chorus-router
```

设置权重目录可使用 `ROUTER_CHECKPOINT`.

## 部署

- **vLLM（推荐）** 对并发请求进行批处理，并支持配置 GPU 显存预算。Clef-Flash 联合决策头通过 `POST /v1/systemone` 提供服务，客户端应用 CHORUS 阈值并返回路由和模型名。[vLLM 部署](vllm/README.md)
- **Hugging Face Transformers** 加载通过 Hugging Face Hub API 下载的权重，并通过本地 FastAPI 服务提供 `POST /route`。[HF 部署](hf/README.md)

## HTTP API

以下为 HF 服务的 API。vLLM 的原生端点和路由客户端见 vLLM 部署说明。

`POST /route` 以三种方式之一接收任务：

- `{"text": "..."}`：任务文本；
- `{"messages": [...]}`：OpenAI 格式的对话。任务是第一个 assistant 回答之前的 user 消息；
  与训练时一样，不考虑 system 提示词和工具 schema；
- `{"items": [{"id": ..., "text" | "messages": ...}, ...]}`：一批任务；回答是顺序相同的列表。

回答：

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

| 字段 | 含义 |
|---|---|
| `route`、`model` | 决策，以及 `config/router.json` 中的模型名称 |
| `p_small_solves` | 小模型一次解决该任务的概率 |
| `threshold` | 阈值：`p_small_solves ≥ threshold` → lite |
| `n_tokens`、`n_tokens_used` | 任务长度（token）：原始长度和模型实际读取的长度 |
| `max_task_tokens`、`truncated`、`warning` | 长度上限、截断标志和警告（仅在截断时出现） |
| `latency_s` | 请求处理时间（对 `items` 为整批的时间） |

`GET /health` 返回状态（`ok` 或 `loading`）、设备、模型、阈值及其来源。

**长任务。** 模型最多读取任务的 12,288 个 token（约 4.3 万个俄文字符）。服务不会拒绝更长的任务，
而是像训练时一样把它缩短：保留开头 8,192 个和结尾 4,096 个 token，中间替换为 `[... N tokens omitted ...]`。
此时回答中有 `"truncated": true` 和 `warning`，服务器日志中会有带任务 id 的警告。

## 环境变量

| 变量 | 默认值 | 作用 |
|---|---|---|
| `ROUTER_CHECKPOINT` | `checkpoints/chorus-router` | 权重目录 |
| `ROUTER_CONFIG` | `router/config/router.json` | 模型名称和阈值 |
| `ROUTER_DEVICE` | 有 GPU 时为 `cuda`，否则为 `cpu` | 设备 |
| `ROUTER_DTYPE` | `bfloat16` | 权重的 dtype |
| `ROUTER_BATCH_SIZE` | `8` | 批量请求的 batch 大小 |
| `ROUTER_ATTN` | `sdpa` | transformers 中的注意力实现 |

## 开放基准测试表现

[LLMRouterBench](../BENCHMARKS.md#llmrouterbench) · [复现评测](../experiments/llmrouterbench/README.md) · [Hugging Face 模型卡片](https://huggingface.co/ai-forever/CHORUS-router)
