# CHORUS-Colloquium

**CHORUS 中的 LLM 编排包。** 策略决定由哪些模型处理请求，以及如何根据它们的回答生成最终答复。应用可通过兼容 OpenAI 的 API 调用该包。

[策略概览](../README.md#主要策略) · [基准测试表现](../BENCHMARKS.md) · [策略实现](policies/POLICY.md)

## 请求的处理流程

```text
POST /v1/chat/completions
  └─ serve.py ─ ColloquiumSwarm.generate(request)
       ├─ 复杂度分类器            路由 trivial / simple / complex        (stages/complexity_classifier.py)
       └─ 路由对应的策略        (policies/)
            ├─ 专家选择器       决定面板中调用哪些模型                 (stages/panel_selector.py, structured_panel_selector.py)
            ├─ 面板             各模型并行作答                         (stages/panel.py)
            ├─ judge            评审各个回答                           (stages/judge*.py)
            └─ writer           给客户端的回答                         (stages/writer.py)
```

智能体 swarm `ColloquiumHardSwarm`（`swarm_hard.py`）跳过 复杂度分类器、专家选择器和 writer：每个回合都进入
`routes.complex`，由 judge 把回答返回给客户端。

所有模型调用都经过 `utils/model_client.py`：它知道每个模型的地址、推理档位和采样参数。模型要么在本地启动
（`model_backend: vllm`，`utils/server_manager.py`），要么通过外部 API 调用
（`model_backend: remote_api`，`utils/remote_api_manager.py`）。

## 模块

| 模块 | 作用 |
|---|---|
| [`serve.py`](serve.py) | HTTP 服务器：`POST /v1/chat/completions`（以及 `/chat/completions`）、`GET /v1/models`、`GET /health` |
| [`swarm.py`](swarm.py) | `ColloquiumSwarm`：复杂度分类器 → 路由对应的策略；策略注册表 |
| [`swarm_hard.py`](swarm_hard.py) | `ColloquiumHardSwarm`：面向智能体的面板 → judge；hard 策略注册表 |
| [`compat.py`](compat.py) | 基类 `SwarmBase` 和 `SwarmConfigBase` |
| [`policies/`](policies/POLICY.md) | 策略：回答如何组装 |
| [`stages/`](stages/README.md) | 阶段：复杂度分类器、专家选择器、面板、judge、writer |
| [`configs/`](configs/README.md) | 配置 schema（pydantic）和现成的配置 |
| [`prompts/`](prompts/README.md) | 各阶段提示词和专家选择器数据 |
| [`utils/`](utils/README.md) | 模型调用、vLLM 启动、会话、追踪、JSON schema |
| [`tests/`](tests/README.md) | 不需要 GPU 和网络的测试 |

## 启动

```bash
python -m colloquium.serve --config <config>.yaml [--host 0.0.0.0] [--port 8000] [--served-model-name NAME]
```

| 环境变量 | 用途 |
|---|---|
| `OPENROUTER_API_KEY` | `configs/remote/` 中配置所用的外部 API 密钥 |
| `NODE_RANK`、`COLLOQUIUM_NODE_HOSTS` | 多节点启动，见 [configs/local](configs/local/README.md#多节点) |
| `COLLOQUIUM_LOG_DIR` | vLLM 日志和 trace 的目录（默认为临时目录） |
| `COLLOQUIUM_LOG_LEVEL` | 日志级别（默认 `INFO`） |

配置中的 `debug: true` 会开启 trace：每个阶段把自己的输入和输出写入 `<log_dir>/traces/*.jsonl`。
这有助于弄清 colloquium 为什么给出这样的回答。
