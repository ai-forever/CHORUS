# 工具模块

| 模块 | 作用 |
|---|---|
| [`model_client.py`](model_client.py) | `ModelClient`：按键调用任意模型的统一入口：地址、推理档位（`cot`）、采样、结构化输出、重试 |
| [`server_manager.py`](server_manager.py) | `ServerManager`：为 `servers` 中的每个模型启动 `vllm serve`，等待其就绪，监控健康状态并重启崩溃的服务器；了解跨节点的布局 |
| [`remote_api_manager.py`](remote_api_manager.py) | `RemoteApiManager`：面向外部 OpenAI 兼容 API（`model_backend: remote_api`）的 `ServerManager` 替代品 |
| [`server_gate.py`](server_gate.py) | `ServerGate`：“现在能否调用这台服务器”；请求会等待重启完成，而不是立即失败 |
| [`session_affinity.py`](session_affinity.py) | 同一会话的请求发往同一个 vLLM 副本，使前缀缓存生效 |
| [`prompts_loader.py`](prompts_loader.py) | 加载各阶段提示词和专家选择器数据：领域排名、模型档案、few-shot 示例 |
| [`panel_selector_context.py`](panel_selector_context.py) | 为专家选择器生成简短、确定性的对话摘要 |
| [`agentic.py`](agentic.py) | 在工具回合和多轮对话中把提示词切换为智能体版本 |
| [`schemas.py`](schemas.py) | 复杂度分类器、专家选择器、面板和 judge 回答的 JSON schema；路由和语言枚举 |
| [`tracer.py`](tracer.py) | 各阶段 trace，写入 `<log_dir>/traces/*.jsonl`（需 `debug: true`） |
| [`traces_compact.py`](traces_compact.py) | 启动时从 trace 中删除上一次运行残留的链路 |
