# 静态测试

它们检查配置、vLLM 命令构建、跨节点的模型寻址、服务器重启和策略逻辑。不需要 GPU 或网络。
在仓库根目录运行 `pytest`，或运行 `./run_tests.sh`。

| 文件 | 检查内容 |
|---|---|
| [`conftest.py`](conftest.py) | 公共 fixture：`configs/local` 中的全部配置，不含多节点变量的干净环境 |
| [`test_single_node_regression.py`](test_single_node_regression.py) | 单节点时，`configs/local` 中的每个配置都按单机方式构建和寻址 |
| [`test_multi_node.py`](test_multi_node.py) | 多节点：每个节点启动哪些服务器、调用发往哪里、服务器监听什么地址 |
| [`test_remote_api.py`](test_remote_api.py) | `model_backend: remote_api`：配置 schema、请求体、会话请求头 |
| [`test_model_inference.py`](test_model_inference.py) | ModelInferencePolicy：模型回答原样返回；`configs/remote` 中的配置有效 |
| [`test_colloquium_hard.py`](test_colloquium_hard.py) | hard 策略：JSON 评审、原生 judge、combo、economy 预设、降级 |
| [`test_agent_tool_review.py`](test_agent_tool_review.py) | 智能体回合：面板调用、judge 评审、writer 回答 |
| [`test_panel_tool_calls.py`](test_panel_tool_calls.py) | 面板成员返回了原生工具调用而不是文本 |
| [`test_judge_truncated_json.py`](test_judge_truncated_json.py) | judge 因 token 上限在 JSON 中间被截断 |
| [`test_restart_gate.py`](test_restart_gate.py) | 请求会等待服务器重启，降级会在日志中可见 |
| [`test_session_affinity.py`](test_session_affinity.py) | 把会话绑定到 vLLM 副本 |
| [`test_heuristic_lang.py`](test_heuristic_lang.py) | 按西里尔字母占比判断请求语言 |
| [`test_traces_compact.py`](test_traces_compact.py) | 启动时清理残留的 trace |
