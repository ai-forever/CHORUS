# Static tests

They check configs, vLLM command building, model addressing across nodes, server restarts and policy logic. No GPU or
network is needed. Run `pytest` from the repository root or `./run_tests.sh`.

| File | What it checks |
|---|---|
| [`conftest.py`](conftest.py) | shared fixtures: all configs from `configs/local`, a clean environment without multi-node variables |
| [`test_single_node_regression.py`](test_single_node_regression.py) | on a single node every config from `configs/local` is built and addressed as on one machine |
| [`test_multi_node.py`](test_multi_node.py) | several nodes: which servers each node starts, where calls go, what the servers listen on |
| [`test_remote_api.py`](test_remote_api.py) | `model_backend: remote_api`: config schema, request body, session headers |
| [`test_model_inference.py`](test_model_inference.py) | ModelInferencePolicy: the model answer is returned as is; `configs/remote` configs are valid |
| [`test_colloquium_hard.py`](test_colloquium_hard.py) | hard policies: JSON review, native judge, combo, economy presets, degradations |
| [`test_agent_tool_review.py`](test_agent_tool_review.py) | agentic turns: panel calls, judge review, writer answer |
| [`test_panel_tool_calls.py`](test_panel_tool_calls.py) | a panelist returned a native tool call instead of text |
| [`test_judge_truncated_json.py`](test_judge_truncated_json.py) | the judge was cut off by the token limit in the middle of JSON |
| [`test_restart_gate.py`](test_restart_gate.py) | requests wait for a server restart, and degradation is visible in the logs |
| [`test_session_affinity.py`](test_session_affinity.py) | binding a session to a vLLM replica |
| [`test_heuristic_lang.py`](test_heuristic_lang.py) | request language by the share of Cyrillic |
| [`test_traces_compact.py`](test_traces_compact.py) | cleaning leftover traces at startup |
