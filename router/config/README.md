# 路由器配置

`router.json`：

```json
{
  "models": {"lite": {"name": "Qwen3.6-35B-A3B"}, "hard": {"name": "Qwen3.8-27B"}},
  "threshold": null
}
```

- `models.*.name`：在回答的 `model` 字段中返回的名称。不影响决策。
- `threshold`：判定为 lite 的 `p_small_solves` 阈值。`null` 表示使用权重中的阈值（`decision_model.json`，
  0.5312）。阈值越高，分配给 hard 的任务越多。

使用自己的文件：`ROUTER_CONFIG=/path/to/router.json`。
