# Router config

`router.json`:

```json
{
  "models": {"lite": {"name": "Qwen3.6-35B-A3B"}, "hard": {"name": "Qwen3.8-27B"}},
  "threshold": null
}
```

- `models.*.name`: what to return in the `model` field of the answer. It does not affect the decision.
- `threshold`: the `p_small_solves` threshold for lite. `null` means the threshold from the weights (`decision_model.json`,
  0.5312). A higher threshold sends more tasks to hard.

Use your own file with `ROUTER_CONFIG=/path/to/router.json`.
