# Конфиг роутера

`router.json`:

```json
{
  "models": {"lite": {"name": "Qwen3.6-35B-A3B"}, "hard": {"name": "Qwen3.8-27B"}},
  "threshold": null
}
```

- `models.*.name` — что вернуть в поле `model` ответа. На решение не влияет.
- `threshold` — порог `p_small_solves` для lite. `null` — порог из весов (`decision_model.json`, 0.5312). Выше
  порог — больше задач уходит в hard.

Свой файл подключается через `ROUTER_CONFIG=/путь/к/router.json`.
