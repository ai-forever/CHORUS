# Тесты

[`static/`](static/README.md) — тесты, которым не нужны GPU и сеть: вызовы моделей подменяются заглушками.

```bash
pip install -e ".[dev]"
pytest                                        # из корня репозитория
colloquium/tests/static/run_tests.sh -k hard   # или скриптом, аргументы уходят в pytest
```
