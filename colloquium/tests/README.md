# Tests

[`static/`](static/README.md): tests that need neither a GPU nor network access; model calls are replaced with stubs.

```bash
pip install -e ".[dev]"
pytest                                        # from the repository root
colloquium/tests/static/run_tests.sh -k hard   # or via the script; arguments go to pytest
```
