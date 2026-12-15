# 测试

[`static/`](static/README.md)：既不需要 GPU 也不需要网络的测试；模型调用由桩替代。

```bash
pip install -e ".[dev]"
pytest                                        # 在仓库根目录运行
colloquium/tests/static/run_tests.sh -k hard   # 或者通过脚本运行；参数传给 pytest
```
