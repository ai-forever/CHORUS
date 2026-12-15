# README 资源

`assets/` 包含[框架概览](../README.md)中的策略动画，以及[基准测试报告](../BENCHMARKS.md)中的表格和图表。

[llmrouterbench](../experiments/llmrouterbench/README.md)

[train_router](../experiments/train_router/README.md)

重新生成明暗两种主题的 GIF

```bash
python -m pip install pillow numpy matplotlib
python docs/assets/generator/make_anims.py -j 2
```

另需 `ffmpeg`.
