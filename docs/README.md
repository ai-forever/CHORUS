# README assets

`assets/` contains policy animations for the [framework overview](../README.md), plus tables and charts for the [benchmark report](../BENCHMARKS.md).

[llmrouterbench](../experiments/llmrouterbench/README.md)

[train_router](../experiments/train_router/README.md)

Regenerate GIFs in both themes

```bash
python -m pip install pillow numpy matplotlib
python docs/assets/generator/make_anims.py -j 2
```

Requires `ffmpeg`.
