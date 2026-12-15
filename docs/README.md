# Материалы для README

В `assets/` хранятся анимации политик для [обзора фреймворка](../README.md) и таблицы и графики для [отчёта о качестве на бенчмарках](../BENCHMARKS.md).

[llmrouterbench](../experiments/llmrouterbench/README.md)

[train_router](../experiments/train_router/README.md)

Пересобрать GIF в обеих темах

```bash
python -m pip install pillow numpy matplotlib
python docs/assets/generator/make_anims.py -j 2
```

Также нужен `ffmpeg`.
