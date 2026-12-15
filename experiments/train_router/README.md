# CHORUS-Router · SFT

使用自有标注任务全量微调。将 JSONL 文件放入本目录的 `datasets/train/` 与 `datasets/val/`。标签表示所选小模型是否一次答对。两个集合的任务 ID 应互不重叠。

```json
{"bench":"arithmetic","instance_id":"a1","instruction":"What is 9 × 7?","label":true}
```

```bash
python -m pip install -e ".[router]" omegaconf numpy
cd experiments/train_router
# 对于单个标注文件，先执行
# python prepare_dataset.py tasks.jsonl datasets
torchrun --standalone --nproc_per_node=8 train.py --config train.yaml
```

离线运行时将 `model.path` 设为本地基础权重路径。输出 — `runs/chorus-router/best/`.
