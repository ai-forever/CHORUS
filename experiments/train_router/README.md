# CHORUS-Router · SFT

Fine-tune on your own labeled tasks. Put JSONL files in `datasets/train/` and `datasets/val/` under this directory. The label records whether the chosen lite model solved the task on its first attempt. Use disjoint task IDs in the two splits.

```json
{"bench":"arithmetic","instance_id":"a1","instruction":"What is 9 × 7?","label":true}
```

```bash
python -m pip install -e ".[router]" omegaconf numpy
cd experiments/train_router
# For one labeled input file, first run
# python prepare_dataset.py tasks.jsonl datasets
torchrun --standalone --nproc_per_node=8 train.py --config train.yaml
```

Set `model.path` to a local base checkpoint to train offline. Output — `runs/chorus-router/best/`.
