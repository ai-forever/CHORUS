# CHORUS-Router · SFT

Полное дообучение на собственных размеченных задачах. Положите JSONL в `datasets/train/` и `datasets/val/` в этом каталоге. Метка показывает, решил ли задачу выбранный lite-кандидат с первой попытки. Для воспроизводимого разбиения используйте разные идентификаторы задач в двух выборках.

```json
{"bench":"arithmetic","instance_id":"a1","instruction":"What is 9 × 7?","label":true}
```

```bash
python -m pip install -e ".[router]" omegaconf numpy
cd experiments/train_router
# Для единого файла с метками сначала выполните
# python prepare_dataset.py tasks.jsonl datasets
torchrun --standalone --nproc_per_node=8 train.py --config train.yaml
```

Базовый чекпойнт можно заменить локальным каталогом в `model.path`. Результат — `runs/chorus-router/best/`.
