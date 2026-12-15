# Локальный запуск на GPU (vLLM)

При `model_backend: vllm` модуль `utils/server_manager.py` запускает `vllm serve` для каждой модели из `servers`, ждёт готовности, отслеживает состояние процессов и перезапускает их при сбое.

| Каталог | Что |
|---|---|
| [`h100/`](h100/README.md) | раскладка под H100 80 ГБ |
| [`h200/`](h200/README.md) | раскладка под H200 141 ГБ; здесь же агентные конфиги |
| [`vllm_patches/`](vllm_patches/README.md) | патчи vLLM для GLM-5.2 Int4 и MiniMax-M3 |

Раскладки отличаются числом GPU на модель (`tensor_parallel_size`, `data_parallel_size`, `cuda_visible_devices`),
долей памяти (`gpu_memory_utilization`) и числом одновременных запросов (`max-num-seqs`). Состав моделей и
политики одинаковые.

## Подготовка

```bash
pip install -e ".[local]"            # vLLM
huggingface-cli download <model_path> # веса всех моделей из servers (или задайте HF_HOME на общий диск)
```

Модели скачиваются по `model_path` при первом старте, если их ещё нет в кэше Hugging Face. Для больших моделей
лучше скачать заранее: старт сервера ограничен `startup_timeout_sec`.

## Одна нода

```bash
python -m colloquium.serve --config colloquium/configs/local/h200/verifiable_small.yaml --port 8000
```

Сервер поднимет все модели на этой машине, дождётся их готовности и начнёт принимать запросы на `:8000`. Логи vLLM —
в `$COLLOQUIUM_LOG_DIR/vllm/` (по умолчанию — временный каталог, путь пишется в лог при старте).

## Несколько нод

Конфиги на больших моделях (`*_large`, `hard_economy_service_nocot`, …) раскладывают модели по
нодам: у каждой записи `servers` есть `node_rank`. Запустите **одну и ту же команду на каждой ноде**, меняя только
`NODE_RANK`:

```bash
export COLLOQUIUM_NODE_HOSTS=node0,node1,node2,node3   # адреса нод по порядку рангов, одинаковые на всех нодах
export COLLOQUIUM_LOG_DIR=/shared/colloquium-logs          # общий каталог, видимый со всех нод
export NODE_RANK=0                                 # 0 на первой ноде, 1 на второй и т. д.
python -m colloquium.serve --config colloquium/configs/local/h200/full_colloquium_large.yaml --port 8000
```

* Каждая нода поднимает только свои серверы (`node_rank` = её `NODE_RANK`) и слушает на `0.0.0.0`.
* Запросы принимает нода 0; остальные ноды только держат свои vLLM. Клиенты ходят на `http://node0:8000/v1`.
* Нода 0 звонит в модели других нод по адресам из `COLLOQUIUM_NODE_HOSTS`; поле `host` в конфиге при этом не используется.
* `COLLOQUIUM_LOG_DIR` должен быть общим: через него ноды видят состояние серверов друг друга (`<log_dir>/state`).
* Число адресов в `COLLOQUIUM_NODE_HOSTS` должно быть не меньше, чем рангов в конфиге. Пустая переменная — запуск на одной ноде.

## Патчи vLLM

Две модели больших конфигов требуют правок vLLM, которые ещё не вошли в релиз:

| Модель | Конфиги | Патч |
|---|---|---|
| GLM-5.2 Int4 (`QuantTrio/GLM-5.2-Int4-Int8Mix`) | `full_colloquium_large`, `structured_large`, `verifiable_large` | `vllm_patches/glm52_int4_mla.py` |
| MiniMax-M3 на H100 / H200 | `structured_large`, `verifiable_large`, `verifiable_large_agentic` | `vllm_patches/minimax_m3_topk.py` |

Наложите их в окружение с vLLM на каждой ноде до запуска — см. [`vllm_patches/README.md`](vllm_patches/README.md).
