# Патчи vLLM

Точечные правки установленного vLLM для моделей, которые без них падают или считают неверно. Каждый скрипт
находит vLLM в текущем Python, проверяет состояние файлов и умеет накладывать и откатывать правку (с бэкапом `.orig`).

| Скрипт | Модель | Что исправляет |
|---|---|---|
| [`glm52_int4_mla.py`](glm52_int4_mla.py) | GLM-5.2 Int4 (`QuantTrio/GLM-5.2-Int4-Int8Mix`) | chunked prefill в MLA-внимании: тип входа приводится к типу весов `kv_b_proj` |
| [`minimax_m3_topk.py`](minimax_m3_topk.py) | MiniMax-M3 на Hopper (H100 / H200) | раскладка буфера top-k в Triton-пути индексера разреженного внимания |
| [`_common.py`](_common.py) | — | общая логика: поиск site-packages, `--check` / `--apply` / `--revert` |

```bash
python glm52_int4_mla.py --check     # clean | patched | upstream | unknown
python glm52_int4_mla.py --apply     # наложить (бэкап — рядом, с суффиксом .orig)
python glm52_int4_mla.py --revert    # вернуть из бэкапа
python glm52_int4_mla.py --apply --site-packages /path/to/site-packages   # vLLM в другом окружении
```

Состояния: `clean` — исходный vLLM, патч можно накладывать; `patched` — уже наложен; `upstream` — исправление уже есть
в вашей версии vLLM, патч не нужен; `unknown` — файл не похож ни на одно из состояний (другая версия vLLM), скрипт его
не трогает.

[vLLM · Apache-2.0](https://github.com/vllm-project/vllm/blob/main/LICENSE)
