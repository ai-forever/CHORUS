"""Данные: строки jsonl -> вход Clef (EncodedRecord релиза) + метка; батчи обучения и валидации по рангам.

Ранг — один процесс torchrun = одна GPU. Все ранги обязаны сделать за шаг одинаковое число forward/backward:
FSDP собирает веса каждого слоя коллективной операцией, в которой участвуют все GPU. Поэтому на шаг каждый ранг
получает одно и то же число задач. Чтобы паддинг не съедал вычисления, задачи глобального батча сортируются по
длине и раздаются рангам по кругу: k-й микро-батч у всех рангов похожей длины.
"""
import glob
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

# Порядок вариантов во входе. Для вопроса type choice и encode_record релиза, и vLLM сортируют варианты по имени:
# сначала "false", потом "true". Логиты головы идут в том же порядке: logits[:, 0] — false, logits[:, 1] — true.
OPTION_IDS = ("false", "true")
TRUE_INDEX = OPTION_IDS.index("true")  # = 1


@dataclass
class Example:
    """Одна задача, готовая к подаче в модель."""
    encoded: Any          # EncodedRecord релиза: input_ids (кортеж int длины L) + спаны вопроса и вариантов
    label: bool           # True — малая модель решила задачу
    id: str               # "<bench>::<instance_id>", уникален во всём датасете
    bench: str            # бенчмарк (для весов loss и метрик по бенчмаркам)

    @property
    def length(self) -> int:
        """L — число токенов входа (задача + обвязка)."""
        return len(self.encoded.input_ids)


def clip_state(tokenizer, text: str, budget: int) -> str:
    """Укорачивает текст задачи до budget токенов, вырезая середину.

    Остаются первые 2/3 бюджета и последние 1/3, между ними строка-маркер «[... N tokens omitted ...]»
    (ещё ~13 токенов). Пример: 20 000 токенов, budget 12 288 -> 8 192 первых + маркер + 4 096 последних.
    Та же функция обязана стоять перед инференсом (predict.py, запрос в vLLM): иначе vLLM обрежет вход с конца,
    и модель увидит не то, на чём училась.
    """
    ids = tokenizer(text, add_special_tokens=False).input_ids   # [n] токенов задачи
    if len(ids) <= budget:
        return text
    head = budget * 2 // 3                                       # токенов начала
    return (tokenizer.decode(ids[:head]) + f"\n[... {len(ids) - budget} tokens omitted ...]\n"
            + tokenizer.decode(ids[-(budget - head):]))          # budget - head токенов конца


def read_split(patterns: List[str], root: Path, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """Все строки файлов сплита (glob-шаблоны от root). Каждой строке дописывается id = "<bench>::<instance_id>".

    limit — взять не все строки, а примерно limit: с каждого файла долю, пропорциональную его размеру, но не
    меньше 8 строк, равномерно по файлу. Так в маленькой выборке остаются все бенчмарки (для отладочных запусков).
    """
    rows, files = [], []
    for pat in patterns:
        found = sorted(glob.glob(str(root / pat)))
        if not found:
            raise FileNotFoundError(f"нет файлов {root / pat}")
        files += found
    per_file = []                     # строки по файлам — для пропорциональной выборки
    for f in files:
        rs = []
        for line in open(f, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                r["id"] = f"{r['bench']}::{r['instance_id']}"
                rs.append(r)
        per_file.append(rs)
    total = sum(len(rs) for rs in per_file)
    for rs in per_file:
        if limit:
            k = min(len(rs), max(8, round(limit * len(rs) / total)))
            rs = [rs[i * len(rs) // k] for i in range(k)]   # k строк с равным шагом по файлу
        rows += rs
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)), "повтор id в сплите"
    return rows


def split_dev(examples, frac: float, seed: int):
    """Делит test на dev (доля frac, по нему выбирается best/) и отчётную часть (остальное, только для отчёта).

    Стратифицировано по (bench, label): в каждой группе перемешивание с фиксированным seed по отсортированным id
    и round(frac × n) задач в dev. Детерминировано и одинаково на всех рангах; не зависит от порядка файлов.
    Возвращает (dev, report) в исходном порядке задач.
    """
    rng = np.random.default_rng(seed)
    groups = {}
    for e in examples:
        groups.setdefault((e.bench, e.label), []).append(e.id)
    dev_ids = set()
    for key in sorted(groups):
        ids = sorted(groups[key])
        dev_ids.update(ids[i] for i in rng.permutation(len(ids))[:round(frac * len(ids))])
    return [e for e in examples if e.id in dev_ids], [e for e in examples if e.id not in dev_ids]


def encode(rows, tokenizer, clef, schema: Dict[str, Any], max_length: int, max_state_tokens: int) -> List[Example]:
    """Строки датасета -> Example. Вход строит encode_record релиза (канонический формат Clef, тот же, что в vLLM):

        system prompt | STATE: <текст задачи> | SCHEMA FIELDS: вопрос + варианты | JOINT SCHEMA DECISIONS:

    Текст задачи сначала укорачивается clip_state до max_state_tokens; max_length — потолок всего входа
    (encode_record обрезал бы задачу с конца, но после clip_state до этого не доходит).
    """
    out = []
    for r in rows:
        state = clip_state(tokenizer, r["instruction"], max_state_tokens)
        enc = clef.encode_record(tokenizer, {"id": r["id"], "state": state, "questions": schema},
                                 max_length=max_length)
        q = enc.questions[0]                  # единственный вопрос: спаны вопроса и вариантов в input_ids
        assert q.option_ids == OPTION_IDS, q.option_ids
        out.append(Example(enc, bool(r["label"]), r["id"], r["bench"]))
    return out


def targets(batch: List[Example], device) -> torch.Tensor:
    """[B] long — номер верного варианта в логитах [B, 2]: TRUE_INDEX (1), если решит, иначе 0 (false)."""
    return torch.tensor([TRUE_INDEX if e.label else 1 - TRUE_INDEX for e in batch], device=device)


class TrainBatches:
    """Порядок обучающих задач по шагам; одинаково вычисляется на всех рангах без обмена.

    Порядок — функция только (seed, эпоха), поэтому после перезапуска с checkpoint-N тот же шаг даёт те же задачи.
    Глобальный батч global_batch задач на шаг = micro_batch задач на ранг × world рангов × grad_accum микро-батчей.
    """

    def __init__(self, examples: List[Example], global_batch: int, micro_batch: int, rank: int, world: int,
                 seed: int):
        if global_batch % (micro_batch * world):
            raise ValueError(f"global_batch_size {global_batch} не делится на micro_batch_size*world "
                             f"{micro_batch}*{world}")
        self.examples, self.gb, self.mb, self.rank, self.world, self.seed = examples, global_batch, micro_batch, rank, world, seed
        # микро-батчей на ранг за шаг: 32 / (4 * 8) = 1 на 8 GPU, 2 на 4 GPU
        self.grad_accum = global_batch // (micro_batch * world)
        # остаток len % global_batch в эпоху не попадает (каждую эпоху — другие задачи)
        self.steps_per_epoch = len(examples) // global_batch
        if self.steps_per_epoch == 0:
            raise ValueError(f"записей {len(examples)} меньше глобального батча {global_batch}")

    def step(self, epoch: int, it: int) -> List[List[Example]]:
        """Микро-батчи этого ранга на шаге it эпохи epoch: список длины grad_accum, в каждом micro_batch задач."""
        g = torch.Generator().manual_seed(self.seed * 1000003 + epoch)   # своё перемешивание на каждую эпоху
        order = torch.randperm(len(self.examples), generator=g).tolist()
        # задачи шага (global_batch штук), по убыванию длины
        idx = sorted(order[it * self.gb:(it + 1) * self.gb], key=lambda i: -self.examples[i].length)
        # по кругу: ранг r берёт r, r+world, r+2*world, ... — у всех рангов похожие длины
        mine = [self.examples[i] for i in idx[self.rank::self.world]]
        return [mine[k * self.mb:(k + 1) * self.mb] for k in range(self.grad_accum)]


def eval_batches(examples: List[Example], micro_batch: int, rank: int, world: int):
    """Доля валидации этого ранга: [(микро-батч, маска «настоящая задача»)], одинаковое число батчей у всех рангов.

    Задачи сортируются по длине (меньше паддинга) и раздаются по кругу. Последним батчам может не хватить задач —
    пустые места заполняются повтором последней задачи ранга с маской False: она считается, но в метрики не идёт.
    """
    order = sorted(range(len(examples)), key=lambda i: -examples[i].length)
    mine = [examples[i] for i in order[rank::world]]
    per_rank = math.ceil(len(examples) / world)          # столько задач у самого нагруженного ранга
    n_batches = math.ceil(per_rank / micro_batch)        # одинаково для всех рангов
    pad = mine[-1] if mine else examples[order[0]]
    out = []
    for b in range(n_batches):
        chunk = mine[b * micro_batch:(b + 1) * micro_batch]
        mask = [True] * len(chunk) + [False] * (micro_batch - len(chunk))
        chunk = chunk + [pad] * (micro_batch - len(chunk))
        out.append((chunk, mask))
    return out
