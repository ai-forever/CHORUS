"""Fine-tune the CHORUS routing decision head and backbone under torchrun / FSDP2."""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from clef_sft import clef_code  # noqa: E402
from clef_sft import data as D  # noqa: E402
from clef_sft import metrics as M  # noqa: E402
from clef_sft import model as MD  # noqa: E402
from clef_sft.config import load_config  # noqa: E402
from clef_sft.env import load_dotenv, project_path  # noqa: E402



def log0(rank, *msg):
    """print только на rank 0 (иначе каждая строка лога повторилась бы 8 раз)."""
    if rank == 0:
        print(time.strftime("%H:%M:%S"), *msg, flush=True)


def lr_lambda(warmup: int, total: int, min_ratio: float):
    """Множитель LR на шаге step (LambdaLR: lr = базовый LR группы × f(step)).

    step < warmup:  (step + 1) / warmup                         — линейно от 1/warmup до 1;
    дальше:         min_ratio + (1 − min_ratio) · ½(1 + cos(π·p)), p = (step − warmup) / (total − warmup)
                                                                — косинусом от 1 до min_ratio к последнему шагу.
    """
    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(1, warmup)
        prog = min(1.0, (step - warmup) / max(1, total - warmup))
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * prog))
    return f


def logits_of(model, clef, batch, pad_id, device) -> torch.Tensor:
    """[B, 2] логиты вариантов (false, true) единственного вопроса каждой задачи, fp32.

    collate_records релиза: input_ids [B, L_max] (паддинг справа pad_id), attention_mask [B, L_max].
    model(b) -> список длины B; у каждой задачи список логитов по вопросам, у нас вопрос один: rec[0] — [2].
    """
    b = clef.collate_records([e.encoded for e in batch], pad_id, device)
    return torch.stack([rec[0] for rec in model(b)]).float()


@torch.no_grad()
def predict(model, clef, examples, pad_id, device, micro_batch, rank, world):
    """Предсказания по всем задачам examples. Коллективная операция: вызывать на всех рангах.

    Каждый ранг считает свою долю (eval_batches), затем все доли собираются на rank 0.
    Rank 0 получает {id: (p_true, loss)}, остальные — None.
    """
    model.eval()
    local = []
    for chunk, mask in D.eval_batches(examples, micro_batch, rank, world):
        logits = logits_of(model, clef, chunk, pad_id, device)                       # [b, 2]
        p = logits.softmax(-1)[:, D.TRUE_INDEX].tolist()                             # P(true), b чисел
        loss = F.cross_entropy(logits, D.targets(chunk, device), reduction="none").tolist()  # CE каждой задачи
        local += [(e.id, pi, li) for e, m, pi, li in zip(chunk, mask, p, loss) if m]  # без заполнителей
    model.train()
    gathered = [None] * world
    # all_gather_object: каждый ранг отдаёт свой питоновский объект (список local), и после вызова
    # на КАЖДОМ ранге gathered[r] = local ранга r. Объекты сериализуются pickle и идут через NCCL
    # (на GPU текущего устройства), поэтому это дороже тензорного all_gather — годится для небольших данных.
    # Блокирующая коллективная операция: должны вызвать все ранги, иначе зависание.
    dist.all_gather_object(gathered, local)
    if rank != 0:
        return None
    return {i: (p, l) for part in gathered for i, p, l in part}


# срез -> префикс метрики в select_metric; порядок важен: test_prod_ / test_rest_ проверяются раньше test_
SPLIT_PREFIXES = {"test_prod": "test_prod_", "test_rest": "test_rest_", "val_prod": "prod_", "dev": "dev_",
                  "test": "test_", "test_report": "report_"}


def metric_split(part: str) -> str:
    """Срез, к которому относится одно слагаемое select_metric (без веса и @порога); без префикса — val."""
    return next((k for k, p in SPLIT_PREFIXES.items() if part.startswith(p)), "val")


def select_value(res, metric: str) -> float:
    """Значение training.select_metric по результату валидации (по ней выбирается best/).

    "auc" — метрика val@0.5; префикс задаёт срез: "prod_" — прод-корзина (val_prod), "dev_" — dev-часть test,
    "test_" — весь test, "report_" — отчётная часть test (test_report); суффикс "@thr" — метрика при пороге,
    подобранном на val (иначе при 0.5), например "test_f1_macro@thr". "a+b" — среднее нескольких, например
    "auc_macro_bench+prod_auc"; "w*a" — слагаемое с весом w:
    "auc_macro_bench+prod_auc+2*dev_auc" = (a + p + 2d) / 4 = ((a + p) / 2 + d) / 2.
    Если прод-корзина лежит в test (а не в val): "test_prod_" — её срез в test, "test_rest_" — остальной test,
    например "test_rest_f1_macro+test_prod_f1_macro".
    """
    vals, ws = [], []
    for part in metric.split("+"):
        w, _, part = part.strip().rpartition("*")
        part, _, at = part.partition("@")
        split = metric_split(part)
        if split != "val":
            part = part[len(SPLIT_PREFIXES[split]):]
        src = res.get(f"{split}@{at or '0.5'}")
        vals.append(float("nan") if src is None else src[part])
        ws.append(float(w) if w else 1.0)
    return float(np.average(vals, weights=ws))


def split_metrics(examples, preds, threshold, prior):
    """Метрики одного сплита (M.compute) при пороге threshold + средний CE loss по его задачам."""
    y = [e.label for e in examples]
    p = [preds[e.id][0] for e in examples]
    out = M.compute(y, p, [e.bench for e in examples], threshold=threshold, bench_prior=prior)
    out["loss"] = float(np.mean([preds[e.id][1] for e in examples]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--output_dir", default=None)
    args = ap.parse_args()
    load_dotenv()
    cfg = load_config(args.config)
    tc = cfg.training

    # torchrun запускает world процессов и задаёт каждому RANK (0..world-1) и LOCAL_RANK (номер GPU на ноде)
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    # init_process_group: объединяет все процессы torchrun в одну группу (default process group).
    # "nccl" — бэкенд связи NVIDIA для обмена между GPU (all-reduce градиентов FSDP, broadcast и т.п.).
    # Адрес/порт мастера, ранг и размер группы берутся из env (MASTER_ADDR, MASTER_PORT, RANK, WORLD_SIZE),
    # которые выставляет torchrun. device_id привязывает процесс к его GPU: NCCL-коммуникатор создаётся
    # сразу (ошибки связи видны на старте), и barrier не лезет по ошибке на cuda:0.
    dist.init_process_group("nccl", device_id=device)
    # get_rank: глобальный номер процесса 0..world-1 (по всем нодам; LOCAL_RANK — номер только внутри ноды).
    # get_world_size: сколько всего процессов (= GPU) в группе.
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(tc.seed)
    np.random.seed(tc.seed)
    out_dir = project_path(args.output_dir or cfg.output.output_dir)
    t0 = time.time()

    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "config.json").write_text(json.dumps(cfg.to_dict(), ensure_ascii=False, indent=1))
    model_path = clef_code.model_dir(cfg.model.path)
    clef = clef_code.load_module(str(model_path))       # joint_schema_model.py релиза: encode_record, голова
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    schema = cfg.question.as_schema()                   # вопрос и варианты — часть входа модели
    dc = cfg.data
    root = project_path(".")
    enc = lambda rows: D.encode(rows, tok, clef, schema, dc.max_length, dc.max_state_tokens)  # noqa: E731
    train = enc(D.read_split(dc.train, root, dc.num_train_samples))
    val = enc(D.read_split(dc.val, root, dc.num_val_samples))
    test = enc(D.read_split(dc.test, root, dc.num_val_samples))
    if not train or not val:
        raise ValueError("Training and validation splits must both contain examples")
    train_ids = {example.id for example in train}
    val_ids = {example.id for example in val}
    if train_ids & val_ids or len(train_ids) != len(train) or len(val_ids) != len(val):
        raise ValueError("Training and validation IDs must be unique and disjoint")
    # dev — доля test для выбора best/ (вместе с val), test_rep — остальное, только для отчёта; test@* — весь test
    dev, test_rep = D.split_dev(test, dc.test_dev_frac, dc.test_dev_seed) if dc.test_dev_frac else ([], [])
    dev_ids = {e.id for e in dev}
    # доля решённых по бенчмаркам на train — «априорная» планка bench_prior_auc в метриках
    prior = {}
    for e in train:
        prior.setdefault(e.bench, []).append(e.label)
    prior = {b: float(np.mean(v)) for b, v in prior.items()}
    if rank == 0:
        (out_dir / "data_meta.json").write_text(json.dumps(
            {name: {"n": len(ex), "pos_rate": float(np.mean([e.label for e in ex])),
                    "benches": {b: sum(e.bench == b for e in ex) for b in sorted({e.bench for e in ex})},
                    "files": list(getattr(dc, name, dc.test))} for name, ex in (("train", train), ("val", val), ("test", test), ("dev", dev), ("test_report", test_rep))
             if ex},
            ensure_ascii=False, indent=1))
    pb = tc.prod_bench
    val_prod = [e for e in val if e.bench == pb] if pb else []   # срез прод-корзины внутри общего val
    if pb and not val_prod:
        log0(rank, f"prod_bench {pb!r}: в val нет таких записей — срез prod не считается")
    # прод-корзина в test (обучение без прод-логов): её срез и остальной test считаются отдельно
    test_prod = [e for e in test if e.bench == pb] if pb else []
    test_rest = [e for e in test if e.bench != pb] if test_prod else []
    have = {"val_prod": val_prod, "dev": dev, "test_prod": test_prod, "test_rest": test_rest}
    for m in [tc.select_metric, *tc.track_metrics]:
        for part in m.split("+"):
            s = metric_split(part.strip().rpartition("*")[2])
            if s in have and not have[s]:
                raise ValueError(f"метрика {m!r}: срез {s} пуст (prod_bench {pb!r} в val / в test, data.test_dev_frac)")
    # веса задач в loss: w_b по бенчмарку (по умолчанию 1), делённые на средний вес по train w̄ (TRAINING.md, «Loss»)
    wmap = dict(tc.bench_loss_weights)
    unknown = set(wmap) - {e.bench for e in train}
    assert not unknown, f"bench_loss_weights: нет в train {sorted(unknown)}"
    w_mean = float(np.mean([wmap.get(e.bench, 1.0) for e in train]))  # w̄ = 1.167 при весе 4 у 396 из 7128
    if wmap:
        log0(rank, "веса loss: " + ", ".join(
            f"{b} x{w} ({sum(e.bench == b for e in train)} записей, доля в loss "
            f"{sum(wmap.get(e.bench, 1.0) for e in train if e.bench == b) / (w_mean * len(train)):.1%})"
            for b, w in wmap.items()))
    lens = np.array([e.length for e in train])
    log0(rank, f"данные: train {len(train)} val {len(val)} test {len(test)} (dev {len(dev)} / отчёт {len(test_rep)}); доля решённых train "
               f"{np.mean([e.label for e in train]):.3f}; токенов на запись mean {lens.mean():.0f} "
               f"p95 {np.percentile(lens, 95):.0f} max {lens.max()}")

    # --- модель: грузится на CPU каждым рангом, затем shard() оставляет на GPU только свою 1/world
    # MD.load_clef: ClefModel на CPU — текстовый backbone Qwen3.5 (~9B, bf16, ~18 ГБ RAM; без визуальной башни)
    # + joint-голова релиза в fp32. Падает, если какие-то веса backbone не загрузились; KV-кэш выключен.
    model = MD.load_clef(model_path, clef, cfg.model.attn_implementation)
    # MD.shard: замораживает всё, кроме обучаемого (голова; при backbone=full ещё 32 слоя и финальная norm),
    # обучаемые веса -> fp32, включает gradient checkpointing, кладёт модель на GPU и вешает FSDP2:
    # каждый слой — свой юнит, root — вся модель (голова + norm); embed/lm_head не шардируются.
    # Возвращает число обучаемых и всех параметров.
    n_train, n_all = MD.shard(model, device, cfg.model.backbone, cfg.model.gradient_checkpointing)
    model.train()
    log0(rank, f"модель {model_path} под FSDP2 x{world}; backbone={cfg.model.backbone}; обучаемых "
               f"{n_train / 1e9:.2f}B из {n_all / 1e9:.2f}B; загрузка {time.time() - t0:.0f}s; "
               f"mem {torch.cuda.memory_allocated(device) / 2**30:.1f} GiB")
    torch.cuda.reset_peak_memory_stats(device)

    # MD.param_groups: делит обучаемые параметры на 4 группы AdamW — (backbone | голова) × (с decay | без).
    # LR: backbone_lr или head_lr; weight decay — только у матриц (ndim ≥ 2), у норм/смещений/скаляров 0.
    groups = MD.param_groups(model, tc.backbone_lr, tc.head_lr, tc.weight_decay)
    # fused=True — один CUDA-kernel на все параметры группы; моменты Adam шардированы так же, как веса
    opt = torch.optim.AdamW(groups, betas=tuple(tc.betas), eps=1e-8, fused=True)
    batches = D.TrainBatches(train, tc.global_batch_size, tc.micro_batch_size, rank, world, tc.seed)
    total = tc.max_steps or max(1, int(batches.steps_per_epoch * tc.num_epochs))   # 222 × 3 = 666 для train_full
    warmup = max(1, round(tc.warmup_ratio * total))                                 # 33
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(warmup, total, tc.min_lr_ratio))
    log0(rank, f"шагов {total} (эпоха = {batches.steps_per_epoch}), warmup {warmup}, global batch "
               f"{tc.global_batch_size} = {tc.micro_batch_size} x {world} рангов x GA {batches.grad_accum}; "
               f"группы: " + ", ".join(f"{g['name']}({sum(p.numel() for p in g['params']) / 1e6:.0f}M, "
                                       f"lr {g['lr']:.0e}, wd {g['weight_decay']})" for g in groups))

    step, best = 0, {"value": -math.inf, "step": None, "val": None, "test": None, "threshold": 0.5}
    zero_shot = None
    # MD.find_checkpoint: rank 0 ищет в out_dir последний целый checkpoint-N (с trainer_state.json)
    # и рассылает путь остальным (broadcast_object_list). Коллектив; None — чекпойнтов нет.
    ckpt = MD.find_checkpoint(out_dir, rank)
    if ckpt is not None:   # перезапуск джобы: продолжаем с последнего целого checkpoint-N
        # MD.load_checkpoint: каждый ранг читает свои шарды весов и Adam (torch.distributed.checkpoint)
        # и общее для всех расписание LR. Требует тот же world, что при сохранении.
        # Возвращает позицию: step, best, zero_shot.
        pos = MD.load_checkpoint(model, opt, sched, ckpt, world)
        step, best, zero_shot = pos["step"], pos["best"], pos.get("zero_shot")
        log0(rank, f"возобновление с {ckpt}: шаг {step}, best {best['value']} (шаг {best['step']})")

    def run_eval(at_step: int):
        """Валидация на val и test; при улучшении select_metric — новый best/. Вызывать на всех рангах."""
        nonlocal best, zero_shot
        t = time.time()
        pv = predict(model, clef, val, pad_id, device, tc.eval_micro_batch_size, rank, world)
        pt = predict(model, clef, test, pad_id, device, tc.eval_micro_batch_size, rank, world) if test else {}
        improved = [False]
        if rank == 0:
            yv, pvv = np.array([e.label for e in val]), np.array([pv[e.id][0] for e in val])
            thr = M.best_threshold(yv, pvv)  # порог по macro-F1 — только на val; test его лишь применяет
            res = {"step": at_step, "val@0.5": split_metrics(val, pv, 0.5, prior),
                   "val@thr": split_metrics(val, pv, thr, prior), "test@0.5": split_metrics(test, pt, 0.5, prior) if test else {},
                   "test@thr": split_metrics(test, pt, thr, prior) if test else {}, "threshold": thr}
            if val_prod:  # прод-корзина отдельно: при 0.5, при общем пороге val и при своём (оптимистично: 99 задач)
                thr_p = M.best_threshold(np.array([e.label for e in val_prod]),
                                         np.array([pv[e.id][0] for e in val_prod]))
                res.update({"val_prod@0.5": split_metrics(val_prod, pv, 0.5, None),
                            "val_prod@thr": split_metrics(val_prod, pv, thr, None),
                            "val_prod@thr_prod": split_metrics(val_prod, pv, thr_p, None), "threshold_prod": thr_p})
            if test_prod:  # прод-корзина в test: её срез и остальной test при 0.5 и при пороге val
                for name, ex in (("test_prod", test_prod), ("test_rest", test_rest)):
                    res.update({f"{name}@0.5": split_metrics(ex, pt, 0.5, prior),
                                f"{name}@thr": split_metrics(ex, pt, thr, prior)})
            if dev:  # dev (выбор best/) и отчётная часть test при пороге 0.5 и при пороге val
                res.update({"dev@0.5": split_metrics(dev, pt, 0.5, prior), "dev@thr": split_metrics(dev, pt, thr, prior),
                            "test_report@0.5": split_metrics(test_rep, pt, 0.5, prior),
                            "test_report@thr": split_metrics(test_rep, pt, thr, prior)})
            res["select"] = {m: select_value(res, m) for m in dict.fromkeys([tc.select_metric, *tc.track_metrics])}
            d = out_dir / "eval" / f"step_{at_step}"
            d.mkdir(parents=True, exist_ok=True)
            for name, ex, pr in (("val", val, pv), ("test", test, pt)):
                with open(d / f"{name}_preds.jsonl", "w", encoding="utf-8") as f:
                    for e in ex:
                        rec = {"id": e.id, "bench": e.bench, "label": e.label,
                               "p_true": round(pr[e.id][0], 6), "loss": round(pr[e.id][1], 6)}
                        if name == "test" and dev:   # часть test: dev (выбор best/) или report (отчёт)
                            rec["split"] = "dev" if e.id in dev_ids else "report"
                        f.write(json.dumps(rec) + "\n")
            (d / "metrics.json").write_text(json.dumps(res, indent=1))
            with open(out_dir / "eval_log.jsonl", "a") as f:
                f.write(json.dumps(res) + "\n")
            v = res["val@0.5"]
            sel = res["select"][tc.select_metric]
            log0(rank, f"eval шаг {at_step} ({time.time() - t:.0f}s): val auc {v['auc']:.4f} "
                       f"auc_macro_bench {v['auc_macro_bench']:.4f} (prior {v.get('bench_prior_auc', float('nan')):.4f}) "
                       f"f1 pos/neg/macro {v['f1_pos']:.3f}/{v['f1_neg']:.3f}/{v['f1_macro']:.3f} "
                       f"P/R pos {v['precision_pos']:.3f}/{v['recall_pos']:.3f} brier {v['brier']:.4f} | "
                       f"порог {thr:.3f}: f1_macro {res['val@thr']['f1_macro']:.3f} | "
                       + (f" | prod ({len(val_prod)}) auc {res['val_prod@0.5']['auc']:.4f} f1 pos/neg/macro "
                          f"{res['val_prod@0.5']['f1_pos']:.3f}/{res['val_prod@0.5']['f1_neg']:.3f}/"
                          f"{res['val_prod@0.5']['f1_macro']:.3f}" if val_prod else "")
                       + (f" | dev ({len(dev)}) auc {res['dev@0.5']['auc']:.4f} | test_report ({len(test_rep)}) "
                          f"auc {res['test_report@0.5']['auc']:.4f}" if dev else "")
                       + "".join(f" | {n} ({len(ex)}) auc {res[n + '@0.5']['auc']:.4f} f1_macro "
                                 f"{res[n + '@0.5']['f1_macro']:.3f}"
                                 for n, ex in (("test_prod", test_prod), ("test_rest", test_rest)) if ex)
                       + "".join(f" | {m} {x:.4f}" for m, x in res["select"].items()))
            if at_step == 0:
                zero_shot = res   # шаг 0 — планка «релиз без обучения», в best/ не идёт
            elif not math.isnan(sel) and sel > best["value"]:
                best = {"value": sel, "step": at_step, "val": res["val@0.5"], "val_thr": res["val@thr"],
                        "test": res["test@0.5"], "test_thr": res["test@thr"], "threshold": thr,
                        "val_prod": res.get("val_prod@0.5"), "val_prod_thr": res.get("val_prod@thr"),
                        "threshold_prod": res.get("threshold_prod"), "dev": res.get("dev@0.5"),
                        "dev_thr": res.get("dev@thr"), "test_report": res.get("test_report@0.5"),
                        "test_report_thr": res.get("test_report@thr"), "test_prod": res.get("test_prod@0.5"),
                        "test_prod_thr": res.get("test_prod@thr"), "test_rest": res.get("test_rest@0.5"),
                        "test_rest_thr": res.get("test_rest@thr"), "select": res["select"]}
                improved[0] = True
        # broadcast_object_list: рассылает список питоновских объектов с ранга src=0 всем остальным —
        # на них improved перезаписывается на месте значением rank 0. Нужно, потому что метрики
        # (и решение «пишем best/») есть только на rank 0, а сохранение ниже — коллективное, и в ветку
        # if improved[0] должны зайти все ранги одинаково, иначе одни ждут других и job зависает.
        dist.broadcast_object_list(improved, src=0)
        if improved[0]:  # коллектив: собрать полные веса на rank 0 и записать релиз
            t = time.time()
            # MD.full_trainable_state: по каждому обучаемому параметру all_gather шардов со всех GPU;
            # полный fp32-тензор копируется в RAM только на rank 0 (~28 ГБ), остальные получают {}.
            # Коллектив — вызывают все ранги.
            state = MD.full_trainable_state(model)
            if rank == 0:
                meta = {"schema": schema, "question": cfg.question.as_request_question(),
                        "max_state_tokens": dc.max_state_tokens, "max_length": dc.max_length,
                        "threshold": best["threshold"]}
                # MD.export_release (только rank 0): каталог релиза в формате исходного clef-flash —
                # обученные тензоры заменяют исходные в тех же safetensors-шардах (в bf16), остальное
                # (визуальная башня, embed, lm_head, конфиги, токенизатор) копируется; meta -> decision_model.json.
                # Пишется в best.tmp и переименовывается в best/, так что недописанный best/ не появится.
                MD.export_release(model_path, out_dir / "best", state, meta)
                log0(rank, f"best/ <- шаг {at_step} ({tc.select_metric} {best['value']:.4f}) за {time.time() - t:.0f}s")
            del state
        # barrier: каждый ранг ждёт здесь, пока до этой точки не дойдут все. Rank 0 мог долго писать
        # best/ на диск — остальные не уходят в следующий шаг обучения раньше него
        # (иначе их коллективы FSDP висели бы в ожидании rank 0 и могли упасть по NCCL-таймауту).
        dist.barrier()

    if step == 0:
        run_eval(0)  # zero-shot планка: релиз как есть, тот же вопрос

    # --- цикл обучения
    t_log = time.time()
    while step < total:
        epoch, it = divmod(step, batches.steps_per_epoch)
        micro = batches.step(epoch, it)        # микро-батчи этого ранга: GA списков по micro_batch задач
        t_step = time.time()
        # счётчики шага (складываются по рангам all_reduce): loss*n, n, верных, токенов, токенов с паддингом,
        # взвешенный loss*n, loss*n прод-корзины, n прод-корзины
        stats = torch.zeros(8, device=device)
        for k, mb in enumerate(micro):
            # при GA > 1 градиенты копятся локально; reduce-scatter между GPU — только на последнем микро-батче
            model.set_requires_gradient_sync(k == len(micro) - 1)
            logits = logits_of(model, clef, mb, pad_id, device)       # [b, 2]
            y = D.targets(mb, device)                                  # [b]: 1 — решит, 0 — нет
            per = F.cross_entropy(logits, y, reduction="none")         # [b]: CE_i = −log softmax(z_i)[y_i]
            w = torch.tensor([wmap.get(e.bench, 1.0) / w_mean for e in mb], device=device)  # [b]: w_b / w̄
            loss = (per * w).mean()                                    # среднее по микро-батчу
            # / GA: сумма по микро-батчам = среднее по задачам ранга; FSDP усредняет ранги -> среднее по 32 задачам
            (loss / len(micro)).backward()
            per_l = per.detach().tolist()
            is_prod = [e.bench == pb for e in mb]
            stats += torch.tensor([sum(per_l), len(mb), (logits.argmax(-1) == y).sum().item(),
                                   sum(e.length for e in mb), len(mb) * max(e.length for e in mb),
                                   loss.item() * len(mb), sum(l for l, q in zip(per_l, is_prod) if q),
                                   sum(is_prod)], device=device)
        # MD.grad_norm_clip: общая L2-норма градиента по всем параметрам и всем GPU (внутри — all_reduce
        # суммы квадратов по шардам); если > max_grad_norm, все градиенты делятся на норму/max. Возвращает
        # норму до обрезки.
        gnorm = MD.grad_norm_clip(model, tc.max_grad_norm)
        opt.step()                                            # каждый ранг обновляет свою 1/world весов
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        # all_reduce: поэлементно складывает тензор stats по всем рангам (op по умолчанию — SUM)
        # и кладёт результат на место в stats на КАЖДОМ ранге. Тензор должен лежать на GPU (NCCL).
        # Так loss/accuracy в логах считаются по глобальному батчу, а не по доле одного ранга.
        dist.all_reduce(stats)
        dt = time.time() - t_step
        if step % tc.log_steps == 0 or step == total:
            rec = {"step": step, "epoch": round(step / batches.steps_per_epoch, 3),
                   "loss": stats[0].item() / stats[1].item(), "accuracy": stats[2].item() / stats[1].item(),
                   "loss_weighted": stats[5].item() / stats[1].item(),
                   "loss_prod": stats[6].item() / stats[7].item() if stats[7].item() else None,
                   "grad_norm": gnorm, **{f"lr_{g['name']}": lr for g, lr in zip(opt.param_groups, sched.get_last_lr())
                                         if not g["name"].endswith("_no_decay")},
                   "step_s": dt, "tokens_per_s": stats[3].item() / dt,
                   "padding": 1 - stats[3].item() / stats[4].item(),   # доля токенов-заполнителей в микро-батчах
                   "maxmem_gib": torch.cuda.max_memory_allocated(device) / 2**30,
                   "reserved_gib": torch.cuda.memory_reserved(device) / 2**30}
            if rank == 0:
                with open(out_dir / "train_log.jsonl", "a") as f:
                    f.write(json.dumps(rec) + "\n")
            log0(rank, f"step {step}/{total} ep {rec['epoch']:.2f} loss {rec['loss']:.4f} acc {rec['accuracy']:.3f} "
                       f"gnorm {gnorm:.3f} lr {rec.get('lr_backbone', 0):.2e}/{rec.get('lr_head', 0):.2e} {dt:.2f}s "
                       f"{rec['tokens_per_s']:.0f} tok/s pad {rec['padding']:.2f} maxmem {rec['maxmem_gib']:.1f}GiB "
                       f"[{time.time() - t_log:.0f}s]")
        if step % tc.eval_steps == 0 or step == total:
            run_eval(step)
        if tc.save_steps and step % tc.save_steps == 0 and step < total:
            # MD.save_checkpoint: checkpoint-<step>/ для продолжения после падения. Каждый ранг пишет свои
            # шарды весов и Adam (torch.distributed.checkpoint) в .tmp; rank 0 добавляет расписание LR и
            # trainer_state.json (позиция) и переименовывает. Старые чекпойнты сверх save_total_limit удаляет.
            # Коллектив (внутри barrier).
            MD.save_checkpoint(model, opt, sched, out_dir,
                               {"step": step, "world": world, "best": best, "zero_shot": zero_shot},
                               tc.save_total_limit, rank)

    if rank == 0:
        summary = {"run_name": cfg.output.run_name, "steps": total, "world": world, "best": best,
                   "zero_shot": zero_shot, "wall_s": time.time() - t0}
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
        log0(rank, f"готово за {time.time() - t0:.0f}s: best шаг {best['step']} {tc.select_metric} "
                   f"{best['value']:.4f} -> {out_dir}/best")
    # Wait for rank zero to finish writing the summary.
    # чтобы никто не закрыл группу, пока другие ещё в работе.
    dist.barrier()
    # destroy_process_group: закрывает группу и освобождает NCCL-коммуникаторы/ресурсы.
    # Без этого PyTorch печатает предупреждение об утечке, а выход процесса может подвиснуть.
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
