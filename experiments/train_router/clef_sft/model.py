"""Модель: backbone Qwen3.5-9B (только текст) + голова JointSchemaHead релиза; FSDP2, чекпойнты, экспорт релиза.

Раскладка на обучении (все ранги — data parallel, веса шардированы FSDP2; подробно — TRAINING.md, «FSDP2»):
  * каждый decoder layer — свой юнит fully_shard: его веса собираются целиком только на время его forward/backward;
  * корневой юнит — ClefModel: всё, что не попало в слои, то есть финальная норма и голова;
  * embed_tokens и lm_head заморожены и НЕ шардируются (ignored_params): bf16-копия по ~2 ГБ на каждой GPU.
    Голова читает строки lm_head.weight[token_ids вариантов] вне forward какого-либо юнита — шардированный
    тензор там был бы лишь 1/world частью. LM-лосса нет, учить их незачем;
  * визуальная башня не грузится (text-only класс), в релиз копируется из исходного чекпойнта без изменений.
Обучаемые веса хранятся в fp32 (мастер-копия), forward/backward — в bf16, reduce-scatter градиентов — в fp32.

Релиз (best/) — каталог того же формата, что Cloudflare/clef-flash: config.json + model-*.safetensors (те же имена
тензоров и шарды) + joint_head.safetensors + joint_head_config.json + joint_schema_model.py + токенизатор.
Его читают load_release_model из релиза, vLLM (ClefFlashForJointSchema, /v1/decisions) и SGLang.
"""
import json
import os
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn

HEAD_FILE = "joint_head.safetensors"   # веса головы в релизе лежат отдельно от весов backbone


def load_clef(model_path: Path, clef, attn_implementation: str):
    """ClefModel на CPU: backbone в bf16, голова в fp32. Проверяет, что все веса текстовой модели загружены.

    AutoModelForCausalLM даёт текстовую Qwen3.5 (без визуальной башни): ~9.0B параметров в bf16 ≈ 18 ГБ RAM.
    clef — модуль joint_schema_model.py релиза (clef_code.load_module): из него JointSchemaHead и ClefModel.
    """
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM

    backbone, info = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, attn_implementation=attn_implementation, output_loading_info=True)
    missing = [k for k in info.get("missing_keys", [])]
    if missing:
        raise RuntimeError(f"{model_path}: не загружены веса бэкбона: {missing[:8]}")
    backbone.config.use_cache = False   # KV-кэш нужен только для генерации; на обучении — лишняя память
    head_cfg = json.loads((model_path / "joint_head_config.json").read_text())  # hidden 4096, width 1024, ...
    head = clef.JointSchemaHead(**head_cfg)
    head.load_state_dict(load_file(model_path / HEAD_FILE), strict=True)
    return clef.ClefModel(backbone, head.float())


def _text_model(model) -> nn.Module:
    """Qwen3_5TextModel: embed_tokens, layers (32 decoder layers), norm (финальная RMSNorm)."""
    return model.language_model.model


def param_groups(model, backbone_lr: float, head_lr: float, weight_decay: float) -> List[Dict]:
    """Группы AdamW: (backbone | голова) × (с weight decay | без). У каждой группы свой LR и decay.

    Decay — только у матриц (ndim ≥ 2). Без decay — нормы, смещения, скаляры головы, A_log / dt_bias Gated
    DeltaNet: их уменьшение к нулю меняет поведение слоя, а не регуляризует его. name нужен для логов lr.
    """
    groups = {(h, d): [] for h in (False, True) for d in (False, True)}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        groups[(name.startswith("head."), p.ndim >= 2 and "embedding" not in name)].append(p)
    out = []
    for (is_head, decay), ps in groups.items():
        if ps:
            out.append({"params": ps, "lr": head_lr if is_head else backbone_lr,
                        "weight_decay": weight_decay if decay else 0.0,
                        "name": f"{'head' if is_head else 'backbone'}{'' if decay else '_no_decay'}"})
    return out


def vectorize_scalars(module: nn.Module) -> List[str]:
    """Скалярные параметры (форма ()) -> форма (1,): fully_shard скаляры не принимает.

    В голове это prior_logit_scale, joint_logit_scale, residual_gate. Они участвуют только в поэлементных
    умножениях с broadcast, поэтому forward не меняется (tests/test_cpu.py: test_vectorize_scalars). Обратно
    в форму () — в export_release, по форме тензора исходного релиза.
    """
    names = []
    for name, p in list(module.named_parameters()):
        if p.dim() == 0:
            owner, _, attr = name.rpartition(".")            # "head.residual_gate" -> ("head", "residual_gate")
            sub = module.get_submodule(owner) if owner else module
            setattr(sub, attr, nn.Parameter(p.data.reshape(1), requires_grad=p.requires_grad))
            names.append(name)
    return names


def shard(model, device: torch.device, backbone: str, gradient_checkpointing: bool) -> Tuple[int, int]:
    """Замораживает лишнее, переводит обучаемое в fp32 и шардирует FSDP2. Возвращает (обучаемых, всего) параметров.

    backbone="full": учатся 32 слоя + финальная норма + голова (7.04B); "frozen": только голова (122M).
    """
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    lm = model.language_model
    text = _text_model(model)
    for p in model.parameters():
        p.requires_grad_(False)
    trainable_modules = [model.head] + ([text.layers, text.norm] if backbone == "full" else [])
    for m in trainable_modules:
        for p in m.parameters():
            p.requires_grad_(True)
            p.data = p.data.float()   # мастер-копия обучаемых весов в fp32: шаг Adam ~1e-5 от веса bf16 бы съел
    vectorize_scalars(model)          # до fully_shard: скаляры он не принимает
    if backbone == "full" and gradient_checkpointing:
        # от forward каждого слоя хранится только вход [B, L, 4096], остальное пересчитывается в backward
        lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(device)                  # пока целиком на каждой GPU; fully_shard ниже оставит каждой её 1/world

    mesh = init_device_mesh("cuda", (dist.get_world_size(),))   # одна ось: все GPU делят каждый юнит поровну
    # вычисления в bf16 (FSDP собирает юнит сразу в bf16), усреднение градиентов между GPU — в fp32
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    ignored = {p for p in model.parameters() if not p.requires_grad}  # embed, lm_head (+ весь backbone при frozen)
    if backbone == "full":
        for layer in text.layers:
            # юнит = слой (210–218M параметров): all-gather перед forward слоя, освобождение сразу после
            fully_shard(layer, mesh=mesh, mp_policy=mp, reshard_after_forward=True)
    # корневой юнит: все параметры, не попавшие в слои и не ignored, — финальная норма и голова
    fully_shard(model, mesh=mesh, mp_policy=mp, ignored_params=ignored)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)  # numel DTensor = полный размер
    n_all = sum(p.numel() for p in model.parameters())
    return n_train, n_all


def grad_norm_clip(model, max_norm: float) -> float:
    """Обрезает градиент по общей L2-норме и возвращает норму до обрезки (по всем GPU, не по своему шарду)."""
    params = [p for p in model.parameters() if p.grad is not None]
    norm = torch.nn.utils.clip_grad_norm_(params, max_norm if max_norm > 0 else float("inf"))
    if hasattr(norm, "full_tensor"):   # у шардированных параметров норма — DTensor; full_tensor() — обычное число
        norm = norm.full_tensor()
    return float(norm)


# ---------------------------------------------------------------- чекпойнты для возобновления (DCP, шардированно)

def _dcp_state(model, opt):
    """Шардированные state dict модели и Adam (каждый ранг — свою часть); замороженные веса не сохраняются."""
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_state_dict

    msd, osd = get_state_dict(model, opt, options=StateDictOptions(ignore_frozen_params=True))
    return {"model": msd, "optim": osd}


def save_checkpoint(model, opt, sched, out_dir: Path, pos: Dict, keep: int, rank: int) -> None:
    """checkpoint-<step>/ атомарно: все ранги пишут свои шарды в .tmp, rank 0 последним кладёт trainer_state.json
    и переименовывает. Каталог без trainer_state.json (упали посередине записи) считается недописанным.

    pos — позиция обучения: step, world, best (лучший шаг и метрики), zero_shot. keep — сколько последних хранить.
    """
    import torch.distributed.checkpoint as dcp

    final = out_dir / f"checkpoint-{pos['step']}"
    tmp = out_dir / f"checkpoint-{pos['step']}.tmp"
    if rank == 0:
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
    dist.barrier()                                     # каталог создан до того, как в него пишут остальные
    dcp.save(_dcp_state(model, opt), checkpoint_id=str(tmp))
    dist.barrier()                                     # все шарды записаны
    if rank == 0:
        torch.save(sched.state_dict(), tmp / "scheduler.pt")
        (tmp / "trainer_state.json").write_text(json.dumps(pos, indent=1))
        shutil.rmtree(final, ignore_errors=True)
        os.rename(tmp, final)
        done = sorted((int(p.name.split("-")[1]), p) for p in out_dir.glob("checkpoint-*")
                      if p.name.split("-")[1].isdigit() and (p / "trainer_state.json").exists())
        for _, p in done[:-keep] if keep > 0 else []:  # старые целые чекпойнты, кроме keep последних
            shutil.rmtree(p, ignore_errors=True)
    dist.barrier()


def find_checkpoint(out_dir: Path, rank: int):
    """Последний целый checkpoint-N (с trainer_state.json) или None. Ищет rank 0, остальным рассылает путь."""
    found = [None]
    if rank == 0 and out_dir.is_dir():
        steps = [int(p.name.split("-")[1]) for p in out_dir.glob("checkpoint-*")
                 if p.name.split("-")[1].isdigit() and (p / "trainer_state.json").exists()]
        if steps:
            found[0] = str(out_dir / f"checkpoint-{max(steps)}")
    dist.broadcast_object_list(found, src=0)
    return Path(found[0]) if found[0] else None


def load_checkpoint(model, opt, sched, ckpt: Path, world: int) -> Dict:
    """Загружает веса, Adam и расписание LR из checkpoint-N; возвращает позицию (step, best, zero_shot).

    Число GPU должно совпадать с моментом сохранения: от него зависит раздача задач по рангам (TrainBatches).
    """
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import StateDictOptions, set_state_dict

    pos = json.loads((ckpt / "trainer_state.json").read_text())
    if pos["world"] != world:
        raise RuntimeError(f"{ckpt}: сохранён при world={pos['world']}, сейчас {world}")
    # 1) «Форма» для чтения: get_state_dict(model, opt) на каждом ранге.
    #    state у каждого ранга СВОЙ: это отдельный объект в памяти своего процесса (8 процессов — 8 state).
    #    Одинаковы ключи, глобальные формы, dtype, placements и значения step / param_groups (у каждого своя копия);
    #    различаются локальные куски to_local() — у каждого ранга его строки. Общего state на все GPU нет:
    #    его роль играют файлы чекпойнта (каждый ранг пишет свой state в свой __R_0.distcp и читает обратно).
    #    model: {"language_model.model.layers.5.mlp.up_proj.weight": DTensor[12288, 4096] (шард [1536, 4096]), ...}
    #           — те же DTensor, что параметры модели (общая память); пока в них исходные веса clef-flash.
    #    optim: {"state": {"<имя>": {"step", "exp_avg", "exp_avg_sq"}}, "param_groups": [...]} — ключи по ИМЕНАМ
    #           параметров, а не по номерам, как в обычном opt.state_dict().
    #    У свежего AdamW m и v ещё нет (создаются на первом step), поэтому get_state_dict вызывает
    #    _init_optim_state: grad = 0, lr = 0, opt.step(), zero_grad — m, v появляются нулями (step = 1), веса не
    #    сдвигаются. Итого здесь state — заготовка: верные ключи, формы, шарды и dtype, но значения — исходные
    #    веса и нулевой Adam; dcp.load ниже перезапишет их числами из чекпойнта.
    #    Замороженных embed_tokens / lm_head в словаре нет (ignore_frozen_params=True).
    state = _dcp_state(model, opt)
    #    Формы: каждое значение — DTensor и несёт обе сразу. На rank 1 для up_proj.weight:
    #      t.shape = [12288, 4096] (глобальная, одна на всех), t.to_local().shape = [1536, 4096] (кусок ранга),
    #      placements = (Shard(0),), mesh из 8 GPU -> у rank 1 строки 1536–3071 глобального тензора.
    # 2) Чтение на место — сопоставление по ГЛОБАЛЬНЫМ координатам, запись в ЛОКАЛЬНЫЙ кусок:
    #    - ранг вычисляет свою область в глобальном тензоре (rank 1: смещение [1536, 0], размер [1536, 4096]);
    #    - в .metadata сохранённые куски тоже записаны глобальными смещениями
    #      («строки 0–1535 -> __0_0.distcp», «1536–3071 -> __1_0.distcp», ...);
    #    - DCP берёт сохранённые куски, пересекающиеся с областью ранга, читает пересечения из их файлов
    #      и кладёт в to_local(). При том же world пересечение ровно одно (rank 1 читает только __1_0.distcp);
    #      при world=4 у rank 1 была бы область 3072–6143 из двух файлов (__2_0, __3_0) — перешардирование.
    #    После этого в state — веса, m, v и step из чекпойнта.
    dcp.load(state, checkpoint_id=str(ckpt))
    # 3) Перенести прочитанное в модель и оптимизатор — локально, шард в шард, без коммуникации между GPU
    #    (раскладки state и модели совпадают: Shard(0) на той же mesh).
    #    Модель: model.load_state_dict -> param.copy_(значение) для каждого параметра, DTensor -> DTensor = copy_
    #    локального куска [1536, 4096] в локальный кусок. Значения state["model"] и так делят память с параметрами,
    #    так что это копирование «в себя».
    #    Оптимизатор: ключи «имя параметра» переводятся обратно в номера, opt.load_state_dict кладёт m, v, step
    #    в opt.state (через .to(dtype, device) параметра; при тех же dtype и device копии нет — тот же тензор).
    #    Без этого шага m, v, step остались бы только в словаре state.
    #    strict=False: замороженных embed_tokens / lm_head в чекпойнте нет (ignore_frozen_params), а strict-загрузка
    #    модели требует все ключи. Вместо strict проверяем сами (шаг 4).
    res = set_state_dict(model, opt, model_state_dict=state["model"], optim_state_dict=state["optim"],
                         options=StateDictOptions(ignore_frozen_params=True, strict=False))
    # 4) Не хватать может только замороженных. Нет обучаемого или есть лишние ключи — чекпойнт от другой модели.
    frozen = {n for n, p in model.named_parameters() if not p.requires_grad}
    bad_missing = sorted(set(res.missing_keys) - frozen)
    if bad_missing or res.unexpected_keys:
        raise RuntimeError(f"{ckpt}: не загружены {bad_missing[:8]}, лишние {list(res.unexpected_keys)[:8]}")
    # 5) Расписание LR: один файл на всех (last_epoch, base_lrs, _last_lr одинаковы на всех рангах);
    #    сама lr_lambda не сохраняется — её заново строит train.py, из файла берётся только позиция.
    sched.load_state_dict(torch.load(ckpt / "scheduler.pt", weights_only=False))
    return pos                                # step, best, zero_shot — откуда продолжать


# ---------------------------------------------------------------- экспорт релиза (формат Cloudflare/clef-flash)

def full_trainable_state(model) -> Dict[str, torch.Tensor]:
    """Полные обучаемые веса (fp32, на CPU) на rank 0: каждый тензор собирается из шардов всех GPU.
    Коллективная операция — вызывать на всех рангах. Пик RAM на rank 0 — ~28 ГБ (7.04B × 4 Б).

    Возвращает обычный dict {имя параметра ClefModel: torch.Tensor}. На rank 0 тензоры — НЕ DTensor, полной
    (глобальной) формы, fp32, на CPU; на остальных рангах — пустой dict {}. Пример на rank 0:

        {"language_model.model.layers.0.mlp.up_proj.weight":     tensor[12288, 4096] fp32 cpu,
         "language_model.model.layers.0.input_layernorm.weight": tensor[4096],
         ...                                                     # все 32 слоя
         "language_model.model.norm.weight":                     tensor[4096],
         "head.<...>":                                           tensor[...],   # joint-голова, 122 тензора
         "head.residual_gate":                                   tensor[1]}     # скаляры ещё в форме (1,)

    embed_tokens и lm_head нет (ignore_frozen_params). Имена — как в model.named_parameters() без обёрток FSDP.
    """
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

    # По одному параметру, в одном порядке на всех рангах:
    #   DTensor.redistribute(Shard(0) -> Replicate()) = all_gather: каждый ранг отдаёт свой шард ВСЕМ остальным
    #   и получает полный fp32-тензор на свою GPU (rank 0 — не единственный получатель, это не gather);
    #   cpu_offload + full_state_dict -> ranks_only=(0,): rank 0 копирует полный тензор в CPU и кладёт в словарь,
    #   остальные выбрасывают его сразу. На GPU одновременно живёт один полный тензор (≤ ~200 МБ).
    # Итог: rank 0 — {имя: полный fp32 тензор на CPU} (~28 ГБ), остальные ранги — {}.
    return get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True,
                                                                ignore_frozen_params=True))


def _ckpt_key(name: str) -> str:
    """Имя параметра ClefModel (text-only backbone) -> имя тензора в чекпойнте релиза (мультимодальная обёртка).

    language_model.model.layers.0.mlp... -> model.language_model.layers.0.mlp...;  language_model.lm_head -> lm_head.
    """
    if name.startswith("language_model.model."):
        return "model.language_model." + name[len("language_model.model."):]
    if name.startswith("language_model."):
        return name[len("language_model."):]
    raise KeyError(name)


def export_release(src: Path, dst: Path, state: Dict[str, torch.Tensor], meta: Dict) -> None:
    """Rank 0: каталог релиза в dst. Обученные тензоры заменяют исходные в тех же шардах (в dtype исходника, bf16),
    остальные (визуальная башня, embed, lm_head) копируются как есть. meta -> decision_model.json.
    Пишется в dst.tmp и переименовывается: недописанный best/ не появится.

    src — исходный релиз (clef-flash), state — результат full_trainable_state (rank 0: полные fp32-тензоры на CPU).
    Пайплайн:
      1. state делится на две части:
         head — ключи "head.*" без префикса (joint-голова, 122 тензора);
         body — остальное (32 слоя + norm), имена через _ckpt_key переводятся в формат релиза:
                language_model.model.layers.0.mlp.up_proj.weight -> model.language_model.layers.0.mlp.up_proj.weight.
      2. Проверка: каждый ключ body должен быть в model.safetensors.index.json исходника (иначе — другая модель).
      3. Backbone: для каждого из 4 файлов model-0000k-of-00004.safetensors читаются все тензоры исходника;
         обученные (есть в body) заменяются на body[k].to(bf16), остальные (embed, lm_head, визуальная башня)
         берутся как есть. Файл пишется с тем же именем и теми же ключами — index.json остаётся верным.
      4. Голова: ключи и число элементов сверяются с исходным joint_head.safetensors; каждый тензор -> bf16
         и reshape в форму исходника (скаляры (1,) -> (), обратно к vectorize_scalars); пишется joint_head.safetensors.
      5. Все не-safetensors файлы исходника копируются (config.json, index.json, токенизатор, joint_schema_model.py,
         joint_head_config.json, ...); meta -> decision_model.json.
      6. Старый dst удаляется, dst.tmp переименовывается в dst.
    """
    from safetensors import safe_open
    from safetensors.torch import save_file

    tmp = dst.with_name(dst.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    head = {k[len("head."):]: v for k, v in state.items() if k.startswith("head.")}
    body = {_ckpt_key(k): v for k, v in state.items() if not k.startswith("head.")}
    index = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]  # тензор -> файл шарда
    unknown = sorted(set(body) - set(index))
    if unknown:
        raise RuntimeError(f"экспорт: тензоров нет в исходном чекпойнте: {unknown[:8]}")
    for shard_name in sorted(set(index.values())):            # 4 файла model-0000k-of-00004.safetensors
        tensors = {}
        with safe_open(src / shard_name, framework="pt") as f:
            for k in f.keys():
                t = f.get_tensor(k)
                tensors[k] = body[k].to(t.dtype).contiguous() if k in body else t
        save_file(tensors, tmp / shard_name, metadata={"format": "pt"})
    with safe_open(src / HEAD_FILE, framework="pt") as f:
        ref = {k: f.get_tensor(k) for k in f.keys()}
    if set(ref) != set(head):
        raise RuntimeError(f"экспорт: ключи головы не совпали: {sorted(set(ref) ^ set(head))[:8]}")
    bad = [k for k in ref if head[k].numel() != ref[k].numel()]
    if bad:
        raise RuntimeError(f"экспорт: размеры тензоров головы не совпали: {bad[:8]}")
    # reshape: скаляры головы на обучении — (1,), в релизе — () (vectorize_scalars)
    save_file({k: head[k].to(ref[k].dtype).reshape(ref[k].shape).contiguous() for k in ref}, tmp / HEAD_FILE,
              metadata={"format": "pt"})
    for p in src.iterdir():   # config, токенизатор, joint_schema_model.py, joint_head_config.json, ...
        if p.is_file() and not p.name.endswith(".safetensors"):
            shutil.copy2(p, tmp / p.name)
    (tmp / "decision_model.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    shutil.rmtree(dst, ignore_errors=True)
    os.rename(tmp, dst)
