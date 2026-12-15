"""Модель роутера: дообученная clef-flash (Qwen3.5-9B + joint schema head).

Читает текст задачи вместе с вопросом «решит ли малая модель задачу с первой попытки» и выдаёт
вероятность ответа «да»: ``p_small_solves``.
"""
import json
import os
import sys
import threading
from pathlib import Path

import torch

from .. import clef
from ..route import checkpoint_dir


def clip_state(tokenizer, text, budget):
    """Укорачивает текст до ``budget`` токенов: первые 2/3 и последняя 1/3, середина вырезается (как на обучении)."""
    ids = tokenizer(text, add_special_tokens=False).input_ids
    if len(ids) <= budget:
        return text
    head = budget * 2 // 3
    return (tokenizer.decode(ids[:head]) + f"\n[... {len(ids) - budget} tokens omitted ...]\n"
            + tokenizer.decode(ids[-(budget - head):]))


class RouterModel:
    """``score_many(texts)`` → ``[{p_small_solves, n_tokens, n_tokens_used, truncated, ...}]``."""

    def __init__(self, device=None, dtype=None, model_dir=None):
        self.device = device or os.environ.get("ROUTER_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device == "cpu":
            # без GPU-ядер линейного внимания: transformers возьмёт эталонную реализацию на torch
            sys.modules.setdefault("fla", None)
            sys.modules.setdefault("causal_conv1d", None)
        from safetensors.torch import load_file
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_dir = Path(model_dir or checkpoint_dir())
        if not (model_dir / "decision_model.json").is_file():
            raise FileNotFoundError(f"{model_dir}: нет весов роутера — см. router/README.md, «Веса»")
        self.dtype = getattr(torch, dtype or os.environ.get("ROUTER_DTYPE") or "bfloat16")
        self.batch_size = int(os.environ.get("ROUTER_BATCH_SIZE", 8))
        self.meta = json.loads((model_dir / "decision_model.json").read_text())
        self.schema = self.meta["schema"]                          # вопрос обучения, менять нельзя
        self.max_task_tokens = int(self.meta["max_state_tokens"])  # 12 288 токенов текста задачи
        self.max_length = int(self.meta["max_length"])             # 16 384 — предел всего входа
        self.threshold = float(self.meta["threshold"])             # порог по f1_macro на валидации

        self.tok = AutoTokenizer.from_pretrained(str(model_dir))
        backbone, info = AutoModelForCausalLM.from_pretrained(
            str(model_dir), dtype=self.dtype, attn_implementation=os.environ.get("ROUTER_ATTN", "sdpa"),
            output_loading_info=True)
        if info.get("missing_keys"):
            raise RuntimeError(f"{model_dir}: не загружены веса бэкбона: {list(info['missing_keys'])[:8]}")
        backbone.config.use_cache = False
        head = clef.JointSchemaHead(**json.loads((model_dir / "joint_head_config.json").read_text()))
        head.load_state_dict(load_file(model_dir / "joint_head.safetensors"), strict=True)
        self.model = clef.ClefModel(backbone, head).to(device=self.device, dtype=self.dtype).eval()
        self.lock = threading.Lock()

    def _prepare(self, text, schema):
        n_in = len(self.tok(text, add_special_tokens=False).input_ids)
        truncated = n_in > self.max_task_tokens
        state = clip_state(self.tok, text, self.max_task_tokens)
        enc = clef.encode_record(self.tok, {"state": state, "questions": schema}, max_length=self.max_length)
        out = dict(n_tokens=n_in, n_tokens_used=min(n_in, self.max_task_tokens),
                   max_task_tokens=self.max_task_tokens, truncated=truncated, input_tokens=len(enc.input_ids))
        if truncated:
            out["warning"] = (f"задача длиннее {self.max_task_tokens} токенов ({n_in}): прочитаны начало "
                              f"и конец, середина ({n_in - self.max_task_tokens} токенов) вырезана")
        return enc, out

    @torch.inference_mode()
    def read_many(self, items):
        """[(text, schema)] → [{probs: {question_id: {option_id: p}}, ...}]; батчи из задач близкой длины."""
        prepared = [self._prepare(text, schema) for text, schema in items]
        order = sorted(range(len(items)), key=lambda i: -len(prepared[i][0].input_ids))
        res = [None] * len(items)
        with self.lock:
            for b in range(0, len(order), self.batch_size):
                idx = order[b:b + self.batch_size]
                encs = [prepared[i][0] for i in idx]
                batch = clef.collate_records(encs, self.tok.pad_token_id, torch.device(self.device))
                for i, e, rec in zip(idx, encs, self.model(batch)):
                    probs = {q.question_id: dict(zip(q.option_ids, lg.float().softmax(-1).tolist()))
                             for q, lg in zip(e.questions, rec)}
                    res[i] = dict(probs=probs, **prepared[i][1])
        return res

    def score_many(self, texts):
        out = []
        for r in self.read_many([(t, self.schema) for t in texts]):
            p = r.pop("probs")["0"]["true"]
            r.pop("input_tokens")
            out.append(dict(p_small_solves=p, **r))
        return out

    def score(self, text):
        return self.score_many([text])[0]
