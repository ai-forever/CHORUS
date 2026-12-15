"""Router model: fine-tuned clef-flash (Qwen3.5-9B + joint schema head).

It reads the task text together with the question "will the small model solve the task on the first try" and outputs
the probability of the answer "yes": ``p_small_solves``.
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
    """Shorten the text to ``budget`` tokens: the first 2/3 and the last 1/3, the middle is cut out (as in training)."""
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
            # without GPU kernels for linear attention: transformers uses the reference torch implementation
            sys.modules.setdefault("fla", None)
            sys.modules.setdefault("causal_conv1d", None)
        from safetensors.torch import load_file
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_dir = Path(model_dir or checkpoint_dir())
        if not (model_dir / "decision_model.json").is_file():
            raise FileNotFoundError(f"{model_dir}: no router weights; see router/README.md, \"Weights\"")
        self.dtype = getattr(torch, dtype or os.environ.get("ROUTER_DTYPE") or "bfloat16")
        self.batch_size = int(os.environ.get("ROUTER_BATCH_SIZE", 8))
        self.meta = json.loads((model_dir / "decision_model.json").read_text())
        self.schema = self.meta["schema"]                          # the training question (in Russian), must not be changed
        self.max_task_tokens = int(self.meta["max_state_tokens"])  # 12,288 tokens of task text
        self.max_length = int(self.meta["max_length"])             # 16,384: the limit for the whole input
        self.threshold = float(self.meta["threshold"])             # threshold by f1_macro on validation

        self.tok = AutoTokenizer.from_pretrained(str(model_dir))
        backbone, info = AutoModelForCausalLM.from_pretrained(
            str(model_dir), dtype=self.dtype, attn_implementation=os.environ.get("ROUTER_ATTN", "sdpa"),
            output_loading_info=True)
        if info.get("missing_keys"):
            raise RuntimeError(f"{model_dir}: backbone weights not loaded: {list(info['missing_keys'])[:8]}")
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
            out["warning"] = (f"the task is longer than {self.max_task_tokens} tokens ({n_in}): the beginning "
                              f"and the end were read, the middle ({n_in - self.max_task_tokens} tokens) was cut out")
        return enc, out

    @torch.inference_mode()
    def read_many(self, items):
        """[(text, schema)] → [{probs: {question_id: {option_id: p}}, ...}]; batches of tasks of similar length."""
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
