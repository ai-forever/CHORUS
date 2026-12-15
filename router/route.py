"""按 ``p_small_solves`` 做 lite / hard 决策，并从对话中提取任务文本。"""
import json
import os
from pathlib import Path

DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[1] / "checkpoints" / "chorus-router"
DEFAULT_CONFIG = Path(__file__).resolve().parent / "config" / "router.json"


def checkpoint_dir() -> Path:
    return Path(os.environ.get("ROUTER_CHECKPOINT") or DEFAULT_CHECKPOINT)


def config_path() -> Path:
    return Path(os.environ.get("ROUTER_CONFIG") or DEFAULT_CONFIG)


class Router:
    """p ≥ 阈值 → lite，否则 hard。阈值取自 router.json；若其中为 null，则取自模型权重。"""

    def __init__(self, default_threshold, path=None):
        path = Path(path or config_path())
        c = json.loads(path.read_text())
        self.models = {k: v["name"] for k, v in c["models"].items()}
        custom = c.get("threshold")
        self.threshold = float(custom) if custom is not None else float(default_threshold)
        self.threshold_source = path.name if custom is not None else "decision_model.json"

    def decide(self, p_small_solves):
        route = "lite" if p_small_solves >= self.threshold else "hard"
        return dict(route=route, model=self.models[route], threshold=self.threshold)

    def info(self):
        return dict(models=self.models, threshold=self.threshold, threshold_source=self.threshold_source)


def task_text(messages):
    """从 OpenAI 对话中提取任务文本：第一个 assistant 回答之前的 user 消息，用空行连接。

    system 提示词、工具 schema、assistant 回答及其之后的所有内容都不包括在内：模型
    只在用户的初始请求上训练过。"""
    def text_of(c):
        if isinstance(c, str):
            return c
        if isinstance(c, list):
            return "\n".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)
        return "" if c is None else json.dumps(c, ensure_ascii=False)

    users = []
    for m in messages:
        if m.get("role") == "assistant":
            break
        if m.get("role") == "user":
            users.append(text_of(m.get("content")))
    return "\n\n".join(u for u in users if u)
