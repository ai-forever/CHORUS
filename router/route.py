"""lite / hard decision by ``p_small_solves`` and extraction of the task text from a dialog."""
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
    """p ≥ threshold → lite, otherwise hard. The threshold comes from router.json, or from the model weights if it is null there."""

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
    """Task text from an OpenAI dialog: user messages before the first assistant answer, joined with a blank line.

    The system prompt, tool schemas, assistant answers and everything after them are not included: the model
    was trained only on the user's initial request."""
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
