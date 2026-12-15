"""Router HTTP service: ``POST /route``, ``GET /health``.

    uvicorn router.hf.server:app --host 0.0.0.0 --port 8000
"""
import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .model import RouterModel
from ..route import Router, task_text

log = logging.getLogger("uvicorn.error")
model = None  # loaded at service startup, not on import
router = None


@asynccontextmanager
async def lifespan(_):
    global model, router
    model = RouterModel()
    router = Router(model.threshold)
    yield


app = FastAPI(title="chorus-router", lifespan=lifespan)


class Item(BaseModel):
    id: str | int | None = None
    text: str | None = None
    messages: list[dict] | None = None


class Request(Item):
    items: list[Item] | None = None


def run(items):
    texts = [it.text if it.text is not None else task_text(it.messages or []) for it in items]
    for it, t in zip(items, texts):
        if not t:
            raise HTTPException(422, f"id={it.id}: text or messages with a user message is required")
    t0 = time.time()
    scores = model.score_many(texts)
    dt = time.time() - t0
    out = []
    for it, s in zip(items, scores):
        r = dict(id=it.id, **s, **router.decide(s["p_small_solves"]), latency_s=round(dt, 4))
        if s["truncated"]:
            log.warning("id=%s: %s", it.id, s["warning"])
        out.append({k: v for k, v in r.items() if not (k == "id" and v is None)})
    return out


@app.post("/route")
def route(req: Request):
    if req.items is not None:
        return run(req.items)
    return run([req])[0]


@app.get("/health")
def health():
    info = router.info() if router is not None else {}
    return dict(status="ok" if model is not None else "loading", device=getattr(model, "device", None), **info)
