"""Colloquium as an OpenAI-compatible server."""

from __future__ import annotations

import argparse
import logging
import os
import threading
from typing import Any, Dict, Type

import yaml
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from .configs.legacy import SWARM_NAMES, config_env, resolve_config_path
from .compat import SwarmBase
from .swarm import ColloquiumSwarm
from .swarm_hard import ColloquiumHardSwarm

logger = logging.getLogger("colloquium.serve")

_SWARMS: Dict[str, Type[SwarmBase]] = {"ColloquiumSwarm": ColloquiumSwarm, "ColloquiumHardSwarm": ColloquiumHardSwarm}


def load_swarm(config_path: str) -> SwarmBase:
    """YAML → validated config → swarm (``setup`` runs in the constructor)."""
    with open(resolve_config_path(config_path), encoding="utf-8") as f:
        data = yaml.safe_load(f)
    name = str(data.get("swarm_class", "")).rsplit(".", 1)[-1]
    name = SWARM_NAMES.get(name, name)
    if name not in _SWARMS:
        raise ValueError(f"swarm_class={data.get('swarm_class')!r}: expected "
                         f"colloquium.ColloquiumSwarm or colloquium.ColloquiumHardSwarm")
    swarm_cls = _SWARMS[name]
    config = swarm_cls.get_config_model()(**data)
    return swarm_cls(config)


def create_app(swarm: SwarmBase, model_id: str) -> FastAPI:
    app = FastAPI(title="chorus-colloquium", description="OpenAI-compatible Colloquium server")

    @app.get("/health")
    async def health():
        return {"status": "healthy"}

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [
            {"id": model_id, "object": "model", "created": 0, "owned_by": "colloquium"}]}

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Dict[str, Any], raw_request: Request):
        session_id = raw_request.headers.get("X-Session-ID")
        if session_id and not request.get("session_id"):
            request["session_id"] = session_id
        try:
            return JSONResponse(content=await swarm.generate(request))
        except ValueError as exc:  # empty messages and the like are client errors
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            logger.exception("chat completion failed")
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")

    app.post("/chat/completions")(chat_completions)
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Colloquium as an OpenAI-compatible server")
    parser.add_argument("--config", required=True, help="colloquium config YAML (configs/local/... or configs/remote/...)")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--served-model-name", default=None,
                        help="id in /v1/models (defaults to the config file name)")
    args = parser.parse_args()
    logging.basicConfig(level=config_env("COLLOQUIUM_LOG_LEVEL", "INFO"),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    import uvicorn

    swarm = load_swarm(args.config)
    if int(os.environ.get("NODE_RANK") or "0") > 0:
        # Worker node: keeps its vLLM servers up, node 0 accepts requests.
        logger.info("NODE_RANK=%s: this node's servers are up, node 0 accepts requests", os.environ["NODE_RANK"])
        threading.Event().wait()
        return
    model_id = args.served_model_name or os.path.splitext(os.path.basename(args.config))[0]
    uvicorn.run(create_app(swarm, model_id), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
