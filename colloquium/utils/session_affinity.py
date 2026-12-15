"""把同一会话的调用固定到同一个 vLLM DP 引擎，使前缀缓存生效。"""

from __future__ import annotations

import contextvars
import hashlib
import json
from typing import Any, Dict, Optional

DP_RANK_HEADER = "X-data-parallel-rank"

_SESSION_FIELDS = ("session_id", "session_name", "conversation_id", "user")

_SESSION_KEY: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "colloquium_session_key", default=None,
)


def session_key(request: Dict[str, Any]) -> Optional[str]:
    """传入请求的会话键（见模块 docstring）。None：没有可用于构建的信息。"""
    for field in _SESSION_FIELDS:
        value = request.get(field)
        if value:
            return f"{field}:{value}"
    metadata = request.get("metadata")
    if isinstance(metadata, dict) and metadata.get("session_id"):
        return f"metadata.session_id:{metadata['session_id']}"

    head = []
    for msg in request.get("messages") or []:
        if not isinstance(msg, dict):
            continue
        head.append({"role": msg.get("role"), "content": msg.get("content")})
        if msg.get("role") == "user":
            break
    if not head:
        return None
    blob = json.dumps(head, ensure_ascii=False, sort_keys=True, default=str)
    return "head:" + hashlib.sha1(blob.encode("utf-8")).hexdigest()


def bind_session(request: Dict[str, Any]) -> contextvars.Token:
    """在处理请求期间记住会话键；返回供 ``reset_session`` 使用的 token。"""
    return _SESSION_KEY.set(session_key(request))


def reset_session(token: contextvars.Token) -> None:
    _SESSION_KEY.reset(token)


def current_session_key() -> Optional[str]:
    return _SESSION_KEY.get()


def dp_rank(data_parallel_size: int) -> Optional[int]:
    """在有 ``data_parallel_size`` 个引擎的服务器上，当前会话对应的 DP 引擎。"""
    key = _SESSION_KEY.get()
    if key is None or data_parallel_size <= 1:
        return None
    digest = hashlib.sha1(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % data_parallel_size


def provider_session_id() -> Optional[str]:
    """远程服务商的当前会话 id：``colloquium-<sha1[:32]>`` 或 None（没有键）。"""
    key = _SESSION_KEY.get()
    if key is None:
        return None
    return "colloquium-" + hashlib.sha1(key.encode("utf-8")).hexdigest()[:32]
