"""ColloquiumHardPolicy（0 级）：面板（全部候选）→ judge（JSON 评审），由代码组装回答。"""

from __future__ import annotations

import copy
import json
import logging
import re
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

from ..stages.judge import JudgeFailed, JudgeStage
from ..stages.panel import PanelMemberAnswer, PanelStage
from ..stages.writer import WriterStage
from ..utils.agentic import ResolvedRoutePrompts, resolve_route_prompts
from ..utils.schemas import get_messages, get_tools, parse_json_lenient
from ..utils.server_gate import ServerUnavailable
from .base import PipelinePolicy, PolicyDeps

logger = logging.getLogger(__name__)

# traces/response.jsonl 中的 judge 模式：JSON 评审 + 代码组装（0 级）/ 原生回答（1 级）。
REVIEW_JSON = "review_json"
NATIVE = "native"

# judge 评审中会把调用发给客户端的结论（drop 不会）。
_EMIT_VERDICTS = ("keep", "fix", "add")


class ColloquiumHardPolicy(PipelinePolicy):
    def __init__(self, deps: PolicyDeps):
        super().__init__(deps)
        self._trace_extra: Dict[str, Any] = {}

    def _judge_sampling(self) -> Dict[str, Any]:
        """Apply client limits to the judge when it produces the response."""
        sampling = self.deps.route_spec.resolve_judge_sampling(self.deps.enforced_sampling)
        sampling.update(self.deps.client_length or {})
        return sampling

    async def run(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """所有 hard 策略的通用回合：[不经 judge 的回合] → 面板 → judge（``_judge_turn``）。"""
        messages = get_messages(request)
        tools = get_tools(request)
        tool_choice = request.get("tool_choice")
        config = self.deps.config
        resolved = self._prompts(tools)
        if not tools and getattr(config, "skip_judge_without_tools", False):
            out = await self._first_panelist_turn(messages, resolved)
            if out is not None:
                return out
        panel, answers = await self._run_panel(messages, tools, resolved)
        if not answers:
            return await self._judge_only(request, resolved, reason="panel: no answers at all")
        if tools and getattr(config, "skip_judge_on_panel_agreement", False):
            out = self._agreed_turn(answers, resolved, tool_choice)
            if out is not None:
                return out
        return await self._judge_turn(messages, tools, tool_choice, panel, answers, resolved)

    def _prompts(self, tools: Optional[List[Dict[str, Any]]]) -> ResolvedRoutePrompts:
        # 没有 complexity_classifier → 也没有 task_type：只有请求中带 tools 时才启用智能体提示词组。
        return resolve_route_prompts(self.deps.route_spec, tools=tools)

    async def _judge_turn(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        tool_choice: Any,
        panel: PanelStage,
        answers: List[PanelMemberAnswer],
        resolved: ResolvedRoutePrompts,
    ) -> Dict[str, Any]:
        """带 judge 的回合；0 级为 JSON 评审。子类各自选择模式。"""
        return await self._review_turn(messages, tools, tool_choice, panel, answers, resolved)

    async def _first_panelist_turn(
        self, messages: List[Dict[str, Any]], resolved: ResolvedRoutePrompts,
    ) -> Optional[Dict[str, Any]]:
        """skip_judge_without_tools：请求中没有 tools → 只由第一个面板成员回答，其文本
        直接发给客户端，不调用 judge。回答为空 / 失败 → None（普通回合）。"""
        _, answers = await self._run_panel(messages, None, resolved, members=self.deps.route_spec.panel[:1])
        if not answers or not (answers[0].final_answer or "").strip():
            return None
        first = answers[0]
        self._trace_extra["judge_skipped"] = "no_tools"
        return self._respond(
            source=f"panel:{first.model_key}", judge_mode=None, resolved=resolved,
            content=first.final_answer, tool_calls=[], usage=first.usage,
        )

    def _agreed_turn(
        self, answers: List[PanelMemberAnswer], resolved: ResolvedRoutePrompts, tool_choice: Any,
    ) -> Optional[Dict[str, Any]]:
        """skip_judge_on_panel_agreement：所有存活的面板成员（≥ 2）提出的调用涉及同一组
        函数 → 客户端原样收到第一个成员的调用（按 routes.complex.panel 顺序），
        不调用 judge。否则返回 None。"""
        if len(answers) < 2:
            return None
        proposed = [_apply_tool_choice(list(a.tool_calls or []), tool_choice) for a in answers]
        names = [frozenset(_call_name(c) for c in calls) for calls in proposed]
        if not names[0] or any(n != names[0] for n in names[1:]):
            return None
        skipped: List[str] = []
        calls = self._cap_tool_calls(proposed[0], skipped)
        self._trace_extra["judge_skipped"] = "panel_agreement"
        return self._respond(
            source=f"panel:{answers[0].model_key}", judge_mode=None, resolved=resolved,
            content=None, tool_calls=calls, usage=answers[0].usage, skipped_calls=skipped,
        )

    async def _run_panel(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        resolved: ResolvedRoutePrompts,
        *,
        members: Optional[List[Any]] = None,
    ) -> Tuple[PanelStage, List[PanelMemberAnswer]]:
        """面板：路由的全部候选（hard 没有面板路由）或 ``members``。"""
        spec = self.deps.route_spec
        panel = PanelStage(
            self.deps.model_client, spec.panel if members is None else members,
            guided=resolved.panel_guided_json, version=resolved.prompt_version,
            tool_calls_as_text=resolved.panel_tool_calls_as_text,
            reasoning_fallback=spec.panel_reasoning_fallback,
            seed=self.deps.config.seed,
            sampling_override=(
                {**(self.deps.enforced_sampling or {}), **(self.deps.client_length or {})}
                if members is not None else self.deps.enforced_sampling
            ),
            tracer=self.deps.tracer, request_id=self.deps.request_id,
        )
        answers = await panel.run(messages, self.deps.lang, tools=tools)
        if not answers:
            logger.warning("[colloquium_hard] panel produced no answers → judge answers alone")
        return panel, answers

    async def _review_turn(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        tool_choice: Any,
        panel: PanelStage,
        answers: List[PanelMemberAnswer],
        resolved: ResolvedRoutePrompts,
    ) -> Dict[str, Any]:
        """0 级：judge 写出调用的 JSON 评审（agent*）或 final_answer（v*/simple*），
        由代码为客户端组装回答。"""
        spec = self.deps.route_spec
        if resolved.judge_guided_json is not None:
            judge_guided = bool(resolved.judge_guided_json)
        else:
            judge_guided = not (resolved.prompt_version or "").startswith("simple")
        judge = JudgeStage(
            self.deps.model_client, self.deps.role_key("judge"),
            guided=judge_guided, version=resolved.prompt_version,
            salvage_truncated_json=spec.judge_salvage_truncated_json or resolved.agentic,
            reasoning_fallback=spec.judge_reasoning_fallback,
            reasoning_effort=spec.judge_reasoning_effort,
            sampling=self._judge_sampling(),
            tracer=self.deps.tracer, request_id=self.deps.request_id,
            panel_position=getattr(self.deps.config, "judge_panel_position", "head"),
        )
        extra_render = None
        if resolved.agentic:
            extra_render = {
                "panel_tool_calls": panel.assemble_proposed_tool_calls(answers),
            }
        try:
            analysis_text = await judge.run(
                messages, self.deps.lang, panel.assemble(answers), tools=tools,
                extra_render=extra_render,
            )
        except ServerUnavailable:
            logger.error("[colloquium_hard] judge server is unavailable → failing the request instead of degrading")
            raise
        except (JudgeFailed, Exception) as exc:
            logger.warning("[colloquium_hard] judge failed (%s) → panelist answer", exc)
            return self._panel_response(
                answers, resolved, tool_choice, judge_mode=REVIEW_JSON,
                reason=f"judge: {type(exc).__name__}: {exc}",
            )

        # -- 响应：judge 输出 → 发给客户端的 OpenAI 响应 --
        meta = judge.last_meta
        tool_calls: List[Dict[str, Any]] = []
        skipped: List[str] = []
        content: Optional[str] = analysis_text
        if resolved.agentic:
            data = parse_json_lenient(analysis_text) or {}
            tool_calls, skipped = self._judge_tool_calls(data, answers, tools)
            tool_calls = _apply_tool_choice(tool_calls, tool_choice)
            content = str(data.get("final_answer") or "").strip()
        if tool_calls:
            content = None   # 一个回合要么是调用，要么是文本
        else:
            reason = None
            if not content:
                reason = "judge: neither calls nor final_answer"
            elif meta.get("finish_reason") == "length":
                reason = "judge: final_answer truncated by max_tokens"
            elif _requires_call(tool_choice):
                reason = f"judge: no call, but tool_choice={tool_choice!r} requires one"
            if reason is not None:
                logger.warning("[colloquium_hard] %s → panelist answer", reason)
                return self._panel_response(
                    answers, resolved, tool_choice, judge_mode=REVIEW_JSON, reason=reason,
                    skipped_calls=skipped,
                )
        return self._respond(
            source="judge", judge_mode=REVIEW_JSON, resolved=resolved, content=content,
            tool_calls=tool_calls, usage=meta, skipped_calls=skipped,
        )

    def _judge_tool_calls(
        self,
        data: Dict[str, Any],
        answers: List[PanelMemberAnswer],
        tools: Optional[List[Dict[str, Any]]],
    ) -> Tuple[List[Dict[str, Any]], List[str]]:
        """根据 judge 评审（keep/fix/add）生成客户端 tool_calls + 被丢弃调用的原因。"""
        declared = _declared_tool_names(tools)
        panel_calls = [(a.model_key, call) for a in answers for call in (a.tool_calls or [])]
        from_panel_only = getattr(self.deps.config, "judge_tools_from_panel", False)
        panel_names = {_call_name(call) for _, call in panel_calls}
        used: set = set()
        seen: set = set()
        calls: List[Dict[str, Any]] = []
        skipped: List[str] = []
        reviews = data.get("tool_call_reviews")
        for review in reviews if isinstance(reviews, list) else []:
            if not isinstance(review, dict):
                continue
            verdict = str(review.get("verdict") or "").strip().lower()
            if verdict not in _EMIT_VERDICTS:
                continue
            name = str(review.get("name") or "").strip()
            if name not in declared and name.rsplit(".", 1)[-1] in declared:
                name = name.rsplit(".", 1)[-1]   # "functions.exec_command" → "exec_command"
            if name not in declared:
                skipped.append(f"{verdict} {name!r}: function is not in tools")
                continue
            if from_panel_only and name not in panel_names:
                skipped.append(f"{verdict} {name!r}: no panelist proposed this function")
                continue
            raw = review.get("arguments")
            if verdict == "fix" and review.get("fixed_arguments"):
                raw = review["fixed_arguments"]
            if verdict == "keep":
                idx = _match_panel_call(
                    panel_calls, used, name, str(review.get("source_model") or ""), _json_object(raw),
                )
                if idx is not None:
                    used.add(idx)
                    raw = _call_arguments(panel_calls[idx][1])
            args = _json_object(raw)
            if args is None:
                skipped.append(f"{verdict} {name!r}: arguments do not parse into a JSON object")
                continue
            restored, missing = _restore_placeholders(
                args, name, str(review.get("source_model") or ""), panel_calls,
            )
            if missing:
                skipped.append(f"{verdict} {name!r}: placeholder '...' in {missing}, the panel has no source value")
                continue
            if restored != args:
                args, raw = restored, json.dumps(restored, ensure_ascii=False)
            key = (name, json.dumps(args, sort_keys=True, ensure_ascii=False))
            if key in seen:
                continue
            seen.add(key)
            calls.append(_tool_call(name, raw if isinstance(raw, str) else json.dumps(args, ensure_ascii=False)))
        return self._cap_tool_calls(calls, skipped), skipped

    def _cap_tool_calls(self, calls: List[Dict[str, Any]], skipped: List[str]) -> List[Dict[str, Any]]:
        """配置项 max_tool_calls：多余的调用（按顺序）被截掉，原因写入 skipped。"""
        limit = getattr(self.deps.config, "max_tool_calls", None)
        if limit is not None and len(calls) > limit:
            skipped.append(f"max_tool_calls={limit}: dropped {len(calls) - limit}")
            return calls[:limit]
        return calls

    def _panel_response(
        self,
        answers: List[PanelMemberAnswer],
        resolved: ResolvedRoutePrompts,
        tool_choice: Any,
        *,
        judge_mode: str,
        reason: Optional[str],
        skipped_calls: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """judge 失败时的降级：原样返回第一个面板成员的回答（按 routes.complex.panel 顺序）。"""
        chosen = answers[0]
        calls: List[Dict[str, Any]] = []
        for answer in answers:
            answer_calls = _apply_tool_choice(list(answer.tool_calls or []), tool_choice) if resolved.agentic else []
            if answer_calls or not _requires_call(tool_choice):
                chosen, calls = answer, answer_calls
                break
        return self._respond(
            source=f"panel:{chosen.model_key}", judge_mode=judge_mode, resolved=resolved,
            content=None if calls else chosen.final_answer, tool_calls=calls,
            usage=chosen.usage, degraded_reason=reason, skipped_calls=skipped_calls,
        )

    async def _judge_only(
        self, request: Dict[str, Any], resolved: ResolvedRoutePrompts, *, reason: str,
    ) -> Dict[str, Any]:
        """面板为空时的降级：judge 作为单个模型根据历史回答。"""
        spec = self.deps.route_spec
        tools = get_tools(request)
        writer = WriterStage(
            self.deps.model_client, self.deps.role_key("judge"),
            policy=None, version=None,
            cot="on",
            strip_leading_newlines=True,
            # 提升到 content 的 CoT 在智能体看来是没有调用的文字：这一回合就浪费了
            promote_reasoning_with_tools=False,
            degraded_reason=reason,
            tracer=self.deps.tracer, request_id=self.deps.request_id,
        )
        resp = await writer.run(
            get_messages(request),
            request_sampling=self._judge_sampling(),
            tools=tools,
            tool_choice=request.get("tool_choice"),
        )
        out = resp.model_dump()
        message = out["choices"][0]["message"]
        self._trace_response(
            source="judge_only", judge_mode=None, resolved=resolved,
            content=message.get("content"), tool_calls=message.get("tool_calls") or [],
            finish_reason=out["choices"][0].get("finish_reason"), degraded_reason=reason,
        )
        return out

    def _respond(
        self,
        *,
        source: str,
        judge_mode: Optional[str],
        resolved: ResolvedRoutePrompts,
        content: Optional[str],
        tool_calls: List[Dict[str, Any]],
        usage: Optional[Dict[str, Any]],
        degraded_reason: Optional[str] = None,
        skipped_calls: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """根据组装好的回答生成 OpenAI chat.completion（并在 traces/response.jsonl 中记录）。"""
        finish_reason = "tool_calls" if tool_calls else "stop"
        self._trace_response(
            source=source, judge_mode=judge_mode, resolved=resolved, content=content,
            tool_calls=tool_calls, finish_reason=finish_reason,
            degraded_reason=degraded_reason, skipped_calls=skipped_calls,
        )
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": "colloquium",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": content, "tool_calls": tool_calls},
                "logprobs": None,
                "finish_reason": finish_reason,
            }],
            "usage": _usage(usage),
        }

    def _trace_response(
        self,
        *,
        source: str,
        judge_mode: Optional[str],
        resolved: ResolvedRoutePrompts,
        content: Optional[str],
        tool_calls: List[Dict[str, Any]],
        finish_reason: Optional[str],
        degraded_reason: Optional[str] = None,
        skipped_calls: Optional[List[str]] = None,
    ) -> None:
        if self.deps.tracer is None:
            return
        self.deps.tracer.response(
            self.deps.request_id, policy=type(self).__name__, source=source,
            judge_mode=judge_mode, agentic=resolved.agentic,
            prompt_version=resolved.prompt_version,
            content=content, tool_calls=tool_calls or None, finish_reason=finish_reason,
            degraded_reason=degraded_reason, skipped_calls=skipped_calls or None,
            **self._trace_extra,
        )


def _declared_tool_names(tools: Optional[List[Dict[str, Any]]]) -> set:
    names = set()
    for tool in tools or []:
        fn = tool.get("function") if isinstance(tool, dict) else None
        if isinstance(fn, dict) and fn.get("name"):
            names.add(str(fn["name"]))
    return names


def _call_name(call: Dict[str, Any]) -> Optional[str]:
    return (call.get("function") or {}).get("name")


def _call_arguments(call: Dict[str, Any]) -> Any:
    return (call.get("function") or {}).get("arguments")


def _json_object(raw: Any) -> Optional[Dict[str, Any]]:
    """调用参数 → dict（JSON 字符串或已是对象）。为空 / 不是对象 → None。"""
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        obj = json.loads(raw)
    except (ValueError, TypeError):
        return None
    return obj if isinstance(obj, dict) else None


def _match_panel_call(
    panel_calls: List[Tuple[str, Dict[str, Any]]],
    used: set,
    name: str,
    source_model: str,
    args: Optional[Dict[str, Any]],
) -> Optional[int]:
    """keep 评审对应的面板成员原始原生调用的下标。"""
    same_name = [
        i for i, (_, call) in enumerate(panel_calls)
        if i not in used and _call_name(call) == name
    ]
    if args is not None:
        for i in same_name:
            if _json_object(_call_arguments(panel_calls[i][1])) == args:
                return i
    from_source = [i for i in same_name if panel_calls[i][0] == source_model]
    return from_source[0] if len(from_source) == 1 else None


_PLACEHOLDER = re.compile(r"^\W{0,3}(\.\.\.|…)\W{0,3}$")
_ELLIPSIS_TAIL = ("...", "…")
_MISSING = object()


def _is_placeholder(value: Any) -> bool:
    return isinstance(value, str) and bool(_PLACEHOLDER.match(value.strip()))


def _leaves(obj: Any, path: Tuple = ()):
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield from _leaves(value, path + (key,))
    elif isinstance(obj, list):
        for index, value in enumerate(obj):
            yield from _leaves(value, path + (index,))
    else:
        yield path, obj


def _get_path(obj: Any, path: Tuple) -> Any:
    for part in path:
        if isinstance(obj, dict) and part in obj:
            obj = obj[part]
        elif isinstance(obj, list) and isinstance(part, int) and part < len(obj):
            obj = obj[part]
        else:
            return _MISSING
    return obj


def _set_path(obj: Any, path: Tuple, value: Any) -> None:
    for part in path[:-1]:
        obj = obj[part]
    obj[path[-1]] = value


def _restore_placeholders(
    args: Dict[str, Any],
    name: str,
    source_model: str,
    panel_calls: List[Tuple[str, Dict[str, Any]]],
) -> Tuple[Dict[str, Any], List[str]]:
    """参数中 judge 的占位符 → 面板成员调用中的值。返回（参数，无法恢复的
    占位符路径；非空 → 不返回该调用）。
    """
    leaves = list(_leaves(args))
    holes = [path for path, value in leaves if _is_placeholder(value)]
    cut = [path for path, value in leaves
           if isinstance(value, str) and not _is_placeholder(value) and value.rstrip().endswith(_ELLIPSIS_TAIL)]
    if not holes and not cut:
        return args, []

    best, best_score = None, None
    for model_key, call in panel_calls:
        if _call_name(call) != name:
            continue
        candidate = _json_object(_call_arguments(call))
        if candidate is None:
            continue
        if any(_get_path(candidate, p) is _MISSING or _is_placeholder(_get_path(candidate, p)) for p in holes):
            continue
        agree = sum(1 for path, value in leaves if path not in holes and _get_path(candidate, path) == value)
        score = (agree, model_key == source_model)
        if best_score is None or score > best_score:
            best, best_score = candidate, score
    if best is None:
        return args, ["/".join(map(str, p)) for p in holes]

    restored = copy.deepcopy(args)
    for path in holes:
        _set_path(restored, path, copy.deepcopy(_get_path(best, path)))
    for path in cut:
        value = _get_path(args, path)
        prefix = value.rstrip().rstrip(".…").rstrip()
        original = _get_path(best, path)
        if prefix and isinstance(original, str) and len(original) > len(value) and original.startswith(prefix):
            _set_path(restored, path, original)
    return restored, []


def _tool_call(name: str, arguments: str) -> Dict[str, Any]:
    return {
        "id": f"call_{uuid.uuid4().hex[:24]}",
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def _forced_function(tool_choice: Any) -> Optional[str]:
    """从 tool_choice={"type": "function", "function": {"name": ...}} 中取函数名。"""
    if isinstance(tool_choice, dict):
        return (tool_choice.get("function") or {}).get("name")
    return None


def _requires_call(tool_choice: Any) -> bool:
    return tool_choice == "required" or _forced_function(tool_choice) is not None


def _apply_tool_choice(calls: List[Dict[str, Any]], tool_choice: Any) -> List[Dict[str, Any]]:
    """客户端 tool_choice：对 writer 由 vLLM 强制执行，这里由代码组装调用。"""
    if tool_choice == "none":
        return []
    forced = _forced_function(tool_choice)
    if forced is not None:
        return [call for call in calls if _call_name(call) == forced]
    return calls


def _usage(fields: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """根据 usage_fields 生成客户端 usage；服务器没有返回 usage → None。"""
    if not fields or fields.get("prompt_tokens") is None:
        return None
    return {k: fields.get(k) for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
