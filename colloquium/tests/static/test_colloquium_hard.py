"""ColloquiumHardSwarm：面板（全部候选）→ judge，没有 complexity_classifier/expert selector/writer。"""

from __future__ import annotations

import asyncio
import json
import os
import types
from typing import Any, Callable, Dict, List

import pytest

from colloquium.configs.config import HARD_POLICIES, HARD_POLICY_PRESETS, ColloquiumHardSwarmConfig
from colloquium.policies.base import PolicyDeps
from colloquium.swarm_hard import _POLICY_REGISTRY
from colloquium.utils.schemas import Lang, Route
from colloquium.utils.server_gate import ServerUnavailable
from colloquium.utils.tracer import Tracer


# -- vLLM / ModelClient 响应桩 --------------------------------------------------------------


class _Obj(types.SimpleNamespace):
    """迷你版 openai SDK 响应对象：属性 + model_dump()（WriterStage/策略需要）。"""

    def model_dump(self) -> Dict[str, Any]:
        def dump(value):
            if isinstance(value, _Obj):
                return value.model_dump()
            if isinstance(value, list):
                return [dump(v) for v in value]
            return value
        return {k: dump(v) for k, v in vars(self).items()}


def _call(name: str, arguments: str, call_id: str = "tc") -> _Obj:
    return _Obj(id=call_id, type="function", function=_Obj(name=name, arguments=arguments))


def _resp(content: Any = "", *, tool_calls=None, finish_reason: str = "stop",
          prompt_tokens: int = 100, completion_tokens: int = 10) -> _Obj:
    message = _Obj(role="assistant", content=content, reasoning=None, tool_calls=tool_calls or [])
    return _Obj(
        choices=[_Obj(index=0, message=message, finish_reason=finish_reason)],
        usage=_Obj(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                   total_tokens=prompt_tokens + completion_tokens),
    )


class _ModelClient:
    """ModelClient 桩：由 handler(model_key, messages, kwargs) 决定回答；调用记录在 calls 中。"""

    seed = 0

    def __init__(self, handler: Callable[[str, List[Dict[str, Any]], Dict[str, Any]], Any]):
        self._handler = handler
        self.calls: List[Dict[str, Any]] = []

    def supports_auto_tool_choice(self, model_key: str) -> bool:
        return True

    async def call(self, model_key, messages, **kwargs):
        self.calls.append({"model_key": model_key, "messages": messages, **kwargs})
        result = self._handler(model_key, messages, kwargs)
        if isinstance(result, Exception):
            raise result
        return result


def _is_judge_call(model_key: str, messages: List[Dict[str, Any]]) -> bool:
    """judge 调用 = 提示词中包含面板回答：作为第一个 system 块（head）或最后一条
    user 消息（tail）。仅 judge 的降级没有提示词。"""
    if model_key != "m/judge" or not messages:
        return False
    first, last = messages[0], messages[-1]
    return ((first.get("role") == "system" and "PANEL ANSWERS" in first.get("content", ""))
            or (last.get("role") == "user" and "PANEL ANSWERS" in str(last.get("content", ""))))


# -- 配置与运行策略 ---------------------------------------------------------------


# 各策略的默认提示词版本（与正式 YAML 一致）。
_POLICY_VERSIONS = {
    "ColloquiumHardPolicy": {"prompt_version": "v6", "agent_prompt_version": "agent_v7"},
    "ColloquiumHardNativePolicy": {"prompt_version": "hard_v1"},
    "ColloquiumHardComboPolicy": {"prompt_version": "hard_v1", "agent_prompt_version": "agent_hard_v1"},
    "HardComboEconomyOptimized": {"prompt_version": "hard_v1", "agent_prompt_version": "agent_hard_v1"},
    "HardComboEconomyServiceNoCoT": {"prompt_version": "hard_v2", "agent_prompt_version": "agent_hard_v1"},
}
# 不带 tools 的请求由不用 CoT 的服务模型（而非第一个面板成员）回答的策略。
_TEXT_JUDGE_POLICIES = [p for p in HARD_POLICIES if p != "HardComboEconomyServiceNoCoT"]


def _config_data(policy: str = "ColloquiumHardPolicy", **route_overrides) -> Dict[str, Any]:
    route = {
        "policy": policy,
        **_POLICY_VERSIONS[policy],
        "panel": [{"model_key": "m/a"}, {"model_key": "m/b"}],
    }
    route.update(route_overrides)
    parser = {"enable_auto_tool_choice": True, "tool_call_parser": "x",
              "cot": {"off": {"chat_template_kwargs": {"thinking": False}}}}
    return {
        "swarm_class": "colloquium.ColloquiumHardSwarm",
        "servers": [
            {"model_path": "m/a", "port": 8001, **parser},
            {"model_path": "m/b", "port": 8002, **parser},
            {"model_path": "m/judge", "port": 8003, **parser},
        ],
        "roles": {"judge": "m/judge"},
        "routes": {"complex": route},
    }


def _config(policy: str = "ColloquiumHardPolicy", **top_overrides) -> ColloquiumHardSwarmConfig:
    data = _config_data(policy)
    data.update(top_overrides)
    return ColloquiumHardSwarmConfig(**data)


_TOOLS = [
    {"type": "function", "function": {"name": name, "parameters": {"type": "object"}}}
    for name in ("exec_command", "fs_read_file", "fs_list_files")
]
_AGENT_REQUEST = {
    "messages": [{"role": "system", "content": "You are a coding agent."},
                 {"role": "user", "content": "fix the bug in a.py"}],
    "tools": _TOOLS,
    "tool_choice": "auto",
}


def _run(handler, request, *, config=None, tracer=None, client_length=None):
    """按配置运行策略（同 ColloquiumHardSwarm.generate：类按名称从注册表中取得）。"""
    config = config or _config()
    route_spec = config.routes[Route.complex]
    model_client = _ModelClient(handler)
    deps = PolicyDeps(
        model_client=model_client, config=config, route_spec=route_spec,
        complexity_classifier_result=None, language=Lang.en,
        tracer=tracer or Tracer("/nonexistent", enabled=False), request_id="r1",
        enforced_sampling=None, client_length=client_length,
    )
    return asyncio.run(_POLICY_REGISTRY[route_spec.policy](deps).run(request)), model_client


def _traces(path, stage: str) -> List[Dict[str, Any]]:
    file = os.path.join(str(path), f"{stage}.jsonl")
    if not os.path.exists(file):
        return []
    with open(file, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _agent_judge(reviews, final_answer: str = "") -> str:
    return json.dumps({
        "overview": "panel proposals reviewed",
        "tool_call_reviews": reviews,
        "recommendation": "emit kept calls" if not final_answer else "answer in text",
        "final_answer": final_answer,
    })


def _review(source, name, arguments, verdict, fixed=""):
    return {"source_model": source, "name": name, "arguments": arguments, "verdict": verdict,
            "review": "", "fixed_arguments": fixed}


# m/a：参数中不含空格，以便区分发出的是面板成员的原始字符串还是 judge 的副本。
_A_GREP = '{"command":"grep -n foo /very/long/path.py"}'
_PANEL = {
    "m/a": _resp("I will grep first.", tool_calls=[
        _call("exec_command", _A_GREP, "a1"), _call("fs_list_files", '{"path": "."}', "a2"),
    ], prompt_tokens=300),
    "m/b": _resp("", tool_calls=[
        _call("exec_command", '{"command": "grep -n foo /very/long/path.py"}', "b1"),
        _call("fs_read_file", '{"path": "a.py"}', "b2"),
    ], prompt_tokens=310),
}


# -- 配置 ------------------------------------------------------------------------------------


def test_registry_matches_config_policy_names():
    assert set(_POLICY_REGISTRY) == set(HARD_POLICIES)


def test_config_panel_cot_defaults_to_on():
    data = _config_data(panel=[{"model_key": "m/a"}, {"model_key": "m/b", "cot": "off"}])
    cfg = ColloquiumHardSwarmConfig(**data)
    assert [m.cot for m in cfg.routes[Route.complex].panel] == ["on", "off"]


@pytest.mark.parametrize("mutate, needle", [
    (lambda d: d.update(complexity_classifier_prompt_version="v4"), "complexity_classifier_prompt_version"),
    (lambda d: d.update(force_route="complex"), "force_route"),
    (lambda d: d.update(panel_selector={"model_key": "m/a", "candidate_count": 2, "selected_count": 1}),
     "panel_selector"),
    (lambda d: d["roles"].update(writer="m/a"), "judge"),
    (lambda d: d["routes"].update(trivial={"policy": "ColloquiumHardPolicy", "prompt_version": "v6",
                                           "panel": [{"model_key": "m/a"}]}), "complex"),
    (lambda d: d["routes"]["complex"].update(writer_prompt_version="v7"), "writer_prompt_version"),
    (lambda d: d["routes"]["complex"].update(writer_cot="on"), "writer_cot"),
    (lambda d: d["routes"]["complex"].update(policy="FullColloquiumPolicy"), "FullColloquiumPolicy"),
    (lambda d: d["routes"]["complex"].update(prompt_version="single_critique_v1"), "single_critique"),
    (lambda d: d["routes"]["complex"].update(agent_prompt_version="v6"), "agent"),
    (lambda d: d["routes"]["complex"].update(prompt_version="simple_v6", judge_reasoning_fallback=True),
     "judge_reasoning_fallback"),
    (lambda d: d["routes"]["complex"].update(panel=[]), "non-empty"),
    (lambda d: d["routes"]["complex"].update(panel=[{"model_key": "m/x"}]), "m/x"),
])
def test_config_rejects_what_hard_swarm_does_not_have(mutate, needle):
    data = _config_data()
    mutate(data)
    with pytest.raises(ValueError, match=needle):
        ColloquiumHardSwarmConfig(**data)


# -- 智能体回合：judge 评审 → tool_calls ---------------------------------------------------


def test_agent_turn_builds_tool_calls_from_judge_reviews(tmp_path):
    reviews = [
        # keep 时命令在复制中被改坏 → 发出 m/a 的原始调用
        _review("m/a", "exec_command", '{"command": "grep -n foo /very/long/pat"}', "keep"),
        # m/b 的相同调用是重复的，不会发出两次
        _review("m/b", "exec_command", '{"command": "grep -n foo /very/long/path.py"}', "keep"),
        _review("m/b", "fs_read_file", '{"path": "a.py"}', "fix", fixed='{"path": "src/a.py"}'),
        _review("m/a", "fs_list_files", '{"path": "."}', "drop"),
        _review("judge", "rm_everything", "{}", "add"),            # 不在 tools 中
        _review("judge", "fs_list_files", "not json", "add"),      # 参数不是 JSON
    ]

    def handler(model_key, messages, kwargs):
        if _is_judge_call(model_key, messages):
            return _resp(_agent_judge(reviews), prompt_tokens=1000, completion_tokens=50)
        return _PANEL[model_key]

    tracer = Tracer(str(tmp_path), enabled=True)
    out, model_client = _run(handler, _AGENT_REQUEST, tracer=tracer)
    tracer.close()

    choice = out["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["content"] is None
    emitted = [(c["function"]["name"], c["function"]["arguments"]) for c in choice["message"]["tool_calls"]]
    assert emitted == [("exec_command", _A_GREP), ("fs_read_file", '{"path": "src/a.py"}')]
    assert all(c["id"].startswith("call_") for c in choice["message"]["tool_calls"])
    assert out["usage"] == {"prompt_tokens": 1000, "completion_tokens": 50, "total_tokens": 1050}

    # 面板默认是两个候选，带 tools 且 cot=on；judge 能看到 tools，但不调用
    panel_calls = [c for c in model_client.calls if c["model_key"] in ("m/a", "m/b")]
    assert sorted(c["model_key"] for c in panel_calls) == ["m/a", "m/b"]
    assert all(c["cot"] == "on" and c["tools"] == _TOOLS for c in panel_calls)
    judge_call = next(c for c in model_client.calls if _is_judge_call(c["model_key"], c["messages"]))
    assert judge_call["tool_choice"] == "none"

    (row,) = _traces(tmp_path, "response")
    assert row["source"] == "judge" and row["agentic"] is True and row["degraded_reason"] is None
    assert len(row["skipped_calls"]) == 2
    assert not _traces(tmp_path, "writer")


def test_agent_turn_text_answer_when_no_call_kept():
    reviews = [_review("m/a", "exec_command", _A_GREP, "drop")]

    def handler(model_key, messages, kwargs):
        if _is_judge_call(model_key, messages):
            return _resp(_agent_judge(reviews, final_answer="The bug is fixed: see a.py line 3."))
        return _PANEL[model_key]

    out, _ = _run(handler, _AGENT_REQUEST)
    message = out["choices"][0]["message"]
    assert message["content"] == "The bug is fixed: see a.py line 3."
    assert message["tool_calls"] == []
    assert out["choices"][0]["finish_reason"] == "stop"


def test_calls_win_over_text_and_max_tool_calls_caps():
    reviews = [
        _review("m/a", "exec_command", _A_GREP, "keep"),
        _review("m/b", "fs_read_file", '{"path": "a.py"}', "keep"),
    ]

    def handler(model_key, messages, kwargs):
        if _is_judge_call(model_key, messages):
            return _resp(_agent_judge(reviews, final_answer="I would also explain the fix."))
        return _PANEL[model_key]

    out, _ = _run(handler, _AGENT_REQUEST)
    assert len(out["choices"][0]["message"]["tool_calls"]) == 2
    assert out["choices"][0]["message"]["content"] is None

    out, _ = _run(handler, _AGENT_REQUEST, config=_config(max_tool_calls=1))
    assert [c["function"]["name"] for c in out["choices"][0]["message"]["tool_calls"]] == ["exec_command"]


def test_tool_choice_none_drops_calls():
    reviews = [_review("m/a", "exec_command", _A_GREP, "keep")]

    def handler(model_key, messages, kwargs):
        if _is_judge_call(model_key, messages):
            return _resp(_agent_judge(reviews, final_answer="Run grep on a.py."))
        return _PANEL[model_key]

    out, _ = _run(handler, {**_AGENT_REQUEST, "tool_choice": "none"})
    assert out["choices"][0]["message"] == {
        "role": "assistant", "content": "Run grep on a.py.", "tool_calls": [],
    }


# -- 普通回合：judge 的 final_answer → content -------------------------------------------------


def test_plain_turn_returns_judge_final_answer():
    panel_json = json.dumps({"analysis": {"key_arguments": "x", "uncertainties": "y",
                                          "alternative_perspectives": "z"},
                             "final_answer": "42"})
    judge_json = json.dumps({"consensus": "42", "contradictions": "none", "partial_coverage": "-",
                             "unique_insights": "-", "blind_spots": "None identified",
                             "final_answer": "The answer is \\boxed{42}"})

    def handler(model_key, messages, kwargs):
        if _is_judge_call(model_key, messages):
            return _resp(judge_json)
        return _resp(panel_json)

    out, model_client = _run(handler, {"messages": [{"role": "user", "content": "6*7?"}]})
    assert out["choices"][0]["message"]["content"] == "The answer is \\boxed{42}"
    assert out["choices"][0]["finish_reason"] == "stop"
    # 没有 tools：普通提示词组，面板 guided v6（JSON），不传 tools/tool_choice
    panel_calls = [c for c in model_client.calls if c["model_key"] in ("m/a", "m/b")]
    assert all(c["guided_json"] is not None and c["tools"] is None for c in panel_calls)


# -- 降级 ------------------------------------------------------------------------------


def test_judge_failure_returns_first_panelist(tmp_path):
    def handler(model_key, messages, kwargs):
        if _is_judge_call(model_key, messages):
            return _resp("")   # 两次尝试都回答为空 → JudgeFailed
        return _PANEL[model_key]

    tracer = Tracer(str(tmp_path), enabled=True)
    out, model_client = _run(handler, _AGENT_REQUEST, tracer=tracer)
    tracer.close()

    message = out["choices"][0]["message"]
    assert [c["function"]["arguments"] for c in message["tool_calls"]] == [_A_GREP, '{"path": "."}']
    assert message["content"] is None
    assert out["usage"]["prompt_tokens"] == 300   # 面板成员 m/a 的 usage
    assert sum(_is_judge_call(c["model_key"], c["messages"]) for c in model_client.calls) == 2
    (row,) = _traces(tmp_path, "response")
    assert row["source"] == "panel:m/a" and row["degraded_reason"].startswith("judge: JudgeFailed")


def test_truncated_judge_text_returns_panelist_instead():
    truncated = '{"overview": "x", "tool_call_reviews": [], "recommendation": "answer in text", '\
                '"final_answer": "The fix is to chan'

    def handler(model_key, messages, kwargs):
        if _is_judge_call(model_key, messages):
            return _resp(truncated, finish_reason="length")
        return _PANEL[model_key]

    out, _ = _run(handler, _AGENT_REQUEST)
    assert out["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] == _A_GREP


def test_judge_server_unavailable_propagates():
    def handler(model_key, messages, kwargs):
        if _is_judge_call(model_key, messages):
            return ServerUnavailable("judge server is down")
        return _PANEL[model_key]

    with pytest.raises(ServerUnavailable):
        _run(handler, _AGENT_REQUEST)


def test_empty_panel_judge_answers_alone(tmp_path):
    judge_direct = _resp(None, tool_calls=[_call("exec_command", '{"command": "ls"}', "j1")],
                         finish_reason="tool_calls")

    def handler(model_key, messages, kwargs):
        if model_key == "m/judge":
            return judge_direct
        return _resp("")   # 面板成员：为空且没有调用 → 被丢弃

    tracer = Tracer(str(tmp_path), enabled=True)
    out, model_client = _run(handler, _AGENT_REQUEST, tracer=tracer)
    tracer.close()

    assert out["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "exec_command"
    direct = model_client.calls[-1]
    assert direct["model_key"] == "m/judge"
    assert direct["messages"] == _AGENT_REQUEST["messages"]      # 没有阶段提示词
    assert direct["tools"] == _TOOLS and direct["tool_choice"] == "auto" and direct["cot"] == "on"
    (writer_row,) = _traces(tmp_path, "writer")
    assert writer_row["model_key"] == "m/judge" and writer_row["policy"] is None
    assert writer_row["degraded_reason"] == "panel: no answers at all"
    (row,) = _traces(tmp_path, "response")
    assert row["source"] == "judge_only"


# -- hard_v* 提示词 ---------------------------------------------------------------------------


@pytest.mark.parametrize("lang", ["en", "ru"])
def test_hard_prompts_exist_and_panel_copies_match(lang):
    """版本由面板和 judge 共用，因此同一个面板提示词放在每个版本下：
    各副本必须一致，否则面板的行为会随 judge 而变化。"""
    from colloquium.utils.prompts_loader import load_prompt

    panel = load_prompt("full_colloquium", "panel", lang, "hard_v1")
    for version in ("hard_v1", "hard_v2", "simple_hard_v1", "agent_hard_v1"):
        assert load_prompt("full_colloquium", "panel", lang, version) == panel, version
        judge = load_prompt("full_colloquium", "judge", lang, version)
        assert "{panel_text}" in judge
        assert ("{panel_tool_calls}" in judge) == (not version.startswith("simple")), version


# -- 级别 1 与 combo 配置 ------------------------------------------------------------------


def test_native_and_combo_configs_parse():
    assert _config("ColloquiumHardNativePolicy").routes[Route.complex].agent_prompt_version is None
    combo = _config("ColloquiumHardComboPolicy", combo_review_min_args_chars=500)
    assert combo.combo_review_min_args_chars == 500


@pytest.mark.parametrize("policy, mutate, needle", [
    ("ColloquiumHardNativePolicy", lambda d: d["servers"][2].pop("tool_call_parser"), "tool_call_parser"),
    ("ColloquiumHardComboPolicy", lambda d: d["servers"][2].pop("enable_auto_tool_choice"), "tool_call_parser"),
    ("ColloquiumHardNativePolicy", lambda d: d["routes"]["complex"].update(agent_prompt_version="agent_hard_v1"),
     "agent_prompt_version"),
    ("ColloquiumHardNativePolicy", lambda d: d["routes"]["complex"].update(judge_reasoning_fallback=True),
     "judge_reasoning_fallback"),
    ("ColloquiumHardNativePolicy", lambda d: d["routes"]["complex"].update(prompt_version="agent_hard_v1"), "hard_v"),
    ("ColloquiumHardComboPolicy", lambda d: d["routes"]["complex"].update(prompt_version="simple_hard_v1"), "hard_v"),
    ("ColloquiumHardNativePolicy", lambda d: d["routes"]["complex"].update(panel_guided_json=True), "panel_guided_json"),
    ("ColloquiumHardNativePolicy", lambda d: d["routes"]["complex"].update(judge_guided_json=True), "judge_guided_json"),
    ("ColloquiumHardComboPolicy", lambda d: d["routes"]["complex"].pop("agent_prompt_version"), "agent_prompt_version"),
    ("ColloquiumHardNativePolicy", lambda d: d.update(combo_review_min_args_chars=500), "combo_review_min_args_chars"),
])
def test_native_configs_reject_what_does_not_apply(policy, mutate, needle):
    data = _config_data(policy)
    mutate(data)
    with pytest.raises(ValueError, match=needle):
        ColloquiumHardSwarmConfig(**data)


# -- 级别 1：原生 judge -----------------------------------------------------------------


_HISTORY = [
    {"role": "system", "content": "You are a coding agent."},
    {"role": "user", "content": "fix the bug in a.py"},
    {"role": "assistant", "content": "", "tool_calls": [
        {"id": "t1", "type": "function", "function": {"name": "fs_read_file", "arguments": '{"path": "a.py"}'}},
        {"id": "t2", "type": "function", "function": {"name": "exec_command", "arguments": '{"command": "pytest"}'}},
    ]},
    {"role": "tool", "tool_call_id": "t1", "content": "def f(): return 1"},
    {"role": "tool", "tool_call_id": "t2", "content": "1 failed"},
]


def _judge_call(model_client):
    return next(c for c in model_client.calls if _is_judge_call(c["model_key"], c["messages"]))


def test_native_judge_reply_goes_to_client_as_is(tmp_path):
    judge_resp = _resp(None, tool_calls=[_call("exec_command", '{"command": "pytest -x"}', "j1")],
                       finish_reason="tool_calls", prompt_tokens=900)

    def handler(model_key, messages, kwargs):
        return judge_resp if _is_judge_call(model_key, messages) else _PANEL[model_key]

    tracer = Tracer(str(tmp_path), enabled=True)
    out, model_client = _run(handler, {**_AGENT_REQUEST, "messages": _HISTORY},
                       config=_config("ColloquiumHardNativePolicy"), tracer=tracer)
    tracer.close()

    message = out["choices"][0]["message"]
    assert message["tool_calls"][0]["function"] == {"name": "exec_command", "arguments": '{"command": "pytest -x"}'}
    assert out["choices"][0]["finish_reason"] == "tool_calls"
    assert out["usage"]["prompt_tokens"] == 900

    judge_call = _judge_call(model_client)
    assert judge_call["tools"] == _TOOLS and judge_call["tool_choice"] == "auto"
    assert judge_call.get("guided_json") is None and judge_call["cot"] == "on"
    # judge 获得完整历史（连续两个工具回答不合并），面板获得合并后的历史
    assert [m["role"] for m in judge_call["messages"]] == ["system", "user", "assistant", "tool", "tool"]
    panel_call = next(c for c in model_client.calls if c["model_key"] == "m/a")
    assert [m["role"] for m in panel_call["messages"]] == ["system", "user", "assistant", "tool"]
    # 面板调用使用匿名的 "Model N" 标签，不带 model_key
    system = judge_call["messages"][0]["content"]
    assert "=== Model 1 ===" in system and '"name": "exec_command"' in system
    assert "m/a" not in system and "m/b" not in system

    (row,) = _traces(tmp_path, "response")
    assert row["policy"] == "ColloquiumHardNativePolicy" and row["judge_mode"] == "native"
    assert row["source"] == "judge" and row["degraded_reason"] is None
    assert [r.get("mode") for r in _traces(tmp_path, "judge")] == ["native"]


def test_native_judge_text_answer_without_leaked_cot():
    def handler(model_key, messages, kwargs):
        if _is_judge_call(model_key, messages):
            return _resp("Model 2 is right because...</think>\n\nThe answer is \\boxed{42}")
        return _resp("42")

    out, _ = _run(handler, {"messages": [{"role": "user", "content": "6*7?"}]},
                  config=_config("ColloquiumHardNativePolicy"))
    assert out["choices"][0]["message"]["content"] == "The answer is \\boxed{42}"


def test_native_max_tool_calls_caps_judge_calls():
    judge_resp = _resp(None, tool_calls=[_call("fs_read_file", '{"path": "a.py"}', "j1"),
                                         _call("fs_read_file", '{"path": "b.py"}', "j2")],
                       finish_reason="tool_calls")

    def handler(model_key, messages, kwargs):
        return judge_resp if _is_judge_call(model_key, messages) else _PANEL[model_key]

    out, _ = _run(handler, _AGENT_REQUEST, config=_config("ColloquiumHardNativePolicy", max_tool_calls=1))
    assert [c["id"] for c in out["choices"][0]["message"]["tool_calls"]] == ["j1"]


def test_native_empty_judge_retries_then_returns_panelist():
    def handler(model_key, messages, kwargs):
        return _resp("") if _is_judge_call(model_key, messages) else _PANEL[model_key]

    out, model_client = _run(handler, _AGENT_REQUEST, config=_config("ColloquiumHardNativePolicy"))
    judge_calls = [c for c in model_client.calls if _is_judge_call(c["model_key"], c["messages"])]
    assert len(judge_calls) == 2 and judge_calls[0]["seed"] != judge_calls[1]["seed"]
    assert out["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] == _A_GREP


def test_native_truncated_judge_returns_panelist():
    def handler(model_key, messages, kwargs):
        if _is_judge_call(model_key, messages):
            return _resp("The fix is to chan", finish_reason="length")
        return _PANEL[model_key]

    out, _ = _run(handler, _AGENT_REQUEST, config=_config("ColloquiumHardNativePolicy"))
    assert out["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] == _A_GREP


# -- combo：长调用 → 级别 0，其余 → 级别 1 ---------------------------------


_LONG_WRITE = json.dumps({"path": "a.py", "content": "x = 1\n" * 600})


def test_combo_long_proposed_call_goes_to_review_json_judge(tmp_path):
    panel = {
        "m/a": _resp("Rewrite a.py.", tool_calls=[_call("fs_write_file", _LONG_WRITE, "a1")]),
        "m/b": _resp("", tool_calls=[_call("exec_command", '{"command": "pytest"}', "b1")]),
    }
    # judge 在复制时“改写”了长内容：必须发出面板成员的原始调用
    reviews = [
        _review("m/a", "fs_write_file", json.dumps({"path": "a.py", "content": "x = 1\n"}), "keep"),
        _review("m/b", "exec_command", '{"command": "pytest"}', "drop"),
    ]

    def handler(model_key, messages, kwargs):
        if _is_judge_call(model_key, messages):
            assert kwargs.get("guided_json") is not None   # 级别 0 的 JSON judge
            return _resp(_agent_judge(reviews))
        return panel[model_key]

    tracer = Tracer(str(tmp_path), enabled=True)
    out, model_client = _run(handler, _AGENT_REQUEST, config=_config("ColloquiumHardComboPolicy"), tracer=tracer)
    tracer.close()

    (call,) = out["choices"][0]["message"]["tool_calls"]
    assert call["function"] == {"name": "fs_write_file", "arguments": _LONG_WRITE}
    assert '`keep` means "run this now"' in _judge_call(model_client)["messages"][0]["content"]
    (row,) = _traces(tmp_path, "response")
    assert row["judge_mode"] == "review_json" and row["longest_args_chars"] == len(_LONG_WRITE)
    assert row["prompt_version"] == "agent_hard_v1"


def test_combo_short_calls_go_to_native_judge(tmp_path):
    judge_resp = _resp(None, tool_calls=[_call("exec_command", _A_GREP, "j1")], finish_reason="tool_calls")

    def handler(model_key, messages, kwargs):
        return judge_resp if _is_judge_call(model_key, messages) else _PANEL[model_key]

    tracer = Tracer(str(tmp_path), enabled=True)
    out, model_client = _run(handler, _AGENT_REQUEST, config=_config("ColloquiumHardComboPolicy"), tracer=tracer)
    tracer.close()

    assert out["choices"][0]["message"]["tool_calls"][0]["id"] == "j1"
    assert _judge_call(model_client).get("guided_json") is None
    (row,) = _traces(tmp_path, "response")
    assert row["judge_mode"] == "native" and row["prompt_version"] == "hard_v1"
    assert row["longest_args_chars"] == len('{"command": "grep -n foo /very/long/path.py"}')


def test_combo_without_tools_uses_native_text_judge():
    def handler(model_key, messages, kwargs):
        if _is_judge_call(model_key, messages):
            assert kwargs.get("guided_json") is None and kwargs.get("tools") is None
            return _resp("The answer is \\boxed{42}")
        return _resp("42")

    out, _ = _run(handler, {"messages": [{"role": "user", "content": "6*7?"}]},
                  config=_config("ColloquiumHardComboPolicy"))
    assert out["choices"][0]["message"]["content"] == "The answer is \\boxed{42}"


# -- 客户端 max_tokens / stop：judge（作答阶段）优先级最高，面板不受影响 ----


# 带预设的策略不经 judge 回答无 tools 的请求：这里只取带 judge 的策略。
@pytest.mark.parametrize("policy", [p for p in HARD_POLICIES if p not in HARD_POLICY_PRESETS])
def test_judge_gets_client_max_tokens_and_stop_over_route(policy):
    def handler(model_key, messages, kwargs):
        if _is_judge_call(model_key, messages):
            return _resp("The answer is 42")
        return _resp("42")

    config = ColloquiumHardSwarmConfig(**_config_data(policy, judge_sampling={"max_tokens": 65536}))
    _, model_client = _run(handler, {"messages": [{"role": "user", "content": "6*7?"}]}, config=config,
                     client_length={"max_tokens": 8192, "stop": ["</x>"]})
    judge = [c for c in model_client.calls if c["model_key"] == "m/judge"]
    panel = [c for c in model_client.calls if c["model_key"] != "m/judge"]
    assert judge and all(c["sampling"]["max_tokens"] == 8192 and c["sampling"]["stop"] == ["</x>"]
                         for c in judge)
    assert panel and all("stop" not in (c.get("sampling") or {})
                         and (c.get("sampling") or {}).get("max_tokens") != 8192 for c in panel)


def test_judge_without_client_length_uses_route_max_tokens():
    def handler(model_key, messages, kwargs):
        if _is_judge_call(model_key, messages):
            return _resp("The answer is 42")
        return _resp("42")

    config = ColloquiumHardSwarmConfig(**_config_data("ColloquiumHardNativePolicy", judge_sampling={"max_tokens": 65536}))
    _, model_client = _run(handler, {"messages": [{"role": "user", "content": "6*7?"}]}, config=config)
    judge = [c for c in model_client.calls if c["model_key"] == "m/judge"]
    assert judge and all(c["sampling"]["max_tokens"] == 65536 for c in judge)


# -- JSON judge 参数中的 "..." 占位符 ---------------------------------------------------

_TOOLS_MAIL = _TOOLS + [
    {"type": "function", "function": {"name": name, "parameters": {"type": "object"}}}
    for name in ("send_email", "turn_finish")
]
_BODY = "Dear student,\n\nyour submission was late by 2 days. " * 20


def _mail_request():
    return {**_AGENT_REQUEST, "tools": _TOOLS_MAIL}


def _mail_panel():
    return {
        "m/a": _resp("", tool_calls=[_call("send_email", json.dumps({"to": "a@x", "body": _BODY}), "a1"),
                                     _call("send_email", json.dumps({"to": "b@x", "body": _BODY + "B"}), "a2")]),
        "m/b": _resp("", tool_calls=[_call("send_email", json.dumps({"to": "a@x", "body": _BODY}), "b1")]),
    }


@pytest.mark.parametrize("review, expected", [
    # keep：源中有两个同名调用，没有唯一的原件；body 按 "to" 从面板中取
    (_review("m/a", "send_email", json.dumps({"to": "b@x", "body": "..."}), "keep"),
     {"to": "b@x", "body": _BODY + "B"}),
    # fix：judge 改了地址，并把 body 缩短为 "[…]"
    (_review("m/b", "send_email", "{}", "fix", fixed=json.dumps({"to": "c@x", "body": "[…]"})),
     {"to": "c@x", "body": _BODY}),
    # body 以省略号截断：面板中有相同的开头，但更长
    (_review("m/b", "send_email", json.dumps({"to": "a@x", "body": "Dear student,\n\nyour submission..."}), "add"),
     {"to": "a@x", "body": _BODY}),
])
def test_review_placeholders_restored_from_panel(review, expected):
    def handler(model_key, messages, kwargs):
        if _is_judge_call(model_key, messages):
            return _resp(_agent_judge([review]))
        return _mail_panel()[model_key]

    out, _ = _run(handler, _mail_request())
    (call,) = out["choices"][0]["message"]["tool_calls"]
    assert call["function"]["name"] == "send_email"
    assert json.loads(call["function"]["arguments"]) == expected


def test_review_placeholder_without_panel_source_is_dropped(tmp_path):
    reviews = [_review("judge", "turn_finish", json.dumps({"task_report": "..."}), "add")]

    def handler(model_key, messages, kwargs):
        if _is_judge_call(model_key, messages):
            return _resp(_agent_judge(reviews))
        return _mail_panel()[model_key]

    tracer = Tracer(str(tmp_path), enabled=True)
    out, _ = _run(handler, _mail_request(), tracer=tracer)
    tracer.close()
    # 带占位符的调用没有发出；judge 既无调用也无文本 → 取第一个面板成员的回答
    assert [c["id"] for c in out["choices"][0]["message"]["tool_calls"]] == ["a1", "a2"]
    (row,) = _traces(tmp_path, "response")
    assert row["source"] == "panel:m/a"
    assert any("task_report" in s for s in row["skipped_calls"])


# -- judge_tools_from_panel ---------------------------------------------------------------------


@pytest.mark.parametrize("judge_calls, expected_source", [
    # judge 自己编造了 fs_write_file → 取最接近 judge 选择的面板成员（fs_read_file 属于 m/b）
    ([_call("fs_read_file", '{"path": "b.py"}', "j1"), _call("fs_write_file", "{}", "j2")], "panel:m/b"),
    # 两个面板成员都调用了工具，judge 却用文本回答 → 取第一个面板成员
    (None, "panel:m/a"),
])
def test_native_judge_tools_from_panel_falls_back(tmp_path, judge_calls, expected_source):
    tools = _TOOLS + [{"type": "function", "function": {"name": "fs_write_file", "parameters": {"type": "object"}}}]
    judge_resp = (_resp(None, tool_calls=judge_calls, finish_reason="tool_calls") if judge_calls
                  else _resp("All done."))

    def handler(model_key, messages, kwargs):
        return judge_resp if _is_judge_call(model_key, messages) else _PANEL[model_key]

    tracer = Tracer(str(tmp_path), enabled=True)
    out, _ = _run(handler, {**_AGENT_REQUEST, "tools": tools},
                  config=_config("ColloquiumHardNativePolicy", judge_tools_from_panel=True), tracer=tracer)
    tracer.close()
    (row,) = _traces(tmp_path, "response")
    assert row["source"] == expected_source and row["degraded_reason"].startswith("judge: not from the panel")
    assert out["choices"][0]["message"]["tool_calls"]


def test_native_judge_tools_from_panel_allows_mix_of_panel_calls():
    # 允许合并两个面板成员的调用：没有新函数
    judge_resp = _resp(None, tool_calls=[_call("fs_read_file", '{"path": "a.py"}', "j1"),
                                         _call("fs_list_files", '{"path": "."}', "j2")],
                       finish_reason="tool_calls")

    def handler(model_key, messages, kwargs):
        return judge_resp if _is_judge_call(model_key, messages) else _PANEL[model_key]

    out, _ = _run(handler, _AGENT_REQUEST, config=_config("ColloquiumHardNativePolicy", judge_tools_from_panel=True))
    assert [c["id"] for c in out["choices"][0]["message"]["tool_calls"]] == ["j1", "j2"]


def test_review_judge_tools_from_panel_drops_new_function():
    tools = _TOOLS + [{"type": "function", "function": {"name": "fs_write_file", "parameters": {"type": "object"}}}]
    reviews = [_review("m/a", "exec_command", _A_GREP, "keep"),
               _review("judge", "fs_write_file", '{"path": "a.py", "content": "x"}', "add")]

    def handler(model_key, messages, kwargs):
        if _is_judge_call(model_key, messages):
            return _resp(_agent_judge(reviews))
        return _PANEL[model_key]

    request = {**_AGENT_REQUEST, "tools": tools}
    out, _ = _run(handler, request)
    assert len(out["choices"][0]["message"]["tool_calls"]) == 2
    out, _ = _run(handler, request, config=_config(judge_tools_from_panel=True))
    assert [c["function"]["name"] for c in out["choices"][0]["message"]["tool_calls"]] == ["exec_command"]


# -- skip_judge_on_panel_agreement / skip_judge_without_tools ----------------------------------


@pytest.mark.parametrize("policy", list(HARD_POLICIES))
def test_panel_agreement_skips_judge(tmp_path, policy):
    panel = {
        "m/a": _resp("", tool_calls=[_call("fs_read_file", '{"path": "a.py"}', "a1")]),
        "m/b": _resp("", tool_calls=[_call("fs_read_file", '{"path": "src/a.py"}', "b1"),
                                     _call("fs_read_file", '{"path": "b.py"}', "b2")]),
    }

    def handler(model_key, messages, kwargs):
        assert not _is_judge_call(model_key, messages), "the judge must not be called when the panel agrees"
        return panel[model_key]

    tracer = Tracer(str(tmp_path), enabled=True)
    out, model_client = _run(handler, _AGENT_REQUEST, config=_config(policy, skip_judge_on_panel_agreement=True),
                       tracer=tracer)
    tracer.close()
    assert [c["id"] for c in out["choices"][0]["message"]["tool_calls"]] == ["a1"]
    assert out["choices"][0]["finish_reason"] == "tool_calls"
    (row,) = _traces(tmp_path, "response")
    assert row["source"] == "panel:m/a" and row["judge_skipped"] == "panel_agreement"
    assert row["judge_mode"] is None and row["degraded_reason"] is None


def test_panel_disagreement_still_goes_to_judge():
    judge_resp = _resp(None, tool_calls=[_call("exec_command", _A_GREP, "j1")], finish_reason="tool_calls")

    def handler(model_key, messages, kwargs):
        return judge_resp if _is_judge_call(model_key, messages) else _PANEL[model_key]

    out, model_client = _run(handler, _AGENT_REQUEST,
                       config=_config("ColloquiumHardComboPolicy", skip_judge_on_panel_agreement=True))
    assert out["choices"][0]["message"]["tool_calls"][0]["id"] == "j1"


@pytest.mark.parametrize("policy", _TEXT_JUDGE_POLICIES)
def test_without_tools_first_panelist_answers_alone(tmp_path, policy):
    def handler(model_key, messages, kwargs):
        assert model_key == "m/a", f"only the first panelist is called, not {model_key}"
        return _resp(json.dumps({"analysis": {"key_arguments": "", "uncertainties": "",
                                              "alternative_perspectives": ""}, "final_answer": "<summary/>"})
                     if policy == "ColloquiumHardPolicy" else "<summary/>")

    tracer = Tracer(str(tmp_path), enabled=True)
    out, model_client = _run(handler, {"messages": [{"role": "user", "content": "summarize"}]},
                       config=_config(policy, skip_judge_without_tools=True), tracer=tracer)
    tracer.close()
    assert out["choices"][0]["message"]["content"] == "<summary/>"
    assert [c["model_key"] for c in model_client.calls] == ["m/a"]
    (row,) = _traces(tmp_path, "response")
    assert row["source"] == "panel:m/a" and row["judge_skipped"] == "no_tools"


def test_without_tools_empty_first_panelist_falls_back_to_full_turn():
    def handler(model_key, messages, kwargs):
        if _is_judge_call(model_key, messages):
            return _resp("judge text")
        return _resp("") if model_key == "m/a" else _resp("b text")

    out, model_client = _run(handler, {"messages": [{"role": "user", "content": "summarize"}]},
                       config=_config("ColloquiumHardComboPolicy", skip_judge_without_tools=True))
    assert out["choices"][0]["message"]["content"] == "judge text"
    assert sorted({c["model_key"] for c in model_client.calls}) == ["m/a", "m/b", "m/judge"]


# -- judge_panel_position：面板回答放在末尾（judge 的前缀缓存）------------------------


@pytest.mark.parametrize("lang", ["en", "ru"])
@pytest.mark.parametrize("version", ["hard_v1", "hard_v2", "agent_hard_v1", "simple_hard_v1"])
def test_hard_judge_prompts_split_into_static_and_panel_tail(lang, version):
    from colloquium.utils.prompts_loader import load_prompt
    from colloquium.utils.schemas import split_panel_tail

    static, tail = split_panel_tail(load_prompt("full_colloquium", "judge", lang, version))
    assert "{panel_" not in static and static.strip()
    assert tail.split("\n", 1)[1].startswith("{panel_text}")


def _two_turns(policy: str, position: str):
    """同一任务的两个回合，面板回答不同 → judge 调用。"""
    seen = []
    history2 = _AGENT_REQUEST["messages"] + [
        {"role": "assistant", "content": "", "tool_calls": [{"id": "t1", "type": "function", "function": {
            "name": "fs_read_file", "arguments": '{"path": "a.py"}'}}]},
        {"role": "tool", "tool_call_id": "t1", "content": "x = 1"},
    ]
    for history, panel in ((_AGENT_REQUEST["messages"], _PANEL), (history2, {
        "m/a": _resp("Run the tests.", tool_calls=[_call("exec_command", '{"command": "pytest"}', "a9")]),
        "m/b": _resp("Read b.py.", tool_calls=[_call("fs_read_file", '{"path": "b.py"}', "b9")]),
    })):
        def handler(model_key, messages, kwargs, panel=panel):
            if _is_judge_call(model_key, messages):
                seen.append(messages)
                return _resp(None, tool_calls=[_call("exec_command", _A_GREP, "j1")], finish_reason="tool_calls")
            return panel[model_key]
        _run(handler, {**_AGENT_REQUEST, "messages": history},
             config=_config(policy, judge_panel_position=position))
    return seen


@pytest.mark.parametrize("policy", ["ColloquiumHardNativePolicy", "ColloquiumHardComboPolicy"])
def test_tail_panel_goes_last_and_judge_prefix_is_stable(policy):
    first, second = _two_turns(policy, "tail")
    # judge 的 system 是不含面板回答的静态提示词，两个回合相同
    assert first[0]["role"] == "system" and "PANEL ANSWERS:\n" not in first[0]["content"]
    assert first[0] == second[0]
    # 面板回答作为最后一条 user 消息，并注明“这不是用户的消息”
    assert first[-1]["role"] == "user" and "not a message from the user" in first[-1]["content"]
    assert "PANEL ANSWERS" in second[-1]["content"] and "Run the tests." in second[-1]["content"]
    # 第二回合的前缀（不含尾部）延续第一回合：历史的 KV 被复用
    assert second[:len(first) - 1] == first[:-1]


def test_head_default_keeps_panel_in_system():
    first, second = _two_turns("ColloquiumHardNativePolicy", "head")
    assert "PANEL ANSWERS:\n" in first[0]["content"] and first[0] != second[0]
    assert first[-1]["role"] == "user" and "PANEL ANSWERS" not in first[-1]["content"]


def test_tail_review_judge_merges_into_trailing_user_message():
    # JSON judge 合并角色（merge_roles）：历史以 user 结尾 → 尾部追加到它后面
    seen = []

    def handler(model_key, messages, kwargs):
        if _is_judge_call(model_key, messages):
            seen.append(messages)
            return _resp(_agent_judge([_review("m/a", "exec_command", _A_GREP, "keep")]))
        return _PANEL[model_key]

    _run(handler, _AGENT_REQUEST, config=_config(judge_panel_position="tail"))
    (messages,) = seen
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[-1]["content"].startswith("fix the bug in a.py\n\nExpert proposals for this turn")
    assert "PANEL TOOL CALLS" in messages[-1]["content"]


@pytest.mark.parametrize("lang", ["en", "ru"])
def test_tail_static_says_where_panel_block_is(lang):
    from colloquium.utils.schemas import build_judge_messages

    path = os.path.join(os.path.dirname(__file__), "..", "..", "prompts", "full_colloquium", "judge",
                        f"prompt_{lang}_hard_v2.md")
    with open(path, encoding="utf-8") as f:
        template = f.read()
    history = [{"role": "system", "content": "UA"}, {"role": "user", "content": "task"}]
    kwargs = {"panel_text": "P", "panel_tool_calls": "C"}
    tail = build_judge_messages(history, template, kwargs, lang=lang, panel_position="tail",
                                merge_roles=False)
    head = build_judge_messages(history, template, kwargs, lang=lang, panel_position="head",
                                merge_roles=False)
    frame = tail[-1]["content"].split("\n\n", 1)[0]
    layout = tail[0]["content"]
    assert frame in layout and layout.index(frame) < layout.index("UA")
    assert frame not in head[0]["content"]


def test_config_rejects_unknown_panel_position():
    with pytest.raises(ValueError, match="judge_panel_position"):
        _config(judge_panel_position="middle")


# -- HardComboEconomyOptimized / HardComboEconomyServiceNoCoT --------------------------------


@pytest.mark.parametrize("policy", ["HardComboEconomyOptimized", "HardComboEconomyServiceNoCoT"])
def test_economy_policies_switch_their_flags_on(policy):
    cfg = _config(policy)
    assert cfg.skip_judge_without_tools and cfg.skip_judge_on_panel_agreement and cfg.judge_tools_from_panel
    assert cfg.judge_panel_position == "tail"
    # YAML 中相同的值没问题，不同的值则报错：没有该标志就是另一种策略
    assert _config(policy, skip_judge_on_panel_agreement=True).skip_judge_on_panel_agreement
    with pytest.raises(ValueError, match="judge_panel_position"):
        _config(policy, judge_panel_position="head")


def test_economy_optimized_allows_judge_to_choose_other_tools():
    cfg = _config("HardComboEconomyOptimized", judge_tools_from_panel=False)
    assert not cfg.judge_tools_from_panel
    assert cfg.skip_judge_without_tools and cfg.skip_judge_on_panel_agreement
    assert cfg.judge_panel_position == "tail"
    with pytest.raises(ValueError, match="judge_tools_from_panel"):
        _config("HardComboEconomyServiceNoCoT", judge_tools_from_panel=False)


def test_combo_without_preset_keeps_flags_off():
    cfg = _config("ColloquiumHardComboPolicy")
    assert not cfg.skip_judge_on_panel_agreement and cfg.judge_panel_position == "head"


def test_service_model_rejected_for_other_policies():
    with pytest.raises(ValueError, match="service_model"):
        _config("HardComboEconomyOptimized", service_model="m/a")


@pytest.mark.parametrize("service, expected", [(None, "m/a"), ("m/b", "m/b")])
def test_service_nocot_calls_one_model_without_cot(tmp_path, service, expected):
    policy = "HardComboEconomyServiceNoCoT"
    request = {"messages": [{"role": "system", "content": "You summarize."},
                            {"role": "user", "content": "summarize"}]}

    def handler(model_key, messages, kwargs):
        return _resp("<summary/>")

    tracer = Tracer(str(tmp_path), enabled=True)
    extra = {"service_model": service} if service else {}
    out, model_client = _run(handler, request, config=_config(policy, **extra),
                       tracer=tracer, client_length={"max_tokens": 4096})
    tracer.close()
    assert out["choices"][0]["message"]["content"] == "<summary/>"
    (call,) = model_client.calls
    assert call["model_key"] == expected and call["cot"] == "off"
    assert call["messages"] == request["messages"]          # 没有阶段提示词，历史原样传递
    assert call["sampling"] == {"max_tokens": 4096} and call["tools"] is None
    (row,) = _traces(tmp_path, "response")
    assert row["source"] == f"service:{expected}" and row["judge_skipped"] == "service"
    assert row["policy"] == policy


def test_service_nocot_keeps_combo_and_requires_cot_off():
    cfg = _config("HardComboEconomyServiceNoCoT", service_model="m/b", combo_review_min_args_chars=3000)
    assert cfg.service_model == "m/b" and cfg.combo_review_min_args_chars == 3000
    data = _config_data("HardComboEconomyServiceNoCoT")
    data["servers"][0].pop("cot")
    with pytest.raises(ValueError, match="cot.off"):
        ColloquiumHardSwarmConfig(**data)


def test_service_nocot_judge_keeps_own_view_on_disagreement(tmp_path):
    """面板意见不一 → 带 CoT 的原生 hard_v2 judge；它自己（修正后）的调用发给客户端。"""
    seen = []

    def handler(model_key, messages, kwargs):
        if _is_judge_call(model_key, messages):
            seen.append((messages, kwargs))
            return _resp("", tool_calls=[_call("exec_command", '{"command": "grep -rn foo src/"}', "j1")])
        return _PANEL[model_key]

    tracer = Tracer(str(tmp_path), enabled=True)
    out, model_client = _run(handler, _AGENT_REQUEST, config=_config("HardComboEconomyServiceNoCoT"), tracer=tracer)
    tracer.close()
    (call,) = out["choices"][0]["message"]["tool_calls"]
    assert call["id"] == "j1" and call["function"]["arguments"] == '{"command": "grep -rn foo src/"}'
    ((messages, kwargs),) = seen
    assert kwargs["cot"] == "on"
    assert any("First form your own view" in str(m.get("content")) for m in messages)  # hard_v2 提示词
    assert not any(c.get("cot") == "off" for c in model_client.calls)        # 带 tools 的回合：不用服务模型
    (row,) = _traces(tmp_path, "response")
    assert row["policy"] == "HardComboEconomyServiceNoCoT" and row["judge_mode"] != "select"
