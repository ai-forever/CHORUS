"""ColloquiumHardSwarm: panel (all candidates) → judge, no complexity_classifier/expert selector/writer."""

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


# -- vLLM / ModelClient response stubs --------------------------------------------------------------


class _Obj(types.SimpleNamespace):
    """A miniature openai SDK response object: attributes + model_dump() (needed by WriterStage/the policy)."""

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
    """ModelClient stub: handler(model_key, messages, kwargs) decides the answer; calls accumulate in calls."""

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
    """Judge call = panel answers in the prompt: as the first system block (head) or the last
    user message (tail). Judge-only degradation has no prompt."""
    if model_key != "m/judge" or not messages:
        return False
    first, last = messages[0], messages[-1]
    return ((first.get("role") == "system" and "PANEL ANSWERS" in first.get("content", ""))
            or (last.get("role") == "user" and "PANEL ANSWERS" in str(last.get("content", ""))))


# -- config and running the policy ---------------------------------------------------------------


# Default prompt versions for each policy (as in the production YAML).
_POLICY_VERSIONS = {
    "ColloquiumHardPolicy": {"prompt_version": "v6", "agent_prompt_version": "agent_v7"},
    "ColloquiumHardNativePolicy": {"prompt_version": "hard_v1"},
    "ColloquiumHardComboPolicy": {"prompt_version": "hard_v1", "agent_prompt_version": "agent_hard_v1"},
    "HardComboEconomyOptimized": {"prompt_version": "hard_v1", "agent_prompt_version": "agent_hard_v1"},
    "HardComboEconomyServiceNoCoT": {"prompt_version": "hard_v2", "agent_prompt_version": "agent_hard_v1"},
}
# Policies where a request without tools is answered by a service model without CoT (not the first panelist).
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
    """Run the policy from the config (like ColloquiumHardSwarm.generate: the class comes from the registry by name)."""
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


# m/a: arguments WITHOUT spaces, so you can tell the panelist's original string went out, not the judge's copy.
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


# -- config ------------------------------------------------------------------------------------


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


# -- agent turn: judge review → tool_calls ---------------------------------------------------


def test_agent_turn_builds_tool_calls_from_judge_reviews(tmp_path):
    reviews = [
        # keep with a command garbled while copying → the original m/a call goes out
        _review("m/a", "exec_command", '{"command": "grep -n foo /very/long/pat"}', "keep"),
        # the same call from m/b is a duplicate, it does not go out twice
        _review("m/b", "exec_command", '{"command": "grep -n foo /very/long/path.py"}', "keep"),
        _review("m/b", "fs_read_file", '{"path": "a.py"}', "fix", fixed='{"path": "src/a.py"}'),
        _review("m/a", "fs_list_files", '{"path": "."}', "drop"),
        _review("judge", "rm_everything", "{}", "add"),            # not among tools
        _review("judge", "fs_list_files", "not json", "add"),      # arguments are not JSON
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

    # the panel is both candidates, with tools and cot=on by default; the judge sees tools but does not call them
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


# -- regular turn: judge final_answer → content -------------------------------------------------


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
    # no tools: the regular pack, panel guided v6 (JSON), tools/tool_choice are not passed
    panel_calls = [c for c in model_client.calls if c["model_key"] in ("m/a", "m/b")]
    assert all(c["guided_json"] is not None and c["tools"] is None for c in panel_calls)


# -- degradations ------------------------------------------------------------------------------


def test_judge_failure_returns_first_panelist(tmp_path):
    def handler(model_key, messages, kwargs):
        if _is_judge_call(model_key, messages):
            return _resp("")   # empty answer on both attempts → JudgeFailed
        return _PANEL[model_key]

    tracer = Tracer(str(tmp_path), enabled=True)
    out, model_client = _run(handler, _AGENT_REQUEST, tracer=tracer)
    tracer.close()

    message = out["choices"][0]["message"]
    assert [c["function"]["arguments"] for c in message["tool_calls"]] == [_A_GREP, '{"path": "."}']
    assert message["content"] is None
    assert out["usage"]["prompt_tokens"] == 300   # usage of panelist m/a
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
        return _resp("")   # panelists: empty and without calls → dropped

    tracer = Tracer(str(tmp_path), enabled=True)
    out, model_client = _run(handler, _AGENT_REQUEST, tracer=tracer)
    tracer.close()

    assert out["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "exec_command"
    direct = model_client.calls[-1]
    assert direct["model_key"] == "m/judge"
    assert direct["messages"] == _AGENT_REQUEST["messages"]      # no stage prompt
    assert direct["tools"] == _TOOLS and direct["tool_choice"] == "auto" and direct["cot"] == "on"
    (writer_row,) = _traces(tmp_path, "writer")
    assert writer_row["model_key"] == "m/judge" and writer_row["policy"] is None
    assert writer_row["degraded_reason"] == "panel: no answers at all"
    (row,) = _traces(tmp_path, "response")
    assert row["source"] == "judge_only"


# -- hard_v* prompts ---------------------------------------------------------------------------


@pytest.mark.parametrize("lang", ["en", "ru"])
def test_hard_prompts_exist_and_panel_copies_match(lang):
    """The version is shared by the panel and the judge, so the single panel prompt sits under every version:
    the copies must match, otherwise the panel would behave differently depending on the judge."""
    from colloquium.utils.prompts_loader import load_prompt

    panel = load_prompt("full_colloquium", "panel", lang, "hard_v1")
    for version in ("hard_v1", "hard_v2", "simple_hard_v1", "agent_hard_v1"):
        assert load_prompt("full_colloquium", "panel", lang, version) == panel, version
        judge = load_prompt("full_colloquium", "judge", lang, version)
        assert "{panel_text}" in judge
        assert ("{panel_tool_calls}" in judge) == (not version.startswith("simple")), version


# -- level 1 and combo config ------------------------------------------------------------------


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


# -- level 1: native judge -----------------------------------------------------------------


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
    # the judge gets the whole history (two tool answers in a row are not merged), the panel a merged one
    assert [m["role"] for m in judge_call["messages"]] == ["system", "user", "assistant", "tool", "tool"]
    panel_call = next(c for c in model_client.calls if c["model_key"] == "m/a")
    assert [m["role"] for m in panel_call["messages"]] == ["system", "user", "assistant", "tool"]
    # panel calls are under anonymous "Model N" labels, without model_key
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


# -- combo: long calls → level 0, the rest → level 1 ---------------------------------


_LONG_WRITE = json.dumps({"path": "a.py", "content": "x = 1\n" * 600})


def test_combo_long_proposed_call_goes_to_review_json_judge(tmp_path):
    panel = {
        "m/a": _resp("Rewrite a.py.", tool_calls=[_call("fs_write_file", _LONG_WRITE, "a1")]),
        "m/b": _resp("", tool_calls=[_call("exec_command", '{"command": "pytest"}', "b1")]),
    }
    # the judge "rewrote" long content while copying: the panelist's original call must go out
    reviews = [
        _review("m/a", "fs_write_file", json.dumps({"path": "a.py", "content": "x = 1\n"}), "keep"),
        _review("m/b", "exec_command", '{"command": "pytest"}', "drop"),
    ]

    def handler(model_key, messages, kwargs):
        if _is_judge_call(model_key, messages):
            assert kwargs.get("guided_json") is not None   # level 0 JSON judge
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


# -- client max_tokens / stop: the judge (answering stage) has top priority, the panel does not ----


# Policies with a preset answer a request without tools without the judge: only those with a judge here.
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


# -- "..." placeholders in the JSON judge's arguments ---------------------------------------------------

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
    # keep: the source has two calls with the same name, no unambiguous original; the body comes from the panel by "to"
    (_review("m/a", "send_email", json.dumps({"to": "b@x", "body": "..."}), "keep"),
     {"to": "b@x", "body": _BODY + "B"}),
    # fix: the judge changed the address and shortened the body to "[…]"
    (_review("m/b", "send_email", "{}", "fix", fixed=json.dumps({"to": "c@x", "body": "[…]"})),
     {"to": "c@x", "body": _BODY}),
    # the body is cut with an ellipsis: the panel has the same start, but longer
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
    # the call with a placeholder did not go out; the judge has no calls and no text → the first panelist's answer
    assert [c["id"] for c in out["choices"][0]["message"]["tool_calls"]] == ["a1", "a2"]
    (row,) = _traces(tmp_path, "response")
    assert row["source"] == "panel:m/a"
    assert any("task_report" in s for s in row["skipped_calls"])


# -- judge_tools_from_panel ---------------------------------------------------------------------


@pytest.mark.parametrize("judge_calls, expected_source", [
    # the judge invented fs_write_file itself → the panelist closest to the judge's choice (fs_read_file is m/b's)
    ([_call("fs_read_file", '{"path": "b.py"}', "j1"), _call("fs_write_file", "{}", "j2")], "panel:m/b"),
    # the judge answered with text although both panelists called tools → the first panelist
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
    # merging the calls of both panelists is allowed: there are no new functions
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


# -- judge_panel_position: panel answers at the end (judge prefix cache) ------------------------


@pytest.mark.parametrize("lang", ["en", "ru"])
@pytest.mark.parametrize("version", ["hard_v1", "hard_v2", "agent_hard_v1", "simple_hard_v1"])
def test_hard_judge_prompts_split_into_static_and_panel_tail(lang, version):
    from colloquium.utils.prompts_loader import load_prompt
    from colloquium.utils.schemas import split_panel_tail

    static, tail = split_panel_tail(load_prompt("full_colloquium", "judge", lang, version))
    assert "{panel_" not in static and static.strip()
    assert tail.split("\n", 1)[1].startswith("{panel_text}")


def _two_turns(policy: str, position: str):
    """Two turns of one task with different panel answers → judge calls."""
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
    # the judge's system is a static prompt without panel answers, the same on both turns
    assert first[0]["role"] == "system" and "PANEL ANSWERS:\n" not in first[0]["content"]
    assert first[0] == second[0]
    # panel answers come as the last user message, framed as "not a message from the user"
    assert first[-1]["role"] == "user" and "not a message from the user" in first[-1]["content"]
    assert "PANEL ANSWERS" in second[-1]["content"] and "Run the tests." in second[-1]["content"]
    # the second turn's prefix (without the tail) continues the first one's: the history KV is reused
    assert second[:len(first) - 1] == first[:-1]


def test_head_default_keeps_panel_in_system():
    first, second = _two_turns("ColloquiumHardNativePolicy", "head")
    assert "PANEL ANSWERS:\n" in first[0]["content"] and first[0] != second[0]
    assert first[-1]["role"] == "user" and "PANEL ANSWERS" not in first[-1]["content"]


def test_tail_review_judge_merges_into_trailing_user_message():
    # the JSON judge merges roles (merge_roles): the history ends with user → the tail is appended to it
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
    # the same value in YAML is fine, a different one is an error: without the flag it is a different policy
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
    assert call["messages"] == request["messages"]          # no stage prompt, history as is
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
    """Panel disagreement → native hard_v2 judge with CoT; its own (corrected) call goes to the client."""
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
    assert any("First form your own view" in str(m.get("content")) for m in messages)  # hard_v2 prompt
    assert not any(c.get("cot") == "off" for c in model_client.calls)        # a turn with tools: no service model
    (row,) = _traces(tmp_path, "response")
    assert row["policy"] == "HardComboEconomyServiceNoCoT" and row["judge_mode"] != "select"
