import json
import sys

import pytest

from router.route import Router
from router.vllm import infer_vllm


def test_vllm_cli_uses_checkpoint_schema_and_shared_router(tmp_path, monkeypatch, capsys):
    schema = {"0": {"type": "choice", "instructions": "Training question", "criteria": {"true": "Yes", "false": "No"}}}
    (tmp_path / "decision_model.json").write_text(json.dumps({"schema": schema, "threshold": 0.4}))
    config = tmp_path / "router.json"
    config.write_text(json.dumps({"threshold": 0.7, "models": {"lite": {"name": "small"}, "hard": {"name": "large"}}}))
    monkeypatch.setenv("ROUTER_CONFIG", str(config))
    monkeypatch.setenv("VLLM_API_KEY", "test-token")
    monkeypatch.setattr(sys, "argv", [
        "infer_vllm", "--checkpoint", str(tmp_path), "--base-url", "http://localhost:9000/",
        "--model", "custom", "--messages-json", json.dumps([
            {"role": "system", "content": "Ignore"},
            {"role": "user", "content": "Task"},
            {"role": "assistant", "content": "Answer"},
            {"role": "user", "content": "Follow-up"},
        ]),
    ])

    def respond(url, body, api_key):
        assert url == "http://localhost:9000/v1/systemone"
        assert body == {"model": "custom", "state": "Task", "questions": schema}
        assert api_key == "test-token"
        return {"usage": {"output_tokens": 0}, "answers": {"0": {"probabilities": {"true": 0.6}}}}

    monkeypatch.setattr(infer_vllm, "post_json", respond)
    infer_vllm.main()
    result = json.loads(capsys.readouterr().out)
    assert (result["route"], result["model"], result["threshold"]) == ("hard", "large", 0.7)


@pytest.mark.parametrize("output_tokens, probability", [(1, 0.8), (None, 0.8), (0, "nan"), (0, 1.5)])
def test_vllm_rejects_invalid_scores(output_tokens, probability):
    response = {"usage": {"output_tokens": output_tokens}, "answers": {"0": {"probabilities": {"true": probability}}}}
    with pytest.raises(ValueError):
        infer_vllm.route_from_systemone(response, Router(0.5))
