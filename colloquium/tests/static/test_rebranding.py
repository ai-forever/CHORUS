import json
from pathlib import Path

import pytest
import yaml

from colloquium import ColloquiumSwarm, ColloquiumSwarmConfig
from colloquium.configs.legacy import config_env
from colloquium.serve import load_swarm
from colloquium.utils.tracer import Tracer

ROOT = Path(__file__).resolve().parents[3]


def test_legacy_config_resolves_to_canonical_fields(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENROUTER_API_KEY", "offline")
    path = ROOT / "colloquium/configs/remote/structured_custom.yaml"
    data = yaml.safe_load(path.read_text())
    canonical = ColloquiumSwarmConfig.model_validate(data)
    data["swarm_class"] = "fusion.FusionSwarm"
    data["roles"]["classifier"] = data["roles"].pop("complexity_classifier")
    data["panel_router"] = data.pop("panel_selector")
    data["panel_router"].pop("selector_class")
    data["panel_router"]["router_class"] = "StructuredRouterPanel"
    for key in list(data):
        if key.startswith("complexity_classifier_"):
            data[key.removeprefix("complexity_")] = data.pop(key)
    for route in data["routes"].values():
        route["policy"] = route["policy"].replace("Colloquium", "Fusion")
    old = tmp_path / "custom.yaml"
    old.write_text(yaml.safe_dump(data))
    assert type(load_swarm(str(old))) is ColloquiumSwarm
    assert ColloquiumSwarmConfig.model_validate(data) == canonical
    data["panel_selector"] = {}
    with pytest.raises(ValueError, match="both 'panel_router' and 'panel_selector'"):
        ColloquiumSwarmConfig.model_validate(data)


def test_legacy_launch_and_environment(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "offline")
    monkeypatch.setenv("FUSION_PORT", "8123")
    monkeypatch.delenv("COLLOQUIUM_PORT", raising=False)
    assert config_env("COLLOQUIUM_PORT") == "8123"
    monkeypatch.setenv("COLLOQUIUM_PORT", "8444")
    assert config_env("COLLOQUIUM_PORT") == "8444"
    assert isinstance(load_swarm(str(ROOT / "fusion/configs/remote/full_fusion_large.yaml")), ColloquiumSwarm)


def test_stage_trace_names(tmp_path):
    tracer = Tracer(str(tmp_path), enabled=True)
    tracer.complexity_classifier("r", route="simple")
    tracer.panel_selector("r", domain="math")
    tracer.close()
    for stage in ("complexity_classifier", "panel_selector"):
        row = json.loads((tmp_path / f"{stage}.jsonl").read_text())
        assert (row["stage"], row["request_id"]) == (stage, "r")
