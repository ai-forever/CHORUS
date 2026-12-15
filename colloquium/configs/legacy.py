"""Translate public configuration names used by earlier CHORUS releases."""

import os
from pathlib import Path


def config_env(name, default=None):
    value = os.environ.get(name)
    if value is None and name.startswith("COLLOQUIUM_"):
        value = os.environ.get("FUSION_" + name.removeprefix("COLLOQUIUM_"))
    return default if value is None else value


def _rename_keys(values, names):
    result = dict(values)
    for old, new in names.items():
        if old in result:
            if new in result:
                raise ValueError(f"config specifies both {old!r} and {new!r}")
            result[new] = result.pop(old)
    return result


SWARM_NAMES = {
    "FusionSwarm": "ColloquiumSwarm",
    "FusionHardSwarm": "ColloquiumHardSwarm",
}


def canonical_config(data):
    """Only translate schema fields. Model IDs and user-supplied paths are opaque."""
    fields = {f"classifier_{suffix}": f"complexity_classifier_{suffix}"
              for suffix in ("prompt_version", "prompt_lang", "task_type", "sampling")}
    data = _rename_keys(data, {**fields, "panel_router": "panel_selector"})
    name = data.get("swarm_class")
    if isinstance(name, str) and name.removeprefix("fusion.") in SWARM_NAMES:
        data["swarm_class"] = "colloquium." + SWARM_NAMES[name.removeprefix("fusion.")]
    if isinstance(data.get("roles"), dict):
        data["roles"] = _rename_keys(data["roles"], {"classifier": "complexity_classifier"})
    if isinstance(data.get("panel_selector"), dict):
        spec = _rename_keys(data["panel_selector"], {"router_class": "selector_class"})
        if spec.get("selector_class") == "StructuredRouterPanel":
            spec["selector_class"] = "StructuredPanelSelector"
        data["panel_selector"] = spec
    if isinstance(data.get("routes"), dict):
        routes = dict(data["routes"])
        for route, spec in routes.items():
            if isinstance(spec, dict) and isinstance(spec.get("policy"), str):
                routes[route] = {**spec, "policy": spec["policy"].replace("Fusion", "Colloquium")}
        data["routes"] = routes
    return data


def resolve_config_path(path):
    """Allow old launch commands to locate renamed presets in the repository."""
    path = Path(path)
    if path.is_file():
        return path
    package = Path(__file__).resolve().parents[1]
    try:
        relative = path.resolve().relative_to(package.parent / "fusion" / "configs")
    except ValueError:
        return path
    if not relative.name:
        return path
    name = relative.name.replace("fusion", "colloquium").replace("router_panel", "panel_selector")
    return package / "configs" / relative.with_name(name)
