"""Loading and formatting prompts."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from typing import Any, Dict, Optional

# the loader lives in utils/, prompts/ is at the package root (one level up).
_PROMPTS_ROOT = os.path.join(os.path.dirname(os.path.dirname(__file__)), "prompts")

PANEL_SELECTOR_PROMPTS_DIRS = ("non_agentic", "agentic")
DEFAULT_PANEL_SELECTOR_PROMPTS_DIR = "non_agentic"


def _panel_selector_path(prompts_dir: str, filename: str) -> str:
    if prompts_dir not in PANEL_SELECTOR_PROMPTS_DIRS:
        raise ValueError(
            f"panel_selector.prompts_dir must be one of {PANEL_SELECTOR_PROMPTS_DIRS}, got {prompts_dir!r}",
        )
    return os.path.join(_PROMPTS_ROOT, "full_colloquium", "panel_selector", prompts_dir, filename)


@lru_cache(maxsize=None)
def _read(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def load_prompt(policy: str, stage: str, lang: str, version: str) -> str:
    """Stage prompt template within a policy. The version is required (no default:
    versions come from the config, see RouteSpec.prompt_version/writer_prompt_version)."""
    path = os.path.join(_PROMPTS_ROOT, policy, stage, f"prompt_{lang}_{version}.md")
    return _read(path)


def load_complexity_classifier_prompt(version: str, lang: str = "ru") -> str:
    """ComplexityClassifier prompt (shared by all policies). Version and language come from the config
    (config.complexity_classifier_prompt_version / complexity_classifier_prompt_lang). lang defaults to 'ru'."""
    path = os.path.join(_PROMPTS_ROOT, "complexity_classifier", f"prompt_{lang}_{version}.md")
    return _read(path)


def _panel_selector_prompt_filename(base: str, prompt_version: str) -> str:
    """``base`` without extension → ``base.json`` (v1) or ``base_v2.json`` and so on."""
    version = (prompt_version or "v1").strip().lower()
    if version in ("", "v1", "1"):
        return f"{base}.json"
    if not version.startswith("v"):
        version = f"v{version}"
    return f"{base}_{version}.json"


def _load_panel_selector_prompt_from(filename: str, model_key: str, lang: str, prompts_dir: str) -> str:
    path = _panel_selector_path(prompts_dir, filename)
    records = json.loads(_read(path))
    matches = [
        item["prompt"]
        for item in records
        if item.get("model") == model_key and item.get("lang") == lang
    ]
    if not matches:  # the model is not in the file → the shared prompt ("model": "*")
        matches = [item["prompt"] for item in records
                   if item.get("model") == "*" and item.get("lang") == lang]
    if len(matches) != 1:
        raise ValueError(
            f"{prompts_dir}/{filename} model={model_key!r}, lang={lang!r}: "
            f"expected 1 match, got {len(matches)}",
        )
    return str(matches[0])


@lru_cache(maxsize=None)
def load_structured_panel_selector_prompt(
    model_key: str, lang: str, prompt_version: str = "v1",
    prompts_dir: str = DEFAULT_PANEL_SELECTOR_PROMPTS_DIR,
) -> str:
    """StructuredPanelSelector prompt (prompts_structured_panel_selector.json / _v2, …)."""
    return _load_panel_selector_prompt_from(
        _panel_selector_prompt_filename("prompts_structured_panel_selector", prompt_version),
        model_key,
        lang,
        prompts_dir,
    )


@lru_cache(maxsize=None)
def load_structured_panel_selector_verifiable_prompt(
    model_key: str, lang: str, prompt_version: str = "v1",
    prompts_dir: str = DEFAULT_PANEL_SELECTOR_PROMPTS_DIR,
) -> str:
    """StructuredPanelSelector + verifiability prompt (…_verifiable.json / _v2, …)."""
    return _load_panel_selector_prompt_from(
        _panel_selector_prompt_filename("prompts_structured_panel_selector_verifiable", prompt_version),
        model_key,
        lang,
        prompts_dir,
    )


@lru_cache(maxsize=None)
def load_domain_few_shots(prompts_dir: str = DEFAULT_PANEL_SELECTOR_PROMPTS_DIR) -> Dict[str, Any]:
    """Few-shot domain examples for StructuredPanelSelector (domain_few_shots.json)."""
    path = _panel_selector_path(prompts_dir, "domain_few_shots.json")
    data = json.loads(_read(path))
    if not isinstance(data, dict):
        raise ValueError("domain_few_shots.json must contain a JSON object")
    for lang in ("en", "ru"):
        examples = data.get(lang)
        if not isinstance(examples, list) or not examples:
            raise ValueError(f"domain_few_shots.json: {lang!r} must be a non-empty list")
        for i, item in enumerate(examples):
            if not isinstance(item, dict):
                raise ValueError(f"domain_few_shots.json: {lang}[{i}] must be an object")
            if not isinstance(item.get("domain"), str) or not item["domain"]:
                raise ValueError(f"domain_few_shots.json: {lang}[{i}] missing domain")
            if not isinstance(item.get("user"), str) or not item["user"]:
                raise ValueError(f"domain_few_shots.json: {lang}[{i}] missing user")
    return data


def format_domain_few_shots(
    lang: str, domains: Optional[list] = None, prompts_dir: str = DEFAULT_PANEL_SELECTOR_PROMPTS_DIR,
) -> str:
    """Build the few-shot block to inject into the StructuredPanelSelector prompt."""
    data = load_domain_few_shots(prompts_dir)
    lang_key = lang if lang in data else "en"
    examples = list(data[lang_key])
    if domains is not None:
        allowed = set(domains)
        by_domain = {item["domain"]: item for item in examples if item["domain"] in allowed}
        examples = [by_domain[d] for d in domains if d in by_domain]
    if not examples:
        return ""

    if lang_key == "ru":
        lines = ["# Примеры (few-shot)", ""]
        for item in examples:
            lines.append(f"Запрос: {item['user']}")
            hint = item.get("hint")
            if isinstance(hint, str) and hint.strip():
                lines.append(f"Почему: {hint.strip()}")
            lines.append(f"Область: {item['domain']}")
            lines.append("")
    else:
        lines = ["# Few-shot examples", ""]
        for item in examples:
            lines.append(f"User: {item['user']}")
            hint = item.get("hint")
            if isinstance(hint, str) and hint.strip():
                lines.append(f"Why: {hint.strip()}")
            lines.append(f"Domain: {item['domain']}")
            lines.append("")
    return "\n".join(lines)


def _panel_selector_data_filename(filename: str, *, kind: str) -> str:
    """Resolve a JSON basename under prompts/full_colloquium/panel_selector/<prompts_dir>/ (no path traversal)."""
    name = (filename or "").strip()
    if not name or name != os.path.basename(name) or ".." in name or "/" in name or "\\" in name:
        raise ValueError(f"panel_selector.{kind} must be a basename under panel_selector/, got {filename!r}")
    if not name.endswith(".json"):
        raise ValueError(f"panel_selector.{kind} must end with .json, got {filename!r}")
    return name


def _normalize_expert(item: Any, where: str) -> Dict[str, str]:
    """``"model_key"`` or ``{"model_key": ..., "cot": "on"|"off"}`` → ``{model_key, cot}``."""
    if isinstance(item, str):
        item = {"model_key": item}
    if not isinstance(item, dict):
        raise ValueError(f"{where}: items must be model_key strings or objects {{model_key, cot}}")
    model_key = item.get("model_key")
    cot = item.get("cot", "on")
    if not isinstance(model_key, str) or not model_key:
        raise ValueError(f"{where}: missing model_key")
    if cot not in ("on", "off"):
        raise ValueError(f"{where}: cot must be 'on' or 'off'")
    return {"model_key": model_key, "cot": cot}


def _rankings_path(filename: str, prompts_dir: str) -> str:
    """Basename → file from prompts/full_colloquium/panel_selector/<prompts_dir>/; a path with a directory → as is."""
    name = (filename or "").strip()
    if os.path.dirname(name):
        if not name.endswith(".json"):
            raise ValueError(f"panel_selector.domain_rankings_file must end with .json, got {filename!r}")
        return os.path.abspath(os.path.expanduser(name))
    return _panel_selector_path(prompts_dir, _panel_selector_data_filename(name, kind="domain_rankings_file"))


@lru_cache(maxsize=None)
def load_domain_rankings(
    filename: str = "domain_rankings.json", prompts_dir: str = DEFAULT_PANEL_SELECTOR_PROMPTS_DIR,
) -> Dict[str, Any]:
    """Domain expert ranking for StructuredPanelSelector."""
    path = _rankings_path(filename, prompts_dir)
    name = os.path.basename(path)
    data = json.loads(_read(path))
    if not isinstance(data, dict):
        raise ValueError(f"{name} must contain a JSON object")
    domains = data.get("domains")
    rankings = data.get("rankings")
    fallback = data.get("fallback_domain")
    verifiable_prior = data.get("verifiable_prior", {})
    if not isinstance(domains, list) or not domains:
        raise ValueError(f"{name}: domains must be a non-empty list")
    if not isinstance(rankings, dict) or not rankings:
        raise ValueError(f"{name}: rankings must be a non-empty object")
    if not isinstance(fallback, str) or fallback not in rankings:
        raise ValueError(f"{name}: fallback_domain missing or unknown")
    if not isinstance(verifiable_prior, dict):
        raise ValueError(f"{name}: verifiable_prior must be an object if present")
    for domain, value in verifiable_prior.items():
        if not isinstance(value, bool):
            raise ValueError(f"{name}: verifiable_prior[{domain!r}] must be a bool")
    data["verifiable_prior"] = verifiable_prior
    for domain in domains:
        if domain not in rankings:
            raise ValueError(f"{name}: missing rankings for {domain!r}")
        by_count = rankings[domain]
        if isinstance(by_count, list):
            experts = [_normalize_expert(item, f"{name}: rankings[{domain!r}]") for item in by_count]
            if not experts:
                raise ValueError(f"{name}: rankings[{domain!r}] must list at least one expert")
            keys = [e["model_key"] for e in experts]
            if len(set(keys)) != len(keys):
                raise ValueError(f"{name}: rankings[{domain!r}] lists a model twice")
            rankings[domain] = {str(k): experts[:k] for k in range(1, min(len(experts), 4) + 1)}
            continue
        if not isinstance(by_count, dict):
            raise ValueError(f"{name}: rankings[{domain!r}] must be a list or an object")
        for n in ("1", "2", "3"):
            models = by_count.get(n)
            if not isinstance(models, list) or len(models) != int(n):
                raise ValueError(f"{name}: rankings[{domain!r}][{n}] must be a list of length {n}")
            by_count[n] = [_normalize_expert(item, f"{name}: rankings[{domain!r}][{n}]") for item in models]
        if "4" in by_count:
            by_count["4"] = [_normalize_expert(item, f"{name}: rankings[{domain!r}][4]")
                             for item in by_count["4"]]
    return data


def render(template: str, **kwargs: object) -> str:
    """Substitute ``{key}`` placeholders with targeted replace, NOT ``str.format``."""
    out = template
    for key, value in kwargs.items():
        out = out.replace("{" + key + "}", str(value))
    return out
