"""Apply client generation options on tool-free calls in agent mode."""

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

_NATIVE = frozenset({
    "temperature", "top_p", "max_tokens", "max_completion_tokens", "stop",
    "presence_penalty", "frequency_penalty", "seed", "n", "logprobs",
    "top_logprobs", "logit_bias", "reasoning_effort", "response_format",
})
_EXTENDED = frozenset({
    "top_k", "min_p", "repetition_penalty", "use_beam_search", "length_penalty",
    "min_tokens", "stop_token_ids", "include_stop_str_in_output", "ignore_eos",
    "skip_special_tokens", "spaces_between_special_tokens", "truncate_prompt_tokens",
    "truncation_side", "prompt_logprobs", "logprob_token_ids", "allowed_token_ids",
    "bad_words", "echo", "add_generation_prompt", "continue_final_message",
    "add_special_tokens", "thinking_token_budget", "include_reasoning",
    "reasoning", "separate_reasoning", "structured_outputs", "repetition_detection",
    "top_a", "verbosity",
})
_TEMPLATE_KEYS = frozenset({"enable_thinking", "thinking", "preserve_thinking", "truncate_history_thinking"})
_FORMAT_KEYS = frozenset({"response_format", "structured_outputs"})
_ALLOWED = _NATIVE | _EXTENDED | _TEMPLATE_KEYS | {"chat_template_kwargs"}
_LENGTH_KEYS = ("max_completion_tokens", "max_tokens")
_OPTIONS: ContextVar[dict[str, Any] | None] = ContextVar("service_generation", default=None)


def _template_options(value: Any) -> dict[str, Any]:
    return {k: v for k, v in value.items() if v is not None} if isinstance(value, Mapping) else {}


@contextmanager
def bind_service_generation(request: Mapping[str, Any], *, agentic_mode: bool) -> Iterator[None]:
    """Keep auxiliary overrides local to the current request, including parallel panel calls."""
    options = None
    if agentic_mode and not request.get("tools"):
        extra = request.get("extra_body")
        options = {k: v for k, v in extra.items() if k in _ALLOWED and v is not None} if isinstance(extra, Mapping) else {}
        template = _template_options(options.get("chat_template_kwargs"))
        if any(request.get(key) is not None for key in _LENGTH_KEYS):
            for key in _LENGTH_KEYS:
                options.pop(key, None)
        options.update({k: v for k, v in request.items() if k in _ALLOWED and v is not None})
        template.update(_template_options(request.get("chat_template_kwargs")))
        if template:
            options["chat_template_kwargs"] = template
        else:
            options.pop("chat_template_kwargs", None)
    token = _OPTIONS.set(options)
    try:
        yield
    finally:
        _OPTIONS.reset(token)


def service_generation_options() -> Mapping[str, Any]:
    """Return explicit client options for the active auxiliary request."""
    return _OPTIONS.get() or {}


def apply_service_generation(
    body: dict[str, Any], extra: dict[str, Any], *, remote: bool, internal_schema: bool,
) -> None:
    """Apply client generation options last while retaining schemas used by internal stages."""
    options = service_generation_options()
    if not options:
        return

    if any(key in options for key in _LENGTH_KEYS):
        for key in _LENGTH_KEYS:
            body.pop(key, None)
            extra.pop(key, None)
        key = next(key for key in _LENGTH_KEYS if key in options)
        body[key] = options[key]

    if not internal_schema and _FORMAT_KEYS.intersection(options):
        for key in _FORMAT_KEYS:
            body.pop(key, None)
            extra.pop(key, None)

    for key, value in options.items():
        if key in _LENGTH_KEYS or (internal_schema and key in _FORMAT_KEYS):
            continue
        if key in _NATIVE:
            extra.pop(key, None)
            body[key] = value
        elif key in _EXTENDED:
            extra[key] = value

    client_template = {key: options[key] for key in _TEMPLATE_KEYS if key in options}
    client_template.update(options.get("chat_template_kwargs", {}))
    reasoning = options.get("reasoning")
    if remote:
        # OpenRouter consumes a reasoning object instead of vLLM template toggles.
        enabled = client_template.get("enable_thinking", client_template.get("thinking"))
        effort = options.get("reasoning_effort", client_template.get("reasoning_effort"))
        if isinstance(enabled, bool) or effort is not None:
            remote_reasoning = _template_options(reasoning if "reasoning" in options else extra.get("reasoning"))
            if isinstance(enabled, bool):
                remote_reasoning["enabled"] = enabled
            if effort is not None:
                remote_reasoning["effort"] = effort
                remote_reasoning.pop("max_tokens", None)
            if remote_reasoning.get("enabled") is False:
                remote_reasoning.pop("effort", None)
                remote_reasoning.pop("max_tokens", None)
            extra["reasoning"] = remote_reasoning
            body.pop("reasoning_effort", None)
    else:
        server_template = _template_options(extra.get("chat_template_kwargs"))
        if isinstance(reasoning, Mapping):
            if isinstance(reasoning.get("enabled"), bool) and not {"enable_thinking", "thinking"}.intersection(client_template):
                client_template["enable_thinking"] = reasoning["enabled"]
            if reasoning.get("effort") is not None and "reasoning_effort" not in options:
                body["reasoning_effort"] = reasoning["effort"]
                extra.pop("reasoning_effort", None)
            if reasoning.get("max_tokens") is not None and "thinking_token_budget" not in options:
                extra["thinking_token_budget"] = reasoning["max_tokens"]
        if "reasoning_effort" in client_template and "reasoning_effort" not in options:
            # vLLM gives the native field precedence over template kwargs.
            body.pop("reasoning_effort", None)
            extra.pop("reasoning_effort", None)
        if body.get("reasoning_effort") == "none" and not {"enable_thinking", "thinking"}.intersection(client_template):
            client_template["enable_thinking"] = False
        for source, target in (("enable_thinking", "thinking"), ("thinking", "enable_thinking")):
            if isinstance(client_template.get(source), bool) and target in server_template and target not in client_template:
                client_template[target] = client_template[source]
    if client_template:
        extra["chat_template_kwargs"] = {**_template_options(extra.get("chat_template_kwargs")), **client_template}
