# Expert selector

Data for the `panel_selector` block of the config: it decides which experts from `routes.*.panel` to call for a request.
The expert selector uses the domain ranking.

| `selector_class` | How it selects | Files it reads |
|---|---|---|
| `StructuredPanelSelector` | the LLM assigns the request to a domain (and, for the verifiable policies, decides whether the answer is verifiable); the panel is the first `selected_count` experts of the domain in the ranking | `prompts_structured_panel_selector*.json`, the `domain_rankings_file` ranking, optionally `domain_few_shots.json` |

The file set is selected by `panel_selector.prompts_dir`:

| `prompts_dir` | Directory | Domains |
|---|---|---|
| `non_agentic` (default) | [`non_agentic/`](non_agentic/README.md) | `science_qa`, `code`, `math`, `english_knowledge`, `russian_knowledge`, `function_calling`, `instructive_task`, `multi_turn_agents` |
| `agentic` | [`agentic/`](agentic/README.md) | `software_engineering`, `terminal_tasks`, `skills_workflows`, `general_agentic` |

## Prompt file

| `emit_verifiability` | `prompt_version: v1` (default) | `prompt_version: v3` |
|---|---|---|
| `false` | `prompts_structured_panel_selector.json` | `prompts_structured_panel_selector_v3.json` |
| `true` | — | `prompts_structured_panel_selector_verifiable_v3.json` |

`v1` sees only the last user request (`{user_query}`), `v3` sees the whole dialog, so it also fits agentic turns. The
file is a list of `{"model": ..., "lang": ..., "prompt": ...}` entries; the entry with `model == panel_selector.model_key`
and the request language is used, and `"model": "*"` matches any model.

## Expert ranking

The `domain_rankings_file` holds the experts per domain. Two formats are supported.

**A list in descending order of quality** is the simplest for your own ranking. A panel of k models is the first k
elements:

```json
{
  "domains": ["science_qa", "code", "math", "..."],
  "fallback_domain": "english_knowledge",
  "verifiable_prior": {"science_qa": true, "code": true, "english_knowledge": false},
  "rankings": {
    "math": ["moonshotai/kimi-k2.6", "qwen/qwen3.5-397b-a17b", {"model_key": "z-ai/glm-5.2", "cot": "off"}]
  }
}
```

An element is a `model_key` string (reasoning on) or `{"model_key": ..., "cot": "on" | "off"}`.

**An explicit lineup for each panel size**, for when the best pair is not "the first two of the best three":

```json
"math": {
  "1": [{"model_key": "moonshotai/Kimi-K2.6", "cot": "on"}],
  "2": [{"model_key": "moonshotai/Kimi-K2.6", "cot": "on"}, {"model_key": "Qwen/Qwen3.5-397B-A17B-FP8", "cot": "on"}]
}
```

Fields:

- `domains`: the domains the expert selector LLM chooses between;
- `fallback_domain`: the domain to use if the LLM did not give a valid answer;
- `verifiable_prior`: the default "the answer is verifiable" value for the verifiable policies if the LLM did not answer
  this question.

The template for your own ranking is [`non_agentic/domain_experts_custom.json`](non_agentic/domain_experts_custom.json);
the example config is `configs/remote/structured_custom.yaml`. `domain_rankings_file` accepts a file name from this
directory or a path to your own JSON. Every `model_key` in the ranking must be in `routes.*.panel`.

## Domain few-shots

`domain_few_shots.json` has one sample request per domain (`en` and `ru`). It is inserted into the prompt with
`inject_domain_few_shots: true`.
