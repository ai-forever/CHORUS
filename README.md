<p align="center">
  <img src="docs/assets/hero.svg" width="100%" alt="CHORUS: Collaborative Heterogeneous Orchestration with Routing and Unified Synthesis">
</p>

<p align="center">
  <a href="https://huggingface.co/ai-forever/CHORUS-router"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-CHORUS--router-ffc107" alt="Hugging Face · CHORUS-router"></a>
  <a href="https://habr.com/ru/companies/sberbank/articles/1120294/"><img src="https://img.shields.io/badge/Habr-Article%20(RU)-65A3BE?logo=habr&amp;logoColor=white" alt="Habr · Article (RU)"></a>
</p>

<p align="center"><a href="README_ru.md">Русский</a> · <b>English</b> · <a href="README_zh.md">中文</a></p>

**A framework for LLM orchestration and request routing.** Colloquium combines model responses at inference time. A policy defines the panel, the judge’s role and how the final answer is produced. An independent router uses the request text to choose between a smaller and a larger model.

The repository has two independent packages:

| Package | What you can do with it |
| --- | --- |
| [CHORUS-Colloquium · `colloquium`](colloquium/README.md) | • Connect a model panel to an OpenAI-compatible client via `base_url`.<br>• Select agent actions with support for `tools` and `tool_calls`.<br>• Run small-model configurations (up to 4B active parameters) on one 8-GPU node.<br>• Set your own models, policy and expert ranking. Run with vLLM on your GPUs or an external API. |
| [CHORUS-Router · `router`](router/README.md) | • Estimate whether a small model will solve the task on its first attempt.<br>• Set the threshold and use `POST /route` to get the `lite` or `hard` route and the selected model name. |

## Contents

- [Benchmark performance](BENCHMARKS.md) includes all measurements, tables and metric definitions.
- [**CHORUS-Colloquium**](#chorus-colloquium)
  - [Quick start](#quick-start)
  - [Core Colloquium components](#core-colloquium-components)
  - [Optional Colloquium components](#optional-colloquium-components)
  - [Main policies](#main-policies): [Full Colloquium](#1-full-colloquium-all-models-answer) ·
    [Structured](#2-structured-domain-experts) · [Verifiable](#3-verifiable-do-not-rewrite-what-can-be-verified) ·
    [Hard](#4-hard-agentic-colloquium)
  - [**Choosing a policy and its models**](#choosing-a-policy-and-its-models)
  - [Custom expert ranking](#custom-expert-ranking)
- [**CHORUS-Router**](#chorus-router)
  - [Lite / hard router](#lite--hard-router)
- [Repository layout](#repository-layout)

# CHORUS-Colloquium

## Quick start

```bash
git clone https://github.com/ai-forever/CHORUS.git
cd CHORUS
pip install -e .            # Colloquium through an external API
pip install -e ".[local]"   # + vLLM to run models on your own GPUs
pip install -e ".[router]"  # + router dependencies
```

After installation, export `OPENROUTER_API_KEY` and run `scripts/quickstart.sh colloquium` for Colloquium on port 8000. After downloading the weights, `scripts/quickstart.sh router` starts vLLM on port 8001. Use `scripts/quickstart.sh router-hf` for the Hugging Face Transformers service.

**Through an external API (no GPUs).** The configs in [`configs/remote/`](colloquium/configs/remote/README.md)
reach the models through [OpenRouter](https://openrouter.ai):

```bash
export OPENROUTER_API_KEY=...
python -m colloquium.serve \
    --config colloquium/configs/remote/hard_economy_optimized.yaml --port 8000
```

**On your own GPUs.** The configs in [`configs/local/h100/`](colloquium/configs/local/h100/README.md) and
[`configs/local/h200/`](colloquium/configs/local/h200/README.md): the server starts `vllm serve` for each
model itself. Configs on small models fit on one node with 8 GPUs:

```bash
python -m colloquium.serve \
    --config colloquium/configs/local/h200/verifiable_small.yaml --port 8000
```

Configs on large models take several nodes; see [multi-node launch](colloquium/configs/local/README.md#multiple-nodes).

**A request** works as with any OpenAI-compatible model:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="-")
r = client.chat.completions.create(
    model="hard_economy_optimized",  # the config name; see GET /v1/models
    messages=[{"role": "user", "content": "What is 17 * 23?"}],
)
print(r.choices[0].message.content)
```

`tools` / `tool_calls`, multi-turn dialogs and the `X-Session-ID` header are supported (requests of one session go to
the same model replica so that the prefix cache works).

## Core Colloquium components

- The **panel** consists of models that independently propose answers in parallel.
- The **judge** compares the panel’s answers, identifies errors, or selects the agent’s next action, depending on the policy.

## Optional Colloquium components

- The **complexity classifier** (`complexity_classifier`) routes a request by difficulty: `trivial`, `simple`, or `complex`.
- The **expert selector** (`panel_selector`) selects expert models for the request.
- The **writer** produces the answer for the user, incorporating the judge’s review when the policy calls for one.

A **policy** is the rule by which the answer is assembled. It answers three questions:

| Question | Options |
|---|---|
| Who is on the panel? | all models · domain experts assigned in advance · one expert |
| What does the judge do? | a full review of the answers · only looks for errors · picks the agent's next step |
| Who writes the answer? | the writer rewrites the answer · the expert's answer goes as is · the judge answers itself |

Other formats: [PNG](docs/assets/table_policy-choices.png) · [CSV](docs/data/table_policy-choices.csv)

Different answers to these questions give different cost and quality. The policy is set in the config separately for
each route (`routes.trivial`, `routes.simple`, `routes.complex`). A detailed technical description and ways to assemble
policies are in the [policy guide](colloquium/policies/POLICY.md).

## Main policies

### 1. Full Colloquium: all models answer

In `full_colloquium_large`, the writer answers `trivial` requests directly. On the `simple` and `complex` routes, all four panel models answer in parallel. They return free-form answers on `simple` and structured answers on `complex`. The judge reviews all four responses, and the writer uses that review to produce the final answer.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/anim_full_colloquium.gif">
  <img src="docs/assets/light/anim_full_colloquium.gif" alt="Full Colloquium: the writer answers trivial requests directly. On the simple and complex routes, four panel models answer in parallel, the judge reviews all four answers, and the writer produces the final response." width="100%">
</picture>

With large models, Full Colloquium achieved the highest mean score on the single-step benchmarks. [Benchmark performance](BENCHMARKS.md#full-colloquium).

**When to use this policy:** you need maximum quality on single-step questions, code, math and instructions, and compute is not the main
concern. Configs: `full_colloquium_large` (large models), `full_colloquium_small` (small models).

### 2. Structured: domain experts

The expert selector determines only the request **domain**: science, code, math, English knowledge, Russian knowledge, function
calling, instruction following, multi-turn dialogs. For each domain, you must rank the models in advance by their scores
on a benchmark for that domain. The panel uses the top k models from the selected domain’s ranking. The other models are not called.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/anim_structured.gif">
  <img src="docs/assets/light/anim_structured.gif" alt="Structured: expert selector → domain → top-k experts → judge → writer" width="100%">
</picture>

With small models, a single domain expert on the panel came close to the mean score of full Colloquium. [Benchmark performance](BENCHMARKS.md#structured).

**When to use this policy:** there are many models in the pool, calling all of them is expensive, and you know (or are ready to
measure) which model is stronger in which domain. You can set your own ranking; see
[Custom expert ranking](#custom-expert-ranking). Configs: `structured_small`, `structured_large`, `structured_custom`
(a template for your own models).

### 3. Verifiable: do not rewrite what can be verified

The expert selector returns the domain and a **verifiability** flag: whether the answer can be verified (math, code, function
calling) or it is free text.

**A verifiable task has a unique correct answer or a way to check a proposed solution. For example, you can solve an equation in different ways and check the roots by substituting them back into the equation.**

* **A trivial request**: one domain expert answers.
* **A verifiable task**: the expert answers, and its answer goes to the user as is. On complex tasks the judge only
  looks for errors in the expert's answer.
* **A non-verifiable task**: several experts, the judge and the writer, as in structured.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/anim_verifiable.gif">
  <img src="docs/assets/light/anim_verifiable.gif" alt="Verifiable: three branches: trivial, verifiable, non-verifiable" width="100%">
</picture>

With small models, Verifiable achieved the highest mean single-step benchmark score while using less compute than base colloquium. [Benchmark performance](BENCHMARKS.md#verifiable).

**When to use this policy:** the default for a chat assistant with a mixed request stream. The best choice if the budget is
limited (e.g. small models only) or precise instruction following and function calling matter. Configs:
`verifiable_small`, `verifiable_large`.

### 4. Hard: agentic Colloquium

For agents that work with tools over many steps. All models are on the panel, with maximum reasoning. On every agent
step the models propose an action (an answer or a tool call), and the judge chooses which action to execute. If the
panel agrees or the step needs no tools, the judge is not called. There is no complexity classifier, expert selector or writer: the judge
returns the answer to the client.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/anim_hard_economy.gif">
  <img src="docs/assets/light/anim_hard_economy.gif" alt="Hard: the panel proposes an action, the judge picks, the environment executes" width="100%">
</picture>

On CoworkBench office tasks, Hard solved more tasks than either panel model on its own. [Benchmark performance](BENCHMARKS.md#hard).

**When to use this policy:** an agent (coding, office tasks, working with files) where a mistake in one step costs the whole task.
For best results, limit the panel to two or three strong models that make different mistakes. The main config for this policy is `hard_economy_optimized`.

## Choosing a policy and its models

**Build a Colloquium from models in the same size class, such as Large with Large or Small with Small.** [MODELS.md groups the recommended models by size class and task domain](colloquium/policies/MODELS.md). Within your class, look for complementary strengths. For example, pair a strong coding model with a strong math model if your workload spans both domains. Check on held-out tasks whether one solves cases the other misses and whether the panel beats its strongest member.

**The policy defines how to combine the models you chose.** It determines which experts answer, how the judge evaluates their answers and how the writer produces the final response. [Policy recipes in POLICY.md](colloquium/policies/POLICY.md)

For routing, pair a cheaper model with a stronger model from another class. Tune the threshold on held-out requests to meet a quality target at lower cost.

On CoworkBench, Hard Economy (`hard_economy_optimized`) combined two Big models, Qwen3.8-Flash-Next and DeepSeek-V4.1-Flash. Together they solved 79.2% of tasks, compared with 77.7% for each model alone. On eight LLMRouterBench benchmarks, the default router retained 92.7% of GPT-5’s mean score and cut model-call costs by 58%. [Benchmark results](BENCHMARKS.md)

## Custom expert ranking

The structured and verifiable policies take experts from a per-domain ranking. Ready-made rankings from our
measurements are in [`prompts/full_colloquium/panel_selector/non_agentic/`](colloquium/prompts/full_colloquium/panel_selector/non_agentic/README.md).
To build a panel from your own models, edit the template
[`domain_experts_custom.json`](colloquium/prompts/full_colloquium/panel_selector/non_agentic/domain_experts_custom.json):
for each domain, list the models **in descending order of quality**. A panel of k experts is the first k models of the
list.

```json
"rankings": {
  "math": ["moonshotai/kimi-k2.6", "qwen/qwen3.5-397b-a17b", "z-ai/glm-5.2"],
  "code": ["moonshotai/kimi-k2.6", {"model_key": "z-ai/glm-5.2", "cot": "off"}],
  ...
}
```

* A list element is a model key from the config's `servers` (a string, then reasoning is on) or an object with
  `cot: "off"` so that the expert answers without reasoning.
* Each domain must have at least `panel_selector.selected_count` models.
* `domains` are the domains the expert selector chooses between; `fallback_domain` is the default domain if the expert selector did not
  answer; `verifiable_prior` says whether a domain's answer counts as verifiable by default (for verifiable).

A ready config for this file is [`configs/remote/structured_custom.yaml`](colloquium/configs/remote/structured_custom.yaml).
You can put your own file anywhere and set its path in `panel_selector.domain_rankings_file`.

# CHORUS-Router

## Lite / hard router

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/anim_router.gif">
  <img src="docs/assets/light/anim_router.gif" alt="Threshold-based routing between two models" width="100%">
</picture>

[`router`](router/README.md) is a separate package. From the task text it predicts the
probability that the small model solves it on the first try, and sends the task to the small model (lite) or to the
large one (hard). The model is a fine-tuned [clef-flash](https://huggingface.co/Cloudflare/clef-flash) (Qwen3.5-9B with
a decision head).

On all queries of eight LLMRouterBench benchmarks, except 1,056 that overlap with the router’s training and validation data, CHORUS retained **92.7%** of GPT-5’s mean score and saved **58%** in model-call costs. On the held-out 30% of six benchmarks from the LLMRouterBench paper, it retained **93.6%** and saved **61.3%**. Our router was not trained on LLMRouterBench queries, while the other routers, except OpenRouter, were trained on 70% of the queries of the same benchmarks. [Benchmark performance](BENCHMARKS.md#llmrouterbench) · [model card on Hugging Face](https://huggingface.co/ai-forever/CHORUS-router) (full description, evaluations and tables).

**The router weights are not included in this repository. Download them from Hugging Face ([ai-forever/CHORUS-router](https://huggingface.co/ai-forever/CHORUS-router)) before running:**

```bash
hf download ai-forever/CHORUS-router --local-dir checkpoints/chorus-router
```

Details are in the [router README](router/README.md).

Use the [vLLM backend](router/vllm/README.md) for concurrent GPU serving or the [Hugging Face Transformers backend](router/hf/README.md) for the `/route` API.

## Repository layout

```text
colloquium/     LLM orchestration package
  policies/                policies: how the answer is assembled
  stages/                  stages: complexity classifier, expert selector, panel, judge, writer
  configs/                 pydantic config schema and ready-made configs
    local/h100, local/h200 running models on your own GPUs via vLLM
    remote/                running through an external OpenAI-compatible API
  prompts/                 stage prompts and expert selector data (rankings, profiles)
  utils/                   model calls, vLLM startup, tracing, answer schemas
  tests/                   tests without GPU or network
router/     the lite / hard router
router/{hf,vllm}/           router serving backends
experiments/                benchmark evaluation and router training
docs/assets/               animations and charts for the README
```

## Acknowledgements and licenses

* The code in this repository is licensed under [Apache 2.0](LICENSE).
* The "panel → judge → writer" scheme is inspired by [OpenRouter Fusion](https://openrouter.ai/fusion). The routing,
  the policies and all measurements are ours.
* `router/clef.py` is code from [Cloudflare/clef-flash](https://huggingface.co/Cloudflare/clef-flash)
  under the Apache 2.0 license; see [NOTICE](NOTICE).
