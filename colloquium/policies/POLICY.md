# Policies

## Recommended sampling policy

For one-turn policies, set `enforce_client_sampling: false` so the configuration controls sampling and reasoning. Clients can override the answering stage's `max_tokens`. If you enable `enforce_client_sampling: true`, clients also control sampling. In agent mode, the policy controls sampling on turns with tools. Tool-free service calls use the generation settings the agent sends through the OpenAI API. Hard enables agent mode by default. For other policies on an agent-only endpoint, set `agentic_mode: true`. [Generation settings and reasoning budgets](MODELS.md#generation-settings)

### One-turn benchmarks

For GPQA or another one-turn benchmark that should use sampling from YAML, set both keys at the top level of the server configuration.

```yaml
agentic_mode: false
enforce_client_sampling: false
```

Set `agentic_mode: false` explicitly when starting from a Hard configuration. Omit `max_tokens` from the benchmark request to use the server’s configured output budget. If the policy has a writer, its default is `writer_default_max_tokens`.

To benchmark client sampling, keep `agentic_mode: false`, set `enforce_client_sampling: true`, and send the desired sampling parameters with the request.

[Policy selection](POLICY.md) · [Model selection](MODELS.md) · [Comparison data](models.json)

A policy decides how the answer to the client is assembled from the model answers: who is on the panel, what the judge
does and who writes the result. A policy is set separately for each complexity classifier route:

```yaml
routes:
  trivial: {policy: TrivialPolicy, ...}
  simple:  {policy: VerifiableAdaptiveFullColloquium, ...}
  complex: {policy: VerifiableAdaptiveFullColloquium, ...}
```

The agentic swarm (`swarm_class: colloquium.ColloquiumHardSwarm`) has no complexity classifier, and all requests go to `routes.complex`.

## Modules

| File | Class | Swarm |
|---|---|---|
| [`base.py`](base.py) | `PipelinePolicy`, `PolicyDeps`: the policy interface and shared dependencies (model client, stages, tracing) | — |
| [`trivial.py`](trivial.py) | `TrivialPolicy` | ColloquiumSwarm |
| [`model_inference.py`](model_inference.py) | `ModelInferencePolicy` | ColloquiumSwarm |
| [`full_colloquium.py`](full_colloquium.py) | `FullColloquiumPolicy` | ColloquiumSwarm |
| [`verifiable_adaptive_full_colloquium.py`](verifiable_adaptive_full_colloquium.py) | `VerifiableAdaptiveFullColloquium` | ColloquiumSwarm |
| [`verifiable_adaptive_full_colloquium_large.py`](verifiable_adaptive_full_colloquium_large.py) | `VerifiableAdaptiveFullColloquiumLarge` | ColloquiumSwarm |
| [`colloquium_hard.py`](colloquium_hard.py) | `ColloquiumHardPolicy` (level 0) | ColloquiumHardSwarm |
| [`colloquium_hard_native.py`](colloquium_hard_native.py) | `ColloquiumHardNativePolicy` (level 1) | ColloquiumHardSwarm |
| [`colloquium_hard_combo.py`](colloquium_hard_combo.py) | `ColloquiumHardComboPolicy` | ColloquiumHardSwarm |
| [`colloquium_hard_economy.py`](colloquium_hard_economy.py) | `HardComboEconomyOptimized`, `HardComboEconomyServiceNoCoT` | ColloquiumHardSwarm |

The "name → class" registry is in [`../swarm.py`](../swarm.py) and [`../swarm_hard.py`](../swarm_hard.py). A new policy
is a subclass of `PipelinePolicy` (the dependencies come into the constructor, the request into `async run(request)`)
added to the registry.

## Best practices for choosing a policy

| Task | Policy | Example config |
|---|---|---|
| Maximum quality on questions, code, math; compute is not the main concern | Full Colloquium | `full_colloquium_large` |
| A chat assistant with a mixed request stream | Verifiable | `verifiable_large`, `verifiable_small` |
| Your expert pool uses the On-device and Small classes, and you want to outperform its individual models | Verifiable | `verifiable_small` |
| Precise instruction following and function calling matter | Verifiable | `verifiable_large` |
| Many models in the pool, you have benchmark rankings for each domain | Structured | `structured_large`, `structured_custom` |
| Your own models and your own expert ranking | Structured | `structured_custom` |
| An agent with tools: coding, office tasks, files | Hard (economy) | `hard_economy_optimized` |
| Measure a single model behind the same endpoint | ModelInference / Trivial | `single_qwen38_flash_next`, `single_qwen35_4b` |

General rules:

* **Panel models should make different mistakes.** Choose experts from different families within the same size class. Test whether one solves tasks the other misses.
* **Choose the judge by how reliably it identifies correct answers.** Use a reasoning model. The same model can serve as writer if it also follows instructions reliably.
* **The `trivial` route is always cheap.** It is usually `TrivialPolicy`: a greeting or a simple fact needs no panel.
* **Measure on your own task.** The numbers below come from open benchmarks and CoworkBench. On your own task, compare
  at least two policies and the best single model.

---

## TrivialPolicy

**What it does.** One call of the writer model (`roles.writer`) with the dialog history and, if `writer_prompt_version`
is set, with the writer prompt. There is no panel and no judge.

**Why.** The `trivial` route: greetings, short facts, rephrasing. Spending a panel on them makes no sense. It is also
the "single model" baseline.

**Route parameters.** `writer_prompt_version` (`null` means no prompt), `writer_cot`: the reasoning profile (`on` /
`off`), `writer_cot_without_tools`: the profile for requests without `tools`.

**Recommended setup.** Put it on `routes.trivial` in any ColloquiumSwarm policy. For a baseline, set `force_route: trivial` so that all
requests go here (the `single_qwen35_4b` config).

## ModelInferencePolicy

**What it does.** A single model "as is": the vLLM answer goes to the client unchanged. Reasoning is not lifted into
`content`, leading newlines are not stripped, no stage prompt is added. Reasoning and sampling are set by the config
only: client fields that could change them (`chat_template_kwargs`, `reasoning_effort`, `extra_body`) do not reach the
model.

**Why.** A fair measurement of a single model behind the same endpoint and with the same agent as colloquium.

**Recommended setup.** Compare Colloquium with a single model only through this policy: this way both sides get the same reasoning
settings. The `single_qwen38_flash_next` config (77.7% on CoworkBench³).


## FullColloquiumPolicy

**What it does.** `[expert selector] → panel → judge → writer`.

1. If the config has `panel_selector`, it selects the participants from `routes.<route>.panel` (see
   [stages](../stages/README.md)). Otherwise all panel models answer.
2. The panel answers in parallel. `panel_guided_json: true` means the panel returns structured JSON (usually on
   `complex`), `false` means plain text (on `simple`).
3. The judge gets all answers under anonymous labels and reviews them: agreement, contradictions, gaps, the final
   verdict.
4. The writer writes the answer to the client based on the review; on tool turns the writer may return `tool_calls`.

One class serves both `simple` and `complex`; the difference is in the route parameters: the prompt version
(`prompt_version`, `writer_prompt_version`), JSON for the panel and the judge, `judge_reasoning_effort`.

**Degradation.** All panelists failed or the judge gave no valid answer → the writer answers on its own from the
history, as in `TrivialPolicy`. Without a judge Colloquium makes no sense, and a raw concatenation of panel answers is worse
than the answer of a single model.

**Why.** Maximum quality: every model solves every task. Full Colloquium of GLM-5.2, Qwen3.5-397B, Kimi-K2.6 and Hy3 scores
0.869 on average over 7 open benchmarks (GPQA-Diamond, HumanEval+, MATH-500, MMLU-Pro-EN, MMLU-RU, BFCL-v4, IFBench) against 0.845 for the best single model.

**Recommended setup.**
* Choose 3–4 models from different families. Select the judge on reasoning tasks and the writer on instruction following. Our panel used Qwen3.5-397B (Large) as judge and GLM-5.2 (Huge) as writer.
* `simple`: `prompt_version: simple_v6`, the panel answers in text; `complex`: `prompt_version: v6`, the panel and the
  judge use JSON.
* If compute matters, switch to verifiable: −0.5 pts with one model in the panel instead of four.

## Structured: FullColloquiumPolicy + StructuredPanelSelector

**What it does.** `panel_selector.selector_class: StructuredPanelSelector`. The LLM expert selector determines only the request domain
(`science_qa`, `code`, `math`, `english_knowledge`, `russian_knowledge`, `function_calling`, `instructive_task`,
`multi_turn_agents`). The panel is the first `selected_count` experts of the domain from `domain_rankings_file`. Then it
is a regular FullColloquiumPolicy.

**Why.** One expert selected from the On-device and Small pool averaged 0.680, close to the four-model Small panel at 0.682.

**Weak spot.** The judge and the writer rewrite the expert's answer and drift away from the instruction: IFBench is
about 0.3, although the instruction-following expert alone gets about 0.7. Verifiable fixes this.

**Recommended setup.**
* `selected_count: 1` for the On-device and Small pool: a second expert dilutes the first one's answer (0.662 against 0.680).
* With experts from the Large and Huge classes, `structured_large` takes 4 in the order set for the domain and scores 0.855.
* Your own ranking is a file with the experts listed in descending order of quality; see the
  [expert selector data README](../prompts/full_colloquium/panel_selector/non_agentic/README.md).
* `inject_domain_few_shots: true` inserts sample requests of each domain into the expert selector prompt to guide domain classification.

## VerifiableAdaptiveFullColloquium

**What it does.** The expert selector (`StructuredPanelSelector` with `emit_verifiability: true`) returns the domain and the
`verifiable` flag: whether the answer can be checked. Then the path depends on the complexity classifier route and the flag:

| Route | `verifiable` | Panel | Judge | Answer to the client |
|---|---|---|---|---|
| trivial | any | top-1 domain expert | — | the expert's answer as is |
| simple | true | top-1 expert | — | the expert's answer as is |
| simple | false | top-k experts | `simple_judge_version` (`simple_priority_v1` by default) | writer |
| complex | true | top-1 expert | `complex_verifiable_judge_version`: `v4` is a full review, `single_critique_v1` only looks for errors | writer |
| complex | false | top-k experts | `complex_judge_version` (`prompt_version` by default) | writer |

k is `panel_selector.selected_count`. If the expert selector did not answer, the flag comes from the domain's `verifiable_prior` in
the ranking file.

**Why.** A verifiable answer of the top-ranked domain expert is better left alone: rewriting introduces an error more often than it
fixes one. With the On-device and Small expert pool, it scores 0.726 on average over 8 open benchmarks (GPQA-Diamond, HumanEval+, MATH-500, MMLU-Pro-EN, MMLU-RU, BFCL-v4, IFBench, τ²-bench; +6.4 pts over Qwen3.5-4B), IFBench 0.613
against 0.303.

**Recommended setup.**
* The default policy for a chat assistant, especially with models in the On-device, Small or Medium class.
* The expert ranking matters more than anything else: check that the `instructive_task` domain starts with the model
  with the best IFBench, and `function_calling` with the best BFCL.
* `selected_count: 2–3` for the non-verifiable branches; the judge is a model with reasoning (gpt-oss-20b, class Small, in our configuration).

## VerifiableAdaptiveFullColloquiumLarge

**What it does.** Like FullColloquiumPolicy, but the panel lineup depends on the flag: `verifiable: true` → the top-1
expert, `false` → top-k. The expert's answer **always** goes through the judge and the writer.

**Why.** The Large and Huge expert pool uses a review even on verifiable tasks, and one model in the panel instead of four
saves compute. `verifiable_large`: 0.864 on 7 open benchmarks (GPQA-Diamond, HumanEval+, MATH-500, MMLU-Pro-EN, MMLU-RU, BFCL-v4, IFBench; full Colloquium: 0.869), the best IFBench (0.740) and BFCL-v4
(0.770) among our configurations. `verifiable_large_agentic` applies the same principle to agentic turns: 77.0% on 100
[SWE-bench Verified](../../docs/data/agent_tasks.json) tasks.


**Recommended setup.** Use this policy for mixed traffic with Large or Huge models when compute matters. For agents, use `verifiable_large_agentic` with the agentic
prompt versions (`agent_prompt_version: agent_v7`).

---

## Hard: agentic Colloquium

The `colloquium.ColloquiumHardSwarm` swarm runs only `panel → judge`, without a complexity classifier, expert selector or writer. Each agent turn is
solved by the full panel with reasoning at maximum, and the judge returns the answer to the client (or a panelist does,
if the judge is not needed).

Common to all hard policies:

* **Degradations.** The judge failed, cut its answer off, or gave neither calls nor text → the answer of the first
  surviving panelist (in `routes.complex.panel` order). The panel is empty → the judge answers on its own from the
  history, like a single model.
* **Tool calls.** A call to a function that is not in the request's `tools`, or with arguments that do not parse into a
  JSON object, is dropped; identical calls from two panelists go out once.

### ColloquiumHardPolicy: level 0

The judge writes a JSON review of the proposed calls: `keep` means the panelist's original call unchanged, `fix` means
the call with corrected arguments, `drop` means discard, `add` means a new call. Code assembles the answer to the client.
The judge prompt on tool turns is `agent_prompt_version`, without tools it is `prompt_version`.

Pro: with `keep`, long arguments (a patch, a whole file, a script) go out without retyping, and the judge cannot
distort them. Con: the JSON wrapper constrains the judge; sometimes it writes an abbreviation into a field instead of
the content.

### ColloquiumHardNativePolicy: level 1

The judge sees the panel answers and calls under "Model N" labels, gets the client's `tools`, and returns native
`tool_calls` or text itself. Its answer goes to the client as is. One prompt for all turns (`prompt_version`, e.g.
`hard_v2`).

Pro: the judge is free: it can take a panelist's step, fix it or propose its own. Con: the judge retypes long arguments
and can make mistakes in them.

### ColloquiumHardComboPolicy

The judge mode is chosen on every turn: if at least one proposed call carries arguments of at least
`combo_review_min_args_chars` characters (2000 by default), level 0 is used, otherwise level 1. It takes the best of
both levels. 79.0% on CoworkBench³ (Qwen3.8-Flash-Next + DeepSeek-V4.1-Flash), 33 PFLOPs per task.


### HardComboEconomyOptimized: the main agentic policy

In the CoworkBench analysis the judge ran on about 40% of steps. Service requests accounted for 14% of all requests, and the panel agreed on the function names on 53–54% of steps with tools. Across 78 consecutive turn pairs, placing panel answers last increased the shared fraction of the judge prompt from 0.65 to 0.99. Tool errors occurred on 6.5% of overrides of panel agreement versus 5.7% when the agreed choice was kept.

ColloquiumHardComboPolicy with economy flags that are always on:

* a request without `tools` (an agent service call) gets the first panelist's answer without the judge;
* the panel agrees on the set of called functions → the first panelist's calls without the judge;
* the panel answers are placed at the end of the judge prompt, so the shared prefix hits the vLLM cache.

79.2% on CoworkBench³ at 21 PFLOPs per task: higher and cheaper than combo; each model alone scores 77.7%.

On SkillsBench Without Skills, the Big + Big pair of Qwen3.8-Flash-Next and DeepSeek-V4.1-Flash used DeepSeek as judge. Together they solved 47/87 tasks (54.02%), compared with 44/87 (50.57%) for DeepSeek alone. [Scores and agent time](../../BENCHMARKS.md#skillsbench)

#### Choosing whether to limit the judge to the panel’s functions

Start with these settings for panels whose members have similar capability. See the [model size classes](MODELS.md#size-classes).

| Panel size class | Starting value | Why |
|---|---|---|
| On-device · Small · Medium | `false` | Give the judge room to correct a missed action during review. It can select another function from the tools the client supplied. |
| Big | `true` / `false` | Use `true` when the panel reliably identifies the right tool. Compare both settings on held-out tasks when the panel’s tool choices are less reliable. |
| Large · Huge · Frontier | `true` | Keep the judge’s choice within the functions the panel proposed. For Frontier, use this starting point when the panel’s tool choices are reliable. |

The default for `HardComboEconomyOptimized` is `true`. With `false`, the judge gets this wider choice on turns that reach review.

**CoworkBench evidence.** The Big Qwen3.8-Flash-Next + DeepSeek-V4.1-Flash panel used `true` and scored 79.2% versus 77.7% for either model alone. We did not run `false` with the same pair and judge, so evaluate the flag on your own tasks.

#### Local recipe for models up to 9B total

Use K2-Horizon-7B as the first panelist and judge, with Granite 4.2 8B as the second panelist. Both are Medium. K2-Horizon led the size-matched comparison on SWE-bench Verified, Terminal-Bench 2.1 and BFCL v4. Granite led on LiveCodeBench v6. The preset uses `judge_tools_from_panel: false`. Evaluate this pair on your own tasks before using the CoworkBench result above as a quality target. [Source comparison](https://arxiv.org/pdf/2611.21003v1#page=108)

The preset uses two H200 GPUs, one per model. The vLLM build must register `k2_horizon` as both a reasoning and tool-call parser. [K2-Horizon-7B](https://huggingface.co/IFM/K2-Horizon-7B) · [Granite 4.2 8B](https://huggingface.co/ibm-granite/granite-4.2-8b)

[`hard_economy_optimized_medium.yaml`](../configs/local/h200/hard_economy_optimized_medium.yaml)

```bash
python -m colloquium.serve --config colloquium/configs/local/h200/hard_economy_optimized_medium.yaml --port 8000
```

### HardComboEconomyServiceNoCoT

Like HardComboEconomyOptimized, but a request without `tools` (history compression, memory reconciliation, formatting)
is answered by a single `service_model` without reasoning and without a stage prompt. Tool turns work as in Optimized.
The Kimi-K2.6 and DeepSeek-V4-Pro pair: 57.6% on CoworkBench³ (56.1% and 53.5% separately).


### Best practices for Hard policies

* **Start with `hard_economy_optimized`.** Choose two models from different families in the same size class. Our CoworkBench pair was Big + Big. Select the judge by task completion rate on representative agent runs.
* **Maximum reasoning for the panel.** The Colloquium gain comes from models proposing different actions on a hard step;
  without reasoning they more often make the same mistake.
* **Use ServiceNoCoT to reduce the cost of service calls.** Our CoworkBench pair was Huge + Huge. Agent service requests are a noticeable share of calls, and they need no
  reasoning.
* **Levels 0 and 1 separately** (`hard_level0`, `hard_level1`) are for experiments with judge prompts.
* **Timeouts.** A Colloquium step takes longer than a single-model step: raise the agent's timeout per model call (30
  minutes for us) and per task.

³ CoworkBench used [Universal Agent 0.3.0](https://gitverse.ru/gigacode-ai/universal-agent). [Task IDs](../../docs/data/agent_tasks.json).
