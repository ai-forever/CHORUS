# Configs for an external API

`model_backend: remote_api`: models are called through an OpenAI-compatible API, no GPUs are needed. All configs are
set up for [OpenRouter](https://openrouter.ai) and mirror the local configs on large models: the same policies, roles
and prompts.

```bash
export OPENROUTER_API_KEY=...
python -m colloquium.serve --config colloquium/configs/remote/hard_economy_optimized.yaml --port 8000
```

| Config | Policy | Models | Result |
|---|---|---|---|
| [`full_colloquium_large`](full_colloquium_large.yaml) | Full Colloquium on large models (FullColloquiumPolicy) | Panel: GLM-5.2, Qwen3.5-397B, Kimi-K2.6, Hy3. Complexity classifier and writer: GLM-5.2; judge: Qwen3.5-397B. | 7 open benchmarks (GPQA-Diamond, HumanEval+, MATH-500, MMLU-Pro-EN, MMLU-RU, BFCL-v4, IFBench), reasoning mode: average 0.869 (best single model, Qwen3.5-397B: 0.845). |
| [`structured_large`](structured_large.yaml) | Domain experts on large models (StructuredPanelSelector + FullColloquiumPolicy) | Panel: GLM-5.2, Qwen3.5-397B, Kimi-K2.6, MiniMax-M3. Complexity classifier and writer: GLM-5.2; judge and expert selector: Qwen3.5-397B. | 7 open benchmarks (GPQA-Diamond, HumanEval+, MATH-500, MMLU-Pro-EN, MMLU-RU, BFCL-v4, IFBench), reasoning mode: average 0.855. |
| [`structured_custom`](structured_custom.yaml) | Template: your own domain experts (StructuredPanelSelector + FullColloquiumPolicy) via OpenRouter | — | — |
| [`verifiable_large`](verifiable_large.yaml) | Verifiable answers on large models (VerifiableAdaptiveFullColloquiumLarge), one model in the panel, vendor-recommended sampling | Panel: GLM-5.2, Qwen3.5-397B, Kimi-K2.6, MiniMax-M3. Complexity classifier and writer: GLM-5.2; judge and expert selector: Qwen3.5-397B. | 7 open benchmarks (GPQA-Diamond, HumanEval+, MATH-500, MMLU-Pro-EN, MMLU-RU, BFCL-v4, IFBench), reasoning mode: average 0.864, 0.5 pts below full Colloquium with 1 answering model instead of 4; best IFBench (0.740) and BFCL-v4 (0.770) among our configurations. |
| [`verifiable_large_agentic`](verifiable_large_agentic.yaml) | Verifiable answers for agents (VerifiableAdaptiveFullColloquiumLarge, agentic expert selector domains) | Panel: GLM-5.1, Kimi-K2.6, Qwen3.5-397B, MiniMax-M3. Complexity classifier and writer: GLM-5.1; judge and expert selector: Qwen3.5-397B. | [SWE-bench Verified](../../../docs/data/agent_tasks.json) (100 tasks): 77.0%, ~52 PFLOPs per task. |
| [`hard_economy_optimized`](hard_economy_optimized.yaml) | Agentic Colloquium, best result (HardComboEconomyOptimized) | Panel: Qwen3.8-Flash-Next (reasoning xhigh) and DeepSeek-V4.1-Flash (reasoning high); judge: Qwen3.8-Flash-Next. The judge is skipped on service requests without tools and when the panel agrees; panel answers go at the end of the judge prompt (prefix cache). | CoworkBench³: 79.2% (each model alone: 77.7%), ~21 PFLOPs per task. |
| [`hard_combo`](hard_combo.yaml) | Agentic Colloquium with the judge on every turn (ColloquiumHardComboPolicy) | Panel: Qwen3.8-Flash-Next (reasoning xhigh) and DeepSeek-V4.1-Flash (reasoning high); judge: Qwen3.8-Flash-Next. | CoworkBench³: 79.0%, ~33 PFLOPs per task. |
| [`hard_economy_service_nocot`](hard_economy_service_nocot.yaml) | Agentic Colloquium with no CoT on service requests (HardComboEconomyServiceNoCoT) | Panel: Kimi-K2.6 and DeepSeek-V4-Pro (reasoning high); judge and service_model: Kimi-K2.6. | CoworkBench³: 57.6% (Kimi-K2.6: 56.1%, DeepSeek-V4-Pro: 53.5%). |
| [`hard_level0`](hard_level0.yaml) | Agentic Colloquium, level 0 (ColloquiumHardPolicy) | Panel: Qwen3.8-Flash-Next (reasoning xhigh) and DeepSeek-V4.1-Flash (reasoning high); judge: Qwen3.8-Flash-Next. | not measured separately; it runs inside ColloquiumHardComboPolicy. For experiments. |
| [`hard_level1`](hard_level1.yaml) | Agentic Colloquium, level 1 (ColloquiumHardNativePolicy) | Panel: Qwen3.8-Flash-Next (reasoning xhigh) and DeepSeek-V4.1-Flash (reasoning high); judge: Qwen3.8-Flash-Next. | not measured separately; it runs inside ColloquiumHardComboPolicy. For experiments. |
| [`single_qwen38_flash_next`](single_qwen38_flash_next.yaml) | Single model as is (ModelInferencePolicy) | — | CoworkBench³ (office agentic tasks): 77.7%, ~8.1 PFLOPs per task. |


The measurements were taken on our own GPUs (vLLM). Through an API, the provider may use different quantization and
server parameters, so the results may differ slightly.

## How it works

```yaml
model_backend: remote_api
remote_api:
  base_url: https://openrouter.ai/api/v1
  api_key: ${OPENROUTER_API_KEY}       # the key comes from the environment; do not write it into the file
  headers: {X-Title: chorus}
  session:                             # the client session id is forwarded to the provider (prefix cache)
    headers: [x-session-id]
    body_fields: [session_id]

servers:
- model_path: z-ai/glm-5.2             # model id at the provider
  model_key: QuantTrio/GLM-5.2-Int4-Int8Mix   # model key in the rest of the config (as in the local version)
  port: 1                              # unused, but the field is required
  cot:
    'on':  {extra_body: {reasoning: {enabled: true}}}
    'off': {extra_body: {reasoning: {enabled: false}}}
```

* Reasoning is enabled through `extra_body.reasoning`: `{enabled: true}` or `{effort: high}`.
* Another provider: change `base_url`, `api_key` and the models' `model_path`; `model_key` can stay as is.
* `structured_custom.yaml` is a template for your own models and your own expert ranking; see
  ["Custom expert ranking"](../../../README.md#custom-expert-ranking).

³ CoworkBench used [Universal Agent 0.3.0](https://gitverse.ru/gigacode-ai/universal-agent). [Task IDs](../../../docs/data/agent_tasks.json).

In the Hard configurations, Qwen3.8-Flash-Next uses the local FP8 checkpoint `Qwen/Qwen3.8-Flash-Next-FP8`. The OpenRouter API identifier is `qwen/qwen3.8-flash`.
