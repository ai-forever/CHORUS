# Configs for H200 (141 GB)

Model layout for nodes with 8×H200 141 GB: fewer GPUs per model and more concurrent requests than on H100. The agentic
configs (hard, `verifiable_large_agentic`) and a single model for comparison are here too.

| Config | Policy | Models | Result | Hardware |
|---|---|---|---|---|
| [`full_colloquium_large`](full_colloquium_large.yaml) | Full Colloquium on large models (FullColloquiumPolicy) | Panel: GLM-5.2, Qwen3.5-397B, Kimi-K2.6, Hy3. Complexity classifier and writer: GLM-5.2; judge: Qwen3.5-397B. | 7 open benchmarks (GPQA-Diamond, HumanEval+, MATH-500, MMLU-Pro-EN, MMLU-RU, BFCL-v4, IFBench), reasoning mode: average 0.869 (best single model, Qwen3.5-397B: 0.845). | 4 nodes × 8 GPUs (one model per node, node_rank 0–3) |
| [`full_colloquium_small`](full_colloquium_small.yaml) | Full Colloquium on small models (FullColloquiumPolicy) | Panel: Qwen3.5-4B, Qwen3-4B-Instruct, Gemma-3-4B, Mellum2-12B-A2.5B. Complexity classifier and writer: Qwen3.5-4B; judge: gpt-oss-20b. | 8 open benchmarks (GPQA-Diamond, HumanEval+, MATH-500, MMLU-Pro-EN, MMLU-RU, BFCL-v4, IFBench, τ²-bench): average 0.682. | one node, 8 GPUs |
| [`structured_large`](structured_large.yaml) | Domain experts on large models (StructuredPanelSelector + FullColloquiumPolicy) | Panel: GLM-5.2, Qwen3.5-397B, Kimi-K2.6, MiniMax-M3. Complexity classifier and writer: GLM-5.2; judge and expert selector: Qwen3.5-397B. | 7 open benchmarks (GPQA-Diamond, HumanEval+, MATH-500, MMLU-Pro-EN, MMLU-RU, BFCL-v4, IFBench), reasoning mode: average 0.855. | 4 nodes × 8 GPUs (one model per node, node_rank 0–3) |
| [`structured_small`](structured_small.yaml) | Domain experts on small models (StructuredPanelSelector + FullColloquiumPolicy) | Panel: Qwen3.5-4B, Qwen3-4B Instruct/Thinking, Mellum2-12B-A2.5B Instruct/Thinking, Gemma-4-E4B, VibeThinker-3B. Complexity classifier and writer: Qwen3.5-4B; judge and expert selector: gpt-oss-20b. | 8 open benchmarks (GPQA-Diamond, HumanEval+, MATH-500, MMLU-Pro-EN, MMLU-RU, BFCL-v4, IFBench, τ²-bench): average 0.680 (base 4-model Colloquium: 0.682). | one node, 8 GPUs |
| [`verifiable_large`](verifiable_large.yaml) | Verifiable answers on large models (VerifiableAdaptiveFullColloquiumLarge), one model in the panel, vendor-recommended sampling | Panel: GLM-5.2, Qwen3.5-397B, Kimi-K2.6, MiniMax-M3. Complexity classifier and writer: GLM-5.2; judge and expert selector: Qwen3.5-397B. | 7 open benchmarks (GPQA-Diamond, HumanEval+, MATH-500, MMLU-Pro-EN, MMLU-RU, BFCL-v4, IFBench), reasoning mode: average 0.864, 0.5 pts below full Colloquium with 1 answering model instead of 4; best IFBench (0.740) and BFCL-v4 (0.770) among our configurations. | 4 nodes × 8 GPUs (one model per node, node_rank 0–3) |
| [`verifiable_small`](verifiable_small.yaml) | Verifiable answers on small models (VerifiableAdaptiveFullColloquium) | Panel: Qwen3.5-4B, Qwen3-4B Instruct/Thinking, Mellum2-12B-A2.5B Instruct/Thinking, Gemma-4-E4B, VibeThinker-3B. Complexity classifier and writer: Qwen3.5-4B; judge and expert selector: gpt-oss-20b. | 8 open benchmarks (GPQA-Diamond, HumanEval+, MATH-500, MMLU-Pro-EN, MMLU-RU, BFCL-v4, IFBench, τ²-bench): average 0.726, the best policy on small models: +6.4 pts over Qwen3.5-4B, IFBench 0.613 vs 0.303. | one node, 8 GPUs |
| [`verifiable_large_agentic`](verifiable_large_agentic.yaml) | Verifiable answers for agents (VerifiableAdaptiveFullColloquiumLarge, agentic expert selector domains) | Panel: GLM-5.1, Kimi-K2.6, Qwen3.5-397B, MiniMax-M3. Complexity classifier and writer: GLM-5.1; judge and expert selector: Qwen3.5-397B. | [SWE-bench Verified](../../../../docs/data/agent_tasks.json) (100 tasks): 77.0%, ~52 PFLOPs per task. | 4 nodes × 8 GPUs (one model per node, node_rank 0–3) |
| [`hard_economy_optimized`](hard_economy_optimized.yaml) | Agentic Colloquium, best result (HardComboEconomyOptimized) | Panel: Qwen3.8-Flash-Next (reasoning xhigh) and DeepSeek-V4.1-Flash (reasoning high); judge: Qwen3.8-Flash-Next. The judge is skipped on service requests without tools and when the panel agrees; panel answers go at the end of the judge prompt (prefix cache). | CoworkBench³: 79.2% (each model alone: 77.7%), ~21 PFLOPs per task. | one node, 8×H200 (4 GPUs per model) |
| [`hard_economy_optimized_medium`](hard_economy_optimized_medium.yaml) | Medium panel, up to 9B total per model | K2-Horizon-7B judges and serves on the panel with Granite 4.2 8B. Judge may choose another client tool during review. | — | 2×H200 |
| [`hard_combo`](hard_combo.yaml) | Agentic Colloquium with the judge on every turn (ColloquiumHardComboPolicy) | Panel: Qwen3.8-Flash-Next (reasoning xhigh) and DeepSeek-V4.1-Flash (reasoning high); judge: Qwen3.8-Flash-Next. | CoworkBench³: 79.0%, ~33 PFLOPs per task. | one node, 8×H200 (4 GPUs per model) |
| [`hard_economy_service_nocot`](hard_economy_service_nocot.yaml) | Agentic Colloquium with no CoT on service requests (HardComboEconomyServiceNoCoT) | Panel: Kimi-K2.6 and DeepSeek-V4-Pro (reasoning high); judge and service_model: Kimi-K2.6. | CoworkBench³: 57.6% (Kimi-K2.6: 56.1%, DeepSeek-V4-Pro: 53.5%). | 2 nodes × 8×H200 (one model per node) |
| [`hard_level0`](hard_level0.yaml) | Agentic Colloquium, level 0 (ColloquiumHardPolicy) | Panel: Qwen3.8-Flash-Next (reasoning xhigh) and DeepSeek-V4.1-Flash (reasoning high); judge: Qwen3.8-Flash-Next. | not measured separately; it runs inside ColloquiumHardComboPolicy. For experiments. | one node, 8×H200 (4 GPUs per model) |
| [`hard_level1`](hard_level1.yaml) | Agentic Colloquium, level 1 (ColloquiumHardNativePolicy) | Panel: Qwen3.8-Flash-Next (reasoning xhigh) and DeepSeek-V4.1-Flash (reasoning high); judge: Qwen3.8-Flash-Next. | not measured separately; it runs inside ColloquiumHardComboPolicy. For experiments. | one node, 8×H200 (4 GPUs per model) |
| [`single_qwen35_4b`](single_qwen35_4b.yaml) | Single model (TrivialPolicy, force_route: trivial) | — | 8 open benchmarks (GPQA-Diamond, HumanEval+, MATH-500, MMLU-Pro-EN, MMLU-RU, BFCL-v4, IFBench, τ²-bench): average 0.662. | one node, 1–2 GPUs |
| [`single_qwen38_flash_next`](single_qwen38_flash_next.yaml) | Single model as is (ModelInferencePolicy) | — | CoworkBench³ (office agentic tasks): 77.7%, ~8.1 PFLOPs per task. | one node, 8×H200 |


Single-node launch:

```bash
python -m colloquium.serve --config colloquium/configs/local/h200/hard_economy_optimized.yaml --port 8000
```

For configs on several nodes, see [multi-node launch](../README.md#multiple-nodes) and
[vLLM patches](../vllm_patches/README.md).

³ CoworkBench used [Universal Agent 0.3.0](https://gitverse.ru/gigacode-ai/universal-agent). [Task IDs](../../../../docs/data/agent_tasks.json).
