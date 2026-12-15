# CHORUS-Router · LLMRouterBench

下载并解压公开的 LLMRouterBench 结果（[bench-release.tar.gz](https://huggingface.co/datasets/NPULH/LLMRouterBench)，1.3 GB），然后把解压后的目录传给脚本。脚本从基准结果中读取模型得分与费用。`queries.csv` 包含问题 ID、路由概率以及与路由器训练集或验证集重合的标记。 [基准测试表现](../../BENCHMARKS.md#llmrouterbench)

## 八项基准，全部请求

```bash
python -m pip install numpy
python experiments/llmrouterbench/evaluate.py /path/to/bench-release > summary.json
```

脚本排除与路由器训练数据重合的 1,056 条请求，评测其余 11,390 条。预期输出：`strong`（GPT-5）为 69.44 分、每 1,000 条请求 $33.52；`default`（阈值 0.5312）为 64.34 分、$13.94，81% 的请求交给 Qwen，即保留 GPT-5 92.7% 的质量、成本降低 58%。`curve` 是不同阈值下的曲线。阈值 0.9061 是与 GPT-5 相差不超过 0.5 分的最低成本点，质量为 99.3%，成本降低 7%。

## 六项基准，论文测试划分

脚本需要 [LLMRouterBench 仓库](https://github.com/ynulihao/LLMRouterBench)的本地克隆：70/30 划分由其加载器生成。其他路由器的结果取自论文表 12 和表 13（`paper_table12_perf.csv`、`paper_table13_cost.csv`）。

```bash
python -m pip install numpy pyyaml loguru
git clone https://github.com/ynulihao/LLMRouterBench /path/to/LLMRouterBench
python experiments/llmrouterbench/compare_routers.py /path/to/bench-release --lrb /path/to/LLMRouterBench
```

预期输出：CHORUS-Router 保留 GPT-5 93.57% 的质量，成本降低 61.30%；OpenRouter 为 68.23% 和 33.44%。

## 路由器推理

要重新推理，请安装路由器依赖、下载权重，然后在仓库根目录运行。

```bash
python experiments/llmrouterbench/prepare_queries.py /path/to/bench-release > questions.jsonl
python -m router.cli --input questions.jsonl --output predictions.jsonl
python experiments/llmrouterbench/evaluate.py /path/to/bench-release --predictions predictions.jsonl
```

使用本地训练集和验证集核对排除标记（`instruction` 字段）：

`python experiments/llmrouterbench/prepare_queries.py /path/to/bench-release --training-files train/*.jsonl val/*.jsonl`
