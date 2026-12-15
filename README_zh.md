<p align="center">
  <img src="docs/assets/hero.svg" width="100%" alt="CHORUS: Collaborative Heterogeneous Orchestration with Routing and Unified Synthesis">
</p>

<p align="center">
  <a href="https://huggingface.co/ai-forever/CHORUS-router"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-CHORUS--router-ffc107" alt="Hugging Face · CHORUS-router"></a>
  <a href="https://habr.com/ru/companies/sberbank/articles/1120294/"><img src="https://img.shields.io/badge/Habr-%E6%96%87%E7%AB%A0%20(%E4%BF%84%E8%AF%AD)-65A3BE?logo=habr&amp;logoColor=white" alt="Habr · 文章（俄语）"></a>
</p>

<p align="center"><a href="README_ru.md">Русский</a> · <a href="README.md">English</a> · <b>中文</b></p>

**用于 LLM 编排与请求路由的框架。** Colloquium 在推理阶段融合多个模型的回答。策略决定面板成员、评审的职责和最终回答的生成方式。独立的路由器根据请求文本在小模型和大模型之间进行选择。

仓库包含两个相互独立的包：

| 软件包 | 用途 |
| --- | --- |
| [CHORUS-Colloquium · `colloquium`](colloquium/README.md) | • 通过 `base_url` 将模型面板连接到兼容 OpenAI API 的客户端。<br>• 使用 `tools` 和 `tool_calls` 选择智能体的下一步动作。<br>• 在单个 8 GPU 节点上运行小模型配置（激活参数不超过 40 亿）。<br>• 自定义模型、策略和专家排名，通过自有 GPU 上的 vLLM 或外部 API 运行。 |
| [CHORUS-Router · `router`](router/README.md) | • 估计小模型一次解决任务的概率。<br>• 设置阈值，通过 `POST /route` 获取 `lite` 或 `hard` 路由以及所选模型名称。 |

## 目录

- [基准测试表现](BENCHMARKS.md)汇总了全部测量数据、表格和指标说明。
- [**CHORUS-Colloquium**](#chorus-colloquium)
  - [快速开始](#快速开始)
  - [Colloquium 的核心组件](#colloquium-的核心组件)
  - [Colloquium 的可选组件](#colloquium-的可选组件)
  - [主要策略](#主要策略)：[Full Colloquium](#1-full-colloquium所有模型作答) ·
    [Structured](#2-structured领域专家) · [Verifiable](#3-verifiable能验证的就不改写) ·
    [Hard](#4-hard智能体-colloquium)
  - [**如何选择策略与模型**](#如何选择策略与模型)
  - [自定义专家排名](#自定义专家排名)
- [**CHORUS-Router**](#chorus-router)
  - [Lite / hard 路由器](#lite--hard-路由器)
- [仓库结构](#仓库结构)

# CHORUS-Colloquium

## 快速开始

```bash
git clone --branch chinese --single-branch https://github.com/ai-forever/CHORUS.git
cd CHORUS
pip install -e .            # 通过外部 API 运行 Colloquium
pip install -e ".[local]"   # + vLLM，在自己的 GPU 上运行模型
pip install -e ".[router]"  # + 路由器的依赖
```

安装后导出 `OPENROUTER_API_KEY`，运行 `scripts/quickstart.sh colloquium` 可在端口 8000 启动 Colloquium。下载权重后，使用 `scripts/quickstart.sh router` 在 8001 端口启动 vLLM。使用 `scripts/quickstart.sh router-hf` 启动 Hugging Face Transformers 服务。

**通过外部 API（不需要 GPU）。** [`configs/remote/`](colloquium/configs/remote/README.md) 中的配置通过
[OpenRouter](https://openrouter.ai) 调用模型：

```bash
export OPENROUTER_API_KEY=...
python -m colloquium.serve \
    --config colloquium/configs/remote/hard_economy_optimized.yaml --port 8000
```

**在自己的 GPU 上。** [`configs/local/h100/`](colloquium/configs/local/h100/README.md) 和
[`configs/local/h200/`](colloquium/configs/local/h200/README.md) 中的配置：服务器会自己为每个模型启动
`vllm serve`。小模型的配置在一个 8 卡节点上即可运行：

```bash
python -m colloquium.serve \
    --config colloquium/configs/local/h200/verifiable_small.yaml --port 8000
```

大模型的配置需要多个节点；见[多节点启动](colloquium/configs/local/README.md#multiple-nodes)。

**发送请求**与任何 OpenAI 兼容模型相同：

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="-")
r = client.chat.completions.create(
    model="hard_economy_optimized",  # 配置名称；见 GET /v1/models
    messages=[{"role": "user", "content": "What is 17 * 23?"}],
)
print(r.choices[0].message.content)
```

支持 `tools` / `tool_calls`、多轮对话和 `X-Session-ID` 请求头（同一会话的请求发往同一个模型副本，
使前缀缓存生效）。

## Colloquium 的核心组件

- **面板**由多个模型或单个模型组成。参与的模型各自独立作答，可并行运行。
- **评审（judge）** 根据策略比较面板的回答、指出错误或选择智能体的下一步操作。

## Colloquium 的可选组件

- **复杂度分类器**（`complexity_classifier`）根据请求难度选择路由：`trivial`、`simple` 或 `complex`。
- **专家选择器**（`panel_selector`）为当前请求选择专家模型。
- **撰写者（writer）**负责生成用户收到的回答。如果策略包含评审环节，撰写者会参考评审意见。

**策略**是组装回答的规则。它回答三个问题：

| 问题 | 选项 |
|---|---|
| 面板里有谁？ | 所有模型 · 预先指定的领域专家 · 一个专家 |
| judge 做什么？ | 对回答做完整评审 · 只找错误 · 选择智能体的下一步 |
| 谁写回答？ | writer 改写回答 · 专家回答原样返回 · judge 自己回答 |

其他格式：[PNG](docs/assets/table_policy-choices.png) · [CSV](docs/data/table_policy-choices.csv)

对这些问题的不同回答带来不同的成本和质量。策略在配置中按路由分别设置（`routes.trivial`、`routes.simple`、
`routes.complex`）。详细的技术说明和策略的组装方式见[策略指南](colloquium/policies/POLICY.md)。

## 主要策略

### 1. Full Colloquium：所有模型作答

在 `full_colloquium_large` 配置中，`trivial` 请求由撰写者直接回答。在 `simple` 和 `complex` 路由上，四个面板模型并行作答。`simple` 使用自由文本回答，`complex` 使用结构化回答。评审审阅全部四份回答后，撰写者根据评审意见生成最终回答。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/anim_full_colloquium.gif">
  <img src="docs/assets/light/anim_full_colloquium.gif" alt="Full Colloquium：trivial 请求由撰写者直接回答。在 simple 和 complex 路由上，四个面板模型并行作答，评审审阅全部四份回答，撰写者生成最终回答。" width="100%">
</picture>

在大模型配置中，Full Colloquium 在单步基准上的平均得分最高。 [基准测试表现](BENCHMARKS.md#full-colloquium).

**何时使用此策略：** 需要在单步问答、代码、数学和指令遵循上获得最高质量，而算力不是主要考虑。配置：
`full_colloquium_large`（大模型）、`full_colloquium_small`（小模型）。

### 2. Structured：领域专家

专家选择器只判断请求的**领域**：科学、代码、数学、英语知识、俄语知识、函数调用、指令遵循、多轮对话。
每个领域都必须根据模型在该领域基准测试中的得分，预先设定模型排名。面板选用请求所属领域排名前 k 的模型。其他模型不会被调用。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/anim_structured.gif">
  <img src="docs/assets/light/anim_structured.gif" alt="Structured：专家选择器 → 领域 → top-k 专家 → judge → writer" width="100%">
</picture>

在小模型配置中，面板仅使用一名领域专家时，平均得分接近完整 Colloquium。 [基准测试表现](BENCHMARKS.md#structured).

**何时使用此策略：** 模型池很大，全部调用代价太高，而且你知道（或愿意评测）哪个模型在哪个领域更强。可以设置自己的排名；
见[自定义专家排名](#自定义专家排名)。配置：`structured_small`、`structured_large`、`structured_custom`
（使用自己模型的模板）。

### 3. Verifiable：能验证的就不改写

专家选择器返回领域和**可验证性**标志：能否验证回答（数学、代码、函数调用），还是自由文本。

**可验证的任务有唯一的正确答案，或有办法检验解答是否正确。例如，同一个方程可以用不同的方法求解，再把求得的根代回原方程进行验证。**

* **trivial 请求**：由一个领域专家作答。
* **可验证任务**：由专家作答，其回答原样交给用户。在复杂任务上，judge 只在专家回答中找错误。
* **不可验证任务**：多个专家、judge 和 writer，与 structured 相同。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/anim_verifiable.gif">
  <img src="docs/assets/light/anim_verifiable.gif" alt="Verifiable：三个分支：trivial、可验证、不可验证" width="100%">
</picture>

在小模型配置中，Verifiable 在单步基准上的平均得分最高，计算量也低于基础 Colloquium。 [基准测试表现](BENCHMARKS.md#verifiable).

**何时使用此策略：** 请求类型混杂的聊天助手的默认选择。在预算有限（例如只有小模型）或精确的指令遵循和函数调用很重要时，
是最佳选择。配置：`verifiable_small`、`verifiable_large`。

### 4. Hard：智能体 Colloquium

面向多步使用工具的智能体。面板包含所有模型，推理强度开到最大。在智能体的每一步，各模型提出一个动作
（回答或工具调用），由 judge 选择执行哪个动作。如果面板意见一致，或这一步不需要工具，就不调用 judge。
没有复杂度分类器、专家选择器和 writer：由 judge 把回答返回给客户端。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/anim_hard_economy.gif">
  <img src="docs/assets/light/anim_hard_economy.gif" alt="Hard：面板提出动作，judge 选择，环境执行" width="100%">
</picture>

在 CoworkBench 的办公智能体任务上，Hard 解决的任务多于面板中任一模型单独运行时的结果。 [基准测试表现](BENCHMARKS.md#hard).

**何时使用此策略：** 某一步出错就会毁掉整个任务的智能体（编程、办公任务、文件处理）。建议将面板规模控制在两到三个强模型以内，并选择容易犯不同错误的模型。
该策略的主要配置是 `hard_economy_optimized`。

## 如何选择策略与模型

**建议使用同一规模档位的模型组成 Colloquium，例如 Large 配 Large、Small 配 Small。** [MODELS.md 按规模档位和任务领域列出推荐模型](colloquium/policies/MODELS.md)。在同一档位内，优先选择优势互补的专家。例如，若任务同时涉及编程和数学，可分别选择擅长这两个领域的模型。在留出集上检查一个模型能否解决另一个模型出错的样例，以及组合后的得分是否超过最强单模型。

**策略决定如何组合选定的模型。** 它规定由哪些专家作答、评审模型如何评价各个答案，以及最终回答如何生成。[POLICY.md 中的策略指南](colloquium/policies/POLICY.md)

构建路由器时，用较低档位的廉价模型处理简单请求，并将难题交给更强的模型。在留出集上调节阈值，衡量质量与成本。

在 CoworkBench 上，Hard Economy 策略（`hard_economy_optimized`）组合了 Big 档的 Qwen3.8-Flash-Next 与 DeepSeek-V4.1-Flash，两者单独使用均解决了 77.7% 的任务，组合后达到 79.2%。在八项 LLMRouterBench 评测中，默认路由器保留了 GPT-5 平均分的 92.7%，模型调用成本降低了 58%。 [基准评测结果](BENCHMARKS.md)

## 自定义专家排名

structured 和 verifiable 策略从分领域的排名中选取专家。根据我们的评测构建的现成排名在
[`prompts/full_colloquium/panel_selector/non_agentic/`](colloquium/prompts/full_colloquium/panel_selector/non_agentic/README.md) 中。
要用自己的模型组建面板，请编辑模板
[`domain_experts_custom.json`](colloquium/prompts/full_colloquium/panel_selector/non_agentic/domain_experts_custom.json)：
为每个领域**按质量从高到低**列出模型。k 个专家的面板就是列表中的前 k 个模型。

```json
"rankings": {
  "math": ["moonshotai/kimi-k2.6", "qwen/qwen3.5-397b-a17b", "z-ai/glm-5.2"],
  "code": ["moonshotai/kimi-k2.6", {"model_key": "z-ai/glm-5.2", "cot": "off"}],
  ...
}
```

* 列表元素是配置 `servers` 中的模型键（字符串，此时开启推理），或带 `cot: "off"` 的对象，让该专家不带推理作答。
* 每个领域至少要有 `panel_selector.selected_count` 个模型。
* `domains` 是专家选择器从中选择的领域；`fallback_domain` 是专家选择器未作答时的默认领域；`verifiable_prior`
  表示某个领域的回答默认是否算作可验证（用于 verifiable）。

使用该文件的现成配置是 [`configs/remote/structured_custom.yaml`](colloquium/configs/remote/structured_custom.yaml)。
你也可以把自己的文件放在任何位置，并在 `panel_selector.domain_rankings_file` 中设置其路径。

# CHORUS-Router

## Lite / hard 路由器

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/anim_router.gif">
  <img src="docs/assets/light/anim_router.gif" alt="根据阈值在两个模型间选择" width="100%">
</picture>

[`router`](router/README.md) 是一个独立的包。它根据任务文本预测小模型一次解决该任务的
概率，并把任务交给小模型（lite）或大模型（hard）。模型是微调后的 [clef-flash](https://huggingface.co/Cloudflare/clef-flash)
（Qwen3.5-9B 加决策输出头）。

在 LLMRouterBench 八项基准测试的全部请求上（排除与路由器训练集和验证集重合的 1,056 条），CHORUS 保留了 GPT-5 平均得分的 **92.7%**，模型调用成本降低了 **58%**。在 LLMRouterBench 论文六项基准测试的 30% 测试请求上，CHORUS 保留了 **93.6%** 的得分，成本降低了 **61.3%**。我们的路由器没有使用 LLMRouterBench 的请求训练，而除 OpenRouter 外的其他路由器都使用了同一批基准测试中 70% 的请求进行训练。 [基准测试表现](BENCHMARKS.md#llmrouterbench) · [Hugging Face 模型卡片](https://huggingface.co/ai-forever/CHORUS-router)（完整说明、评测结果和表格）。

**路由器权重不包含在本仓库中。运行前请从 Hugging Face（[ai-forever/CHORUS-router](https://huggingface.co/ai-forever/CHORUS-router)）下载：**

```bash
hf download ai-forever/CHORUS-router --local-dir checkpoints/chorus-router
```

详见[路由器 README](router/README.md)。

GPU 并发部署推荐使用 [vLLM](router/vllm/README.md)。[Hugging Face Transformers](router/hf/README.md) 提供 `/route` API。

## 仓库结构

```text
colloquium/     LLM 编排包
  policies/                策略：回答如何组装
  stages/                  阶段：复杂度分类器、专家选择器、面板、judge、writer
  configs/                 pydantic 配置 schema 和现成的配置
    local/h100, local/h200 通过 vLLM 在自己的 GPU 上运行模型
    remote/                通过外部 OpenAI 兼容 API 运行
  prompts/                 各阶段提示词和专家选择器数据（排名、档案）
  utils/                   模型调用、vLLM 启动、追踪、回答 schema
  tests/                   不需要 GPU 和网络的测试
router/     lite / hard 路由器
router/{hf,vllm}/           路由器服务后端
experiments/                基准评测和路由器训练
docs/assets/               README 所用的动画和图表
```

## 致谢与许可证

* 本仓库代码采用 [Apache 2.0](LICENSE) 许可证。
* “面板 → judge → writer”的方案受 [OpenRouter Fusion](https://openrouter.ai/fusion) 启发。路由、策略和所有评测均为我们自己的工作。
* `router/clef.py` 是来自 [Cloudflare/clef-flash](https://huggingface.co/Cloudflare/clef-flash) 的代码，
  使用 Apache 2.0 许可证；见 [NOTICE](NOTICE)。
