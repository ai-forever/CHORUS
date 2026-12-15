# Stages

A stage is one pipeline step, usually one model call. Policies (`../policies/`) assemble their flow from stages.

| Module | Class | What it does |
|---|---|---|
| [`complexity_classifier.py`](complexity_classifier.py) | `ComplexityClassifier` | one complexity classifier call with a structured answer: route (`trivial` / `simple` / `complex`), task type, language |
| [`structured_panel_selector.py`](structured_panel_selector.py) | `StructuredPanelSelectorStage` | the LLM determines the domain (and the verifiability flag), the panel is taken from the domain ranking; `members_for_domain` returns the "ladder" of experts for top-ups |
| [`panel.py`](panel.py) | `PanelStage` | queries the panel in parallel; JSON or text; a panelist's tool calls are appended to its answer as text |
| [`judge.py`](judge.py) | `JudgeStage` | reviews panel answers: full (`v4`, `v6`), soft (`simple_*`), error search (`single_critique_v1`), JSON review of calls (`agent_*`); completes truncated JSON |
| [`judge_native.py`](judge_native.py) | `JudgeNativeStage` | the judge is the last step: it sees the panel answers and returns `tool_calls` or text itself (hard, level 1) |
| [`writer.py`](writer.py) | `WriterStage` | the final answer, the only one the client sees |

Each stage's prompt is selected by the version in the config (`prompt_version`, `writer_prompt_version`, etc.) and the
request language; see [`../prompts/`](../prompts/README.md).
