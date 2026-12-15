# Colloquium prompts: panel, judge, writer

One prompt version is a consistent set for the panel, the judge and the writer: the panel answer format matches what
the judge expects, and the judge review format matches what the writer expects.

| Version | Where it is used | Panel | Judge | Writer |
|---|---|---|---|---|
| `v4`, `v6` | `complex` route | structured JSON | full review in JSON | writes the answer from the review |
| `v7` | writer on `complex` | — | — | answer from the review, more careful with formatting |
| `simple_v4`, `simple_v6` | `simple` route | text | short text review | writes the answer |
| `simple_v7` | writer on `simple` | — | — | |
| `agent_v7` | tool turns in ColloquiumSwarm | answer and tool calls | JSON review of the calls | returns `tool_calls` or text |
| `simple_priority_v1` | judge of non-verifiable `simple` requests in verifiable | — | priority to the best expert | — |
| `single_critique_v1` | judge of verifiable `complex` requests in verifiable | — | only looks for errors in the expert's answer | — |
| `hard_v1`, `hard_v2` | hard, level 1 and combo | agent answer | native judge: picks or fixes the step | — |
| `simple_hard_v1` | hard, level 0 without tools | answer | text review | — |
| `agent_hard_v1` | hard, level 0 on tool turns | calls | JSON review `keep` / `fix` / `drop` / `add` | — |

| Directory | What |
|---|---|
| [`panel/`](panel/README.md) | panel prompts |
| [`judge/`](judge/README.md) | judge prompts |
| [`writer/`](writer/README.md) | writer prompts |
| [`panel_selector/`](panel_selector/README.md) | expert selector |
