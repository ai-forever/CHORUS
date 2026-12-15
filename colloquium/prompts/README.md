# Prompts

Stage prompts are Markdown files `prompt_<lang>_<version>.md`. A stage picks the file by the version in the config and
the request language (`ru` or `en`, by the share of Cyrillic in the last user message). These are the working prompts:
their text affects quality, so both languages are kept unchanged in every branch of the repository.

| Directory | Stage | Version in the config |
|---|---|---|
| [`complexity_classifier/`](complexity_classifier/README.md) | route complexity classifier | `complexity_classifier_prompt_version`, language: `complexity_classifier_prompt_lang` |
| [`trivial/writer/`](trivial/README.md) | writer on the `trivial` route | `routes.trivial.writer_prompt_version` |
| [`full_colloquium/panel/`](full_colloquium/README.md) | panel | `routes.*.prompt_version`, `agent_prompt_version` |
| [`full_colloquium/judge/`](full_colloquium/README.md) | judge | `routes.*.prompt_version`, `agent_prompt_version`, `*_judge_version`, `judge_select_prompt_version` |
| [`full_colloquium/writer/`](full_colloquium/README.md) | writer | `routes.*.writer_prompt_version`, `agent_writer_prompt_version` |
| [`full_colloquium/panel_selector/`](full_colloquium/panel_selector/README.md) | expert selector: prompts, expert rankings, model profiles | `panel_selector.*` |

Your own prompt: put `prompt_ru_<version>.md` and `prompt_en_<version>.md` into the stage directory and set `<version>`
in the config. Placeholders (`{answers}`, `{few_shots}`, etc.) must match those in the neighboring versions.
