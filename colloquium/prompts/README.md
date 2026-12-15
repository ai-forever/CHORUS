# Промпты

Промпты стадий — Markdown-файлы `prompt_<язык>_<версия>.md`. Стадия берёт файл по версии из конфига и языку запроса
(`ru` или `en`, по доле кириллицы в последнем сообщении пользователя). Промпты рабочие: их текст влияет на качество,
поэтому оба языка лежат в каждой ветке репозитория без изменений.

| Каталог | Стадия | Версия в конфиге |
|---|---|---|
| [`complexity_classifier/`](complexity_classifier/README.md) | классификатор сложности маршрута | `complexity_classifier_prompt_version`, язык — `complexity_classifier_prompt_lang` |
| [`trivial/writer/`](trivial/README.md) | писатель на маршруте `trivial` | `routes.trivial.writer_prompt_version` |
| [`full_colloquium/panel/`](full_colloquium/README.md) | панель | `routes.*.prompt_version`, `agent_prompt_version` |
| [`full_colloquium/judge/`](full_colloquium/README.md) | судья | `routes.*.prompt_version`, `agent_prompt_version`, `*_judge_version`, `judge_select_prompt_version` |
| [`full_colloquium/writer/`](full_colloquium/README.md) | писатель | `routes.*.writer_prompt_version`, `agent_writer_prompt_version` |
| [`full_colloquium/panel_selector/`](full_colloquium/panel_selector/README.md) | селектор экспертов: промпты, рейтинги экспертов, профили моделей | `panel_selector.*` |

Свой промпт: положите файлы `prompt_ru_<версия>.md` и `prompt_en_<версия>.md` в каталог стадии и укажите `<версия>`
в конфиге. Плейсхолдеры (`{answers}`, `{few_shots}` и т. п.) должны совпадать с теми, что в соседних версиях.
