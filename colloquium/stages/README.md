# Стадии

Стадия — один шаг пайплайна, обычно один вызов модели. Политики (`../policies/`) собирают из стадий свой поток.

| Модуль | Класс | Что делает |
|---|---|---|
| [`complexity_classifier.py`](complexity_classifier.py) | `ComplexityClassifier` | один вызов классификатора сложности со структурированным ответом: маршрут (`trivial` / `simple` / `complex`), тип задачи, язык |
| [`structured_panel_selector.py`](structured_panel_selector.py) | `StructuredPanelSelectorStage` | LLM определяет домен (и флаг верифицируемости), панель берётся из рейтинга домена; `members_for_domain` отдаёт «лестницу» экспертов для добора |
| [`panel.py`](panel.py) | `PanelStage` | параллельный опрос панели; JSON или текст; вызовы инструментов панелиста дописываются в ответ текстом |
| [`judge.py`](judge.py) | `JudgeStage` | разбор ответов панели: полный (`v4`, `v6`), мягкий (`simple_*`), поиск ошибок (`single_critique_v1`), JSON-ревью вызовов (`agent_*`); достраивает оборванный JSON |
| [`judge_native.py`](judge_native.py) | `JudgeNativeStage` | судья — последний шаг: видит ответы панели и сам отдаёт `tool_calls` или текст (hard, уровень 1) |
| [`writer.py`](writer.py) | `WriterStage` | финальный ответ — единственный, который видит клиент |

Промпт каждой стадии выбирается по версии из конфига (`prompt_version`, `writer_prompt_version` и т. д.) и языку
запроса — см. [`../prompts/`](../prompts/README.md).
