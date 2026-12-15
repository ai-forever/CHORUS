# Селектор экспертов

Данные для блока `panel_selector` в конфиге: он решает, каких экспертов из `routes.*.panel` позвать на запрос.
Селектор выбирает экспертов по рейтингу домена.

| `selector_class` | Как выбирает | Какие файлы читает |
|---|---|---|
| `StructuredPanelSelector` | LLM относит запрос к домену (и, для verifiable-политик, решает, верифицируем ли ответ); панель — первые `selected_count` экспертов домена из рейтинга | `prompts_structured_panel_selector*.json`, рейтинг `domain_rankings_file`, по желанию `domain_few_shots.json` |

Набор файлов выбирает `panel_selector.prompts_dir`:

| `prompts_dir` | Каталог | Домены |
|---|---|---|
| `non_agentic` (по умолчанию) | [`non_agentic/`](non_agentic/README.md) | `science_qa`, `code`, `math`, `english_knowledge`, `russian_knowledge`, `function_calling`, `instructive_task`, `multi_turn_agents` |
| `agentic` | [`agentic/`](agentic/README.md) | `software_engineering`, `terminal_tasks`, `skills_workflows`, `general_agentic` |

## Файл промпта

| `emit_verifiability` | `prompt_version: v1` (по умолчанию) | `prompt_version: v3` |
|---|---|---|
| `false` | `prompts_structured_panel_selector.json` | `prompts_structured_panel_selector_v3.json` |
| `true` | — | `prompts_structured_panel_selector_verifiable_v3.json` |

`v1` видит только последний запрос пользователя (`{user_query}`), `v3` — весь диалог, поэтому подходит и для
агентных ходов. Файл — список записей `{"model": ..., "lang": ..., "prompt": ...}`; берётся запись с
`model == panel_selector.model_key` и языком запроса, `"model": "*"` подходит любой модели.

## Рейтинг экспертов

Файл `domain_rankings_file` — эксперты по доменам. Поддерживаются два формата.

**Список по убыванию качества** — проще всего для своего рейтинга. Панель из k моделей — первые k элементов:

```json
{
  "domains": ["science_qa", "code", "math", "..."],
  "fallback_domain": "english_knowledge",
  "verifiable_prior": {"science_qa": true, "code": true, "english_knowledge": false},
  "rankings": {
    "math": ["moonshotai/kimi-k2.6", "qwen/qwen3.5-397b-a17b", {"model_key": "z-ai/glm-5.2", "cot": "off"}]
  }
}
```

Элемент — `model_key` строкой (рассуждения включены) или `{"model_key": ..., "cot": "on" | "off"}`.

**Явный состав на каждый размер панели** — когда лучшая пара не совпадает с «первые два из лучшей тройки»:

```json
"math": {
  "1": [{"model_key": "moonshotai/Kimi-K2.6", "cot": "on"}],
  "2": [{"model_key": "moonshotai/Kimi-K2.6", "cot": "on"}, {"model_key": "Qwen/Qwen3.5-397B-A17B-FP8", "cot": "on"}]
}
```

Поля:

- `domains` — домены, между которыми выбирает LLM селектора экспертов;
- `fallback_domain` — домен, если LLM не дала корректный ответ;
- `verifiable_prior` — «ответ верифицируем» по умолчанию для verifiable-политик, если LLM не ответила на этот вопрос.

Шаблон своего рейтинга — [`non_agentic/domain_experts_custom.json`](non_agentic/domain_experts_custom.json),
пример конфига — `configs/remote/structured_custom.yaml`. `domain_rankings_file` принимает имя файла из
этого каталога или путь к своему JSON. Все `model_key` из рейтинга должны быть в `routes.*.panel`.

## Few-shot доменов

`domain_few_shots.json` — по примеру запроса на домен (`en` и `ru`). Подставляется в промпт при
`inject_domain_few_shots: true`.
