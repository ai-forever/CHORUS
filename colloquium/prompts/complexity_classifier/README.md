# Промпт классификатора сложности

`prompt_<язык>_v4.md` — классификатор сложности относит запрос к маршруту `trivial` / `simple` / `complex`, определяет тип задачи
и язык. Ответ — JSON по схеме `ComplexityClassifierOutput` из `utils/schemas.py`. Язык промпта задаёт `complexity_classifier_prompt_lang`
(у нас `en` для всех запросов).
