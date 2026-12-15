# Complexity classifier prompt

`prompt_<lang>_v4.md`: the complexity classifier assigns a request to the `trivial` / `simple` / `complex` route and determines the
task type and the language. The answer is JSON following the `ComplexityClassifierOutput` schema from `utils/schemas.py`. The
prompt language is set by `complexity_classifier_prompt_lang` (we use `en` for all requests).
