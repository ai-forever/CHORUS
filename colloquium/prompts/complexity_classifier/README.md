# 复杂度分类器 提示词

`prompt_<lang>_v4.md`：复杂度分类器 把请求分配到 `trivial` / `simple` / `complex` 路由，并判断任务类型和语言。
回答是符合 `utils/schemas.py` 中 `ComplexityClassifierOutput` schema 的 JSON。提示词语言由 `complexity_classifier_prompt_lang`
设置（我们对所有请求都使用 `en`）。
