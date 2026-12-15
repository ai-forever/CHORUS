# Селектор экспертов: агентные домены

Альтернативный набор (`panel_selector.prompts_dir: agentic`) с доменами агентных задач. Форматы и выбор файла — те
же, что в [`../README.md`](../README.md). Конфиги из `configs/` его не используют: он нужен, если вы хотите
различать экспертов по типу агентной задачи.

| Домен | Задачи | Бенчмарк, по которому построен рейтинг |
|---|---|---|
| `software_engineering` | исправление багов в существующем репозитории | SWE-bench Verified |
| `terminal_tasks` | сборка, настройка окружения, системные задачи, обработка данных в CLI | Terminal-Bench 2.1 |
| `skills_workflows` | предметные задачи с артефактом: документы, таблицы, анализ данных, расчёты | SkillsBench |
| `general_agentic` | всё остальное; домен по умолчанию | среднее трёх |

| Файл | Для чего |
|---|---|
| `domain_rankings_large_agentic.json` | рейтинг для панели GLM-5.1, Qwen3.5-397B, Kimi-K2.6, MiniMax-M3 |
| `prompts_structured_panel_selector_v3.json`, `prompts_structured_panel_selector_verifiable_v3.json` | промпты селектора экспертов, весь диалог |
| `domain_few_shots.json` | примеры по доменам |
