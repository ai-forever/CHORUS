# Статические тесты

Проверяют конфиги, сборку команд vLLM, адресацию моделей на нодах, перезапуск серверов и логику политик.
GPU и сеть не нужны. Запуск: `pytest` из корня репозитория или `./run_tests.sh`.

| Файл | Что проверяет |
|---|---|
| [`conftest.py`](conftest.py) | общие фикстуры: все конфиги из `configs/local`, чистое окружение без переменных мультинода |
| [`test_single_node_regression.py`](test_single_node_regression.py) | на одной ноде каждый конфиг из `configs/local` собирается и адресуется как на одной машине |
| [`test_multi_node.py`](test_multi_node.py) | несколько нод: какие серверы поднимает каждая нода, куда идут вызовы, на чём слушают серверы |
| [`test_remote_api.py`](test_remote_api.py) | `model_backend: remote_api`: схема конфига, тело запроса, заголовки сеанса |
| [`test_model_inference.py`](test_model_inference.py) | ModelInferencePolicy: ответ модели уходит как есть; конфиги `configs/remote` валидны |
| [`test_colloquium_hard.py`](test_colloquium_hard.py) | hard-политики: JSON-ревью, нативный судья, combo, экономия, деградации |
| [`test_agent_tool_review.py`](test_agent_tool_review.py) | агентные ходы: вызовы панели, ревью судьи, ответ писателя |
| [`test_panel_tool_calls.py`](test_panel_tool_calls.py) | панелист отдал нативный вызов инструмента вместо текста |
| [`test_judge_truncated_json.py`](test_judge_truncated_json.py) | судья оборвался по лимиту токенов посреди JSON |
| [`test_restart_gate.py`](test_restart_gate.py) | запросы ждут перезапуска сервера, а деградация видна в логах |
| [`test_session_affinity.py`](test_session_affinity.py) | привязка сеанса к реплике vLLM |
| [`test_heuristic_lang.py`](test_heuristic_lang.py) | язык запроса по доле кириллицы |
| [`test_traces_compact.py`](test_traces_compact.py) | очистка обрывков трасс при старте |
