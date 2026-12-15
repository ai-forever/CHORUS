<p align="center">
  <img src="docs/assets/hero.svg" width="100%" alt="CHORUS: Collaborative Heterogeneous Orchestration with Routing and Unified Synthesis">
</p>

<p align="center">
  <a href="https://huggingface.co/ai-forever/CHORUS-router"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-CHORUS--router-ffc107" alt="Hugging Face · CHORUS-router"></a>
  <a href="https://habr.com/ru/companies/sberbank/articles/1120294/"><img src="https://img.shields.io/badge/Habr-%D0%A1%D1%82%D0%B0%D1%82%D1%8C%D1%8F-65A3BE?logo=habr&amp;logoColor=white" alt="Хабр · Статья"></a>
</p>

<p align="center"><b>Русский</b> · <a href="README_en.md">English</a> · <a href="README_zh.md">中文</a></p>

**Фреймворк для оркестрации LLM и маршрутизации запросов.** Colloquium объединяет ответы моделей во время инференса. Политика задаёт состав панели, роль судьи и способ подготовки итогового ответа. Независимый роутер по тексту запроса выбирает между малой и большой моделью.

В репозитории два независимых пакета:

| Пакет | Что с ним можно сделать |
| --- | --- |
| [CHORUS-Colloquium · `colloquium`](colloquium/README.md) | • Подключить панель моделей к OpenAI-совместимому клиенту через `base_url`.<br>• Выбирать действия агента с поддержкой `tools` и `tool_calls`.<br>• Запускать конфигурации малых моделей (до 4 млрд активных параметров) на узле с 8 GPU.<br>• Задать свои модели, политику и рейтинг экспертов. Использовать vLLM на своих GPU или внешний API. |
| [CHORUS-Router · `router`](router/README.md) | • Оценить вероятность того, что малая модель решит задачу с первой попытки.<br>• Настроить порог и получить маршрут `lite` или `hard` и имя выбранной модели через `POST /route`. |

## Содержание

- [Качество на бенчмарках](BENCHMARKS.md) — все замеры, таблицы и описание метрик.
- [**CHORUS-Colloquium**](#chorus-colloquium)
  - [Быстрый старт](#быстрый-старт)
  - [Основные компоненты Colloquium](#основные-компоненты-colloquium)
  - [Опциональные компоненты Colloquium](#опциональные-компоненты-colloquium)
  - [Основные политики](#основные-политики): [Full Colloquium](#1-full-colloquium-отвечают-все-модели) ·
    [Structured](#2-structured-эксперты-домена) · [Verifiable](#3-verifiable-верифицируемое-не-переписываем) ·
    [Hard](#4-hard-агентный-colloquium)
  - [**Выбор политики и моделей**](#выбор-политики-и-моделей)
  - [Свой рейтинг экспертов](#свой-рейтинг-экспертов)
- [**CHORUS-Router**](#chorus-router)
  - [Роутер lite / hard](#роутер-lite--hard)
- [Структура репозитория](#структура-репозитория)

# CHORUS-Colloquium

## Быстрый старт

```bash
git clone --branch russian --single-branch https://github.com/ai-forever/CHORUS.git
cd CHORUS
pip install -e .            # Colloquium через внешний API
pip install -e ".[local]"   # + vLLM для запуска моделей на своих GPU
pip install -e ".[router]"  # + зависимости роутера
```

После установки можно запустить Colloquium через `scripts/quickstart.sh colloquium` с экспортированным `OPENROUTER_API_KEY` (порт 8000). После загрузки весов `scripts/quickstart.sh router` запускает vLLM на порту 8001. Для сервиса Hugging Face Transformers используйте `scripts/quickstart.sh router-hf`.

**Через внешний API (без GPU).** Конфиги в [`configs/remote/`](colloquium/configs/remote/README.md)
ходят в модели через [OpenRouter](https://openrouter.ai):

```bash
export OPENROUTER_API_KEY=...
python -m colloquium.serve \
    --config colloquium/configs/remote/hard_economy_optimized.yaml --port 8000
```

**На своих GPU.** Конфиги в [`configs/local/h100/`](colloquium/configs/local/h100/README.md) и
[`configs/local/h200/`](colloquium/configs/local/h200/README.md): сервер сам поднимает `vllm serve`
для каждой модели. Конфиги на малых моделях помещаются на одну ноду с 8 GPU:

```bash
python -m colloquium.serve \
    --config colloquium/configs/local/h200/verifiable_small.yaml --port 8000
```

Конфиги на больших моделях занимают несколько нод — см. [запуск на нескольких нодах](colloquium/configs/local/README.md#несколько-нод).

**Запрос** — как к любой OpenAI-совместимой модели:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="-")
r = client.chat.completions.create(
    model="hard_economy_optimized",  # имя конфига; см. GET /v1/models
    messages=[{"role": "user", "content": "Сколько будет 17 * 23?"}],
)
print(r.choices[0].message.content)
```

Поддерживаются `tools` / `tool_calls`, многоходовые диалоги и заголовок `X-Session-ID` (запросы одного
сеанса идут на одну реплику модели, чтобы работал кэш префикса).

## Основные компоненты Colloquium

- **Панель** — модели, которые независимо и параллельно предлагают свои ответы.
- **Судья** сравнивает ответы панели, выявляет ошибки или выбирает следующий шаг агента в зависимости от политики.

## Опциональные компоненты Colloquium

- **Классификатор сложности** (`complexity_classifier`) выбирает для запроса один из трёх маршрутов: `trivial`, `simple` или `complex`.
- **Селектор экспертов** (`panel_selector`) подбирает экспертов для запроса.
- **Писатель** формирует ответ пользователю. Если политика предусматривает разбор судьи, писатель учитывает его.

**Политика** — правило, по которому собирается ответ. Она отвечает на три вопроса:

| Вопрос | Варианты |
|---|---|
| Кто в панели? | все модели · заранее назначенные эксперты домена · один эксперт |
| Что делает судья? | полный разбор ответов · только ищет ошибки · выбирает следующий шаг агента |
| Кто пишет ответ? | писатель переписывает ответ · ответ эксперта идёт как есть · судья отвечает сам |

Другие форматы: [PNG](docs/assets/table_policy-choices.png) · [CSV](docs/data/table_policy-choices.csv)

Разные ответы на эти вопросы дают разную цену и разное качество. Политика задаётся в конфиге отдельно
для каждого маршрута (`routes.trivial`, `routes.simple`, `routes.complex`). Подробное техническое описание
и способы сборки политик — в [руководстве по политикам](colloquium/policies/POLICY.md).

## Основные политики

### 1. Full Colloquium: отвечают все модели

В конфигурации `full_colloquium_large` на маршруте `trivial` отвечает один писатель. На маршрутах `simple` и `complex` все четыре модели панели отвечают параллельно. На `simple` они дают ответы в свободной форме, на `complex` — структурированные. Судья получает все четыре ответа, а писатель готовит итог по его разбору.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/anim_full_colloquium.gif">
  <img src="docs/assets/light/anim_full_colloquium.gif" alt="Full Colloquium: на маршруте trivial отвечает писатель. На simple и complex четыре модели панели отвечают параллельно, судья разбирает все четыре ответа, а писатель формирует итоговый." width="100%">
</picture>

На больших моделях Full Colloquium показал лучший средний результат на одношаговых бенчмарках. [Качество на бенчмарках](BENCHMARKS.md#full-colloquium).

**Когда использовать эту политику:** нужен максимум качества на одношаговых вопросах, коде, математике и инструкциях, а вычисления не главное.
Конфиги: `full_colloquium_large` (большие модели), `full_colloquium_small` (малые).

### 2. Structured: эксперты домена

Селектор экспертов определяет только **домен** запроса: наука, код, математика, знания на английском, знания на
русском, вызов функций, следование инструкциям, многоходовые диалоги. Для каждого домена нужно заранее задать
рейтинг моделей по их результатам на бенчмарке этого домена. В панель входят первые k моделей из рейтинга
выбранного домена. Остальные модели не вызываются.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/anim_structured.gif">
  <img src="docs/assets/light/anim_structured.gif" alt="Structured: селектор экспертов → домен → топ-k экспертов → судья → писатель" width="100%">
</picture>

На малых моделях панель из одного доменного эксперта приблизилась по среднему баллу к полному Colloquium. [Качество на бенчмарках](BENCHMARKS.md#structured).

**Когда использовать эту политику:** моделей в пуле много, звать все дорого, и вы знаете (или готовы измерить), какая модель
сильнее в каком домене. Рейтинг можно задать свой — см. [Свой рейтинг экспертов](#свой-рейтинг-экспертов).
Конфиги: `structured_small`, `structured_large`, `structured_custom` (шаблон под свои модели).

### 3. Verifiable: верифицируемое не переписываем

Селектор экспертов возвращает домен и флаг **верифицируемости**: можно ли верифицировать ответ (математика, код, вызов
функций) или это свободный текст.

**У верифицируемой задачи есть однозначный правильный ответ или способ проверить решение. Например, уравнение можно решить разными способами и проверить полученные корни подстановкой.**

* **Тривиальный запрос** — отвечает один эксперт домена.
* **Верифицируемая задача** — отвечает эксперт, и его ответ уходит пользователю как есть. На сложных задачах
  судья только ищет ошибки в ответе эксперта.
* **Неверифицируемая задача** — несколько экспертов, судья и писатель, как в structured.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/anim_verifiable.gif">
  <img src="docs/assets/light/anim_verifiable.gif" alt="Verifiable: три ветки — тривиальная, верифицируемая, неверифицируемая" width="100%">
</picture>

На малых моделях Verifiable показала лучший средний результат на одношаговых бенчмарках и потребовала меньше вычислений, чем базовый Colloquium. [Качество на бенчмарках](BENCHMARKS.md#verifiable).

**Когда использовать эту политику:** по умолчанию для чат-ассистента со смешанным потоком запросов. Лучший выбор, если бюджет
ограничен (например, только малые модели) или важно точное следование инструкциям и вызов функций.
Конфиги: `verifiable_small`, `verifiable_large`.

### 4. Hard: агентный Colloquium

Для агентов, которые работают с инструментами много шагов подряд. В панели все модели, рассуждения на максимуме.
На каждом шаге агента модели предлагают действие — ответ или вызов инструмента, — и судья выбирает, какое
действие выполнить. Если панель согласна или шаг не требует инструментов, судья не вызывается. Классификатора сложности,
селектора экспертов и писателя нет: ответ клиенту отдаёт судья.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/anim_hard_economy.gif">
  <img src="docs/assets/light/anim_hard_economy.gif" alt="Hard: панель предлагает действие, судья выбирает, среда выполняет" width="100%">
</picture>

На офисных агентных задачах CoworkBench политика Hard решила больше задач, чем каждая модель панели по отдельности. [Качество на бенчмарках](BENCHMARKS.md#hard).

**Когда использовать эту политику:** агент (кодинг, офисные задачи, работа с файлами), где ошибка одного шага стоит всей задачи.
Лучше всего в панель ставить не более 2–3 сильных моделей, которые ошибаются по-разному. Основной конфиг политики — `hard_economy_optimized`.

## Выбор политики и моделей

**Собирайте коллоквиум из моделей одного размерного класса: Large с Large, Small с Small.** В [MODELS.md модели сгруппированы по размерным классам и доменам задач](colloquium/policies/MODELS.md). Внутри своего класса подбирайте экспертов с разными сильными сторонами. Например, если в ваших задачах встречаются и код, и математика, возьмите модель, сильную в коде, и модель, сильную в математике. На отложенных задачах проверьте, решает ли одна модель примеры, на которых ошибается другая, и превосходит ли коллоквиум сильнейшего участника.

**Политика определяет, как комбинировать выбранные модели.** Она задаёт, какие эксперты отвечают, как судья оценивает их ответы и как формируется итоговый ответ. [Рецепты политик в POLICY.md](colloquium/policies/POLICY.md)

Для роутинга возьмите дешёвую модель из младшего класса и сильную из старшего. Подберите порог на отложенных запросах под нужное качество и стоимость.

На CoworkBench политика Hard Economy (`hard_economy_optimized`) объединила две модели класса Big, Qwen3.8-Flash-Next и DeepSeek-V4.1-Flash. Вместе они решили 79,2% задач, по отдельности — по 77,7%. На восьми бенчмарках LLMRouterBench роутер со стандартным порогом сохранил 92,7% среднего балла GPT-5 и снизил стоимость вызовов моделей на 58%. [Результаты бенчмарков](BENCHMARKS.md)

## Свой рейтинг экспертов

Политики structured и verifiable берут экспертов из рейтинга по доменам. Готовые рейтинги из наших замеров лежат
в [`prompts/full_colloquium/panel_selector/non_agentic/`](colloquium/prompts/full_colloquium/panel_selector/non_agentic/README.md).
Чтобы собрать панель из своих моделей, отредактируйте шаблон
[`domain_experts_custom.json`](colloquium/prompts/full_colloquium/panel_selector/non_agentic/domain_experts_custom.json):
для каждого домена перечислите модели **по убыванию качества**. Панель из k экспертов — первые k моделей списка.

```json
"rankings": {
  "math": ["moonshotai/kimi-k2.6", "qwen/qwen3.5-397b-a17b", "z-ai/glm-5.2"],
  "code": ["moonshotai/kimi-k2.6", {"model_key": "z-ai/glm-5.2", "cot": "off"}],
  ...
}
```

* Элемент списка — ключ модели из `servers` конфига (строкой, тогда рассуждения включены) или объект с полем
  `cot: "off"`, чтобы эксперт отвечал без рассуждений.
* В каждом домене должно быть не меньше `panel_selector.selected_count` моделей.
* `domains` — домены, между которыми выбирает селектор экспертов; `fallback_domain` — домен по умолчанию, если
  селектор экспертов не ответил; `verifiable_prior` — считать ли ответ домена верифицируемым по умолчанию (для verifiable).

Готовый конфиг под этот файл — [`configs/remote/structured_custom.yaml`](colloquium/configs/remote/structured_custom.yaml).
Свой файл можно положить куда угодно и указать путь в `panel_selector.domain_rankings_file`.

# CHORUS-Router

## Роутер lite / hard

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/anim_router.gif">
  <img src="docs/assets/light/anim_router.gif" alt="Выбор между двумя моделями по порогу" width="100%">
</picture>

[`router`](router/README.md) — отдельный пакет. По тексту задачи он предсказывает
вероятность того, что малая модель решит её с первой попытки, и отправляет задачу в малую модель (lite) или в
большую (hard). Модель — дообученная [clef-flash](https://huggingface.co/Cloudflare/clef-flash) (Qwen3.5-9B
с головой для решений).

На всех запросах восьми бенчмарков LLMRouterBench, кроме 1 056 совпавших с обучающей и валидационной выборкой роутера, CHORUS сохранил **92,7%** среднего балла GPT-5 при экономии **58%** стоимости вызовов. На тестовых 30% шести бенчмарков из статьи LLMRouterBench — **93,6%** при экономии **61,3%**. Наш роутер не обучался на запросах LLMRouterBench, а другие роутеры, кроме OpenRouter, обучены на 70% запросов тех же бенчмарков. [Качество на бенчмарках](BENCHMARKS.md#llmrouterbench) · [карточка модели на Hugging Face](https://huggingface.co/ai-forever/CHORUS-router) (полное описание, замеры и таблицы).

**Веса роутера в репозиторий не входят. Скачайте их с Hugging Face ([ai-forever/CHORUS-router](https://huggingface.co/ai-forever/CHORUS-router)) перед запуском:**

```bash
hf download ai-forever/CHORUS-router --local-dir checkpoints/chorus-router
```

Подробнее — в [README роутера](router/README.md).

Для параллельной обработки на GPU используйте [vLLM](router/vllm/README.md). API `/route` доступен через [Hugging Face Transformers](router/hf/README.md).

## Структура репозитория

```text
colloquium/     пакет оркестрации LLM
  policies/                политики: как собирается ответ
  stages/                  стадии: классификатор сложности, селектор экспертов, панель, судья, писатель
  configs/                 pydantic-схема конфига и готовые конфиги
    local/h100, local/h200 запуск моделей на своих GPU через vLLM
    remote/                запуск через внешний OpenAI-совместимый API
  prompts/                 промпты стадий и данные селектора экспертов (рейтинги, профили)
  utils/                   вызов моделей, запуск vLLM, трассировка, схемы ответов
  tests/                   тесты без GPU и сети
router/     роутер lite / hard
router/{hf,vllm}/           бэкенды сервинга роутера
experiments/                оценка на бенчмарках и обучение роутера
docs/assets/               анимации и графики для README
```

## Благодарности и лицензии

* Код репозитория распространяется под лицензией [Apache 2.0](LICENSE).
* Схема «панель → судья → писатель» вдохновлена [OpenRouter Fusion](https://openrouter.ai/fusion). Маршрутизация,
  политики и все замеры — наши.
* `router/clef.py` — код [Cloudflare/clef-flash](https://huggingface.co/Cloudflare/clef-flash)
  под лицензией Apache 2.0, см. [NOTICE](NOTICE).
