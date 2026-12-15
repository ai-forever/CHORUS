"""Схема конфига обучения: YAML -> dataclass через OmegaConf. Лишний или опечатанный ключ в YAML — ошибка.

Значения по умолчанию здесь; YAML в configs/ переопределяет нужные. Описание каждого поля — в комментарии рядом.
"""
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from omegaconf import OmegaConf


@dataclass
class ModelConfig:
    path: str = "model/clef-flash"   # каталог релиза (от корня проекта) или HF id (из HF_HOME, офлайн)
    # реализация внимания в 8 слоях полного внимания; 24 слоя линейного внимания всегда считают ядра fla
    attn_implementation: str = "flash_attention_3"
    # от forward каждого decoder layer хранится только его вход hidden_states [B, L, 4096] (он же выход предыдущего
    # слоя — один тензор); промежуточное внутри слоя (q/k/v, MLP [B, L, 12288], нормы) не хранится и в backward
    # пересчитывается повторным forward слоя. Память активаций падает в разы ценой ~30% вычислений
    gradient_checkpointing: bool = True
    # full — обучаем все decoder layers + финальную норму + голову; frozen — только голову (бейзлайн).
    # embed_tokens и lm_head заморожены всегда: LM-лосса нет. Строки lm_head голова берёт как направления «сказать
    # слова варианта» в пространстве выходов backbone — это её лексическая ветка (TRAINING.md, «Как голова
    # получает ответ»).
    backbone: str = "full"


@dataclass
class QuestionConfig:
    """Вопрос. Он часть входа модели, поэтому на обучении он ровно такой, каким его соберёт vLLM из запроса
    /v1/decisions (OpenAI Decisions API): type choice, choices [{value: true, ...}, {value: false, ...}].
    vLLM даёт вопросу id "0" (номер в запросе), варианты сортирует по имени -> ("false", "true");
    encode_record релиза для type choice делает то же (tests/test_cpu.py сверяет токены)."""
    instructions: str = "Will the small model solve this task correctly on its first attempt?"   # строка INSTRUCTION
    true: str = "Yes: the small model will solve this task."                          # описание варианта true
    false: str = "No: the small model will fail this task, a stronger model is needed."   # описание варианта false

    def as_schema(self) -> Dict[str, Any]:
        """Схема для encode_record релиза (HF): {id вопроса: {type, instructions, criteria: {вариант: описание}}}."""
        return {"0": {"type": "choice", "instructions": self.instructions,
                      "criteria": {"true": self.true, "false": self.false}}}

    def as_request_question(self) -> Dict[str, Any]:
        """Тот же вопрос в запросе vLLM /v1/decisions (поле questions[0]); пишется в best/decision_model.json."""
        return {"type": "choice", "instructions": self.instructions,
                "choices": [{"value": True, "description": self.true},
                            {"value": False, "description": self.false}]}


@dataclass
class DataConfig:
    # jsonl-файлы сплитов (glob от корня проекта); строка: bench, instance_id, instruction, label
    train: List[str] = field(default_factory=lambda: ["datasets/train/*.jsonl"])
    val: List[str] = field(default_factory=lambda: ["datasets/val/*.jsonl"])
    test: List[str] = field(default_factory=lambda: ["datasets/test/*.jsonl"])
    max_length: int = 16384       # потолок всего входа в токенах; = MAX_LENGTH Clef в vLLM
    max_state_tokens: int = 12288  # потолок текста задачи; длиннее — вырезаем середину (clip_state)
    num_train_samples: Optional[int] = None  # для отладки: взять ~N задач train, равномерно по файлам; None — все
    num_val_samples: Optional[int] = None    # то же для val и test
    # доля test, которая уходит в dev: по dev вместе с val выбирается best/ ("dev_<m>" в select_metric),
    # отчёт — по остальной части (серии test_report@*). 0 — test целиком только для отчёта, как раньше
    test_dev_frac: float = 0.0
    test_dev_seed: int = 0         # seed разбиения test -> dev / report (стратифицировано по бенчмарку и метке)


@dataclass
class TrainingConfig:
    backbone_lr: float = 1.0e-5    # пиковый LR слоёв backbone и финальной нормы
    head_lr: float = 1.0e-4        # пиковый LR головы
    weight_decay: float = 0.01     # только матрицы; нормы, смещения, скаляры головы, A_log/dt_bias — без decay
    betas: List[float] = field(default_factory=lambda: [0.9, 0.95])  # AdamW: сглаживание градиента и его квадрата
    warmup_ratio: float = 0.05     # доля шагов линейного разгона LR от ~0 до пика
    min_lr_ratio: float = 0.1      # после разгона — косинус от пика вниз до min_lr_ratio * пик на последнем шаге
    num_epochs: float = 3.0        # проходов по train (может быть дробным)
    max_steps: Optional[int] = None  # если задан — столько шагов вместо num_epochs (для отладки)
    global_batch_size: int = 32    # задач на шаг оптимизатора (по всем рангам)
    micro_batch_size: int = 4      # задач на ранг за один forward; GA = global / (micro * world)
    max_grad_norm: float = 1.0     # обрезка градиента по общей L2-норме; 0 — без обрезки
    seed: int = 42                 # перемешивание train по эпохам
    eval_steps: int = 50           # валидация каждые N шагов (+ на шаге 0 = zero-shot, + в конце)
    eval_micro_batch_size: int = 8  # задач на ранг за forward на валидации (без backward — можно больше)
    # по ней выбирается best/ (метрики val при пороге 0.5, см. metrics.py); "prod_<m>" — метрика среза prod_bench,
    # "dev_<m>" — метрика dev-части test (data.test_dev_frac), "test_<m>" — всего test, "report_<m>" — отчётной части;
    # "<m>@thr" — при пороге val вместо 0.5; "a+b" — среднее нескольких; "w*a" — вес в среднем:
    # "auc_macro_bench+prod_auc+2*dev_auc" = 0.25 a + 0.25 p + 0.5 d = (старая + dev) / 2
    select_metric: str = "auc_macro_bench"
    # дополнительно считать и логировать (eval_log.jsonl) — на выбор best/ не влияют
    track_metrics: List[str] = field(default_factory=list)
    # прод-корзина: бенчмарк, который в val считается ещё и отдельным срезом (серии val_prod, графики prod/*)
    prod_bench: Optional[str] = None
    # вес задачи в loss по бенчмарку (остальные 1); loss делится на средний вес train, масштаб шага не меняется
    bench_loss_weights: Dict[str, float] = field(default_factory=dict)
    save_steps: int = 100          # checkpoint-N для возобновления каждые N шагов (~85 ГБ); 0 — не писать
    save_total_limit: int = 1      # сколько последних checkpoint-N держать
    log_steps: int = 1             # строка в train_log.jsonl каждые N шагов


@dataclass
class OutputConfig:
    output_dir: Optional[str] = None   # null -> runs/<run_name>
    run_name: Optional[str] = None     # null -> имя YAML без расширения


@dataclass
class RunConfig:
    data: DataConfig
    model: ModelConfig = field(default_factory=ModelConfig)
    question: QuestionConfig = field(default_factory=QuestionConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def load_config(path: str) -> RunConfig:
    """Читает YAML. Ключ base: — путь к другому YAML (относительно текущего), значения текущего важнее; цепочка
    base может быть любой длины. Незаданные run_name / output_dir выводятся из имени файла."""
    from pathlib import Path

    schema = OmegaConf.structured(RunConfig)   # типы и значения по умолчанию из dataclass выше
    layers, cur = [], Path(path)
    while True:
        layer = OmegaConf.load(cur)
        layers.insert(0, layer)                # базовые — раньше, текущий — последним (перекрывает)
        if "base" not in layer:
            break
        cur = cur.parent / layer.pop("base")
    cfg = OmegaConf.merge(schema, *layers)     # проверка ключей и типов по схеме
    OmegaConf.resolve(cfg)                     # подстановки ${...}
    obj: RunConfig = OmegaConf.to_object(cfg)
    if obj.output.run_name is None:
        obj.output.run_name = Path(path).stem
    if obj.output.output_dir is None:
        obj.output.output_dir = f"runs/{obj.output.run_name}"
    if obj.model.backbone not in ("full", "frozen"):
        raise ValueError(f"model.backbone: {obj.model.backbone!r}; есть full | frozen")
    return obj
