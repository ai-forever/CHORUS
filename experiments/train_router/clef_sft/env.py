"""Пути проекта и .env. Личных путей в коде нет: всё из окружения или experiments/train_router/.env."""
import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent  # experiments/train_router/


def load_dotenv(path=None) -> None:
    """KEY=VALUE из path (по умолчанию ROUTER_SFT_ENV_FILE или experiments/train_router/.env); уже заданная
    переменная важнее файла."""
    path = Path(path or os.environ.get("ROUTER_SFT_ENV_FILE", PROJECT_DIR / ".env"))
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip().removeprefix("export ").strip(), value.strip().strip("'\"")
        if key:
            os.environ.setdefault(key, value)   # setdefault: переменная из окружения важнее файла


def project_path(path: str) -> Path:
    """Относительный путь — от каталога проекта (datasets/, model/, runs/), абсолютный — как есть."""
    p = Path(os.path.expandvars(path))
    return p if p.is_absolute() else PROJECT_DIR / p
