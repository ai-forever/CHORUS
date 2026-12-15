"""Код релиза Clef (joint_schema_model.py из каталога модели): кодирование записи, коллатор, голова.

Берём ровно файл релиза, а не копию: encode_record токенизирует вход по кускам (префикс, state, поля схемы,
суффикс) и считает по ним спаны вопроса и вариантов — любое расхождение с инференсом (HF-код релиза, vLLM
ClefFlashForJointSchema, SGLang) молча меняет то, на что смотрит голова.
"""
import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType

_CACHE = {}


def model_dir(path: str) -> Path:
    """Локальный каталог модели: путь как есть или снапшот HF из кэша (на нодах HF_HUB_OFFLINE=1)."""
    from .env import project_path

    p = project_path(path)
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(path, local_files_only=os.environ.get("HF_HUB_OFFLINE") == "1"))


def load_module(path: str) -> ModuleType:
    """joint_schema_model.py из каталога модели как модуль (один раз на каталог): encode_record, collate_records,
    JointSchemaHead, ClefModel, load_release_model."""
    d = model_dir(path)
    if d not in _CACHE:
        spec = importlib.util.spec_from_file_location("clef_joint_schema_model", d / "joint_schema_model.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod  # dataclasses в модуле ищут себя в sys.modules
        spec.loader.exec_module(mod)
        _CACHE[d] = mod
    return _CACHE[d]
