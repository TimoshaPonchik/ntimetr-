"""Blueprint ``evaluation`` — UI и API для оценки качества RAG-системы.

Запуск идёт в фоновом потоке (как и для документов / LLM-задач),
прогресс публикуется в общий реестр и опрашивается фронтом.
"""
from __future__ import annotations

from flask import Blueprint

bp = Blueprint("evaluation", __name__, url_prefix="/evaluation")

from . import routes  # noqa: E402,F401
