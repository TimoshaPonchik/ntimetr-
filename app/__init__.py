"""Flask app factory.

Отвечает за конструкцию приложения, инициализацию расширений и регистрацию
Blueprint-модулей (раздел 2.1 отчёта).
"""
from __future__ import annotations

import logging
import os
import threading
from pathlib import Path

from flask import Flask, jsonify, request
from werkzeug.exceptions import RequestEntityTooLarge

from .config import (
    CHROMA_DIR,
    Config,
    DATA_DIR,
    LLM_MODELS_DIR,
    MODELS_DIR,
    UPLOADS_DIR,
)
from .extensions import db


def _ensure_directories() -> None:
    for directory in (DATA_DIR, UPLOADS_DIR, CHROMA_DIR, MODELS_DIR, LLM_MODELS_DIR):
        Path(directory).mkdir(parents=True, exist_ok=True)


def _setup_logging() -> None:
    level = os.environ.get("LOG_LEVEL", "INFO").upper()
    logging.basicConfig(
        level=getattr(logging, level, logging.INFO),
        format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    # ChromaDB пытается слать телеметрию в сломанный клиент PostHog — каждый
    # запрос Query оставляет ERROR в журнале, хотя на работу RAG это не влияет.
    logging.getLogger("chromadb.telemetry").setLevel(logging.CRITICAL)


def _maybe_warmup_llm(app: Flask) -> None:
    """Прогрев LLM в фоновом потоке: грузим модель в RAM ещё до того,
    как пользователь нажмёт «Сгенерировать тест». Делается при старте
    основного процесса (не reloader-watcher), чтобы не делать прогрев
    дважды в debug-режиме."""
    if not app.config.get("OLLAMA_WARMUP_ON_START", True):
        return
    if os.environ.get("WERKZEUG_RUN_MAIN") != "true" and app.debug:
        # Это первый процесс reloader-а; прогревать будем во втором.
        return

    def _runner() -> None:
        try:
            from .services import get_llm_client

            with app.app_context():
                client = get_llm_client()
                if not client.is_available():
                    logging.getLogger(__name__).info(
                        "Warmup пропущен: Ollama недоступна или модель %s "
                        "не найдена. Запустите Ollama и проверьте `ollama list`.",
                        client.model,
                    )
                    return
                logging.getLogger(__name__).info(
                    "Прогреваем модель %s (Ollama загрузит веса в RAM)...",
                    client.model,
                )
                if client.warmup():
                    logging.getLogger(__name__).info("Модель %s прогрета.", client.model)
        except Exception as exc:  # noqa: BLE001
            logging.getLogger(__name__).warning("Warmup не удался: %s", exc)

    threading.Thread(target=_runner, name="llm-warmup", daemon=True).start()


def create_app(config_class: type[Config] = Config) -> Flask:
    """Фабрика приложения.

    Параметр ``config_class`` позволяет подменять конфигурацию в тестах.
    """
    _setup_logging()

    app = Flask(__name__)
    app.config.from_object(config_class)

    _ensure_directories()

    db.init_app(app)

    from . import models  # noqa: F401  — регистрация моделей

    with app.app_context():
        db.create_all()
        from .db_migrate import apply_migrations
        apply_migrations()

    from .blueprints.documents import bp as documents_bp
    from .blueprints.tests import bp as tests_bp
    from .blueprints.quiz import bp as quiz_bp
    from .blueprints.results import bp as results_bp
    from .blueprints.history import bp as history_bp
    from .blueprints.review import bp as review_bp
    from .blueprints.exchange import bp as exchange_bp
    from .blueprints.evaluation import bp as evaluation_bp

    app.register_blueprint(documents_bp)
    app.register_blueprint(tests_bp)
    app.register_blueprint(quiz_bp)
    app.register_blueprint(results_bp)
    app.register_blueprint(history_bp)
    app.register_blueprint(review_bp)
    app.register_blueprint(exchange_bp)
    app.register_blueprint(evaluation_bp)

    @app.template_filter("datetimeformat")
    def _datetimeformat(value, fmt: str = "%d.%m.%Y %H:%M"):
        """UNIX-timestamp → читаемая строка."""
        if value in (None, "", 0):
            return ""
        try:
            from datetime import datetime as _dt
            return _dt.fromtimestamp(float(value)).strftime(fmt)
        except (TypeError, ValueError):
            return str(value)

    @app.context_processor
    def _inject_globals():
        return {"app_name": "НТИметр"}

    @app.errorhandler(RequestEntityTooLarge)
    def _too_large(_exc):
        # Если фронт ждёт JSON (XHR-загрузка), отдаём JSON, а не HTML.
        accept_json = (
            request.path.startswith("/upload")
            or "application/json" in (request.headers.get("Accept") or "")
            or request.is_json
        )
        msg = (
            "Запрос превышает лимит сервера. Уменьшите размер пакета "
            "(см. MAX_FILES_PER_BATCH в upload.js) или поднимите "
            "MAX_CONTENT_LENGTH_MB в .env."
        )
        if accept_json:
            return jsonify({"error": msg}), 413
        return msg, 413

    _maybe_warmup_llm(app)

    return app
