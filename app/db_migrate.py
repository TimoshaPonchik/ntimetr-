"""Лёгкая миграция SQLite-схемы под новые поля.

В прототипе мы умышленно не используем Alembic: для одного-двух
пользователей и трёх таблиц проще добавить недостающие колонки
напрямую через ``ALTER TABLE``. Скрипт идемпотентен: пропускает
колонки, которые уже есть.

Запускается один раз при старте приложения после ``db.create_all()``.
"""
from __future__ import annotations

import logging
from typing import Iterable

from sqlalchemy import inspect, text

from .extensions import db


logger = logging.getLogger(__name__)


# (table, column, ddl_for_alter)
_NEW_COLUMNS: list[tuple[str, str, str]] = [
    ("documents", "difficulty",
     "ALTER TABLE documents ADD COLUMN difficulty VARCHAR(32) NOT NULL DEFAULT ''"),

    ("test_sessions", "options_per_question",
     "ALTER TABLE test_sessions ADD COLUMN options_per_question INTEGER NOT NULL DEFAULT 4"),
    ("test_sessions", "time_limit_seconds",
     "ALTER TABLE test_sessions ADD COLUMN time_limit_seconds INTEGER NOT NULL DEFAULT 0"),
    ("test_sessions", "difficulty_filter",
     "ALTER TABLE test_sessions ADD COLUMN difficulty_filter VARCHAR(32) NOT NULL DEFAULT ''"),
    ("test_sessions", "llm_model",
     "ALTER TABLE test_sessions ADD COLUMN llm_model VARCHAR(128) NOT NULL DEFAULT ''"),
    ("test_sessions", "embedding_model",
     "ALTER TABLE test_sessions ADD COLUMN embedding_model VARCHAR(128) NOT NULL DEFAULT ''"),

    ("questions", "difficulty",
     "ALTER TABLE questions ADD COLUMN difficulty VARCHAR(32) NOT NULL DEFAULT ''"),
    ("questions", "flagged_inaccurate",
     "ALTER TABLE questions ADD COLUMN flagged_inaccurate BOOLEAN NOT NULL DEFAULT 0"),

    # Пайплайн методиста: статус, источник, заметка по перегенерации.
    ("test_sessions", "source",
     "ALTER TABLE test_sessions ADD COLUMN source VARCHAR(32) NOT NULL DEFAULT 'generated'"),
    ("test_sessions", "approved_at",
     "ALTER TABLE test_sessions ADD COLUMN approved_at DATETIME NULL"),
    ("questions", "review_note",
     "ALTER TABLE questions ADD COLUMN review_note TEXT NULL"),
    ("questions", "regenerated_count",
     "ALTER TABLE questions ADD COLUMN regenerated_count INTEGER NOT NULL DEFAULT 0"),

    ("test_sessions", "export_library_filename",
     "ALTER TABLE test_sessions ADD COLUMN export_library_filename VARCHAR(512) NULL"),
    ("test_sessions", "export_meta_json",
     "ALTER TABLE test_sessions ADD COLUMN export_meta_json TEXT NULL"),
]


# Точечные DML-миграции: применяются после ALTER-ов.
_DATA_MIGRATIONS: list[tuple[str, str]] = [
    # Старые записи могли быть в статусе «generated» (значил «только что
    # сгенерирован, не пройден»). По новой логике это эквивалент «draft».
    ("rename_generated_to_draft",
     "UPDATE test_sessions SET status='draft' WHERE status='generated'"),
]


def apply_migrations() -> None:
    """Добавить недостающие колонки в существующие таблицы."""
    inspector = inspect(db.engine)
    existing_tables = set(inspector.get_table_names())

    applied = 0
    skipped = 0

    for table, column, ddl in _NEW_COLUMNS:
        if table not in existing_tables:
            # Таблицы ещё нет — её создаст db.create_all() с нужной колонкой.
            continue
        cols = {c["name"] for c in inspector.get_columns(table)}
        if column in cols:
            skipped += 1
            continue
        with db.engine.begin() as conn:
            conn.execute(text(ddl))
        logger.info("DB migration: добавлена колонка %s.%s", table, column)
        applied += 1

    if applied:
        logger.info("DB migration: применено %d ALTER TABLE (пропущено %d).",
                    applied, skipped)

    # DML-миграции: безопасно прогоняем все, эффект только для подходящих строк.
    for name, sql in _DATA_MIGRATIONS:
        try:
            with db.engine.begin() as conn:
                result = conn.execute(text(sql))
            affected = getattr(result, "rowcount", -1)
            if affected and affected > 0:
                logger.info("DB migration %s: затронуто строк: %d", name, affected)
        except Exception as exc:  # noqa: BLE001
            logger.warning("DB migration %s failed: %s", name, exc)
