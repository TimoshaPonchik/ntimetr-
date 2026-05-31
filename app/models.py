"""SQLAlchemy-модели метаданных приложения.

В соответствии с разделом 2.1 отчёта SQLite используется только для
вспомогательной информации: список загруженных документов, сессии
тестирования, вопросы и ответы пользователя. Векторное хранилище
(ChromaDB) живёт отдельно.
"""
from __future__ import annotations

from datetime import datetime

from sqlalchemy import Boolean, Column, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import relationship

from .extensions import db


# ─── Категории сложности документов ─────────────────────────────────
DIFFICULTY_BEGINNER = "Beginner"
DIFFICULTY_INTERMEDIATE = "Intermediate"
DIFFICULTY_PROFESSIONAL = "Professional"
DIFFICULTY_NONE = ""

DIFFICULTY_CHOICES = (
    DIFFICULTY_BEGINNER,
    DIFFICULTY_INTERMEDIATE,
    DIFFICULTY_PROFESSIONAL,
)

DIFFICULTY_LABELS = {
    DIFFICULTY_BEGINNER: "Начальный",
    DIFFICULTY_INTERMEDIATE: "Средний",
    DIFFICULTY_PROFESSIONAL: "Профессиональный",
    DIFFICULTY_NONE: "Без уровня",
}


class Document(db.Model):
    """Метаданные о загруженном пользователем файле."""

    __tablename__ = "documents"

    id = Column(Integer, primary_key=True)
    filename = Column(String(255), nullable=False)
    stored_path = Column(String(512), nullable=False)
    extension = Column(String(16), nullable=False)
    size_bytes = Column(Integer, nullable=False, default=0)
    chunks_count = Column(Integer, nullable=False, default=0)
    tokens_estimate = Column(Integer, nullable=False, default=0)
    difficulty = Column(String(32), nullable=False, default=DIFFICULTY_NONE)
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "filename": self.filename,
            "extension": self.extension,
            "size_bytes": self.size_bytes,
            "chunks_count": self.chunks_count,
            "tokens_estimate": self.tokens_estimate,
            "difficulty": self.difficulty,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class TestSession(db.Model):
    """Сессия тестирования: одна генерация теста = одна сессия.

    Хранит тему, число запрошенных вопросов, метаинформацию о генерации
    (время, число попыток, число отклонённых вопросов) и состояние
    прохождения. С версии «два» дополнительно хранит выбранные
    пользователем настройки: лимит времени, число вариантов ответа,
    желаемый уровень сложности и связку с моделями LLM/эмбеддингов.
    """

    __tablename__ = "test_sessions"

    # Старое имя «generated» = свежесгенерированный тест без проверки.
    # Сейчас оно эквивалентно DRAFT — оставлено для обратной совместимости
    # с уже существующими записями в БД.
    STATUS_GENERATED = "generated"
    STATUS_DRAFT = "draft"  # сгенерирован, ждёт ревью методиста
    STATUS_APPROVED = "approved"  # утверждён, можно экспортировать
    STATUS_IN_PROGRESS = "in_progress"
    STATUS_COMPLETED = "completed"

    SOURCE_GENERATED = "generated"  # создан RAG-агентом
    SOURCE_IMPORTED = "imported"    # импортирован из Excel

    id = Column(Integer, primary_key=True)
    topic = Column(String(512), nullable=False, default="")
    requested_count = Column(Integer, nullable=False)
    options_per_question = Column(Integer, nullable=False, default=4)
    time_limit_seconds = Column(Integer, nullable=False, default=0)  # 0 = без лимита
    difficulty_filter = Column(String(32), nullable=False, default=DIFFICULTY_NONE)
    llm_model = Column(String(128), nullable=False, default="")
    embedding_model = Column(String(128), nullable=False, default="")
    status = Column(String(32), nullable=False, default=STATUS_DRAFT)
    source = Column(String(32), nullable=False, default=SOURCE_GENERATED)
    generation_seconds = Column(Float, nullable=False, default=0.0)
    retries_used = Column(Integer, nullable=False, default=0)
    rejected_count = Column(Integer, nullable=False, default=0)
    score_percent = Column(Float, nullable=True)
    approved_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)
    completed_at = Column(DateTime, nullable=True)

    # Копия в библиотеке экспорта (имя файла в TEST_LIBRARY_DIR) + снимок метаданных (JSON).
    export_library_filename = Column(String(512), nullable=True)
    export_meta_json = Column(Text, nullable=True)

    questions = relationship(
        "Question",
        backref="session",
        order_by="Question.position",
        cascade="all, delete-orphan",
    )

    @property
    def correct_count(self) -> int:
        return sum(1 for q in self.questions if q.is_answered_correctly)

    @property
    def answered_count(self) -> int:
        return sum(1 for q in self.questions if q.user_answer is not None)

    @property
    def flagged_count(self) -> int:
        return sum(1 for q in self.questions if q.flagged_inaccurate)

    @property
    def topic_display(self) -> str:
        return self.topic.strip() or "по всем материалам"

    @property
    def difficulty_label(self) -> str:
        return DIFFICULTY_LABELS.get(self.difficulty_filter or "", "Любая")

    @property
    def duration_seconds(self) -> float:
        if self.completed_at and self.created_at:
            return (self.completed_at - self.created_at).total_seconds()
        return 0.0

    @property
    def status_label(self) -> str:
        return {
            self.STATUS_DRAFT: "Черновик",
            self.STATUS_GENERATED: "Черновик",  # legacy alias
            self.STATUS_APPROVED: "Утверждён",
            self.STATUS_IN_PROGRESS: "Прохождение",
            self.STATUS_COMPLETED: "Завершён",
        }.get(self.status, self.status)

    @property
    def is_draft(self) -> bool:
        return self.status in (self.STATUS_DRAFT, self.STATUS_GENERATED)

    @property
    def is_approved(self) -> bool:
        return self.status in (
            self.STATUS_APPROVED, self.STATUS_IN_PROGRESS, self.STATUS_COMPLETED,
        )


class Question(db.Model):
    """Сгенерированный тестовый вопрос."""

    __tablename__ = "questions"

    id = Column(Integer, primary_key=True)
    session_id = Column(
        Integer,
        ForeignKey("test_sessions.id", ondelete="CASCADE"),
        nullable=False,
    )
    position = Column(Integer, nullable=False)
    question_text = Column(Text, nullable=False)
    options_json = Column(Text, nullable=False)  # JSON-массив строк
    correct_answer = Column(Text, nullable=False)
    source_file = Column(String(255), nullable=True)
    source_page = Column(Integer, nullable=True)
    source_quote = Column(Text, nullable=True)
    difficulty = Column(String(32), nullable=False, default=DIFFICULTY_NONE)

    user_answer = Column(Text, nullable=True)
    answered_at = Column(DateTime, nullable=True)
    flagged_inaccurate = Column(Boolean, nullable=False, default=False)
    # Заметка методиста при перегенерации (например, «укажи даты»).
    # Хранится последняя инструкция, по которой вопрос был переделан.
    review_note = Column(Text, nullable=True)
    regenerated_count = Column(Integer, nullable=False, default=0)

    @property
    def options(self) -> list[str]:
        import json

        try:
            return list(json.loads(self.options_json or "[]"))
        except json.JSONDecodeError:
            return []

    @options.setter
    def options(self, values: list[str]) -> None:
        import json

        self.options_json = json.dumps(list(values), ensure_ascii=False)

    @property
    def is_answered_correctly(self) -> bool:
        if self.user_answer is None:
            return False
        return self.user_answer.strip() == (self.correct_answer or "").strip()

    @property
    def difficulty_label(self) -> str:
        return DIFFICULTY_LABELS.get(self.difficulty or "", "Без уровня")
