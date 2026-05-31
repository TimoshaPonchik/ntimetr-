"""Маршруты Blueprint ``history``.

История тестов: список всех созданных сессий с базовой статистикой
(тема, дата, %, время, сложность, модель). Поддерживает удаление
конкретной сессии, чтобы пользователь мог чистить выборку.
"""
from __future__ import annotations

from flask import flash, redirect, render_template, url_for

from ...extensions import db
from ...models import DIFFICULTY_LABELS, TestSession
from ...exchange_library import delete_session_library_artifacts
from . import bp


@bp.get("/")
def index():
    sessions = (
        TestSession.query
        .order_by(TestSession.created_at.desc())
        .all()
    )

    aggregate: dict[str, int | float] = {
        "total": len(sessions),
        "completed": sum(1 for s in sessions if s.status == TestSession.STATUS_COMPLETED),
        "avg_score": 0.0,
        "flagged": 0,
        "questions_total": 0,
    }
    completed = [s for s in sessions if s.status == TestSession.STATUS_COMPLETED and s.score_percent is not None]
    if completed:
        aggregate["avg_score"] = round(
            sum(s.score_percent or 0 for s in completed) / len(completed), 1
        )
    aggregate["flagged"] = sum(s.flagged_count for s in sessions)
    aggregate["questions_total"] = sum(len(s.questions) for s in sessions)

    return render_template(
        "history.html",
        sessions=sessions,
        aggregate=aggregate,
        difficulty_labels=DIFFICULTY_LABELS,
    )


@bp.post("/<int:session_id>/delete")
def delete(session_id: int):
    session = db.session.get(TestSession, session_id)
    if session is None:
        flash("Сессия не найдена.", "error")
        return redirect(url_for("history.index"))
    delete_session_library_artifacts(session.id)
    db.session.delete(session)
    db.session.commit()
    flash("Сессия удалена.", "success")
    return redirect(url_for("history.index"))
