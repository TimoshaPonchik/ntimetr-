"""Маршруты Blueprint ``results`` — экран результатов теста.

Четвёртый сценарий (раздел 2.2 отчёта): итоговый балл, статистика,
разбор каждого вопроса с цитатой из документа-источника. Дополнительно:
кнопка «фактологическая ошибка» помечает вопрос как недостоверный
(хранится флагом ``flagged_inaccurate`` в рамках сессии).
"""
from __future__ import annotations

from flask import abort, jsonify, render_template, request

from ...extensions import db
from ...models import Question, TestSession
from . import bp


@bp.get("/<int:session_id>")
def show(session_id: int):
    session = db.session.get(TestSession, session_id)
    if session is None:
        abort(404)

    total = len(session.questions)
    correct = sum(1 for q in session.questions if q.is_answered_correctly)
    answered = sum(1 for q in session.questions if q.user_answer is not None)
    incorrect = answered - correct
    skipped = total - answered

    return render_template(
        "results.html",
        session=session,
        total=total,
        correct=correct,
        incorrect=incorrect,
        skipped=skipped,
        score=session.score_percent or (round(100.0 * correct / max(1, total), 2)),
    )


@bp.post("/<int:session_id>/flag/<int:question_id>")
def flag_question(session_id: int, question_id: int):
    """Пометить вопрос как «недостоверный» (или снять отметку).

    Используется кнопкой «фактологическая ошибка» в разборе результатов.
    Вызов AJAX-ный, в ответ возвращается JSON со статусом.
    """
    question = db.session.get(Question, question_id)
    if question is None or question.session_id != session_id:
        return jsonify({"ok": False, "error": "Вопрос не найден."}), 404

    data = request.get_json(silent=True) or {}
    desired = bool(data.get("flagged", not question.flagged_inaccurate))

    question.flagged_inaccurate = desired
    db.session.commit()
    return jsonify({"ok": True, "flagged": question.flagged_inaccurate})
