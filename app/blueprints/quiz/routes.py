"""Маршруты Blueprint ``quiz`` — постраничное прохождение теста.

Третий пользовательский сценарий из раздела 2.2 отчёта: вопросы
показываются по одному, выбор фиксируется, по последнему вопросу
происходит редирект на экран результатов. Если у сессии задан лимит
времени (``time_limit_seconds``) — фронтенд показывает обратный отсчёт
и при истечении автоматически вызывает /finish.
"""
from __future__ import annotations

from datetime import datetime, timedelta

from flask import abort, flash, redirect, render_template, request, url_for

from ...extensions import db
from ...models import Question, TestSession
from . import bp


def _get_session(session_id: int) -> TestSession:
    session = db.session.get(TestSession, session_id)
    if session is None:
        abort(404)
    return session


def _is_expired(session: TestSession) -> bool:
    if not session.time_limit_seconds or session.time_limit_seconds <= 0:
        return False
    if session.created_at is None:
        return False
    deadline = session.created_at + timedelta(seconds=session.time_limit_seconds)
    return datetime.utcnow() >= deadline


def _finalize(session: TestSession) -> None:
    if session.status != TestSession.STATUS_COMPLETED:
        session.status = TestSession.STATUS_COMPLETED
        session.completed_at = datetime.utcnow()
        total = max(1, len(session.questions))
        correct = sum(1 for q in session.questions if q.is_answered_correctly)
        session.score_percent = round(100.0 * correct / total, 2)
        db.session.commit()


def _ensure_runnable(session: TestSession):
    """Проверить, что сессию можно проходить.

    Черновик сгенерированного теста недоступен — нужно утверждение.
    После утверждения ту же сессию можно проходить без загрузки Excel
    (копии всё равно сохраняются в библиотеку на сервере для офлайна).
    Импортированные сессии уже приходят с ``approved``.
    """
    if session.source == TestSession.SOURCE_GENERATED and session.is_draft:
        flash(
            "Этот тест ещё не утверждён методистом. Сначала проверьте его и утвердите.",
            "info",
        )
        return redirect(url_for("review.show", session_id=session.id))
    return None


@bp.get("/<int:session_id>")
def start(session_id: int):
    session = _get_session(session_id)
    blocked = _ensure_runnable(session)
    if blocked is not None:
        return blocked
    if session.status == TestSession.STATUS_APPROVED:
        session.status = TestSession.STATUS_IN_PROGRESS
        db.session.commit()
    return redirect(url_for("quiz.show", session_id=session_id, position=1))


@bp.get("/<int:session_id>/q/<int:position>")
def show(session_id: int, position: int):
    session = _get_session(session_id)
    blocked = _ensure_runnable(session)
    if blocked is not None:
        return blocked

    total = len(session.questions)
    if total == 0:
        abort(404)

    # Если время истекло — финализируем и редиректим на результаты.
    if _is_expired(session):
        _finalize(session)
        return redirect(url_for("results.show", session_id=session_id))

    if session.status == TestSession.STATUS_COMPLETED:
        return redirect(url_for("results.show", session_id=session_id))

    if session.status == TestSession.STATUS_APPROVED:
        session.status = TestSession.STATUS_IN_PROGRESS
        db.session.commit()

    if position < 1 or position > total:
        return redirect(url_for("results.show", session_id=session_id))

    current_q = next((q for q in session.questions if q.position == position), None)
    if current_q is None:
        abort(404)

    return render_template(
        "quiz.html",
        session=session,
        question=current_q,
        position=position,
        total=total,
    )


@bp.post("/<int:session_id>/q/<int:position>")
def answer(session_id: int, position: int):
    session = _get_session(session_id)
    total = len(session.questions)
    current_q = next((q for q in session.questions if q.position == position), None)
    if current_q is None:
        abort(404)

    # Если время истекло — игнорируем ответ и финализируем.
    if _is_expired(session):
        _finalize(session)
        return redirect(url_for("results.show", session_id=session_id))

    selected = request.form.get("answer")
    if selected is not None:
        if selected in current_q.options:
            current_q.user_answer = selected
            current_q.answered_at = datetime.utcnow()
            db.session.commit()

    next_pos = position + 1
    if next_pos > total:
        _finalize(session)
        return redirect(url_for("results.show", session_id=session_id))

    return redirect(url_for("quiz.show", session_id=session_id, position=next_pos))


@bp.post("/<int:session_id>/finish")
def finish(session_id: int):
    """Принудительное завершение сессии (например, при истечении времени)."""
    session = _get_session(session_id)
    _finalize(session)
    return redirect(url_for("results.show", session_id=session_id))
