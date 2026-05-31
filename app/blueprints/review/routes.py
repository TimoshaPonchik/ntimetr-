"""Маршруты Blueprint ``review`` — проверка теста методистом."""
from __future__ import annotations

import logging
from datetime import datetime

from flask import (
    abort,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    url_for,
)

from ...extensions import db
from ...models import Question, TestSession
from ...services import get_agent
from ...exchange_library import (
    delete_session_library_artifacts,
    sync_session_library_files,
)
from . import bp


logger = logging.getLogger(__name__)


def _wants_json_payload() -> bool:
    """True, когда клиент ожидает JSON (XHR с FormData — тело не JSON, но есть Accept)."""
    if request.headers.get("X-Requested-With") == "XMLHttpRequest":
        return True
    best = request.accept_mimetypes.best_match(
        ["application/json", "text/html", "*/*"], default=None
    )
    return best == "application/json"


def _get_session_or_404(session_id: int) -> TestSession:
    session = TestSession.query.get(session_id)
    if session is None:
        abort(404)
    return session


@bp.get("/<int:session_id>")
def show(session_id: int):
    """Страница «Проверка теста»."""
    session = _get_session_or_404(session_id)
    return render_template(
        "review.html",
        session=session,
        questions=session.questions,
    )


@bp.post("/<int:session_id>/regenerate/<int:question_id>")
def regenerate(session_id: int, question_id: int):
    """Перегенерировать один вопрос с учётом заметки методиста.

    Возвращает JSON с новой формулировкой/опциями (для AJAX), либо
    редирект, если запрос пришёл без ``Accept: application/json``.
    """
    session = _get_session_or_404(session_id)
    question = Question.query.get(question_id)
    if question is None or question.session_id != session.id:
        abort(404)
    if not session.is_draft:
        if _wants_json_payload():
            return jsonify({"error": "Тест уже утверждён, изменения запрещены."}), 400
        flash("Тест уже утверждён, изменения запрещены.", "error")
        return redirect(url_for("review.show", session_id=session.id))

    if request.is_json and request.json is not None:
        note = str(request.json.get("note") or "").strip()
    else:
        note = (request.form.get("note") or "").strip()

    agent = get_agent(llm_model=session.llm_model or None)
    new_q = agent.regenerate_one(
        question=question.question_text,
        options=question.options,
        answer=question.correct_answer,
        topic=session.topic or "",
        note=note,
        options_per_question=session.options_per_question,
        difficulty=session.difficulty_filter or None,
    )

    if new_q is None:
        msg = ("Не удалось получить новый вопрос от LLM. Попробуйте ещё раз "
               "или измените замечание.")
        if _wants_json_payload():
            return jsonify({"error": msg}), 502
        flash(msg, "error")
        return redirect(url_for("review.show", session_id=session.id))

    question.question_text = new_q.question
    question.options = new_q.options
    question.correct_answer = new_q.answer
    question.source_file = new_q.source_file or question.source_file
    question.source_page = new_q.source_page or question.source_page
    question.source_quote = new_q.source_quote or question.source_quote
    question.difficulty = new_q.difficulty or question.difficulty
    question.review_note = note or None
    question.regenerated_count = (question.regenerated_count or 0) + 1
    db.session.commit()

    payload = {
        "ok": True,
        "question": {
            "id": question.id,
            "question_text": question.question_text,
            "options": question.options,
            "correct_answer": question.correct_answer,
            "source_file": question.source_file,
            "source_page": question.source_page,
            "source_quote": question.source_quote,
            "difficulty": question.difficulty,
            "regenerated_count": question.regenerated_count,
            "review_note": question.review_note,
        },
    }
    if _wants_json_payload():
        return jsonify(payload)
    return redirect(url_for("review.show", session_id=session.id))


@bp.post("/<int:session_id>/delete-question/<int:question_id>")
def delete_question(session_id: int, question_id: int):
    """Удалить вопрос из черновика теста."""
    session = _get_session_or_404(session_id)
    if not session.is_draft:
        flash("Тест уже утверждён.", "error")
        return redirect(url_for("review.show", session_id=session.id))

    question = Question.query.get(question_id)
    if question is None or question.session_id != session.id:
        abort(404)

    db.session.delete(question)
    db.session.commit()

    # Сжимаем позиции, чтобы шли подряд 1..N
    for new_pos, q in enumerate(
        sorted(session.questions, key=lambda x: x.position), start=1
    ):
        q.position = new_pos
    db.session.commit()
    flash("Вопрос удалён.", "success")
    return redirect(url_for("review.show", session_id=session.id))


@bp.post("/<int:session_id>/approve")
def approve(session_id: int):
    """Утвердить тест: статус draft → approved."""
    session = _get_session_or_404(session_id)
    if not session.is_draft:
        flash("Тест уже утверждён ранее.", "info")
        return redirect(url_for("review.show", session_id=session.id))

    if not session.questions:
        flash("Нельзя утвердить пустой тест.", "error")
        return redirect(url_for("review.show", session_id=session.id))

    session.status = TestSession.STATUS_APPROVED
    session.approved_at = datetime.utcnow()
    db.session.commit()
    try:
        sync_session_library_files(session.id)
    except Exception as exc:  # noqa: BLE001
        logger.warning("test library export failed: %s", exc)
        flash(
            "Тест утверждён, но не удалось сохранить копию в библиотеку экспорта на сервере. "
            "Скачивание Excel всё равно доступно.",
            "warning",
        )
        return redirect(url_for("review.show", session_id=session.id))
    flash(
        "Тест утверждён. Его можно сразу начинать из истории, скачать Excel "
        "или поднять копию через «Импортировать тест» → вкладку «Из списка». "
        "На сервере в каталоге библиотеки сохранены .xlsx и файл метаданных.",
        "success",
    )
    return redirect(url_for("review.show", session_id=session.id))


@bp.post("/<int:session_id>/reopen")
def reopen(session_id: int):
    """Откатить утверждение, чтобы снова править вопросы."""
    session = _get_session_or_404(session_id)
    if session.status != TestSession.STATUS_APPROVED:
        flash("Открыть на доработку можно только утверждённый тест.", "error")
        return redirect(url_for("review.show", session_id=session.id))

    delete_session_library_artifacts(session.id)
    session.status = TestSession.STATUS_DRAFT
    session.approved_at = None
    session.export_library_filename = None
    session.export_meta_json = None
    db.session.commit()
    flash("Тест возвращён в черновик.", "info")
    return redirect(url_for("review.show", session_id=session.id))


@bp.post("/<int:session_id>/delete")
def delete_session(session_id: int):
    """Удалить весь тест (вместе с вопросами)."""
    session = _get_session_or_404(session_id)
    delete_session_library_artifacts(session.id)
    db.session.delete(session)
    db.session.commit()
    flash("Тест удалён.", "success")
    return redirect(url_for("history.index"))
