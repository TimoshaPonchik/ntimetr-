"""Маршруты Blueprint ``tests`` — настройка и генерация теста."""
from __future__ import annotations

import logging

from flask import (
    abort,
    current_app,
    flash,
    redirect,
    render_template,
    request,
    url_for,
)

from ...core.rag_agent import GenerationResult
from ...extensions import db
from ...models import (
    DIFFICULTY_CHOICES,
    DIFFICULTY_LABELS,
    DIFFICULTY_NONE,
    Document,
    Question,
    TestSession,
)
from ...services import (
    get_agent,
    is_embedding_model_available,
    is_llm_available,
    list_embedding_profiles,
    list_ollama_models,
)
from . import bp


logger = logging.getLogger(__name__)


_OPTIONS_MIN = 2
_OPTIONS_MAX = 6
_OPTIONS_DEFAULT = 4

_TIME_LIMITS = (
    (0, "Без ограничения"),
    (5 * 60, "5 минут"),
    (10 * 60, "10 минут"),
    (15 * 60, "15 минут"),
    (20 * 60, "20 минут"),
    (30 * 60, "30 минут"),
    (45 * 60, "45 минут"),
    (60 * 60, "1 час"),
)


@bp.get("/configure")
def configure():
    documents_count = Document.query.count()
    ollama_models = list_ollama_models()
    default_model = current_app.config.get("OLLAMA_MODEL", "saiga:latest")
    if default_model and default_model not in ollama_models:
        ollama_models = [default_model] + ollama_models  # покажем хотя бы дефолт

    return render_template(
        "configure.html",
        documents_count=documents_count,
        llm_ready=is_llm_available(),
        embedding_ready=is_embedding_model_available(),
        ollama_host=current_app.config["OLLAMA_HOST"],
        ollama_default_model=default_model,
        ollama_models=ollama_models,
        embedding_profiles=list_embedding_profiles(),
        active_embedding=current_app.config.get("EMBEDDING_PROFILE", "multilingual"),
        difficulty_choices=DIFFICULTY_CHOICES,
        difficulty_labels=DIFFICULTY_LABELS,
        time_limits=_TIME_LIMITS,
        options_min=_OPTIONS_MIN,
        options_max=_OPTIONS_MAX,
        options_default=_OPTIONS_DEFAULT,
        q_min=current_app.config["QUESTIONS_MIN"],
        q_max=current_app.config["QUESTIONS_MAX"],
    )


def _coerce_int(raw, default: int, lo: int, hi: int) -> int:
    try:
        v = int(raw)
    except (TypeError, ValueError):
        v = default
    return max(lo, min(hi, v))


@bp.post("/generate")
def generate():
    topic = (request.form.get("topic") or "").strip()
    count = _coerce_int(
        request.form.get("count"),
        default=10,
        lo=current_app.config["QUESTIONS_MIN"],
        hi=current_app.config["QUESTIONS_MAX"],
    )
    options_per_question = _coerce_int(
        request.form.get("options_per_question"),
        default=_OPTIONS_DEFAULT,
        lo=_OPTIONS_MIN,
        hi=_OPTIONS_MAX,
    )
    time_limit_seconds = _coerce_int(
        request.form.get("time_limit_seconds"),
        default=0,
        lo=0,
        hi=24 * 60 * 60,
    )
    difficulty_filter = (request.form.get("difficulty_filter") or "").strip()
    if difficulty_filter and difficulty_filter not in DIFFICULTY_CHOICES:
        difficulty_filter = DIFFICULTY_NONE

    llm_model = (request.form.get("llm_model") or "").strip() or current_app.config.get("OLLAMA_MODEL")

    if Document.query.count() == 0:
        flash("Сначала загрузите хотя бы один документ.", "error")
        return redirect(url_for("documents.index"))

    if not is_embedding_model_available():
        flash(
            f"Не найдена модель эмбеддингов в папке "
            f"{current_app.config['EMBEDDING_MODEL_PATH']!r}. "
            "Положите ONNX-файлы и tokenizer.json в эту директорию.",
            "error",
        )
        return redirect(url_for("tests.configure"))

    if not is_llm_available():
        flash(
            f"Сервер Ollama по адресу {current_app.config['OLLAMA_HOST']} недоступен "
            f"или модель {current_app.config['OLLAMA_MODEL']!r} не загружена. "
            "Запустите Ollama и проверьте `ollama list`.",
            "error",
        )
        return redirect(url_for("tests.configure"))

    agent = get_agent(llm_model=llm_model)
    result: GenerationResult = agent.generate(
        topic=topic,
        n=count,
        options_per_question=options_per_question,
        difficulty=difficulty_filter or None,
    )

    if not result.questions:
        flash(
            f"Не удалось сгенерировать тест: {result.error or 'модель вернула пустой результат'}.",
            "error",
        )
        return redirect(url_for("tests.configure"))

    actual = len(result.questions)
    if actual < count:
        flash(
            f"Запрошено {count} вопросов, модель вернула {actual}. "
            "Возможные причины: переполнение контекста (увеличьте OLLAMA_NUM_CTX), "
            "лимит ответа (OLLAMA_NUM_PREDICT) или часть вопросов отклонена валидатором.",
            "warning",
        )

    # Профиль эмбеддингов берём из активного, а не из захардкоженного
    # в конфиге — иначе при переключении в UI поле не отразит правду.
    from ...services import get_active_profile
    try:
        active_embedding = get_active_profile().key
    except Exception:  # noqa: BLE001
        active_embedding = current_app.config.get("EMBEDDING_PROFILE", "")

    session = TestSession(
        topic=topic,
        requested_count=count,
        options_per_question=options_per_question,
        time_limit_seconds=time_limit_seconds,
        difficulty_filter=difficulty_filter,
        llm_model=llm_model or "",
        embedding_model=active_embedding,
        # По выбранному заказчиком пайплайну тест после генерации идёт
        # на проверку методистом, а не сразу на прохождение.
        status=TestSession.STATUS_DRAFT,
        source=TestSession.SOURCE_GENERATED,
        generation_seconds=result.duration_seconds,
        retries_used=result.retries_used,
        rejected_count=result.rejected_count,
    )
    db.session.add(session)
    db.session.flush()

    for idx, q in enumerate(result.questions, start=1):
        question = Question(
            session_id=session.id,
            position=idx,
            question_text=q.question,
            correct_answer=q.answer,
            source_file=q.source_file,
            source_page=q.source_page,
            source_quote=q.source_quote,
            difficulty=(q.difficulty or difficulty_filter or ""),
        )
        question.options = q.options
        db.session.add(question)

    db.session.commit()

    flash(
        "Тест сгенерирован и отправлен на проверку методистом. "
        "Проверьте каждый вопрос и при необходимости перегенерируйте.",
        "info",
    )
    return redirect(url_for("review.show", session_id=session.id))
