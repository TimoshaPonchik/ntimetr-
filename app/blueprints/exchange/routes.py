"""Маршруты Blueprint ``exchange`` — экспорт/импорт тестов в Excel."""
from __future__ import annotations

import io
import logging
from datetime import datetime

from flask import (
    abort,
    current_app,
    flash,
    redirect,
    render_template,
    request,
    send_file,
    url_for,
)
from openpyxl import load_workbook

from ...core.test_excel_packaging import build_test_workbook, workbook_to_bytes
from ...extensions import db
from ...models import Question, TestSession
from ...exchange_library import (
    iter_library_catalog,
    safe_library_xlsx,
)
from . import bp


logger = logging.getLogger(__name__)

def _parse_import_workbook(wb) -> tuple[list[dict], dict[str, str], list[str]]:
    """Разобрать книгу как при загрузке. Возвращает (вопросы, meta_sheet, ошибки построчно)."""
    if not wb.worksheets:
        return [], {}, ["В файле нет ни одного листа."]

    ws = wb.worksheets[0]
    rows = list(ws.iter_rows(values_only=True))
    if len(rows) < 2:
        return [], {}, ["Нужно ≥2 строк: шапка и хотя бы один вопрос."]

    headers = [str(h or "").strip() for h in rows[0]]
    try:
        col_q = headers.index("Заголовок вопроса")
    except ValueError:
        return [], {}, ["Не найден столбец «Заголовок вопроса»."]

    variant_cols: list[int] = []
    for idx, h in enumerate(headers):
        if h.startswith("Вариант "):
            try:
                int(h.split(" ", 1)[1])
                variant_cols.append(idx)
            except (ValueError, IndexError):
                continue
    if not variant_cols:
        return [], {}, ["Не найден ни один столбец «Вариант N»."]

    try:
        col_correct = headers.index("Правильный ответ")
    except ValueError:
        col_correct = -1

    col_explain = headers.index("Пояснение (источник)") if "Пояснение (источник)" in headers else -1
    col_verb = headers.index("Верный вариант") if "Верный вариант" in headers else -1

    meta: dict[str, str] = {}
    if "__meta__" in wb.sheetnames:
        for row in wb["__meta__"].iter_rows(values_only=True):
            if not row or row[0] is None:
                continue
            key = str(row[0]).strip()
            value = "" if len(row) < 2 or row[1] is None else str(row[1]).strip()
            meta[key] = value

    questions_payload: list[dict] = []
    errors: list[str] = []
    for ridx, raw_row in enumerate(rows[1:], start=2):
        row = list(raw_row) + [None] * (len(headers) - len(raw_row))
        q_text = str(row[col_q] or "").strip()
        if not q_text:
            continue
        options = []
        for vc in variant_cols:
            v = row[vc]
            if v is None:
                continue
            text = str(v).strip()
            if text:
                options.append(text)
        if len(options) < 2:
            errors.append(f"Строка {ridx}: нужно минимум 2 варианта (найдено {len(options)}).")
            continue

        correct_text = ""
        if col_correct >= 0 and row[col_correct] is not None:
            correct_text = str(row[col_correct]).strip()
        if not correct_text and col_verb >= 0 and row[col_verb] is not None:
            v_label = str(row[col_verb]).strip()
            if v_label.startswith("Вариант "):
                try:
                    idx = int(v_label.split(" ", 1)[1]) - 1
                    if 0 <= idx < len(options):
                        correct_text = options[idx]
                except (ValueError, IndexError):
                    pass
        if not correct_text:
            errors.append(f"Строка {ridx}: не определён правильный ответ.")
            continue
        if correct_text not in options:
            errors.append(
                f"Строка {ridx}: «Правильный ответ» ({correct_text!r}) не совпадает с вариантами."
            )
            continue

        explanation = ""
        if col_explain >= 0 and row[col_explain] is not None:
            explanation = str(row[col_explain]).strip()

        questions_payload.append({
            "question_text": q_text,
            "options": options,
            "correct_answer": correct_text,
            "explanation": explanation,
        })

    return questions_payload, meta, errors


def _commit_import_session(questions_payload: list[dict], meta: dict[str, str]):
    """Создать утверждённую импортированную сессию."""
    try:
        opts_per_q = int(meta.get("options_per_question") or 0)
    except (TypeError, ValueError):
        opts_per_q = 0
    if not opts_per_q:
        opts_per_q = max(len(q["options"]) for q in questions_payload)

    try:
        time_limit = int(meta.get("time_limit_seconds") or 0)
    except (TypeError, ValueError):
        time_limit = 0

    session = TestSession(
        topic=meta.get("topic") or "",
        requested_count=len(questions_payload),
        options_per_question=opts_per_q,
        time_limit_seconds=time_limit,
        difficulty_filter=meta.get("difficulty_filter") or "",
        llm_model=meta.get("llm_model") or "",
        embedding_model=meta.get("embedding_model") or "",
        status=TestSession.STATUS_APPROVED,
        source=TestSession.SOURCE_IMPORTED,
        approved_at=datetime.utcnow(),
    )
    db.session.add(session)
    db.session.flush()

    for pos, payload in enumerate(questions_payload, start=1):
        q = Question(
            session_id=session.id,
            position=pos,
            question_text=payload["question_text"],
            correct_answer=payload["correct_answer"],
            source_quote=payload["explanation"] or None,
        )
        q.options = payload["options"]
        db.session.add(q)
    db.session.commit()
    return session


# ─── Экспорт ─────────────────────────────────────────────────────


@bp.get("/export/<int:session_id>.xlsx")
def export_xlsx(session_id: int):
    """Сформировать xlsx-файл с тестом и отдать пользователю."""
    session = TestSession.query.get(session_id)
    if session is None:
        abort(404)
    if not session.questions:
        flash("В тесте нет вопросов — нечего экспортировать.", "error")
        return redirect(url_for("review.show", session_id=session.id))

    wb = build_test_workbook(session)
    buffer = io.BytesIO(workbook_to_bytes(wb))
    buffer.seek(0)

    fname = f"test-{session.id}-{datetime.utcnow():%Y%m%d-%H%M}.xlsx"
    return send_file(
        buffer,
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        as_attachment=True,
        download_name=fname,
    )


# ─── Импорт ──────────────────────────────────────────────────────


@bp.get("/import")
def import_form():
    """Страница «Импортировать тест из Excel»."""
    try:
        entries = iter_library_catalog()
    except Exception as exc:  # noqa: BLE001
        logger.warning("library catalog: %s", exc)
        entries = []
    lib_path = current_app.config.get("TEST_LIBRARY_DIR", "")
    return render_template(
        "exchange_import.html",
        library_entries=entries,
        library_path_display=lib_path,
    )


@bp.post("/import")
def import_xlsx():
    """Принять xlsx-файл, разобрать его и создать новую сессию (approved)."""
    file = request.files.get("xlsx")
    if not file or not file.filename:
        flash("Не выбран Excel-файл.", "error")
        return redirect(url_for("exchange.import_form"))
    if not file.filename.lower().endswith(".xlsx"):
        flash("Поддерживается только .xlsx.", "error")
        return redirect(url_for("exchange.import_form"))

    try:
        wb = load_workbook(file, data_only=True)
    except Exception as exc:  # noqa: BLE001
        flash(f"Не удалось открыть файл как Excel: {exc}", "error")
        return redirect(url_for("exchange.import_form"))

    questions_payload, meta, errors = _parse_import_workbook(wb)
    if not questions_payload:
        flash(
            "Не удалось прочитать ни одного валидного вопроса. "
            + ("Причины: " + "; ".join(errors[:5]) if errors else ""),
            "error",
        )
        return redirect(url_for("exchange.import_form"))

    session = _commit_import_session(questions_payload, meta)

    if errors:
        flash(
            f"Импортировано {len(questions_payload)} вопросов; "
            f"пропущено {len(errors)} строк с ошибками: "
            + "; ".join(errors[:5]) + ("…" if len(errors) > 5 else ""),
            "warning",
        )
    else:
        flash(
            f"Импортировано {len(questions_payload)} вопросов. "
            "Можно начинать прохождение.",
            "success",
        )
    return redirect(url_for("quiz.start", session_id=session.id))


@bp.post("/import/library")
def import_from_library():
    """Импортировать готовый xlsx из каталога библиотеки на сервере."""
    filename = (request.form.get("filename") or "").strip()
    path = safe_library_xlsx(filename)
    if path is None:
        flash("Файл не найден или недоступен.", "error")
        return redirect(url_for("exchange.import_form"))

    try:
        wb = load_workbook(path, data_only=True)
    except Exception as exc:  # noqa: BLE001
        flash(f"Не удалось открыть файл: {exc}", "error")
        return redirect(url_for("exchange.import_form"))

    questions_payload, meta, errors = _parse_import_workbook(wb)
    if not questions_payload:
        flash(
            "Не удалось прочитать ни одного валидного вопроса. "
            + ("Причины: " + "; ".join(errors[:5]) if errors else ""),
            "error",
        )
        return redirect(url_for("exchange.import_form"))

    session = _commit_import_session(questions_payload, meta)
    if errors:
        flash(
            f"Импорт из «{path.name}»: добавлено {len(questions_payload)} вопросов; есть предупреждения.",
            "warning",
        )
    else:
        flash(f"Тест загружен из библиотеки («{path.name}»). Можно начинать прохождение.", "success")
    return redirect(url_for("quiz.start", session_id=session.id))
