"""Сборка Excel-теста для экспорта и сохранения в библиотеку на диске."""
from __future__ import annotations

import io
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Iterable

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from ..models import Question, TestSession


def library_basename_for_session(session_id: int) -> str:
    """Имя файла в папке библиотеки (стабильное, перезапись при повторном утверждении)."""
    return f"test_session_{int(session_id)}.xlsx"


_SESSION_ID_RE = re.compile(r"^test_session_(\d+)\.xlsx$", re.IGNORECASE)


def parse_session_id_from_library_basename(name: str) -> int | None:
    m = _SESSION_ID_RE.match((name or "").strip())
    if not m:
        return None
    return int(m.group(1))


def _max_options(questions: Iterable[Question]) -> int:
    return max((len(q.options) for q in questions), default=4)


def build_test_workbook(session: TestSession) -> Workbook:
    """Построить книгу в формате приложения (лист «Тест» + опционально __meta__)."""
    questions = sorted(session.questions, key=lambda x: x.position)
    max_opts = _max_options(questions)

    wb = Workbook()
    ws = wb.active
    ws.title = "Тест"

    headers = ["№", "Заголовок вопроса"]
    for i in range(1, max_opts + 1):
        headers.append(f"Вариант {i}")
    headers.extend(["Правильный ответ", "Пояснение (источник)", "Верный вариант"])
    ws.append(headers)

    head_font = Font(bold=True, color="FFFFFF")
    head_fill = PatternFill("solid", fgColor="4F46E5")
    head_align = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for col_idx, _ in enumerate(headers, start=1):
        cell = ws.cell(row=1, column=col_idx)
        cell.font = head_font
        cell.fill = head_fill
        cell.alignment = head_align

    body_align = Alignment(vertical="top", wrap_text=True)

    for q in questions:
        opts = list(q.options)
        try:
            correct_idx = opts.index(q.correct_answer) + 1
            verb = f"Вариант {correct_idx}"
        except ValueError:
            verb = "(не определён в списке)"

        source_parts: list[str] = []
        if q.source_file:
            source_parts.append(q.source_file)
        if q.source_page:
            source_parts.append(f"стр. {q.source_page}")
        explanation = " | ".join(source_parts)
        if q.source_quote:
            explanation += (": " if explanation else "") + f"«{q.source_quote}»"

        row = [q.position, q.question_text]
        for i in range(max_opts):
            row.append(opts[i] if i < len(opts) else "")
        row.extend([q.correct_answer, explanation, verb])
        ws.append(row)

        for col_idx in range(1, len(row) + 1):
            ws.cell(row=ws.max_row, column=col_idx).alignment = body_align

    ws.column_dimensions[get_column_letter(1)].width = 5
    ws.column_dimensions[get_column_letter(2)].width = 60
    for i in range(3, 3 + max_opts):
        ws.column_dimensions[get_column_letter(i)].width = 28
    ws.column_dimensions[get_column_letter(3 + max_opts)].width = 28
    ws.column_dimensions[get_column_letter(4 + max_opts)].width = 36
    ws.column_dimensions[get_column_letter(5 + max_opts)].width = 16

    meta_ws = wb.create_sheet("__meta__")
    meta_rows = [
        ("session_id", session.id),
        ("topic", session.topic or ""),
        ("options_per_question", session.options_per_question),
        ("time_limit_seconds", session.time_limit_seconds),
        ("difficulty_filter", session.difficulty_filter or ""),
        ("llm_model", session.llm_model or ""),
        ("embedding_model", session.embedding_model or ""),
        ("exported_at", datetime.utcnow().isoformat() + "Z"),
        ("schema_version", "1"),
    ]
    for key, value in meta_rows:
        meta_ws.append([key, str(value)])

    return wb


def workbook_to_bytes(wb: Workbook) -> bytes:
    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf.read()


def build_export_snapshot_meta(
    *,
    session: TestSession,
    library_filename: str,
) -> dict:
    """Снимок метаданных для поля БД ``export_meta_json``."""
    return {
        "session_id": session.id,
        "topic": session.topic or "",
        "question_count": len(session.questions),
        "options_per_question": session.options_per_question,
        "time_limit_seconds": session.time_limit_seconds,
        "difficulty_filter": session.difficulty_filter or "",
        "llm_model": session.llm_model or "",
        "embedding_model": session.embedding_model or "",
        "source": session.source,
        "status": session.status,
        "approved_at": session.approved_at.isoformat() + "Z" if session.approved_at else None,
        "library_filename": library_filename,
        "library_saved_at": datetime.utcnow().isoformat() + "Z",
    }


def write_session_to_library_dir(session: TestSession, library_root: Path) -> Path:
    """Сохранить xlsx в каталог библиотеки. Возвращает полный путь к файлу."""
    library_root.mkdir(parents=True, exist_ok=True)
    fname = library_basename_for_session(session.id)
    path = library_root / fname
    wb = build_test_workbook(session)
    wb.save(path)
    return path


def sidecar_meta_path(xlsx_path: Path) -> Path:
    return xlsx_path.with_suffix(".meta.json")


def write_sidecar_meta_file(session: TestSession, xlsx_path: Path) -> None:
    """Рядом с xlsx положить *.meta.json для просмотра вне БД."""
    meta = build_export_snapshot_meta(
        session=session,
        library_filename=xlsx_path.name,
    )
    sidecar_meta_path(xlsx_path).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
