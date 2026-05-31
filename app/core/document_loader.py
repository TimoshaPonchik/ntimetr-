"""Загрузка и извлечение текста из пользовательских документов.

Поддерживаемые форматы (раздел 3.2 отчёта): PDF (с текстовым слоем
**и/или** распознаваемый OCR-fallback'ом), DOCX, TXT в кодировках
UTF-8 и Windows-1251. Возвращает список объектов ``Page``, что
позволяет сохранить связь чанков с конкретной страницей — эта
метаинформация затем выводится пользователю в виде цитаты-источника
на экране результатов.

OCR подключается опционально через ``app.core.ocr``: если он включён
и доступен (стоят `pytesseract`+`pdf2image`+бинарники), пустые
страницы PDF (без текстового слоя) перепрогоняются через Tesseract.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List


logger = logging.getLogger(__name__)


@dataclass
class Page:
    """Одна логическая страница документа.

    Для DOCX/TXT, у которых нет понятия страницы, используется одно
    значение ``page_number=1``: важно лишь сохранить ссылку на источник.
    """

    file_name: str
    page_number: int
    text: str


SUPPORTED_EXTENSIONS = {"pdf", "docx", "txt"}


def detect_extension(filename: str) -> str:
    return Path(filename).suffix.lower().lstrip(".")


def is_supported(filename: str) -> bool:
    return detect_extension(filename) in SUPPORTED_EXTENSIONS


def load_pages(path: str | Path, *, original_name: str | None = None) -> List[Page]:
    """Извлечь текстовое содержимое файла.

    ``original_name`` — оригинальное имя файла, под которым его загрузил
    пользователь; полезно сохранять отдельно, поскольку файл на диске
    обычно имеет уникализированное имя (с timestamp / uuid).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Файл не найден: {path}")

    file_name = original_name or path.name
    ext = detect_extension(file_name)

    if ext == "pdf":
        return _load_pdf(path, file_name)
    if ext == "docx":
        return _load_docx(path, file_name)
    if ext == "txt":
        return _load_txt(path, file_name)

    raise ValueError(f"Неподдерживаемый формат файла: .{ext}")


def _load_pdf(path: Path, file_name: str) -> List[Page]:
    from pypdf import PdfReader

    from . import ocr

    reader = PdfReader(str(path))
    total_pages = len(reader.pages)
    by_page: dict[int, str] = {}
    empty_pages: list[int] = []

    for idx, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:  # noqa: BLE001 — pypdf может ругнуться на повреждённую страницу
            text = ""
        text = text.strip()
        if text:
            by_page[idx] = text
        else:
            empty_pages.append(idx)

    # Если пустых страниц много (или вообще все страницы пустые) и OCR
    # включён — прогоним их через Tesseract. Делаем это только при
    # реальной нужде, чтобы не тратить минуты на «нормальные» PDF.
    if empty_pages and ocr.is_enabled():
        if ocr.ensure_ready():
            logger.info(
                "OCR: распознаём %d/%d страниц без текстового слоя в %s",
                len(empty_pages), total_pages, file_name,
            )
            try:
                ocr_results = ocr.ocr_pdf_pages(str(path), only_pages=empty_pages)
            except Exception as exc:  # noqa: BLE001
                logger.warning("OCR упал на %s: %s", file_name, exc)
                ocr_results = {}
            for page_num, text in ocr_results.items():
                if text and page_num not in by_page:
                    by_page[page_num] = text
            recovered = len(set(ocr_results) & set(empty_pages))
            if recovered:
                logger.info("OCR: восстановили текст %d страниц(ы) из %s",
                            recovered, file_name)
        else:
            # Один раз сообщаем причину, дальше тихо.
            logger.info(
                "PDF %s содержит %d страниц без текстового слоя, "
                "но OCR недоступен (см. логи выше).",
                file_name, len(empty_pages),
            )

    pages: List[Page] = []
    for idx in sorted(by_page):
        pages.append(Page(file_name=file_name, page_number=idx, text=by_page[idx]))
    return pages


def _load_docx(path: Path, file_name: str) -> List[Page]:
    import docx  # python-docx

    document = docx.Document(str(path))
    paragraphs: list[str] = [p.text.strip() for p in document.paragraphs if p.text.strip()]

    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                paragraphs.append(" | ".join(cells))

    text = "\n".join(paragraphs).strip()
    if not text:
        return []
    return [Page(file_name=file_name, page_number=1, text=text)]


def _load_txt(path: Path, file_name: str) -> List[Page]:
    raw = path.read_bytes()
    text: str | None = None
    for encoding in ("utf-8-sig", "utf-8", "cp1251"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        text = raw.decode("utf-8", errors="replace")

    text = text.strip()
    if not text:
        return []
    return [Page(file_name=file_name, page_number=1, text=text)]


def estimate_tokens(pages: Iterable[Page]) -> int:
    """Грубая оценка числа токенов: 1 токен ≈ 4 символа.

    Точная оценка не нужна — достаточно для заявленных показателей в
    интерфейсе и эксперименте (раздел 4.1 отчёта).
    """
    total_chars = sum(len(p.text) for p in pages)
    return max(1, total_chars // 4)
