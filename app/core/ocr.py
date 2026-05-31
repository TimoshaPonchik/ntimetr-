"""Опциональный OCR-fallback для PDF, в которых текст лежит картинкой.

Использует **Tesseract OCR** (бинарник + языковые пакеты) и
**Poppler** (для рендеринга страниц через `pdf2image`). Оба не
ставятся через pip — это системные зависимости. Поэтому модуль
устроен так, чтобы:

* при выключенном `OCR_ENABLED` ничего не делать;
* при включённом, но недоступных бинарниках или Python-пакетах —
  один раз залогировать понятное предупреждение и спокойно
  возвращать пустую строку (даже если OCR не сработал, остальной
  пайплайн отработает по тем страницам, где текстовый слой есть).

Подключение в Windows:

1. Скачать и установить Tesseract OCR:
   https://github.com/UB-Mannheim/tesseract/wiki
   (поставьте русский и английский языковые пакеты).
2. Скачать Poppler для Windows:
   https://github.com/oschwartz10612/poppler-windows/releases
   и распаковать.
3. В `.env` указать:

     OCR_ENABLED=True
     OCR_TESSERACT_CMD=C:\\Program Files\\Tesseract-OCR\\tesseract.exe
     OCR_POPPLER_PATH=C:\\poppler-24.08.0\\Library\\bin

   (если бинарники в `PATH` — пути можно не указывать).
"""
from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import List, Optional


logger = logging.getLogger(__name__)

_INIT_LOCK = threading.Lock()
_INIT_DONE = False
_OCR_READY = False
_INIT_REASON = ""


def _bool_env(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def is_enabled() -> bool:
    return _bool_env("OCR_ENABLED", False)


def _initialise() -> tuple[bool, str]:
    """Однократная проверка: нужные пакеты и бинарники есть.

    Возвращает (ready, reason). ``reason`` содержит понятный текст
    причины, если OCR недоступен (это сообщение мы один раз
    показываем в логах, чтобы пользователь понял, что докрутить).
    """
    try:
        import pytesseract  # type: ignore
        import pdf2image  # type: ignore
        from PIL import Image  # type: ignore  # noqa: F401
    except ImportError as exc:
        return False, (
            "Не установлены Python-пакеты для OCR: "
            "pip install pytesseract pdf2image pillow. "
            f"Подробности: {exc}"
        )

    tess_cmd = (os.environ.get("OCR_TESSERACT_CMD") or "").strip()
    if tess_cmd:
        if not Path(tess_cmd).exists():
            return False, f"Файл tesseract не найден: {tess_cmd}"
        pytesseract.pytesseract.tesseract_cmd = tess_cmd

    try:
        version = pytesseract.get_tesseract_version()
    except Exception as exc:  # noqa: BLE001
        return False, (
            "Не удалось вызвать tesseract. Установите Tesseract OCR и/или "
            "укажите OCR_TESSERACT_CMD. Подробности: " + str(exc)
        )

    poppler = (os.environ.get("OCR_POPPLER_PATH") or "").strip()
    if poppler and not Path(poppler).is_dir():
        return False, f"Папка Poppler не найдена: {poppler}"

    logger.info("OCR готов: Tesseract %s; languages=%s; poppler=%s",
                version,
                os.environ.get("OCR_LANGUAGES", "rus+eng"),
                poppler or "(из PATH)")
    return True, ""


def ensure_ready() -> bool:
    """Лениво инициализируем OCR. Безопасно вызывать многократно."""
    global _INIT_DONE, _OCR_READY, _INIT_REASON
    if _INIT_DONE:
        return _OCR_READY
    with _INIT_LOCK:
        if _INIT_DONE:
            return _OCR_READY
        if not is_enabled():
            _INIT_DONE = True
            _OCR_READY = False
            return False
        ready, reason = _initialise()
        _OCR_READY = ready
        _INIT_REASON = reason
        if not ready:
            logger.warning("OCR-fallback недоступен: %s", reason)
        _INIT_DONE = True
    return _OCR_READY


def _build_pdf2image_kwargs() -> dict:
    kwargs: dict = {
        "dpi": int(os.environ.get("OCR_DPI") or 200),
        "thread_count": 1,
    }
    poppler = (os.environ.get("OCR_POPPLER_PATH") or "").strip()
    if poppler:
        kwargs["poppler_path"] = poppler
    return kwargs


def ocr_pdf_pages(path: str, *, only_pages: Optional[List[int]] = None) -> dict[int, str]:
    """Запустить OCR по страницам PDF.

    ``only_pages`` — 1-based номера страниц, которые надо
    распознать. Если не задано — обрабатываются все страницы.
    Возвращает словарь ``{page_number: text}``. Страницы с пустым
    результатом OCR в словаре отсутствуют.
    """
    if not ensure_ready():
        return {}

    import pytesseract  # type: ignore
    from pdf2image import convert_from_path  # type: ignore

    languages = (os.environ.get("OCR_LANGUAGES") or "rus+eng").strip() or "rus+eng"

    out: dict[int, str] = {}
    pdf_kwargs = _build_pdf2image_kwargs()

    targets = sorted(set(only_pages)) if only_pages else None

    if targets:
        # Конвертируем нужные страницы поштучно (экономит RAM на больших PDF).
        for page_num in targets:
            try:
                images = convert_from_path(
                    path,
                    first_page=page_num,
                    last_page=page_num,
                    **pdf_kwargs,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("OCR: не удалось отрендерить стр. %d из %s: %s",
                               page_num, path, exc)
                continue
            for img in images:
                try:
                    text = pytesseract.image_to_string(img, lang=languages) or ""
                except Exception as exc:  # noqa: BLE001
                    logger.warning("OCR: tesseract упал на стр. %d: %s", page_num, exc)
                    text = ""
                text = text.strip()
                if text:
                    out[page_num] = text
    else:
        try:
            images = convert_from_path(path, **pdf_kwargs)
        except Exception as exc:  # noqa: BLE001
            logger.warning("OCR: не удалось отрендерить %s: %s", path, exc)
            return {}
        for idx, img in enumerate(images, start=1):
            try:
                text = pytesseract.image_to_string(img, lang=languages) or ""
            except Exception as exc:  # noqa: BLE001
                logger.warning("OCR: tesseract упал на стр. %d: %s", idx, exc)
                text = ""
            text = text.strip()
            if text:
                out[idx] = text
    return out
