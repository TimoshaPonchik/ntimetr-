"""Высокоуровневая функция индексирования документов.

Связывает воедино четыре шага конвейера обработки документов:

1. Извлечение текста (``document_loader``);
2. Чанкинг (``chunker``);
3. Построение эмбеддингов (``embeddings``);
4. Запись в векторное хранилище (``vector_store``).

Используется как Blueprint-роутом загрузки (раздел 2.2 отчёта), так и
потенциальным CLI-импортёром корпуса для эксперимента (раздел 4.1).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from .chunker import split_pages
from .document_loader import Page, estimate_tokens, load_pages
from .embeddings import encode_passages
from .vector_store import VectorStore


logger = logging.getLogger(__name__)


ProgressCallback = Callable[[str, float], None]


@dataclass
class IngestResult:
    file_name: str
    pages_count: int
    chunks_count: int
    tokens_estimate: int
    error: Optional[str] = None


def ingest_file(
    *,
    path: Path | str,
    original_name: str,
    store: VectorStore,
    embedding_model_path: str,
    embedding_batch_size: int = 16,
    chunk_size: int,
    chunk_overlap: int,
    difficulty: str = "",
    progress: ProgressCallback | None = None,
) -> IngestResult:
    """Полный цикл индексирования одного файла."""
    path = Path(path)

    def _report(stage: str, ratio: float) -> None:
        if progress:
            try:
                progress(stage, max(0.0, min(1.0, ratio)))
            except Exception:  # noqa: BLE001
                logger.debug("progress callback failed", exc_info=True)

    _report("Извлечение текста", 0.05)
    try:
        pages: list[Page] = load_pages(path, original_name=original_name)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Не удалось извлечь текст из %s", original_name)
        return IngestResult(
            file_name=original_name,
            pages_count=0,
            chunks_count=0,
            tokens_estimate=0,
            error=f"Не удалось прочитать файл: {exc}",
        )

    if not pages:
        return IngestResult(
            file_name=original_name,
            pages_count=0,
            chunks_count=0,
            tokens_estimate=0,
            error="Документ пуст или не содержит распознаваемого текста.",
        )

    _report("Разбиение на чанки", 0.30)
    chunks = split_pages(
        pages,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        difficulty=difficulty,
    )
    if not chunks:
        return IngestResult(
            file_name=original_name,
            pages_count=len(pages),
            chunks_count=0,
            tokens_estimate=estimate_tokens(pages),
            error="Не удалось получить ни одного чанка из документа.",
        )

    _report("Построение эмбеддингов", 0.55)
    try:
        vectors = encode_passages(
            [c.text for c in chunks],
            model_path=embedding_model_path,
            batch_size=embedding_batch_size,
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("Не удалось построить эмбеддинги")
        return IngestResult(
            file_name=original_name,
            pages_count=len(pages),
            chunks_count=0,
            tokens_estimate=estimate_tokens(pages),
            error=f"Ошибка эмбеддинга: {exc}",
        )

    _report("Запись в ChromaDB", 0.85)
    try:
        store.add_chunks(chunks, vectors)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Не удалось записать в ChromaDB")
        return IngestResult(
            file_name=original_name,
            pages_count=len(pages),
            chunks_count=0,
            tokens_estimate=estimate_tokens(pages),
            error=f"Ошибка ChromaDB: {exc}",
        )

    _report("Готово", 1.0)
    return IngestResult(
        file_name=original_name,
        pages_count=len(pages),
        chunks_count=len(chunks),
        tokens_estimate=estimate_tokens(pages),
        error=None,
    )
