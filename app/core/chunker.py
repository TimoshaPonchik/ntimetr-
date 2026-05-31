"""Разбиение текста документа на чанки для индексирования.

Используется ``RecursiveCharacterTextSplitter`` из LangChain (раздел 3.2
отчёта). Размер фрагмента и перекрытие задаются в конфигурации; по
умолчанию — 512 «псевдо-токенов» с перекрытием 50.

Оценка длины: вместо точного подсчёта токенов BPE/WordPiece используется
грубая аппроксимация «1 токен ≈ 4 символа». Это компромисс между
точностью и скоростью индексирования; такой подход типичен для
прикладных RAG-систем.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List

from langchain_text_splitters import RecursiveCharacterTextSplitter

from .document_loader import Page


@dataclass
class Chunk:
    text: str
    file_name: str
    page_number: int
    chunk_index: int
    difficulty: str = ""


_CHARS_PER_TOKEN = 4  # эвристика, см. модуль document_loader


def _build_splitter(chunk_size_tokens: int, chunk_overlap_tokens: int) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size_tokens * _CHARS_PER_TOKEN,
        chunk_overlap=chunk_overlap_tokens * _CHARS_PER_TOKEN,
        length_function=len,
        separators=["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""],
    )


def split_pages(
    pages: Iterable[Page],
    *,
    chunk_size: int = 512,
    chunk_overlap: int = 50,
    difficulty: str = "",
) -> List[Chunk]:
    """Разбить все страницы на чанки.

    Чанк наследует ``file_name`` и ``page_number`` от своей исходной
    страницы. Это сохраняет привязку текста к источнику, благодаря чему
    на экране результатов можно показать пользователю цитату.

    Параметр ``difficulty`` (Beginner/Intermediate/Professional или
    пустая строка) пробрасывается в чанк и в дальнейшем используется
    как метаданное в ChromaDB для фильтрации.
    """
    splitter = _build_splitter(chunk_size, chunk_overlap)
    chunks: List[Chunk] = []
    counter = 0
    for page in pages:
        if not page.text.strip():
            continue
        for fragment in splitter.split_text(page.text):
            fragment = fragment.strip()
            if not fragment:
                continue
            chunks.append(
                Chunk(
                    text=fragment,
                    file_name=page.file_name,
                    page_number=page.page_number,
                    chunk_index=counter,
                    difficulty=difficulty or "",
                )
            )
            counter += 1
    return chunks
