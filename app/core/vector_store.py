"""Обёртка над ChromaDB для хранения и поиска чанков документов.

Реализует две операции, нужные RAG-конвейеру (раздел 1.1 отчёта):

* ``add_chunks`` — индексирование уже посчитанных эмбеддингов с
  сохранением метаданных (имя файла, номер страницы, уровень сложности);
* ``query`` — поиск top-K ближайших по косинусному сходству фрагментов
  с фильтрацией по порогу ``similarity_threshold`` и (опционально) по
  уровню сложности;
* ``random_sample`` — случайная выборка чанков (используется при
  генерации теста «по всему материалу», когда тема не указана).

Эмбеддинги нормализованы (см. ``embeddings.encode_*``); Chroma работает
с косинусным расстоянием (``hnsw:space=cosine``), поэтому сходство
получаем как ``1 - distance``.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

from .chunker import Chunk


@dataclass
class RetrievedChunk:
    text: str
    file_name: str
    page_number: int
    similarity: float
    difficulty: str = ""
    chunk_id: str = ""


class VectorStore:
    """Тонкая обёртка над ``chromadb.PersistentClient``."""

    def __init__(self, persist_dir: str | Path, collection_name: str = "documents") -> None:
        import chromadb
        from chromadb.config import Settings

        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(persist_dir),
            settings=Settings(anonymized_telemetry=False, allow_reset=True),
        )
        self._collection_name = collection_name
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self, *, difficulty: Optional[str] = None) -> int:
        try:
            if difficulty:
                res = self._collection.get(where={"difficulty": difficulty}, include=[])
                return len(res.get("ids", []) or [])
            return int(self._collection.count())
        except Exception:  # noqa: BLE001
            return 0

    def add_chunks(self, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]) -> None:
        if not chunks:
            return
        if len(chunks) != len(embeddings):
            raise ValueError("Число чанков и эмбеддингов должно совпадать")

        ids = [self._make_id(c) for c in chunks]
        documents = [c.text for c in chunks]
        metadatas = [
            {
                "file_name": c.file_name,
                "page_number": int(c.page_number),
                "chunk_index": int(c.chunk_index),
                "difficulty": (getattr(c, "difficulty", "") or ""),
            }
            for c in chunks
        ]
        self._collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=[list(vec) for vec in embeddings],
        )

    def query(
        self,
        embedding: Sequence[float],
        *,
        top_k: int = 8,
        similarity_threshold: float = 0.35,
        difficulty: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        avail = self.count(difficulty=difficulty)
        if avail == 0:
            return []
        n_results = min(max(1, top_k), avail)
        kwargs: dict = {
            "query_embeddings": [list(embedding)],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if difficulty:
            kwargs["where"] = {"difficulty": difficulty}
        result = self._collection.query(**kwargs)
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        ids = (result.get("ids") or [[]])[0]

        retrieved: List[RetrievedChunk] = []
        for cid, doc, meta, dist in zip(ids, documents, metadatas, distances):
            similarity = max(0.0, 1.0 - float(dist))
            if similarity < similarity_threshold:
                continue
            meta = meta or {}
            retrieved.append(
                RetrievedChunk(
                    text=str(doc or ""),
                    file_name=str(meta.get("file_name", "—")),
                    page_number=int(meta.get("page_number", 0) or 0),
                    similarity=round(similarity, 4),
                    difficulty=str(meta.get("difficulty") or ""),
                    chunk_id=str(cid or ""),
                )
            )
        return retrieved

    def random_sample(
        self,
        *,
        k: int,
        difficulty: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> List[RetrievedChunk]:
        """Случайная выборка чанков из коллекции (для генерации без темы).

        Извлекаем все ID + документы по фильтру (Chroma ``get`` без
        запроса по эмбеддингу), затем берём ``k`` случайных. Возвращаем
        в формате ``RetrievedChunk`` с ``similarity=0`` (для отчёта в
        UI).
        """
        if k <= 0 or self.count() == 0:
            return []
        try:
            kwargs: dict = {"include": ["documents", "metadatas"]}
            if difficulty:
                kwargs["where"] = {"difficulty": difficulty}
            res = self._collection.get(**kwargs)
        except Exception:  # noqa: BLE001
            return []

        documents = res.get("documents") or []
        metadatas = res.get("metadatas") or []
        ids = res.get("ids") or []
        if not documents:
            return []

        rng = random.Random(seed)
        indices = list(range(len(documents)))
        rng.shuffle(indices)
        picked = indices[: max(1, k)]

        retrieved: List[RetrievedChunk] = []
        for idx in picked:
            meta = metadatas[idx] or {}
            cid = ids[idx] if idx < len(ids) else ""
            retrieved.append(
                RetrievedChunk(
                    text=str(documents[idx] or ""),
                    file_name=str(meta.get("file_name", "—")),
                    page_number=int(meta.get("page_number", 0) or 0),
                    similarity=0.0,
                    difficulty=str(meta.get("difficulty") or ""),
                    chunk_id=str(cid or ""),
                )
            )
        return retrieved

    def reset(self) -> None:
        """Полностью очистить коллекцию (для отладки/перестройки индекса)."""
        try:
            self._client.delete_collection(self._collection.name)
        except Exception:  # noqa: BLE001
            pass
        self._collection = self._client.get_or_create_collection(
            name=self._collection.name,
            metadata={"hnsw:space": "cosine"},
        )

    @staticmethod
    def _make_id(chunk: Chunk) -> str:
        return f"{chunk.file_name}::p{chunk.page_number}::c{chunk.chunk_index}"


_STORES: dict[str, VectorStore] = {}


def get_vector_store(persist_dir: str | Path, collection_name: str) -> VectorStore:
    """Глобальный синглтон стора в рамках процесса (per-collection)."""
    key = f"{Path(persist_dir).resolve()}::{collection_name}"
    if key not in _STORES:
        _STORES[key] = VectorStore(persist_dir, collection_name)
    return _STORES[key]
