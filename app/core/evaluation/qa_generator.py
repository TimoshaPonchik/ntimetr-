"""Авто-генерация QA-набора для оценки RAG-системы.

Идея: чтобы измерить ретривер «честно», нам нужны пары
(вопрос → правильный чанк-источник). Мы выбираем случайные чанки
из ChromaDB и просим LLM сформулировать по каждому **один**
короткий вопрос, ответ на который очевиден из этого чанка.

Дополнительно (для дипломных метрик дистракторов / correctness): в том же JSON
можно попросить **ровно четыре** варианта ответа, один из них —
эталонный ``answer``.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Tuple

from ..llm_client import ChatMessage, LLMError, OllamaClient
from ..vector_store import RetrievedChunk, VectorStore

from .jsonutil import extract_json_object


logger = logging.getLogger(__name__)


@dataclass
class QAExample:
    """Один синтетический пример: вопрос + правильный ответ + источник."""

    question: str
    expected_answer: str
    source_chunk_id: str
    source_file: str
    source_page: int | None
    context: str  # текст чанка-источника
    options: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = {
            "question": self.question,
            "expected_answer": self.expected_answer,
            "source_chunk_id": self.source_chunk_id,
            "source_file": self.source_file,
            "source_page": self.source_page,
            "context": self.context,
        }
        if self.options:
            d["options"] = self.options
        return d


_QA_PROMPT = """Ты помощник, который формирует ВОПРОСЫ С ВАРИАНТАМИ для оценки RAG-системы.

ИСХОДНЫЙ ОТРЫВОК:
\"\"\"
{context}
\"\"\"

ЗАДАЧА:
1. Сформулируй ОДИН короткий вопрос с ОДИНОЧНЫМ верным выбором (форма multiple-choice).
2. Придумай РОВНО 4 различных строковых варианта ответа (без номеров A/B только текст).
   Один из них — строго правильный, полностью выводимый из отрывка.
3. Три оставшихся — ошибочные, но звучат правдоподобно в том же домене.
4. Поле answer должно побуквенно совпадать с одним из четырёх вариантов.

Верни ТОЛЬКО один JSON:
{{"question": "...", "answer": "...", "options": ["вариант1","вариант2","вариант3","вариант4"]}}

Запрещено добавлять факты извне приведённого отрывка."""


def _normalize_mc(data: dict) -> Tuple[List[str], str]:
    """Вернуть (options_clean, answer) или ([], '')."""
    raw_opts = data.get("options") or []
    if not isinstance(raw_opts, list):
        return [], ""
    opts = []
    seen: set[str] = set()
    for o in raw_opts:
        t = str(o).strip()
        if t and t not in seen:
            seen.add(t)
            opts.append(t)
    ans = (data.get("answer") or "").strip()
    return opts, ans


def generate_qa_set(
    *,
    llm: OllamaClient,
    store: VectorStore,
    n: int,
    on_progress=None,
) -> Tuple[List[QAExample], dict]:
    """Сгенерировать ``n`` синтетических QA.

    Возвращает пару ``(examples, stats)``, где stats:
    chunks_tried, json_parsed_ok, mc_complete.
    """
    stats = {"chunks_tried": 0, "json_parsed_ok": 0, "mc_complete": 0}
    if n <= 0:
        return [], stats

    chunks: List[RetrievedChunk] = store.random_sample(k=n, difficulty=None)
    if not chunks:
        logger.warning("generate_qa_set: пустое хранилище.")
        return [], stats

    examples: List[QAExample] = []
    for i, ch in enumerate(chunks, start=1):
        if on_progress:
            try:
                on_progress(f"QA {i}/{len(chunks)}", i / max(1, len(chunks)) * 0.25)
            except Exception:  # noqa: BLE001
                pass
        if not ch.text or not ch.text.strip():
            continue
        stats["chunks_tried"] += 1
        try:
            raw = llm.chat(
                [
                    ChatMessage(role="system", content=(
                        "Ты помогаешь оценивать качество RAG-систем. "
                        "Возвращай только один валидный JSON-объект."
                    )),
                    ChatMessage(role="user", content=_QA_PROMPT.format(context=ch.text[:3000])),
                ],
                temperature=0.2,
            )
        except LLMError as exc:
            logger.warning("QA-gen failed for chunk %s: %s", ch.chunk_id, exc)
            continue

        data = extract_json_object(raw or "")
        if not data:
            logger.warning("QA-gen: не удалось извлечь JSON из ответа: %r", (raw or "")[:200])
            continue
        stats["json_parsed_ok"] += 1

        q = (data.get("question") or "").strip()
        opts, ans = _normalize_mc(data)
        mc_ok = len(opts) == 4 and ans in opts and bool(q)
        if mc_ok:
            stats["mc_complete"] += 1

        # Даже без полного MC оставляем пару для IR-части; дистракторные метрики пропускаются
        if not q or not ans:
            continue

        examples.append(QAExample(
            question=q,
            expected_answer=ans,
            source_chunk_id=ch.chunk_id,
            source_file=ch.file_name or "",
            source_page=ch.page_number or None,
            context=ch.text,
            options=opts if mc_ok else [],
        ))

    logger.info(
        "QA-gen: пар=%d из %d чанков | json_ok=%d | mc_complete=%d",
        len(examples),
        stats["chunks_tried"],
        stats["json_parsed_ok"],
        stats["mc_complete"],
    )
    return examples, stats
