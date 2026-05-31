"""Оркестратор RAG-конвейера и генерации тестов.

Объединяет четыре подсистемы:

1. ``embeddings`` — кодирование запроса пользователя;
2. ``vector_store`` — поиск top-K релевантных чанков (или случайная
   выборка, если тема не указана);
3. ``llm_client`` — обращение к языковой модели;
4. ``validator`` — парсинг и валидация структурированного JSON-ответа.

Реализует логику повторных запросов (раздел 1.3 отчёта): при сбое
парсинга агент формирует «усиленный» промпт и отправляет его повторно,
суммарно — не более ``max_retries`` попыток. Если хотя бы часть вопросов
прошла валидацию, они возвращаются как частичный результат вместе с
числом отклонённых элементов.

При отсутствии темы агент берёт случайную выборку чанков (с учётом
фильтра по уровню сложности). Это используется для общей проверки
знаний по всему корпусу.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import List, Optional

from . import embeddings as emb
from .llm_client import ChatMessage, LLMError, OllamaClient
from .prompt_templates import (
    SYSTEM_PROMPT,
    build_continuation_prompt,
    build_expand_options_prompt,
    build_regenerate_prompt,
    build_user_prompt,
)
from .validator import (
    ValidatedQuestion,
    normalise_question_key,
    parse_and_validate,
)
from .vector_store import RetrievedChunk, VectorStore


logger = logging.getLogger(__name__)


@dataclass
class GenerationResult:
    questions: List[ValidatedQuestion] = field(default_factory=list)
    retrieved_chunks: List[RetrievedChunk] = field(default_factory=list)
    rejected_count: int = 0
    retries_used: int = 0
    duration_seconds: float = 0.0
    error: str | None = None


class RAGAgent:
    """Высокоуровневый агент: тема (или None) → провалидированный список вопросов."""

    def __init__(
        self,
        *,
        vector_store: VectorStore,
        llm: OllamaClient,
        embedding_model_path: str,
        embedding_batch_size: int = 16,
        top_k: int = 8,
        similarity_threshold: float = 0.35,
        max_retries: int = 3,
        max_continuations: int = 2,
    ) -> None:
        self._store = vector_store
        self._llm = llm
        self._embedding_model_path = embedding_model_path
        self._embedding_batch_size = embedding_batch_size
        self._top_k = top_k
        self._threshold = similarity_threshold
        self._max_retries = max_retries
        self._max_continuations = max_continuations

    def generate(
        self,
        *,
        topic: str,
        n: int,
        options_per_question: int = 4,
        difficulty: Optional[str] = None,
    ) -> GenerationResult:
        topic = (topic or "").strip()
        difficulty = (difficulty or "").strip() or None
        result = GenerationResult()

        started = time.monotonic()

        logger.info(
            "RAG.generate: topic=%r, n=%d, opts=%d, difficulty=%s",
            topic, n, options_per_question, difficulty,
        )

        # ── Получение контекстных чанков ──────────────────────────
        retrieved: List[RetrievedChunk]
        if topic:
            t0 = time.monotonic()
            try:
                query_vec = emb.encode_query(topic, model_path=self._embedding_model_path)
            except Exception as exc:  # noqa: BLE001
                logger.exception("Не удалось построить эмбеддинг запроса")
                result.error = f"Ошибка эмбеддинга: {exc}"
                result.duration_seconds = time.monotonic() - started
                return result
            logger.info("Эмбеддинг запроса построен за %.2f с", time.monotonic() - t0)

            t0 = time.monotonic()
            retrieved = self._store.query(
                query_vec,
                top_k=self._top_k,
                similarity_threshold=self._threshold,
                difficulty=difficulty,
            )
            logger.info(
                "ChromaDB вернула %d чанков за %.2f с (порог=%.2f, top_k=%d, diff=%s)",
                len(retrieved), time.monotonic() - t0, self._threshold, self._top_k,
                difficulty,
            )
        else:
            # Тема не задана → случайная выборка из коллекции (с
            # учётом фильтра по уровню, если задан).
            t0 = time.monotonic()
            sample_k = max(self._top_k, min(self._top_k * 2, 16))
            retrieved = self._store.random_sample(k=sample_k, difficulty=difficulty)
            logger.info(
                "Случайная выборка: %d чанков за %.2f с (k=%d, diff=%s)",
                len(retrieved), time.monotonic() - t0, sample_k, difficulty,
            )

        result.retrieved_chunks = retrieved

        if not retrieved:
            result.error = (
                "В базе документов не нашлось подходящих фрагментов. "
                "Загрузите больше документов (или с другой меткой сложности), "
                "либо измените тему/фильтр."
            )
            result.duration_seconds = time.monotonic() - started
            return result

        # ── Основная генерация (с retry) ──────────────────────────
        last_error: str | None = None
        all_valid: list[ValidatedQuestion] = []
        total_rejected = 0

        for attempt in range(1, self._max_retries + 1):
            result.retries_used = attempt
            strict = attempt > 1
            user_prompt = build_user_prompt(
                topic=topic,
                chunks=retrieved,
                n=n,
                options_per_question=options_per_question,
                forced_difficulty=difficulty,
                strict_retry=strict,
            )
            messages = [
                ChatMessage(role="system", content=SYSTEM_PROMPT),
                ChatMessage(role="user", content=user_prompt),
            ]
            t_llm = time.monotonic()
            logger.info("Попытка %d/%d: отправляем промпт в LLM (strict=%s)",
                        attempt, self._max_retries, strict)
            try:
                raw = self._llm.chat(messages, temperature=0.2 if not strict else 0.0)
            except LLMError as exc:
                last_error = str(exc)
                logger.warning("Попытка %d: ошибка LLM за %.1f с: %s",
                               attempt, time.monotonic() - t_llm, exc)
                continue
            logger.info("Попытка %d: LLM ответила за %.1f с (%d символов)",
                        attempt, time.monotonic() - t_llm, len(raw))

            valid, rejected = parse_and_validate(raw, expected_options=options_per_question)
            if rejected == -1 and not valid:
                last_error = "Ответ LLM не содержит валидного JSON."
                logger.info("Попытка %d: JSON не извлечён из ответа", attempt)
                continue
            logger.info(
                "Попытка %d: валидно %d вопросов (запрошено %d, опций=%d), отклонено %d",
                attempt, len(valid), n, options_per_question, max(0, rejected),
            )

            all_valid = valid
            total_rejected = max(0, rejected)
            break
        else:
            result.error = last_error or "Не удалось получить валидный ответ от LLM."
            result.duration_seconds = time.monotonic() - started
            return result

        # ── Continuation: добор недостающих вопросов ──────────────
        target = int(n)
        continuations_used = 0
        for cont_attempt in range(1, self._max_continuations + 1):
            if len(all_valid) >= target:
                break
            n_more = target - len(all_valid)
            existing_questions = [q.question for q in all_valid]
            cont_prompt = build_continuation_prompt(
                topic=topic,
                chunks=retrieved,
                existing_questions=existing_questions,
                n_more=n_more,
                options_per_question=options_per_question,
            )
            messages = [
                ChatMessage(role="system", content=SYSTEM_PROMPT),
                ChatMessage(role="user", content=cont_prompt),
            ]
            t_cont = time.monotonic()
            logger.info(
                "Continuation %d/%d: имеем %d/%d, дозапрашиваем %d вопросов",
                cont_attempt, self._max_continuations,
                len(all_valid), target, n_more,
            )
            continuations_used = cont_attempt
            try:
                raw = self._llm.chat(messages, temperature=0.3)
            except LLMError as exc:
                logger.warning("Continuation %d: ошибка LLM за %.1f с: %s",
                               cont_attempt, time.monotonic() - t_cont, exc)
                break
            logger.info("Continuation %d: LLM ответила за %.1f с (%d символов)",
                        cont_attempt, time.monotonic() - t_cont, len(raw))

            new_valid, new_rejected = parse_and_validate(
                raw, expected_options=options_per_question
            )
            total_rejected += max(0, new_rejected)

            existing_keys = {
                normalise_question_key(q.question) for q in all_valid
            }
            added = 0
            duplicates = 0
            for q in new_valid:
                key = normalise_question_key(q.question)
                if not key or key in existing_keys:
                    duplicates += 1
                    continue
                existing_keys.add(key)
                all_valid.append(q)
                added += 1
                if len(all_valid) >= target:
                    break
            total_rejected += duplicates
            logger.info(
                "Continuation %d: добавлено %d новых, отброшено %d дубликатов (всего %d/%d)",
                cont_attempt, added, duplicates, len(all_valid), target,
            )
            if added == 0:
                break

        # ── Доведение числа вариантов ответа до запрошенного ──────
        # Локальные LLM (Saiga 8B) часто игнорируют просьбу про 5/6
        # вариантов и выдают 4. Прогоняем недокомплектные вопросы
        # через отдельный «expand options»-промпт, который точечно
        # дополняет options до нужного числа.
        if options_per_question and options_per_question > 2:
            self._expand_options_if_needed(
                questions=all_valid,
                chunks=retrieved,
                target=options_per_question,
            )

        # Если у вопроса не указана сложность — подставим из forced_difficulty.
        if difficulty:
            for q in all_valid:
                if not q.difficulty:
                    q.difficulty = difficulty

        result.questions = all_valid[:target]
        result.rejected_count = total_rejected + max(0, len(all_valid) - target)
        result.duration_seconds = time.monotonic() - started
        logger.info(
            "RAG.generate итого: %d/%d вопросов за %.1f с "
            "(попыток %d, continuations %d, отклонено %d)",
            len(result.questions), target, result.duration_seconds,
            result.retries_used, continuations_used, result.rejected_count,
        )
        return result

    # ─────────────────────────────────────────────────────────────────
    def regenerate_one(
        self,
        *,
        question: str,
        options: List[str],
        answer: str,
        topic: str = "",
        note: str = "",
        options_per_question: int = 4,
        difficulty: Optional[str] = None,
    ) -> "ValidatedQuestion | None":
        """Заменить один вопрос на новый, опираясь на инструкцию методиста.

        Поиск релевантных чанков выполняется по объединению темы,
        старой формулировки и замечания методиста — это даёт более
        точный контекст для перегенерации.
        """
        topic = (topic or "").strip()
        note = (note or "").strip()
        difficulty = (difficulty or "").strip() or None

        # Строим поисковый запрос: тема + старый вопрос + замечание.
        search_query = " ".join(filter(None, [topic, question, note])).strip()
        retrieved: List[RetrievedChunk] = []
        if search_query:
            try:
                vec = emb.encode_query(search_query, model_path=self._embedding_model_path)
                retrieved = self._store.query(
                    vec,
                    top_k=self._top_k,
                    similarity_threshold=self._threshold,
                    difficulty=difficulty,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("regenerate_one: эмбеддинг/поиск упал: %s", exc)
                retrieved = []
        if not retrieved:
            retrieved = self._store.random_sample(k=self._top_k, difficulty=difficulty)
        if not retrieved:
            logger.warning("regenerate_one: пустая выборка чанков")
            return None

        prompt = build_regenerate_prompt(
            question=question,
            options=options,
            answer=answer,
            chunks=retrieved,
            note=note,
            options_per_question=options_per_question,
            forced_difficulty=difficulty,
        )
        messages = [
            ChatMessage(role="system", content=SYSTEM_PROMPT),
            ChatMessage(role="user", content=prompt),
        ]
        try:
            raw = self._llm.chat(messages, temperature=0.25)
        except LLMError as exc:
            logger.warning("regenerate_one: LLM error: %s", exc)
            return None

        # Промпт возвращает «один вопрос», но валидатор универсальный:
        # обёрнуть в {"questions": [...]} ему помогает _normalise_to_list.
        valid, rejected = parse_and_validate(raw, expected_options=options_per_question)
        if not valid:
            logger.warning("regenerate_one: ответ не прошёл валидацию (rejected=%d)", rejected)
            return None

        new_q = valid[0]
        if difficulty and not new_q.difficulty:
            new_q.difficulty = difficulty

        # Если у нового вопроса меньше опций, чем нужно — дополним
        # точечно тем же шагом expand_options.
        if options_per_question and len(new_q.options) < options_per_question:
            self._expand_options_if_needed(
                questions=[new_q],
                chunks=retrieved,
                target=options_per_question,
            )
        return new_q

    # ─────────────────────────────────────────────────────────────────
    def _expand_options_if_needed(
        self,
        *,
        questions: List[ValidatedQuestion],
        chunks: List[RetrievedChunk],
        target: int,
    ) -> None:
        """Для каждого вопроса с числом опций < target — отдельный
        запрос к LLM, чтобы догнать список до ``target``. Изменяет
        ``questions`` на месте; ошибки не фатальны (вопрос остаётся
        с исходным набором опций).
        """
        import json as _json

        for q in questions:
            if len(q.options) >= target:
                continue
            missing = target - len(q.options)
            prompt = build_expand_options_prompt(
                question=q.question,
                options=q.options,
                answer=q.answer,
                target=target,
                chunks=chunks,
            )
            messages = [
                ChatMessage(role="system", content=SYSTEM_PROMPT),
                ChatMessage(role="user", content=prompt),
            ]
            try:
                raw = self._llm.chat(messages, temperature=0.2)
            except LLMError as exc:
                logger.warning("expand_options: LLM error: %s", exc)
                continue

            new_options = _parse_expand_options(raw)
            if not new_options:
                logger.info("expand_options: не удалось распарсить ответ для %r",
                            q.question[:60])
                continue

            # Сохраняем порядок: сначала исходные опции, затем НОВЫЕ из
            # ответа модели, исключая дубликаты.
            seen = {o.strip().lower() for o in q.options}
            merged = list(q.options)
            for o in new_options:
                key = o.strip().lower()
                if not key or key in seen:
                    continue
                merged.append(o.strip())
                seen.add(key)
                if len(merged) >= target:
                    break

            # Гарантируем, что правильный ответ остался в списке (если
            # модель его невзначай заменила).
            if q.answer not in merged:
                merged.insert(0, q.answer)

            q.options = merged[:target]
            logger.info(
                "expand_options: вопрос «%s…» дополнен до %d (было %d, нужно +%d)",
                q.question[:50], len(q.options), target - missing, missing,
            )


def _parse_expand_options(raw: str) -> list[str]:
    """Извлечь список options из ответа expand_options-промпта."""
    import json as _json
    import re as _re

    if not raw:
        return []
    text = raw.strip()
    # На случай если модель завернула в markdown
    if text.startswith("```"):
        text = _re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = _re.sub(r"\s*```$", "", text)

    try:
        payload = _json.loads(text)
    except (ValueError, TypeError):
        # Попытка вытащить JSON-объект из текста
        m = _re.search(r"\{.*\}", text, _re.DOTALL)
        if not m:
            return []
        try:
            payload = _json.loads(m.group(0))
        except (ValueError, TypeError):
            return []

    if isinstance(payload, dict):
        opts = payload.get("options")
    elif isinstance(payload, list):
        opts = payload
    else:
        return []

    if not isinstance(opts, list):
        return []
    return [str(o).strip() for o in opts if str(o).strip()]
