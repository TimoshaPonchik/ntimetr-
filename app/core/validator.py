"""Парсинг и валидация JSON-ответа языковой модели.

Реализует многоуровневый механизм, описанный в разделе 1.3 отчёта:

1. Прямой ``json.loads`` — самый быстрый путь;
2. Извлечение JSON-подстроки регулярным выражением, если модель добавила
   пояснительный текст;
3. Валидация схемы каждого элемента (поля, типы, согласованность
   ``answer`` со списком ``options``);
4. Возврат частичного результата: вопросы, прошедшие схему, идут в
   ответ, остальные накапливаются как «отклонённые».
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import List, Optional, Tuple


_JSON_ARRAY_RE = re.compile(r"\[.*\]", re.DOTALL)
_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)


_VALID_DIFFICULTIES = {"Beginner", "Intermediate", "Professional"}


# Регулярка для нормализации формулировки вопроса при дедупликации:
# выбрасываем всё, что не буква/цифра, чтобы пунктуация и регистр
# не «помогали» модели проталкивать почти одинаковые формулировки.
_Q_NORM_RE = re.compile(r"[\W_]+", re.UNICODE)


def normalise_question_key(text: str) -> str:
    """Унифицированный ключ для сравнения формулировок вопросов.

    Используется и валидатором (внутри одной партии ответов), и
    RAG-агентом (между несколькими попытками/continuation), чтобы
    одинаковые вопросы с разной пунктуацией/регистром считались
    дубликатами.
    """
    if not text:
        return ""
    return _Q_NORM_RE.sub("", text).lower()


@dataclass
class ValidatedQuestion:
    question: str
    options: List[str]
    answer: str
    source_file: Optional[str]
    source_page: Optional[int]
    source_quote: Optional[str]
    difficulty: str = ""


def _extract_json_payload(raw: str) -> Optional[object]:
    """Попытка получить любой Python-объект из ответа LLM."""
    if not raw:
        return None

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    cleaned = _strip_code_fences(raw)
    if cleaned != raw:
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            pass

    match = _JSON_ARRAY_RE.search(cleaned)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    match = _JSON_OBJECT_RE.search(cleaned)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    return None


def _strip_code_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        # Срезаем первую строку (```json / ```) и закрывающие ```
        lines = text.splitlines()
        if lines:
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def _normalise_to_list(payload: object) -> Optional[List[dict]]:
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        for key in ("questions", "items", "data", "result"):
            value = payload.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
        # одиночный объект — оборачиваем в список
        return [payload]
    return None


def _coerce_question(item: dict, *, expected_options: Optional[int] = None) -> Optional[ValidatedQuestion]:
    question = item.get("question") or item.get("q")
    options = item.get("options") or item.get("variants") or item.get("choices")
    answer = item.get("answer") or item.get("correct") or item.get("correct_answer")

    if not isinstance(question, str) or not question.strip():
        return None
    if not isinstance(options, list):
        return None

    options_clean = [str(o).strip() for o in options if str(o).strip()]
    options_clean = list(dict.fromkeys(options_clean))  # удаляем дубликаты с сохранением порядка
    if len(options_clean) < 2:
        return None

    if expected_options:
        # Если модель выдала БОЛЬШЕ опций, чем нужно — подрезаем сверху.
        # Если МЕНЬШЕ — НЕ отклоняем вопрос: вернём как есть, а агент
        # отдельным шагом «доведёт» число вариантов до expected_options
        # (см. RAGAgent._expand_options). Это компромисс между строгим
        # форматом и тем, что локальная LLM на 8B параметров стабильно
        # выдаёт максимум 4 опции.
        if len(options_clean) > expected_options:
            options_clean = options_clean[:expected_options]

    if isinstance(answer, int):
        if 0 <= answer < len(options_clean):
            answer_str = options_clean[answer]
        else:
            return None
    elif isinstance(answer, str):
        answer_str = answer.strip()
    else:
        return None

    if answer_str not in options_clean:
        # пытаемся подобрать по нечёткому совпадению (LLM иногда меняет
        # пунктуацию или регистр)
        match = next(
            (o for o in options_clean if o.lower() == answer_str.lower()),
            None,
        )
        if match is None:
            return None
        answer_str = match

    source_file = item.get("source_file") or item.get("source") or None
    source_page = item.get("source_page")
    if isinstance(source_page, str):
        try:
            source_page = int(source_page)
        except ValueError:
            source_page = None
    elif not isinstance(source_page, int):
        source_page = None

    source_quote = item.get("source_quote") or item.get("quote") or None
    if source_quote is not None:
        source_quote = str(source_quote).strip() or None
    if source_file is not None:
        source_file = str(source_file).strip() or None

    difficulty_raw = item.get("difficulty") or item.get("level") or ""
    difficulty = ""
    if isinstance(difficulty_raw, str):
        candidate = difficulty_raw.strip()
        if candidate in _VALID_DIFFICULTIES:
            difficulty = candidate
        else:
            # Toleriraй кириллические/нижний регистр варианты
            low = candidate.lower()
            mapping = {
                "beginner": "Beginner",
                "новичок": "Beginner",
                "начальный": "Beginner",
                "intermediate": "Intermediate",
                "средний": "Intermediate",
                "professional": "Professional",
                "профи": "Professional",
                "продвинутый": "Professional",
                "expert": "Professional",
            }
            difficulty = mapping.get(low, "")

    return ValidatedQuestion(
        question=question.strip(),
        options=options_clean,
        answer=answer_str,
        source_file=source_file,
        source_page=source_page,
        source_quote=source_quote,
        difficulty=difficulty,
    )


def parse_and_validate(
    raw: str,
    *,
    expected_options: Optional[int] = None,
) -> Tuple[List[ValidatedQuestion], int]:
    """Распарсить и провалидировать ответ LLM.

    Возвращает кортеж ``(валидные вопросы, число отклонённых элементов)``.
    Если JSON в принципе не удалось извлечь, возвращает ``([], -1)``,
    чтобы вышестоящий код мог отличить «структурную ошибку» от
    «вопросы пришли, но часть отклонена».
    """
    payload = _extract_json_payload(raw)
    if payload is None:
        return [], -1

    items = _normalise_to_list(payload)
    if items is None:
        return [], -1

    valid: List[ValidatedQuestion] = []
    rejected = 0
    seen_keys: set[str] = set()
    for item in items:
        coerced = _coerce_question(item, expected_options=expected_options)
        if coerced is None:
            rejected += 1
            continue
        # Внутри одной партии не пускаем дубликаты по нормализованному
        # тексту вопроса (без учёта регистра и пунктуации).
        key = normalise_question_key(coerced.question)
        if key and key in seen_keys:
            rejected += 1
            continue
        seen_keys.add(key)
        valid.append(coerced)
    return valid, rejected
