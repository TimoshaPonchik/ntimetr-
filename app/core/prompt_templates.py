"""Шаблоны промптов для генерации тестовых заданий.

Соответствуют структуре, описанной в разделе 1.2 отчёта:

* системная роль — «эксперт-методист, составляющий тесты по
  корпоративной документации»;
* контекстный блок — конкатенация найденных чанков с указанием
  источника (имя файла, номер страницы);
* инструкция — требование вернуть строго валидный JSON с заданной
  схемой и явный запрет «выходить за рамки контекста».

Промпт параметризуется числом вариантов ответа (2–6) и опциональным
уровнем сложности; модель просят явно проставлять поле ``difficulty``
в каждом вопросе.
"""
from __future__ import annotations

from typing import Iterable, Optional

from .vector_store import RetrievedChunk


SYSTEM_PROMPT = (
    "Ты — эксперт-методист, составляющий контрольно-измерительные "
    "материалы по корпоративной и научно-технической документации. "
    "Ты получаешь набор фрагментов из реальных документов и формируешь "
    "тестовые вопросы строго по их содержанию. "
    "Твой ответ ВСЕГДА является валидным JSON-объектом вида "
    "{\"questions\": [...]} без какого-либо пояснительного текста до или после."
)


_FORMAT_INSTRUCTION = """\
Сформируй РОВНО {n} тестовых вопросов{topic_clause}.
Не больше, не меньше — РОВНО {n}. Перед возвратом сосчитай элементы в массиве "questions": их должно быть {n}.

Используй ТОЛЬКО информацию из приведённых ниже фрагментов.
Категорически запрещено привлекать сведения, которых нет в контексте.

Верни JSON-объект вида:
{{
  "questions": [
    {{
      "question": "формулировка вопроса",
      "options": [{options_example}],
      "answer": "точная копия одной из строк options — правильный ответ",
      "difficulty": "{difficulty_value}",
      "source_file": "имя файла, из которого взят факт",
      "source_page": 1,
      "source_quote": "короткая дословная цитата из контекста, обосновывающая правильный ответ"
    }}
    // ... всего {n} объектов
  ]
}}

Требования к качеству:
* массив "questions" содержит РОВНО {n} объектов;
* в поле "options" — РОВНО {opts} РАЗНЫХ вариантов ответа (ни больше, ни меньше; без дубликатов и без перефразирований одного и того же варианта). Перед возвратом каждого вопроса пересчитай элементы массива "options": их должно быть {opts};
* ровно один вариант правильный; «answer» — это ТОЧНАЯ копия одной из строк «options» (включая знаки препинания и регистр);
* остальные {distractors} варианта (дистракторы) — правдоподобные, но однозначно неверные по содержанию контекста;
* «source_page» — целое число (0 если страница неизвестна);
* «difficulty» — одна из строк: "Beginner", "Intermediate", "Professional" или "" (пустая, если не определена). {difficulty_hint}
* формулировки лаконичные, без воды и риторики;
* ВСЕ {n} вопросов должны быть РАЗНЫМИ по смыслу. Категорически запрещены дубликаты, перефразированные повторы и почти одинаковые формулировки — каждый вопрос проверяет отдельный факт из контекста;
* возвращай результат как JSON-объект с ключом "questions", БЕЗ markdown-разметки.
"""


_STRICT_RETRY_INSTRUCTION = (
    "Предыдущий ответ не прошёл валидацию. "
    "Верни ИСКЛЮЧИТЕЛЬНО валидный JSON-объект {{\"questions\": [...]}} указанного формата, "
    "без пояснений, без markdown-разметки, без префиксов и комментариев. "
    "Используй двойные кавычки. Все поля обязательны. "
    "В массиве должно быть РОВНО {n} объектов, в каждом — РОВНО {opts} вариантов в \"options\"."
)


_CONTINUATION_INSTRUCTION = """\
Тебе уже сгенерировали {existing_count} тестовых вопросов{topic_clause}.
Нужно дополнить набор: сгенерируй ЕЩЁ {n_more} НОВЫХ вопросов по тому же контексту.

ЗАПРЕЩЕНО:
* повторять или перефразировать уже существующие вопросы (см. список ниже) — даже с другими словами или порядком слов, если по смыслу проверяется тот же факт;
* возвращать вопросы с другим количеством вариантов: в "options" должно быть РОВНО {opts} РАЗНЫХ варианта;
* выходить за рамки приведённого контекста.

УЖЕ СГЕНЕРИРОВАННЫЕ ВОПРОСЫ (только формулировки, без вариантов ответа):
{existing_questions_list}

Верни JSON-объект {{"questions": [...]}} ровно с {n_more} НОВЫМИ объектами в массиве.
Каждый объект — с полями question/options/answer/difficulty/source_file/source_page/source_quote.
"""


def format_context(chunks: Iterable[RetrievedChunk]) -> str:
    """Преобразовать набор чанков в текстовый контекстный блок."""
    lines: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        source_parts = [chunk.file_name, f"стр. {chunk.page_number}"]
        if getattr(chunk, "difficulty", ""):
            source_parts.append(f"уровень: {chunk.difficulty}")
        if getattr(chunk, "similarity", 0):
            source_parts.append(f"сходство: {chunk.similarity:.2f}")
        source = " | ".join(source_parts)
        lines.append(
            f"[Фрагмент {idx} | источник: {source}]\n"
            f"{chunk.text.strip()}"
        )
    return "\n\n".join(lines) if lines else "(контекст не найден)"


def _options_example(opts: int) -> str:
    letters = ["A", "B", "C", "D", "E", "F", "G", "H"]
    return ", ".join(f'"вариант {letters[i]}"' for i in range(max(2, opts)))


def _topic_clause(topic: str) -> str:
    topic = (topic or "").strip()
    if topic:
        return f" на тему: «{topic}»"
    return " по содержанию приведённых ниже фрагментов"


def _difficulty_hint(forced: Optional[str]) -> str:
    if forced:
        return (
            f"Все вопросы должны соответствовать уровню «{forced}» — "
            "указывай это значение в поле \"difficulty\"."
        )
    return (
        "Если в источнике явно указан уровень сложности — используй его; "
        "иначе подбирай сам по сложности формулировки."
    )


def build_user_prompt(
    *,
    topic: str,
    chunks: Iterable[RetrievedChunk],
    n: int,
    options_per_question: int = 4,
    forced_difficulty: Optional[str] = None,
    strict_retry: bool = False,
) -> str:
    context = format_context(chunks)
    opts = max(2, int(options_per_question))
    instruction = _FORMAT_INSTRUCTION.format(
        n=int(n),
        opts=opts,
        distractors=opts - 1,
        options_example=_options_example(opts),
        topic_clause=_topic_clause(topic),
        difficulty_value=forced_difficulty or "",
        difficulty_hint=_difficulty_hint(forced_difficulty),
    )
    parts = [
        f"КОНТЕКСТ (фрагменты документов):\n\n{context}",
        f"ЗАДАЧА:\n{instruction}",
    ]
    if strict_retry:
        parts.append(
            f"ВАЖНО:\n{_STRICT_RETRY_INSTRUCTION.format(n=int(n), opts=opts)}"
        )
    return "\n\n".join(parts)


_EXPAND_OPTIONS_INSTRUCTION = """\
К существующему тестовому вопросу нужно ДОПОЛНИТЬ список вариантов ответа до {target} штук.
Сейчас вариантов: {have}. Нужно добавить {missing} НОВЫХ дистракторов
(неправильных, но правдоподобных вариантов), не меняя сам вопрос и правильный ответ.

ВОПРОС:
{question}

ТЕКУЩИЕ ВАРИАНТЫ (порядок сохраняем):
{current_options}

ПРАВИЛЬНЫЙ ОТВЕТ (входит в список выше): {answer}

КОНТЕКСТ (фрагменты документов, использовать ТОЛЬКО его):

{context}

Верни строгий JSON следующего вида (БЕЗ пояснений и markdown):
{{
  "options": [
    {existing_options_json}
    // ... плюс ровно {missing} НОВЫХ строк
  ]
}}

Требования:
* в массиве "options" должно быть РОВНО {target} элементов (включая текущие в исходном порядке);
* новые варианты — РАЗНЫЕ между собой и с уже существующими;
* новые варианты НЕ должны быть правильными по содержанию контекста;
* стиль и длина — как у существующих вариантов.
"""


_REGENERATE_INSTRUCTION = """\
Тебе нужно ЗАМЕНИТЬ один тестовый вопрос на новый. Существующий
вопрос забракован методистом{review_clause}; используй замечание
методиста как руководство.

ЗАМЕЧАНИЕ МЕТОДИСТА:
{note}

ИСХОДНЫЙ ВОПРОС (нужно заменить):
{question}

ТЕКУЩИЕ ВАРИАНТЫ:
{current_options}

ПРАВИЛЬНЫЙ ОТВЕТ (в существующей версии): {answer}

ЗАПРЕЩЕНО:
* возвращать исходный вопрос без существенных изменений;
* выходить за рамки приведённого контекста.

Используй ТОЛЬКО приведённый ниже контекст.

Верни JSON-объект {{"question": ...}} вида:
{{
  "question": "формулировка нового вопроса",
  "options": [{options_example}],
  "answer": "точная копия одной из строк options — правильный ответ",
  "difficulty": "{difficulty_value}",
  "source_file": "имя файла, из которого взят факт",
  "source_page": 1,
  "source_quote": "короткая дословная цитата из контекста"
}}

Требования:
* массив "options" — РОВНО {opts} РАЗНЫХ варианта;
* «answer» — ТОЧНАЯ копия одной из строк «options»;
* {distractors} варианта (кроме верного) — правдоподобные дистракторы.
"""


def build_regenerate_prompt(
    *,
    question: str,
    options: list[str],
    answer: str,
    chunks: Iterable[RetrievedChunk],
    note: str = "",
    options_per_question: int = 4,
    forced_difficulty: Optional[str] = None,
) -> str:
    """Промпт для замены одного вопроса с учётом инструкции методиста."""
    context = format_context(chunks)
    opts = max(2, int(options_per_question))
    note_clean = (note or "").strip() or "(методист не оставил конкретного замечания)"
    review_clause = " (по своим причинам)" if not (note or "").strip() else ""
    current = "\n".join(f"- {o}" for o in options)
    instruction = _REGENERATE_INSTRUCTION.format(
        review_clause=review_clause,
        note=note_clean,
        question=question.strip(),
        current_options=current,
        answer=answer.strip(),
        opts=opts,
        distractors=opts - 1,
        options_example=_options_example(opts),
        difficulty_value=forced_difficulty or "",
    )
    return "\n\n".join([
        f"КОНТЕКСТ (фрагменты документов):\n\n{context}",
        f"ЗАДАЧА:\n{instruction}",
    ])


def build_expand_options_prompt(
    *,
    question: str,
    options: list[str],
    answer: str,
    target: int,
    chunks: Iterable[RetrievedChunk],
) -> str:
    """Промпт «дополни список options до target штук, не меняя вопрос/ответ»."""
    context = format_context(chunks)
    have = len(options)
    missing = max(0, target - have)
    current = "\n".join(f"- {o}" for o in options)
    existing_json = ", ".join(f'"{o}"' for o in options)
    return _EXPAND_OPTIONS_INSTRUCTION.format(
        target=int(target),
        have=have,
        missing=missing,
        question=question.strip(),
        current_options=current,
        answer=answer.strip(),
        context=context,
        existing_options_json=existing_json,
    )


def build_continuation_prompt(
    *,
    topic: str,
    chunks: Iterable[RetrievedChunk],
    existing_questions: list[str],
    n_more: int,
    options_per_question: int = 4,
) -> str:
    """Промпт для добора недостающих вопросов: модель видит уже
    сгенерированные формулировки и должна выдать только новые."""
    context = format_context(chunks)
    existing_count = len(existing_questions)
    existing_list = "\n".join(
        f"{i + 1}. {q}" for i, q in enumerate(existing_questions)
    )
    instruction = _CONTINUATION_INSTRUCTION.format(
        topic_clause=_topic_clause(topic),
        existing_count=existing_count,
        n_more=int(n_more),
        opts=max(2, int(options_per_question)),
        existing_questions_list=existing_list,
    )
    return "\n\n".join([
        f"КОНТЕКСТ (фрагменты документов):\n\n{context}",
        f"ЗАДАЧА:\n{instruction}",
    ])
