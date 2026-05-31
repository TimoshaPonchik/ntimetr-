"""LLM-as-judge оценки качества генерации.

Реализованы три метрики из RAGAS-подхода (упрощённые, без внешнего
сервиса — судья тот же локальный LLM, что и генератор):

* **Faithfulness** — насколько сгенерированный ответ опирается ТОЛЬКО
  на предоставленный контекст. Оценка: доля «подтверждённых
  контекстом» утверждений ответа.

* **Context Relevance** — насколько найденный контекст релевантен
  вопросу пользователя. Шкала 0..1, оценивает судья.

* **Answer Relevance** — насколько сгенерированный ответ отвечает на
  заданный вопрос (без учёта правды). Шкала 0..1.

Это упрощение оригинальных RAGAS-метрик, но логика та же:
LLM-судья оценивает пары (контекст, вопрос, ответ). Подходит для
демонстрации в дипломе. Для серьёзного сравнения рекомендуется
использовать модель более крупного класса в качестве судьи.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import List

from ..llm_client import ChatMessage, LLMError, OllamaClient


logger = logging.getLogger(__name__)


@dataclass
class RAGASScores:
    faithfulness: float
    context_relevance: float
    answer_relevance: float
    n_examples: int

    def to_dict(self) -> dict:
        return {
            "faithfulness": round(self.faithfulness, 4),
            "context_relevance": round(self.context_relevance, 4),
            "answer_relevance": round(self.answer_relevance, 4),
            "n_examples": self.n_examples,
        }


_JUDGE_SYSTEM = (
    "Ты строгий и беспристрастный судья качества ответов RAG-системы. "
    "Возвращай ТОЛЬКО валидный JSON без пояснений."
)


_FAITHFULNESS_PROMPT = """Оцени, насколько ответ опирается ТОЛЬКО на приведённый контекст.
Если в ответе есть утверждения, которых нет (или которые противоречат)
контексту — считай их «не подтверждёнными».

КОНТЕКСТ:
\"\"\"
{context}
\"\"\"

ОТВЕТ СИСТЕМЫ:
\"\"\"
{answer}
\"\"\"

Сначала мысленно разбей ответ на отдельные утверждения. Затем верни JSON:
{{"supported_claims": N, "total_claims": M, "score": <число от 0 до 1>}}
Score = supported_claims / total_claims (если total_claims=0, верни 0)."""


_CONTEXT_RELEVANCE_PROMPT = """Оцени, насколько найденный контекст релевантен вопросу.
Учитывай: достаточно ли в контексте информации, чтобы ответить на вопрос,
и нет ли там лишнего, не относящегося к делу.

ВОПРОС:
{question}

КОНТЕКСТ:
\"\"\"
{context}
\"\"\"

Верни JSON: {{"score": <число от 0 до 1>}}, где
1.0 — контекст полностью отвечает на вопрос,
0.5 — частично/с лишним,
0.0 — не относится к вопросу."""


_ANSWER_RELEVANCE_PROMPT = """Оцени, насколько ответ системы по форме отвечает на вопрос
(вне зависимости от того, правильный он или нет).

ВОПРОС:
{question}

ОТВЕТ СИСТЕМЫ:
{answer}

Верни JSON: {{"score": <число от 0 до 1>}}.
1.0 — это прямой и чёткий ответ на вопрос;
0.5 — ответ частично затрагивает тему;
0.0 — ответ не имеет отношения к вопросу."""


def _extract_json_object(raw: str) -> dict | None:
    """Достать первый JSON-объект из ответа LLM (даже из шумного)."""
    m = re.search(r"\{[\s\S]*\}", raw)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        # Попробуем чистый «жадный» с обрезкой до последней «}»
        text = m.group(0)
        try:
            return json.loads(text[: text.rindex("}") + 1])
        except (ValueError, json.JSONDecodeError):
            return None


def _judge_single(llm: OllamaClient, prompt: str) -> float:
    """Спросить LLM-судью один раз и достать ``score`` из JSON."""
    try:
        raw = llm.chat(
            [
                ChatMessage(role="system", content=_JUDGE_SYSTEM),
                ChatMessage(role="user", content=prompt),
            ],
            temperature=0.0,
        )
    except LLMError as exc:
        logger.warning("RAGAS judge failed: %s", exc)
        return 0.0
    data = _extract_json_object(raw)
    if not data:
        return 0.0
    try:
        s = float(data.get("score", 0.0))
    except (TypeError, ValueError):
        return 0.0
    if s < 0.0:
        s = 0.0
    if s > 1.0:
        s = 1.0
    return s


@dataclass
class _Example:
    question: str
    expected_answer: str
    context: str
    generated_answer: str


def score_ragas(
    *,
    llm: OllamaClient,
    examples: List[_Example],
    on_progress=None,
) -> RAGASScores:
    if not examples:
        return RAGASScores(0.0, 0.0, 0.0, 0)

    f_sum = c_sum = a_sum = 0.0
    n = 0
    total = len(examples) * 3
    step = 0
    for ex in examples:
        n += 1
        f = _judge_single(llm, _FAITHFULNESS_PROMPT.format(context=ex.context[:3000], answer=ex.generated_answer[:1000]))
        step += 1
        if on_progress:
            on_progress(f"Faithfulness {n}/{len(examples)}", 0.5 + 0.5 * step / total)
        c = _judge_single(llm, _CONTEXT_RELEVANCE_PROMPT.format(question=ex.question, context=ex.context[:3000]))
        step += 1
        if on_progress:
            on_progress(f"Context relevance {n}/{len(examples)}", 0.5 + 0.5 * step / total)
        a = _judge_single(llm, _ANSWER_RELEVANCE_PROMPT.format(question=ex.question, answer=ex.generated_answer[:1000]))
        step += 1
        if on_progress:
            on_progress(f"Answer relevance {n}/{len(examples)}", 0.5 + 0.5 * step / total)
        f_sum += f
        c_sum += c
        a_sum += a

    return RAGASScores(
        faithfulness=f_sum / n,
        context_relevance=c_sum / n,
        answer_relevance=a_sum / n,
        n_examples=n,
    )
