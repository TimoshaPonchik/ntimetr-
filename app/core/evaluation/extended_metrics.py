"""Дополнительные метрики оценки RAG по контуру дипломной спецификации.

Реализованы надстройки над базовым IR + RAGAS из runner.py (ничего там не удаляется):
  • Context Precision / Context Recall — в reference-light постановке через LLM-судью;
  • Answer correctness — опора эталонного ответа на найденный контекст и «утечки» дистракторов;
  • Distractor quality — правдоподобие альтернатив при сохранении неверности;
  • Bloom — распределение уровней когнитивной сложности вопроса (прогноз судьи);
  • Format compliance — доля успешно распарсенных JSON при генерации QA;
  • Псевдо-IRT — прогноз трудности и различения без реальных ответов экзаменуемых;
  • Операционные прокси — число LLM-вызовов оценки, средняя задержка на пару.

Все оценки 0..1, кроме явно помеченных; в отчёте есть поле ``methodological_note``
для ссылки на ограничения в дипломе.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable, List, Optional

from ..llm_client import ChatMessage, LLMError, OllamaClient
from ..vector_store import RetrievedChunk
from .jsonutil import extract_json_object
from .qa_generator import QAExample


logger = logging.getLogger(__name__)

_JUDGE = (
    "Ты строгий методист и судья качества RAG-тестов. "
    "Отвечай ТОЛЬКО валидным JSON без пояснений."
)


@dataclass
class ExtendedMetrics:
    context_precision_llm_mean: float = 0.0
    context_recall_llm_mean: float = 0.0
    answer_entailment_mean: float = 0.0
    distractor_leak_rate_mean: float = 0.0
    distractor_quality_mean: float = 0.0
    bloom_distribution: dict[str, float] = field(default_factory=dict)
    format_compliance_rate: float = 0.0
    qa_chunks_tried: int = 0
    qa_json_parsed_ok: int = 0
    qa_mc_complete: int = 0
    llm_judge_calls: int = 0
    latency_mean_per_qa_sec: float = 0.0
    cost_proxy_units: float = 0.0
    pseudo_irt_b_mean: float = 0.0
    pseudo_irt_a_mean: float = 0.0
    methodological_note: str = ""

    def to_dict(self) -> dict:
        return {
            "context_precision_llm_mean": round(self.context_precision_llm_mean, 4),
            "context_recall_llm_mean": round(self.context_recall_llm_mean, 4),
            "answer_entailment_mean": round(self.answer_entailment_mean, 4),
            "distractor_leak_rate_mean": round(self.distractor_leak_rate_mean, 4),
            "distractor_quality_mean": round(self.distractor_quality_mean, 4),
            "bloom_distribution": {k: round(v, 4) for k, v in self.bloom_distribution.items()},
            "format_compliance_rate": round(self.format_compliance_rate, 4),
            "qa_chunks_tried": self.qa_chunks_tried,
            "qa_json_parsed_ok": self.qa_json_parsed_ok,
            "qa_mc_complete": self.qa_mc_complete,
            "llm_judge_calls": self.llm_judge_calls,
            "latency_mean_per_qa_sec": round(self.latency_mean_per_qa_sec, 4),
            "cost_proxy_units": round(self.cost_proxy_units, 4),
            "pseudo_irt_b_mean": round(self.pseudo_irt_b_mean, 4),
            "pseudo_irt_a_mean": round(self.pseudo_irt_a_mean, 4),
            "methodological_note": self.methodological_note,
        }


def _chat_json(llm: OllamaClient, user_prompt: str, *, counter: list[int]) -> dict | None:
    counter[0] += 1
    try:
        raw = llm.chat(
            [ChatMessage(role="system", content=_JUDGE), ChatMessage(role="user", content=user_prompt)],
            temperature=0.0,
        )
    except LLMError as exc:
        logger.warning("extended judge: %s", exc)
        return None
    return extract_json_object(raw)


def _score01(data: dict | None, key: str = "score") -> float:
    if not data:
        return 0.0
    try:
        s = float(data.get(key, 0.0))
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, s))


def _bool_frac(data: dict | None, key: str) -> float:
    if not data or key not in data:
        return 0.0
    v = data[key]
    if isinstance(v, bool):
        return 1.0 if v else 0.0
    if isinstance(v, (int, float)):
        return 1.0 if v else 0.0
    if isinstance(v, str):
        return 1.0 if v.strip().lower() in ("true", "1", "yes", "да") else 0.0
    return 0.0


_BLOOM_LEVELS = ("remember", "understand", "apply", "analyze", "evaluate", "create")


def compute_extended_metrics(
    *,
    llm: OllamaClient,
    examples: List[tuple[QAExample, List[RetrievedChunk]]],
    qa_stats: dict,
    total_eval_duration_sec: float,
    n_qa_pairs_valid: int,
    on_progress: Optional[Callable[[str, float], None]] = None,
) -> ExtendedMetrics:
    """``examples`` — пары (QA, список retrieved из того же запроса, что и IR)."""
    note = (
        "Псевдо-IRT (b̂, â) и LLM-оценки не заменяют классическую калибровку IRT по ответам "
        "экзаменуемых. Context Precision/Recall здесь — reference-light с одним эталонным "
        "чанком и судьёй-LLM, что родственно, но не тождественно RAGAS на полных размеченных корпусах."
    )
    out = ExtendedMetrics(methodological_note=note)
    calls = [0]
    n = len(examples)

    # --- Format compliance из статистики QA-генератора (даже если судья не запускался) ---
    tried = int(qa_stats.get("chunks_tried", 0) or 0)
    ok = int(qa_stats.get("json_parsed_ok", 0) or 0)
    out.qa_chunks_tried = tried
    out.qa_json_parsed_ok = ok
    out.format_compliance_rate = (ok / tried) if tried else 0.0
    out.qa_mc_complete = int(qa_stats.get("mc_complete", 0) or 0)

    if n == 0:
        note2 = " LLM-блок судьи не запускался (extended_subset = 0 или нет пар)."
        out.methodological_note = (note + note2).strip()
        out.latency_mean_per_qa_sec = total_eval_duration_sec / max(1, n_qa_pairs_valid)
        out.cost_proxy_units = out.llm_judge_calls * 1.0 + total_eval_duration_sec * 0.02
        return out

    cp_sum = cr_sum = ent_sum = leak_sum = dq_sum = 0.0
    leak_n = 0
    b_hat_sum = 0.0
    a_hat_sum = 0.0
    bloom_counts = {lev: 0 for lev in _BLOOM_LEVELS}
    bloom_other = 0

    total_steps = max(1, n * 10)
    step = 0

    def _prog(msg: str) -> None:
        nonlocal step
        step += 1
        if on_progress:
            on_progress(msg, min(1.0, step / total_steps))

    for qa, retrieved in examples:
        gold_ctx = (qa.context or "")[:2800]
        retr_ctx = "\n\n".join((c.text or "")[:1200] for c in retrieved[:6])[:4000]

        qtext = qa.question[:800]
        exp = qa.expected_answer[:900]

        # Context Precision: доля найденных фрагментов, полезных для вопроса (LLM-as-judge)
        rel_bits: list[float] = []
        slice_r = retrieved[: min(6, len(retrieved))] if retrieved else []
        for idx, ch in enumerate(slice_r):
            snippet = (ch.text or "")[:900]
            data = _chat_json(
                llm,
                f"ВОПРОС: {qtext}\n\nФРАГМЕНТ-{idx + 1}:\n'''{snippet}'''\n\n"
                "Этот фрагмент реально помогает ответить на вопрос?\n"
                'Верни JSON: {{"relevant": true/false}}',
                counter=calls,
            )
            rel_bits.append(_bool_frac(data, "relevant"))
        cp_sum += sum(rel_bits) / max(1, len(rel_bits)) if rel_bits else 0.0
        _prog("Context precision (LLM)")

        # Context Recall (light): покрытие эталонного короткого ответа контекстом retrieval vs gold
        data = _chat_json(
            llm,
            f"ЭТАЛОННЫЙ КОНТЕКСТ (истина из корпуса):\n'''{gold_ctx}'''\n\n"
            f"ЭТАЛОННЫЙ ОТВЕТ: '''{exp}'''\n\n"
            f"НАЙДЕННЫЙ КОНТЕКСТ RETRIEVAL:\n'''{retr_ctx}'''\n\n"
            "Оцени, какая доля смысла эталонного ответа подтверждается или явно следует "
            "из НАЙДЕННОГО контекста (не из эталонного текста напрямую). "
            "Верни JSON: {\"score\": число от 0 до 1}.",
            counter=calls,
        )
        cr_sum += _score01(data)
        _prog("Context recall proxy")

        # Answer entailment эталона к найденному контексту
        data = _chat_json(
            llm,
            f"ВОПРОС: {qtext}\n\nКОНТЕКСТ (retrieval):\n'''{retr_ctx}'''\n\n"
            f"ЭТАЛОННЫЙ ПРАВИЛЬНЫЙ ОТВЕТ: '''{exp}'''\n\n"
            "Вся ли ключевая информация из эталонного ответа строго выводима из этого контекста "
            "(без додумывания)? Верни JSON {\"score\": 0..1}. "
            "0 если есть недоказанные факты, 1 если полностью доказуем.",
            counter=calls,
        )
        ent_sum += _score01(data)
        _prog("Answer entailment")

        # Дистракторы + «утечки» + качество
        opts = [o.strip() for o in (qa.options or []) if (o or "").strip()]
        correct = (qa.expected_answer or "").strip()
        wrong = [o for o in opts if o and o != correct]
        if len(opts) >= 3 and correct in opts and wrong:
            leaks = 0
            for d in wrong[:4]:
                data = _chat_json(
                    llm,
                    f"КОНТЕКСТ:\n'''{retr_ctx}'''\n\nВОПРОС: {qtext}\n\nВАРИАНТ: '''{d[:500]}'''\n\n"
                    "Можно ли считать этот вариант правдоподобным ПРАВИЛЬНЫМ ответом, "
                    "опираясь только на контекст (даже если вне контекста он мог бы быть неверным)?\n"
                    'Верни JSON: {{"could_be_correct_from_context": true/false}}',
                    counter=calls,
                )
                if _bool_frac(data, "could_be_correct_from_context") >= 0.5:
                    leaks += 1
            leak_sum += leaks / max(1, len(wrong[:4]))
            leak_n += 1

            data = _chat_json(
                llm,
                f"ВОПРОС: {qtext}\nПРАВИЛЬНЫЙ ОТВЕТ: '''{correct}'''\n"
                f"НЕВЕРНЫЕ ВАРИАНТЫ: {wrong[:4]!r}\nКОНТЕКСТ:\n'''{retr_ctx[:2000]}'''\n\n"
                "Оцени качество дистракторов: звучат правдоподобно, но не дублируют правильный ответ "
                "и не очевидно неверны глупостью. Верни JSON {\"score\": 0..1}.",
                counter=calls,
            )
            dq_sum += _score01(data)
        _prog("Дистракторы / Bloom-prep")

        # Bloom (один уровень)
        data = _chat_json(
            llm,
            f"ВОПРОС ДЛЯ ТЕСТА:\n'{qtext}'\n\n"
            "Выбери ОДИН доминирующий уровень таксономии Блума (латиницей, нижний регистр): "
            "remember | understand | apply | analyze | evaluate | create .\n"
            'JSON: {"level":"remember", "confidence": 0..1}',
            counter=calls,
        )
        if data:
            lev = str(data.get("level", "")).strip().lower()
            if lev in bloom_counts:
                bloom_counts[lev] += 1
            else:
                bloom_other += 1
        _prog("Bloom taxonomy")

        # Псевдо-IRT â, b̂ (без данных ответов экзаменуемых)
        data_b = _chat_json(
            llm,
            f"ВОПРОС: {qtext}\n\nНасколько задание сложно для типичного студента бакалавриата?\n"
            "Верни JSON с целым полем difficulty от 1 (очень легко) до 5 (очень сложно).",
            counter=calls,
        )
        data_a = _chat_json(
            llm,
            f"ВОПРОС: {qtext}\n\n"
            "Насколько это задание В РАЗРЕЗЕ ОДИНАКОВОГО КОНТЕКСТА различает подготовленного "
            "и неподготовленного (дискриминативность)? Верни JSON {\"discrimination\": 0..1}.",
            counter=calls,
        )
        if data_b:
            try:
                d = int(data_b.get("difficulty", 3))
            except (TypeError, ValueError):
                d = 3
            d = max(1, min(5, d))
            b_hat_sum += (d - 3) * 0.6
        else:
            b_hat_sum += 0.0
        if data_a:
            a_hat_sum += _score01(data_a, "discrimination")
        _prog("Pseudo-IRT")

    out.context_precision_llm_mean = cp_sum / n
    out.context_recall_llm_mean = cr_sum / n
    out.answer_entailment_mean = ent_sum / n
    out.distractor_leak_rate_mean = leak_sum / leak_n if leak_n else 0.0
    out.distractor_quality_mean = dq_sum / leak_n if leak_n else 0.0

    tot_bloom = float(sum(bloom_counts.values()) + bloom_other)
    if tot_bloom > 0:
        out.bloom_distribution = {lev: bloom_counts[lev] / tot_bloom for lev in _BLOOM_LEVELS}
        out.bloom_distribution["_other_or_parse"] = bloom_other / tot_bloom
    else:
        out.bloom_distribution = {}

    out.llm_judge_calls = calls[0]
    out.latency_mean_per_qa_sec = total_eval_duration_sec / max(1, n_qa_pairs_valid)
    # «Стоимость» как прокси: условные единицы (вызовы судьи + время)
    out.cost_proxy_units = out.llm_judge_calls * 1.0 + total_eval_duration_sec * 0.02
    out.pseudo_irt_b_mean = b_hat_sum / n
    out.pseudo_irt_a_mean = a_hat_sum / n

    return out
