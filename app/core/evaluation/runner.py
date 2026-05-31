"""Точка входа в оценку RAG-системы.

1. Сгенерировать N синтетических QA (с 4 вариантами при успехе LLM).
2. Запустить retriever → IR-метрики (chunk_id источника vs top-k).
3. RAGAS-подмножество (faithfulness, context relevance, answer relevance).
4. Дополнительный «дипломный» блок: Context Precision/Recall судьёй, entailment,
   дистракторы, Bloom, псевдо-IRT, прокси стоимости и format compliance.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional

from ..llm_client import ChatMessage, LLMError, OllamaClient
from ..vector_store import RetrievedChunk, VectorStore
from .. import embeddings as emb
from .extended_metrics import ExtendedMetrics, compute_extended_metrics
from .ir_metrics import IRMetrics, aggregate_ir_metrics
from .qa_generator import QAExample, generate_qa_set
from .ragas_metrics import RAGASScores, _Example, score_ragas


logger = logging.getLogger(__name__)


@dataclass
class EvaluationConfig:
    """Параметры запуска оценки."""

    n_qa_pairs: int = 10
    top_k: int = 5
    similarity_threshold: float = 0.0
    ragas_subset: int = 5
    extended_subset: int = 8  # 0 — не считать расширенный блок (много LLM)
    judge_max_chars: int = 3000
    random_seed: Optional[int] = None


@dataclass
class EvaluationReport:
    """Итоговый отчёт об оценке."""

    config: EvaluationConfig
    ir: IRMetrics
    ragas: RAGASScores
    extended: Optional[ExtendedMetrics] = None  # может быть None при пустом QA-сете
    examples: List[dict] = field(default_factory=list)
    duration_seconds: float = 0.0
    errors: List[str] = field(default_factory=list)
    qa_stats: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = {
            "config": {
                "n_qa_pairs": self.config.n_qa_pairs,
                "top_k": self.config.top_k,
                "ragas_subset": self.config.ragas_subset,
                "extended_subset": self.config.extended_subset,
            },
            "ir": self.ir.to_dict(),
            "ragas": self.ragas.to_dict(),
            "examples": self.examples[:50],
            "duration_seconds": round(self.duration_seconds, 2),
            "errors": self.errors[:20],
            "qa_stats": dict(self.qa_stats),
        }
        if self.extended is not None:
            d["extended"] = self.extended.to_dict()
        return d


_ANSWER_PROMPT = """Ты отвечаешь на вопрос, опираясь ТОЛЬКО на приведённый контекст.
Если ответа в контексте нет — честно напиши «В контексте нет ответа».

КОНТЕКСТ:
\"\"\"
{context}
\"\"\"

ВОПРОС: {question}

ОТВЕТ:"""


def _generate_answer(llm: OllamaClient, *, question: str, context: str) -> str:
    try:
        raw = llm.chat(
            [
                ChatMessage(role="system", content=(
                    "Ты отвечаешь точно и кратко, опираясь только на приведённый контекст."
                )),
                ChatMessage(role="user", content=_ANSWER_PROMPT.format(
                    question=question, context=context[:3000],
                )),
            ],
            temperature=0.0,
        )
    except LLMError as exc:
        logger.warning("answer generation failed: %s", exc)
        return ""
    return (raw or "").strip()


ProgressCallback = Callable[[str, float], None]


def run_evaluation(
    *,
    config: EvaluationConfig,
    llm: OllamaClient,
    store: VectorStore,
    embedding_model_path: str,
    on_progress: Optional[ProgressCallback] = None,
) -> EvaluationReport:
    started = time.monotonic()
    errors: List[str] = []

    def _progress(stage: str, ratio: float) -> None:
        if on_progress:
            try:
                on_progress(stage, max(0.0, min(1.0, ratio)))
            except Exception:  # noqa: BLE001
                pass

    _progress("Сбор QA-пар", 0.02)
    qa_set, qa_stats = generate_qa_set(
        llm=llm,
        store=store,
        n=config.n_qa_pairs,
        on_progress=lambda s, r: _progress(s, 0.02 + r * 0.18),
    )

    if not qa_set:
        errors.append("Не удалось сгенерировать ни одной QA-пары.")
        return EvaluationReport(
            config=config,
            ir=IRMetrics(0.0, 0.0, 0.0, 0.0, 0.0, config.top_k, 0),
            ragas=RAGASScores(0.0, 0.0, 0.0, 0),
            extended=None,
            qa_stats=qa_stats,
            errors=errors,
            duration_seconds=time.monotonic() - started,
        )

    _progress("Поиск ретривером", 0.22)
    ir_examples: List[tuple[list[str], set[str]]] = []
    rag_inputs: List[_Example] = []
    per_query: List[dict] = []
    detailed_for_ext: List[tuple[QAExample, List[RetrievedChunk]]] = []

    ntot = len(qa_set)
    for i, qa in enumerate(qa_set, start=1):
        try:
            vec = emb.encode_query(qa.question, model_path=embedding_model_path)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"encode_query failed: {exc}")
            continue
        retrieved = store.query(
            vec,
            top_k=config.top_k,
            similarity_threshold=config.similarity_threshold,
        )
        predicted_ids = [c.chunk_id for c in retrieved]
        ir_examples.append((predicted_ids, {qa.source_chunk_id}))
        detailed_for_ext.append((qa, list(retrieved)))

        row = {
            "question": qa.question,
            "expected_chunk_id": qa.source_chunk_id,
            "expected_source": f"{qa.source_file}" + (f", стр. {qa.source_page}" if qa.source_page else ""),
            "predicted_chunk_ids": predicted_ids,
            "hit": qa.source_chunk_id in predicted_ids,
            "has_mc_options": len(qa.options) == 4,
        }
        per_query.append(row)

        if len(rag_inputs) < config.ragas_subset and retrieved:
            top_text = "\n\n".join(c.text for c in retrieved[: min(3, config.top_k)])
            answer = _generate_answer(llm, question=qa.question, context=top_text)
            rag_inputs.append(_Example(
                question=qa.question,
                expected_answer=qa.expected_answer,
                context=top_text,
                generated_answer=answer,
            ))
        _progress(f"IR {i}/{ntot}", 0.22 + 0.18 * i / ntot)

    ir_metrics = aggregate_ir_metrics(ir_examples, k=config.top_k)

    _progress("RAGAS-блок", 0.42)
    if config.ragas_subset > 0 and rag_inputs:
        # score_ragas передаёт sub в [~0.5, 1.0]; мапим в наш общий шкаляр 0.42→0.68
        def _rag_prog(s: str, r_inner: float) -> None:
            r01 = max(0.0, min(1.0, (float(r_inner) - 0.5) * 2.0))
            _progress(s, 0.42 + 0.26 * r01)

        ragas_scores = score_ragas(llm=llm, examples=rag_inputs, on_progress=_rag_prog)
    else:
        ragas_scores = RAGASScores(0.0, 0.0, 0.0, len(rag_inputs))

    extended: ExtendedMetrics
    if config.extended_subset > 0:
        lim = min(config.extended_subset, len(detailed_for_ext))
        ext_slice = detailed_for_ext[:lim]
        _progress(f"Дополнительные метрики (дипломный контур): {lim} пар", 0.68)

        def _ext_prog(s: str, sub: float) -> None:
            _progress(s, 0.68 + 0.31 * float(sub))

        dt = time.monotonic() - started
        extended = compute_extended_metrics(
            llm=llm,
            examples=ext_slice,
            qa_stats=qa_stats,
            total_eval_duration_sec=dt,
            n_qa_pairs_valid=len(qa_set),
            on_progress=_ext_prog,
        )
    else:
        dt = time.monotonic() - started
        extended = compute_extended_metrics(
            llm=llm,
            examples=[],
            qa_stats=qa_stats,
            total_eval_duration_sec=dt,
            n_qa_pairs_valid=len(qa_set),
            on_progress=None,
        )

    _progress("Готово", 1.0)
    return EvaluationReport(
        config=config,
        ir=ir_metrics,
        ragas=ragas_scores,
        extended=extended,
        examples=per_query[:50],
        errors=errors,
        duration_seconds=time.monotonic() - started,
        qa_stats=qa_stats,
    )
