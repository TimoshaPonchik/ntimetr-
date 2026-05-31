"""Подсистема оценки качества RAG-системы.

Реализует гибридный подход к измерению качества:

1. **Авто-генерация QA-набора** (``qa_generator.py``) — LLM
   формулирует вопросы по случайно выбранным чанкам корпуса. Эти
   чанки становятся «истинными источниками» для метрик
   ретриверa.
2. **IR-метрики** (``ir_metrics.py``) — Recall@k, Precision@k, MRR,
   nDCG@k, Hit Rate. Они проверяют, насколько хорошо retriever
   находит чанк-источник в топ-k результатов.
3. **RAGAS-метрики** (``ragas_metrics.py``) — Faithfulness, Context
   Relevance, Answer Relevance. Они оценивают качество генерации
   (соответствие ответа источнику и вопросу) через LLM-as-judge.
4. **Дополнительные метрики** (``extended_metrics.py``) — контур дипломной модели:
   Context Precision / Recall судьёй, entailment, дистракторы, распределение Блума,
   псевдо-IRT и прокси стоимости; не удаляют и не заменяют базовые IR/RAGAS.
5. **Runner** (``runner.py``) — связывает всё вместе и складывает
   результаты в структурированный объект для отчёта.

Все метрики и формулы описаны в README → раздел
«Оценка качества RAG-системы».
"""
from .runner import EvaluationConfig, EvaluationReport, run_evaluation

__all__ = ["EvaluationConfig", "EvaluationReport", "run_evaluation"]
