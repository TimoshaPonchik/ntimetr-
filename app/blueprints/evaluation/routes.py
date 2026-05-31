"""Маршруты Blueprint ``evaluation``."""
from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Optional

from flask import (
    abort,
    current_app,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    url_for,
)

from ...core.evaluation import EvaluationConfig, run_evaluation
from ...services import get_active_profile, get_llm_client, get_store
from . import bp


logger = logging.getLogger(__name__)


# ─── Лёгкий in-memory реестр запусков ────────────────────────────


@dataclass
class EvalJob:
    job_id: str
    status: str = "Запуск..."
    ratio: float = 0.0
    done: bool = False
    error: Optional[str] = None
    report: Optional[dict] = None
    started_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None
    config: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


_JOBS: dict[str, EvalJob] = {}
_LOCK = threading.Lock()


def _create_job(cfg: EvaluationConfig) -> EvalJob:
    job = EvalJob(
        job_id=uuid.uuid4().hex[:12],
        config={
            "n_qa_pairs": cfg.n_qa_pairs,
            "top_k": cfg.top_k,
            "ragas_subset": cfg.ragas_subset,
            "extended_subset": cfg.extended_subset,
        },
    )
    with _LOCK:
        _JOBS[job.job_id] = job
    return job


def _get_job(job_id: str) -> Optional[EvalJob]:
    with _LOCK:
        return _JOBS.get(job_id)


def _list_jobs() -> list[EvalJob]:
    with _LOCK:
        return list(_JOBS.values())


# ─── Маршруты ────────────────────────────────────────────────────


@bp.get("/")
def index():
    """Страница «Оценка качества RAG» — форма + список запусков."""
    jobs = sorted(_list_jobs(), key=lambda j: j.started_at, reverse=True)
    profile = None
    try:
        profile = get_active_profile()
    except Exception:  # noqa: BLE001
        pass
    store_count = 0
    try:
        store_count = get_store().count()
    except Exception:  # noqa: BLE001
        pass
    return render_template(
        "evaluation_index.html",
        jobs=[j.to_dict() for j in jobs[:20]],
        embedding_label=getattr(profile, "label", "—"),
        store_count=store_count,
        llm_model=current_app.config.get("OLLAMA_MODEL", ""),
    )


@bp.post("/run")
def run():
    def _int(name: str, default: int, lo: int, hi: int) -> int:
        try:
            v = int(request.form.get(name, default))
        except (TypeError, ValueError):
            v = default
        return max(lo, min(hi, v))

    n_qa = _int("n_qa_pairs", 10, 1, 100)
    cfg = EvaluationConfig(
        n_qa_pairs=n_qa,
        top_k=_int("top_k", 5, 1, 20),
        ragas_subset=_int("ragas_subset", 5, 0, 50),
        extended_subset=_int("extended_subset", min(n_qa, 8), 0, 50),
    )

    try:
        if get_store().count() == 0:
            flash("Сначала загрузите хотя бы один документ.", "error")
            return redirect(url_for("evaluation.index"))
    except Exception as exc:  # noqa: BLE001
        flash(f"Не удалось обратиться к векторному хранилищу: {exc}", "error")
        return redirect(url_for("evaluation.index"))

    job = _create_job(cfg)

    # Захватываем приложение / профиль / клиента в текущем контексте,
    # потому что фоновый поток ничего этого не знает.
    app = current_app._get_current_object()  # type: ignore[attr-defined]
    profile = get_active_profile()
    llm = get_llm_client()
    store = get_store()

    def _runner():
        def _progress(stage: str, ratio: float) -> None:
            job.status = stage
            job.ratio = max(job.ratio, min(0.99, float(ratio)))

        with app.app_context():
            try:
                report = run_evaluation(
                    config=cfg,
                    llm=llm,
                    store=store,
                    embedding_model_path=profile.path,
                    on_progress=_progress,
                )
                job.report = report.to_dict()
                job.error = None
            except Exception as exc:  # noqa: BLE001
                logger.exception("evaluation failed")
                job.error = str(exc)
        job.ratio = 1.0
        job.status = "Готово" if not job.error else "Ошибка"
        job.done = True
        job.finished_at = time.time()

    threading.Thread(target=_runner, daemon=True, name=f"eval-{job.job_id}").start()
    flash(
        f"Запущена оценка ({cfg.n_qa_pairs} QA-пар, top-{cfg.top_k}, "
        f"RAGAS на {cfg.ragas_subset}, расширенный блок на {cfg.extended_subset}). "
        "Это займёт несколько минут.",
        "info",
    )
    return redirect(url_for("evaluation.show", job_id=job.job_id))


@bp.get("/jobs/<job_id>")
def status(job_id: str):
    """JSON-статус оценки (для поллера)."""
    job = _get_job(job_id)
    if not job:
        abort(404)
    return jsonify(job.to_dict())


@bp.get("/<job_id>")
def show(job_id: str):
    """Страница с результатами/прогрессом конкретной оценки."""
    job = _get_job(job_id)
    if not job:
        abort(404)
    return render_template("evaluation_show.html", job=job.to_dict())
