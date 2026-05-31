"""Маршруты Blueprint ``documents``.

Покрывают первый пользовательский сценарий из раздела 2.2 отчёта:
загрузка документа → отображение прогресса обработки → сводка по
проиндексированному корпусу.
"""
from __future__ import annotations

import logging
import threading
import time
import uuid
from pathlib import Path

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
from werkzeug.utils import secure_filename

from ...core.document_loader import is_supported
from ...core.ingest import IngestResult, ingest_file
from ...extensions import db
from ...models import (
    DIFFICULTY_BEGINNER,
    DIFFICULTY_CHOICES,
    DIFFICULTY_INTERMEDIATE,
    DIFFICULTY_LABELS,
    DIFFICULTY_NONE,
    DIFFICULTY_PROFESSIONAL,
    Document,
)
from ...services import get_active_profile, get_store
from . import bp
from .jobs import FileProgress, IngestJob, get_registry


logger = logging.getLogger(__name__)


@bp.get("/")
def index():
    documents = Document.query.order_by(Document.created_at.desc()).all()
    store = get_store()
    profile = get_active_profile()

    # Группировка по уровням сложности — для блока «по уровням».
    by_difficulty = {DIFFICULTY_NONE: 0, DIFFICULTY_BEGINNER: 0,
                     DIFFICULTY_INTERMEDIATE: 0, DIFFICULTY_PROFESSIONAL: 0}
    for d in documents:
        key = d.difficulty if d.difficulty in by_difficulty else DIFFICULTY_NONE
        by_difficulty[key] = by_difficulty.get(key, 0) + 1

    from ...services import get_llm_client, list_embedding_profiles
    from ...core.llm_jobs import get_llm_job_registry
    profiles = list_embedding_profiles()

    try:
        llm_models = get_llm_client().list_models_detailed()
    except Exception:  # noqa: BLE001
        llm_models = []

    for m in llm_models:
        m["size_human"] = _humanize_bytes(int(m.get("size_bytes") or 0))

    active_llm = current_app.config.get("OLLAMA_MODEL", "")
    llm_jobs = sorted(
        get_llm_job_registry().all(), key=lambda j: j.started_at, reverse=True,
    )[:10]

    return render_template(
        "upload.html",
        documents=documents,
        total_chunks=store.count(),
        by_difficulty=by_difficulty,
        difficulty_labels=DIFFICULTY_LABELS,
        difficulty_choices=DIFFICULTY_CHOICES,
        active_profile=profile.key,
        active_profile_label=profile.label,
        active_collection=profile.collection,
        embedding_profiles=profiles,
        llm_models=llm_models,
        active_llm=active_llm,
        llm_jobs=[j.to_dict() for j in llm_jobs],
    )


# ─── Эвристическое определение сложности по имени папки ──────────
# Названия подпапок из выборки пользователя (русский / английский) →
# каноническая метка. Используется как подсказка по умолчанию для
# поля «difficulty» при загрузке всей папки.
_DIFFICULTY_HEURISTICS: list[tuple[tuple[str, ...], str]] = [
    (("новичков", "beginner", "junior", "basic", "starter", "intro"), DIFFICULTY_BEGINNER),
    (("продвинутых", "продвинут", "intermediate", "middle"), DIFFICULTY_INTERMEDIATE),
    (("профи", "professional", "expert", "senior", "advanced"), DIFFICULTY_PROFESSIONAL),
]


def _detect_difficulty_by_name(text: str) -> str:
    text_lower = (text or "").lower()
    for keys, label in _DIFFICULTY_HEURISTICS:
        if any(k in text_lower for k in keys):
            return label
    return DIFFICULTY_NONE


@bp.post("/detect-difficulty")
def detect_difficulty():
    """Возвращает рекомендованную метку для имени папки/файла.

    Используется фронтендом: пользователь выбрал папку — UI отправляет
    сюда её имя, получает в ответе `Beginner`/`Intermediate`/...
    Никаких side-эффектов, чисто функция.
    """
    data = request.get_json(silent=True) or {}
    name = str(data.get("name") or "")
    return jsonify({"difficulty": _detect_difficulty_by_name(name)})


@bp.post("/upload")
def upload():
    files = request.files.getlist("files")
    files = [f for f in files if f and f.filename]
    if not files:
        return jsonify({"error": "Не выбран ни один файл."}), 400

    difficulty_raw = (request.form.get("difficulty") or "").strip()
    if difficulty_raw and difficulty_raw not in DIFFICULTY_CHOICES:
        difficulty_raw = DIFFICULTY_NONE

    saved: list[tuple[Path, str]] = []
    upload_dir = Path(current_app.config["UPLOAD_FOLDER"])
    upload_dir.mkdir(parents=True, exist_ok=True)

    skipped: list[str] = []

    for storage in files:
        original = storage.filename or "untitled"
        # При webkitdirectory браузер подставляет относительный путь —
        # берём только имя файла, чтобы избежать конфликтов на ФС.
        if "/" in original:
            original = original.rsplit("/", 1)[-1]
        if "\\" in original:
            original = original.rsplit("\\", 1)[-1]

        if not is_supported(original):
            skipped.append(original)
            continue

        safe_name = secure_filename(original) or "file"
        unique_name = f"{uuid.uuid4().hex[:8]}_{safe_name}"
        target = upload_dir / unique_name
        storage.save(str(target))
        saved.append((target, original))

    if not saved:
        return jsonify({
            "error": "В выбранных файлах нет поддерживаемых форматов "
                     "(PDF, DOCX, TXT). Проверьте содержимое папки."
        }), 400

    registry = get_registry()
    job = registry.create([orig for _, orig in saved])
    job.skipped = skipped  # type: ignore[attr-defined]

    profile = get_active_profile()
    cfg_snapshot = {
        "EMBEDDING_MODEL_PATH": profile.path,
        "EMBEDDING_BATCH_SIZE": current_app.config["EMBEDDING_BATCH_SIZE"],
        "CHUNK_SIZE": current_app.config["CHUNK_SIZE"],
        "CHUNK_OVERLAP": current_app.config["CHUNK_OVERLAP"],
        "CHROMA_DIR": current_app.config["CHROMA_DIR"],
        "CHROMA_COLLECTION": profile.collection,
        "DIFFICULTY": difficulty_raw,
    }
    flask_app = current_app._get_current_object()  # type: ignore[attr-defined]

    thread = threading.Thread(
        target=_run_ingest,
        args=(flask_app, job, saved, cfg_snapshot),
        daemon=True,
    )
    thread.start()

    return jsonify({"job_id": job.job_id, "skipped": skipped})


@bp.get("/status/<job_id>")
def status(job_id: str):
    job = get_registry().get(job_id)
    if job is None:
        abort(404)
    return jsonify(job.to_dict())


@bp.post("/reset")
def reset():
    """Полностью очистить корпус документов (БД + ChromaDB).

    Удобно для повторных экспериментов и демонстрации.
    """
    store = get_store()
    store.reset()
    Document.query.delete()
    db.session.commit()
    return redirect(url_for("documents.index"))


# ─── Управление эмбеддинг-профилями ──────────────────────────────


@bp.post("/embedding/switch")
def embedding_switch():
    """Сделать выбранный профиль активным.

    Документы и векторы старого профиля сохраняются — переключение
    обратно мгновенное, переиндексация не нужна. Если у нового
    профиля нет ни одного документа в его коллекции ChromaDB,
    пользователю нужно будет заново их загрузить (мы об этом
    сигнализируем во flash).
    """
    from ...services import get_registry, invalidate_caches_for_profile_change

    key = (request.form.get("profile") or "").strip()
    reg = get_registry()
    try:
        profile = reg.set_active_key(key)
    except (KeyError, ValueError) as exc:
        flash(str(exc), "error")
        return redirect(url_for("documents.index"))

    invalidate_caches_for_profile_change()
    store = get_store()
    chunks_in_collection = store.count()
    if chunks_in_collection == 0:
        flash(
            f"Профиль «{profile.label}» активен. В его коллекции пока 0 "
            "фрагментов — загрузите документы заново, чтобы они появились "
            "в поиске.",
            "warning",
        )
    else:
        flash(
            f"Профиль «{profile.label}» активен. В коллекции уже "
            f"{chunks_in_collection} фрагментов.",
            "success",
        )
    return redirect(url_for("documents.index"))


@bp.post("/embedding/upload")
def embedding_upload():
    """Загрузить и установить новую ONNX-модель эмбеддингов (ZIP-архив)."""
    from ...services import get_registry

    file = request.files.get("model_zip")
    if not file or not file.filename:
        flash("Не выбран ZIP-архив с моделью.", "error")
        return redirect(url_for("documents.index"))
    if not file.filename.lower().endswith(".zip"):
        flash("Ожидается ZIP-архив (.zip).", "error")
        return redirect(url_for("documents.index"))

    upload_dir = Path(current_app.config["UPLOAD_FOLDER"])
    upload_dir.mkdir(parents=True, exist_ok=True)
    safe_name = secure_filename(file.filename) or "model.zip"
    tmp_path = upload_dir / f"_model_{uuid.uuid4().hex[:8]}_{safe_name}"
    file.save(str(tmp_path))

    try:
        suggested = (request.form.get("name") or Path(safe_name).stem).strip()
        profile = get_registry().install_zip(tmp_path, suggested_name=suggested)
    except ValueError as exc:
        flash(f"Не удалось установить модель: {exc}", "error")
        return redirect(url_for("documents.index"))
    finally:
        try:
            tmp_path.unlink()
        except OSError:
            pass

    flash(
        f"Модель «{profile.label}» установлена. Чтобы начать ей пользоваться, "
        "переключите профиль в блоке «Эмбеддинги».",
        "success",
    )
    return redirect(url_for("documents.index"))


@bp.post("/embedding/remove")
def embedding_remove():
    """Удалить внешний (загруженный через UI) эмбеддинг-профиль."""
    from ...services import get_registry, invalidate_caches_for_profile_change

    key = (request.form.get("profile") or "").strip()
    try:
        get_registry().remove_profile(key)
    except (KeyError, ValueError, FileNotFoundError) as exc:
        flash(str(exc), "error")
        return redirect(url_for("documents.index"))

    invalidate_caches_for_profile_change()
    flash(f"Профиль «{key}» удалён.", "success")
    return redirect(url_for("documents.index"))


# ─── Управление LLM-моделями (Ollama) ────────────────────────────


def _humanize_bytes(b: int) -> str:
    if b <= 0:
        return "—"
    for unit in ("Б", "КБ", "МБ", "ГБ"):
        if b < 1024:
            return f"{b:.1f} {unit}" if unit != "Б" else f"{int(b)} {unit}"
        b = b / 1024
    return f"{b:.1f} ТБ"


@bp.post("/llm/pull")
def llm_pull():
    """Скачать модель из реестра Ollama в фоне.

    Принимает имя как в ``ollama pull`` (например, ``llama3.1:8b`` или
    ``saiga:latest``). Сама задача идёт в отдельном потоке, прогресс
    запрашивается через ``/llm/jobs/<id>``.
    """
    from ...core.llm_jobs import get_llm_job_registry
    from ...services import get_llm_client

    name = (request.form.get("name") or "").strip()
    if not name:
        flash("Не указано имя модели для скачивания.", "error")
        return redirect(url_for("documents.index"))

    # Базовая защита от опечаток: имя не должно содержать пробелов/слешей.
    if any(c.isspace() for c in name) or "\\" in name:
        flash("Имя модели не должно содержать пробелов/обратных слешей.", "error")
        return redirect(url_for("documents.index"))

    client = get_llm_client()
    job = get_llm_job_registry().create(kind="pull", target_name=name)

    def _runner():
        def _on_progress(status: str, ratio: float) -> None:
            job.status = status or job.status
            if ratio > 0:
                job.ratio = max(job.ratio, min(ratio, 0.99))

        try:
            result = client.pull(name, on_progress=_on_progress)
        except Exception as exc:  # noqa: BLE001
            result = {"ok": False, "error": str(exc)}
        job.error = None if result.get("ok") else (result.get("error") or "Неизвестная ошибка")
        job.ratio = 1.0
        job.status = "Готово" if result.get("ok") else "Ошибка"
        job.done = True
        job.finished_at = time.time()

    threading.Thread(target=_runner, daemon=True, name=f"llm-pull-{name}").start()
    flash(
        f"Запущена загрузка модели «{name}». Прогресс показывается в блоке "
        "«LLM-модели». После завершения модель появится в списке.",
        "info",
    )
    return redirect(url_for("documents.index") + f"#llm-job-{job.job_id}")


@bp.post("/llm/upload")
def llm_upload():
    """Загрузить GGUF-файл и зарегистрировать его как модель Ollama.

    Файл сохраняется в ``models/llm/<name>.gguf``, после чего через
    HTTP API Ollama создаётся модель с этим именем. Ollama должна
    быть запущена на той же машине.
    """
    from ...core.llm_jobs import get_llm_job_registry
    from ...services import get_llm_client

    file = request.files.get("gguf")
    raw_name = (request.form.get("name") or "").strip()
    if not file or not file.filename:
        flash("Не выбран GGUF-файл.", "error")
        return redirect(url_for("documents.index"))
    if not file.filename.lower().endswith(".gguf"):
        flash("Ожидается файл с расширением .gguf.", "error")
        return redirect(url_for("documents.index"))

    name = raw_name or Path(file.filename).stem
    # Нормализуем имя: оставляем только буквы/цифры/тире/подчёркивания и :tag
    import re
    if not re.match(r"^[a-zA-Z0-9._\-]+(:[a-zA-Z0-9._\-]+)?$", name):
        flash(
            "Некорректное имя модели. Разрешены латиница, цифры, точка, тире "
            "и двоеточие перед тегом (например: my-saiga:latest).",
            "error",
        )
        return redirect(url_for("documents.index"))

    llm_dir = Path(current_app.config["LLM_MODELS_DIR"])
    llm_dir.mkdir(parents=True, exist_ok=True)
    safe = secure_filename(file.filename) or "model.gguf"
    target_path = llm_dir / safe
    if target_path.exists():
        # Делаем имя уникальным, чтобы не затирать прежние веса.
        target_path = llm_dir / f"{uuid.uuid4().hex[:8]}_{safe}"
    file.save(str(target_path))
    logger.info("GGUF сохранён: %s (%d МБ)",
                target_path, target_path.stat().st_size // (1024 * 1024))

    client = get_llm_client()
    job = get_llm_job_registry().create(kind="create", target_name=name)
    job.status = "Регистрация в Ollama..."

    def _runner():
        try:
            result = client.create_from_gguf(
                name, str(target_path),
                on_progress=lambda s, r: (
                    setattr(job, "status", s or job.status),
                    setattr(job, "ratio", max(job.ratio, 0.5)),
                ),
            )
        except Exception as exc:  # noqa: BLE001
            result = {"ok": False, "error": str(exc)}
        job.error = None if result.get("ok") else (result.get("error") or "Неизвестная ошибка")
        job.ratio = 1.0
        job.status = "Готово" if result.get("ok") else "Ошибка"
        job.done = True
        job.finished_at = time.time()

    threading.Thread(target=_runner, daemon=True, name=f"llm-create-{name}").start()
    flash(
        f"GGUF загружен ({_humanize_bytes(target_path.stat().st_size)}). "
        f"Регистрируем как «{name}» в Ollama — прогресс ниже.",
        "info",
    )
    return redirect(url_for("documents.index") + f"#llm-job-{job.job_id}")


@bp.post("/llm/remove")
def llm_remove():
    """Удалить модель из Ollama (через `ollama rm`).

    Сам GGUF-файл (если был положен через /llm/upload) остаётся в
    ``models/llm/`` — его можно удалить вручную или повторно
    зарегистрировать.
    """
    from ...services import get_llm_client

    name = (request.form.get("name") or "").strip()
    if not name:
        flash("Не выбрана модель для удаления.", "error")
        return redirect(url_for("documents.index"))

    result = get_llm_client().delete(name)
    if not result.get("ok"):
        flash(f"Не удалось удалить «{name}»: {result.get('error')}", "error")
    else:
        flash(f"Модель «{name}» удалена из Ollama.", "success")
    return redirect(url_for("documents.index"))


@bp.get("/llm/jobs/<job_id>")
def llm_job_status(job_id: str):
    """JSON-статус фоновой задачи LLM."""
    from ...core.llm_jobs import get_llm_job_registry

    job = get_llm_job_registry().get(job_id)
    if job is None:
        abort(404)
    return jsonify(job.to_dict())


@bp.get("/llm/jobs")
def llm_jobs_index():
    """Список всех активных и завершённых LLM-задач (для отрисовки на странице)."""
    from ...core.llm_jobs import get_llm_job_registry

    jobs = sorted(
        get_llm_job_registry().all(),
        key=lambda j: j.started_at,
        reverse=True,
    )
    return jsonify([j.to_dict() for j in jobs[:20]])


def _run_ingest(
    flask_app,
    job: IngestJob,
    saved: list[tuple[Path, str]],
    cfg: dict,
) -> None:
    """Фоновое индексирование набора файлов."""
    from ...core.vector_store import get_vector_store

    store = get_vector_store(cfg["CHROMA_DIR"], cfg["CHROMA_COLLECTION"])
    total = max(1, len(saved))
    difficulty = cfg.get("DIFFICULTY", "") or ""

    with flask_app.app_context():
        for index, ((path, original), progress) in enumerate(zip(saved, job.files)):
            def _cb(stage: str, ratio: float, _p: FileProgress = progress) -> None:
                _p.stage = stage
                _p.ratio = ratio
                done_part = (index + ratio) / total
                job.overall_ratio = max(job.overall_ratio, done_part)

            try:
                result: IngestResult = ingest_file(
                    path=path,
                    original_name=original,
                    store=store,
                    embedding_model_path=cfg["EMBEDDING_MODEL_PATH"],
                    embedding_batch_size=cfg["EMBEDDING_BATCH_SIZE"],
                    chunk_size=cfg["CHUNK_SIZE"],
                    chunk_overlap=cfg["CHUNK_OVERLAP"],
                    difficulty=difficulty,
                    progress=_cb,
                )
            except Exception as exc:  # noqa: BLE001
                logger.exception("Ошибка фонового индексирования %s", original)
                progress.error = f"Внутренняя ошибка: {exc}"
                progress.stage = "Ошибка"
                progress.done = True
                continue

            progress.error = result.error
            progress.chunks_count = result.chunks_count
            progress.tokens_estimate = result.tokens_estimate
            progress.stage = "Ошибка" if result.error else "Готово"
            progress.ratio = 1.0
            progress.done = True

            if result.error is None:
                doc = Document(
                    filename=original,
                    stored_path=str(path),
                    extension=Path(original).suffix.lstrip(".").lower(),
                    size_bytes=path.stat().st_size if path.exists() else 0,
                    chunks_count=result.chunks_count,
                    tokens_estimate=result.tokens_estimate,
                    difficulty=difficulty,
                )
                db.session.add(doc)
                db.session.commit()

        job.overall_ratio = 1.0
        job.finished_at = time.time()
