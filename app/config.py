"""Конфигурация приложения.

Все параметры читаются из переменных окружения с разумными значениями
по умолчанию. Числовые параметры RAG-конвейера (top_k, threshold,
chunk_size, overlap) соответствуют значениям, описанным в отчёте
(разделы 1.1 и 3.2).

Стек прототипа полностью локальный: эмбеддинги через ONNX Runtime
(модель ``intfloat/multilingual-e5-large`` в папке ``./multilingual``),
LLM — через локальный сервер Ollama.
"""
from __future__ import annotations

import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
CHROMA_DIR = DATA_DIR / "chroma"
TEST_LIBRARY_DIR = DATA_DIR / "test_library"
DB_PATH = DATA_DIR / "app.db"
# Папка для динамически устанавливаемых через UI моделей.
# embeddings/ — ONNX-модели эмбеддингов (распакованные из ZIP),
# llm/        — GGUF-файлы LLM, которые регистрируются в Ollama.
MODELS_DIR = BASE_DIR / "models" / "embeddings"
LLM_MODELS_DIR = BASE_DIR / "models" / "llm"

# ─── Профили эмбеддингов ───────────────────────────────────────
# Каждый профиль — отдельная ONNX-модель в собственной папке. Каждый
# профиль использует отдельную коллекцию ChromaDB, чтобы вектора с
# несовместимым «смыслом» не смешивались. Переключение профиля
# делается через переменную окружения EMBEDDING_PROFILE и требует
# повторного индексирования корпуса.
EMBEDDING_PROFILES: dict[str, dict[str, str]] = {
    "multilingual": {
        "label": "intfloat/multilingual-e5-large (ONNX)",
        "path": str(BASE_DIR / "multilingual"),
        "collection": "documents_multilingual",
    },
    "bge": {
        "label": "deepvk/USER-bge-m3 (ONNX)",
        "path": str(BASE_DIR / "user-bge"),
        "collection": "documents_bge",
    },
}


def _bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


class Config:
    """Базовая конфигурация Flask-приложения."""

    SECRET_KEY: str = os.environ.get("SECRET_KEY", "dev-secret-change-me")

    SQLALCHEMY_DATABASE_URI: str = f"sqlite:///{DB_PATH.as_posix()}"
    SQLALCHEMY_TRACK_MODIFICATIONS: bool = False

    UPLOAD_FOLDER: str = str(UPLOADS_DIR)
    # Лимит на ОДИН multipart-запрос. Клиент бьёт большие папки на батчи
    # (см. upload.js), поэтому 1 ГБ хватает с запасом.
    MAX_CONTENT_LENGTH: int = _int("MAX_CONTENT_LENGTH_MB", 1024) * 1024 * 1024
    ALLOWED_EXTENSIONS: set[str] = {"pdf", "docx", "txt"}

    # RAG / эмбеддинги
    EMBEDDING_PROFILE: str = (
        os.environ.get("EMBEDDING_PROFILE", "multilingual").strip().lower()
        or "multilingual"
    )
    # Можно явно перебить путь и имя коллекции через переменные окружения
    # (полезно, если положили модель в нестандартное место).
    EMBEDDING_MODEL_PATH: str = os.environ.get(
        "EMBEDDING_MODEL_PATH",
        EMBEDDING_PROFILES.get(EMBEDDING_PROFILE, EMBEDDING_PROFILES["multilingual"])["path"],
    )
    EMBEDDING_MAX_LENGTH: int = _int("EMBEDDING_MAX_LENGTH", 512)
    EMBEDDING_BATCH_SIZE: int = _int("EMBEDDING_BATCH_SIZE", 16)

    TOP_K: int = _int("TOP_K", 8)
    SIMILARITY_THRESHOLD: float = _float("SIMILARITY_THRESHOLD", 0.35)
    CHUNK_SIZE: int = _int("CHUNK_SIZE", 512)
    CHUNK_OVERLAP: int = _int("CHUNK_OVERLAP", 50)

    CHROMA_DIR: str = str(CHROMA_DIR)
    CHROMA_COLLECTION: str = os.environ.get(
        "CHROMA_COLLECTION",
        EMBEDDING_PROFILES.get(EMBEDDING_PROFILE, EMBEDDING_PROFILES["multilingual"])["collection"],
    )

    EMBEDDING_PROFILES: dict[str, dict[str, str]] = EMBEDDING_PROFILES
    # Корень для внешних (загружаемых через UI) моделей и runtime-состояния.
    MODELS_DIR: str = str(MODELS_DIR)
    LLM_MODELS_DIR: str = str(LLM_MODELS_DIR)
    DATA_DIR: str = str(DATA_DIR)
    # Каталог с копиями утверждённых тестов (*.xlsx + *.meta.json) для импорта без загрузки.
    TEST_LIBRARY_DIR: str = os.environ.get(
        "TEST_LIBRARY_DIR",
        str(TEST_LIBRARY_DIR.resolve()),
    )

    # LLM (Ollama)
    OLLAMA_HOST: str = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    OLLAMA_MODEL: str = os.environ.get("OLLAMA_MODEL", "saiga:latest")
    OLLAMA_TIMEOUT: float = _float("OLLAMA_TIMEOUT", 900.0)
    OLLAMA_FORCE_JSON: bool = _bool("OLLAMA_FORCE_JSON", True)
    OLLAMA_STREAM: bool = _bool("OLLAMA_STREAM", True)
    OLLAMA_KEEP_ALIVE: str = os.environ.get("OLLAMA_KEEP_ALIVE", "30m")
    OLLAMA_WARMUP_ON_START: bool = _bool("OLLAMA_WARMUP_ON_START", True)
    # Размер контекста: переопределяет num_ctx из modelfile (saiga: 8192).
    # 16384 хватает на 8 чанков по 512 токенов + системник + ответ на 20
    # вопросов с цитатами.
    OLLAMA_NUM_CTX: int = _int("OLLAMA_NUM_CTX", 16384)
    # Максимальное число токенов в ответе. -1 = без ограничения (до stop
    # tokens или конца контекста).
    OLLAMA_NUM_PREDICT: int = _int("OLLAMA_NUM_PREDICT", 8192)

    # OCR (опциональный fallback для PDF, где текст лежит картинкой)
    OCR_ENABLED: bool = _bool("OCR_ENABLED", False)
    OCR_LANGUAGES: str = os.environ.get("OCR_LANGUAGES", "rus+eng")
    OCR_DPI: int = _int("OCR_DPI", 200)
    OCR_TESSERACT_CMD: str = os.environ.get("OCR_TESSERACT_CMD", "")
    OCR_POPPLER_PATH: str = os.environ.get("OCR_POPPLER_PATH", "")

    # Агент
    MAX_GENERATION_RETRIES: int = _int("MAX_GENERATION_RETRIES", 3)
    # Сколько раз агент дозапрашивает у LLM недостающие вопросы, если
    # при первой попытке модель сгенерировала меньше N. Каждый
    # continuation — отдельный запрос к LLM.
    MAX_CONTINUATIONS: int = _int("MAX_CONTINUATIONS", 2)
    QUESTIONS_MIN: int = 5
    QUESTIONS_MAX: int = 20
