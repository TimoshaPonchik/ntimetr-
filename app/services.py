"""Фабрики прикладных сервисов: vector store, LLM, RAG-агент.

Сервисы лениво создаются и кэшируются на уровне приложения, чтобы
тяжёлые объекты (модель эмбеддингов, ChromaDB-клиент, HTTP-клиент к
Ollama) поднимались один раз за процесс.
"""
from __future__ import annotations

from typing import Optional

from flask import current_app, has_app_context

from .core.embedding_registry import EmbeddingProfile, EmbeddingRegistry
from .core.llm_client import OllamaClient
from .core.rag_agent import RAGAgent
from .core.vector_store import VectorStore, get_vector_store


def get_registry() -> EmbeddingRegistry:
    """Реестр эмбеддинг-моделей (встроенные + установленные через UI)."""
    reg = current_app.extensions.setdefault("embedding_registry", None)
    if reg is None:
        cfg = current_app.config
        reg = EmbeddingRegistry(
            builtin=cfg.get("EMBEDDING_PROFILES", {}),
            external_root=cfg.get("MODELS_DIR", ""),
            runtime_dir=cfg.get("DATA_DIR", ""),
            default_profile=cfg.get("EMBEDDING_PROFILE", "multilingual"),
        )
        current_app.extensions["embedding_registry"] = reg
    return reg


def get_active_profile() -> EmbeddingProfile:
    """Активный профиль эмбеддингов с учётом runtime-переключения."""
    profile = get_registry().active()
    if profile is None:
        raise RuntimeError(
            "Активный профиль эмбеддингов не найден. "
            "Проверьте папку с моделью или установите её через интерфейс."
        )
    return profile


def get_store() -> VectorStore:
    """Векторное хранилище для активного профиля.

    При переключении профиля в UI этот метод вернёт новую коллекцию
    ChromaDB — без перезапуска процесса.
    """
    cfg = current_app.config
    profile = get_active_profile()
    stores: dict = current_app.extensions.setdefault("rag_stores", {})
    store = stores.get(profile.key)
    if store is None:
        store = get_vector_store(cfg["CHROMA_DIR"], profile.collection)
        stores[profile.key] = store
    return store


def get_llm_client(model_override: Optional[str] = None) -> OllamaClient:
    """Получить кэшированный клиент к Ollama.

    Если ``model_override`` задан и отличается от модели по умолчанию,
    создаётся отдельный клиент (без кэша) — это позволяет конкретной
    сессии теста выбирать модель из списка доступных в Ollama.
    """
    cfg = current_app.config

    if model_override and model_override != cfg.get("OLLAMA_MODEL"):
        return _build_llm(cfg, model=model_override)

    client = current_app.extensions.setdefault("rag_llm", None)
    if client is None:
        client = _build_llm(cfg, model=cfg.get("OLLAMA_MODEL", "saiga:latest"))
        current_app.extensions["rag_llm"] = client
    return client


def _build_llm(cfg, *, model: str) -> OllamaClient:
    return OllamaClient(
        host=cfg.get("OLLAMA_HOST", "http://localhost:11434"),
        model=model,
        timeout=float(cfg.get("OLLAMA_TIMEOUT", 900.0)),
        force_json=bool(cfg.get("OLLAMA_FORCE_JSON", True)),
        stream=bool(cfg.get("OLLAMA_STREAM", True)),
        keep_alive=str(cfg.get("OLLAMA_KEEP_ALIVE", "30m")),
        num_ctx=int(cfg.get("OLLAMA_NUM_CTX", 16384)),
        num_predict=int(cfg.get("OLLAMA_NUM_PREDICT", 8192)),
    )


def get_agent(*, llm_model: Optional[str] = None) -> RAGAgent:
    """RAG-агент, кэшированный по паре (profile_key, llm_model).

    Профиль эмбеддингов учитывается в ключе кэша — после переключения
    из UI старый агент не используется.
    """
    cfg = current_app.config
    profile_key = get_active_profile().key
    llm_key = llm_model or cfg.get("OLLAMA_MODEL", "")
    cache: dict = current_app.extensions.setdefault("rag_agents", {})
    agent = cache.get((profile_key, llm_key))
    if agent is None:
        agent = _build_agent(cfg, llm=get_llm_client(llm_model))
        cache[(profile_key, llm_key)] = agent
    return agent


def invalidate_caches_for_profile_change() -> None:
    """Сбросить кэш store/agent после смены активного профиля."""
    current_app.extensions["rag_stores"] = {}
    current_app.extensions["rag_agents"] = {}


def _build_agent(cfg, *, llm: OllamaClient) -> RAGAgent:
    profile = get_active_profile()
    return RAGAgent(
        vector_store=get_store(),
        llm=llm,
        embedding_model_path=profile.path,
        embedding_batch_size=int(cfg.get("EMBEDDING_BATCH_SIZE", 16)),
        top_k=cfg["TOP_K"],
        similarity_threshold=cfg["SIMILARITY_THRESHOLD"],
        max_retries=cfg["MAX_GENERATION_RETRIES"],
        max_continuations=int(cfg.get("MAX_CONTINUATIONS", 2)),
    )


# ─── Проверки готовности зависимостей ─────────────────────────────


def is_embedding_model_available(profile: Optional[str] = None) -> bool:
    """Доступна ли локальная модель эмбеддингов (активного профиля или указанного)."""
    if not has_app_context():
        return False
    reg = get_registry()
    if profile:
        p = reg.get(profile)
        return bool(p and p.available)
    active = reg.active()
    return bool(active and active.available)


def is_llm_available() -> bool:
    """Доступен ли сервер Ollama и нужная модель."""
    if not has_app_context():
        return False
    try:
        return get_llm_client().is_available()
    except Exception:  # noqa: BLE001
        return False


def list_ollama_models() -> list[str]:
    """Список моделей, известных Ollama (для выпадающего списка в UI)."""
    if not has_app_context():
        return []
    try:
        return get_llm_client().list_models()
    except Exception:  # noqa: BLE001
        return []


def list_embedding_profiles() -> list[dict]:
    """Список профилей эмбеддингов с пометкой «доступен / активен / встроенный»."""
    if not has_app_context():
        return []
    reg = get_registry()
    active_key = reg.get_active_key()
    out: list[dict] = []
    for profile in reg.list_profiles():
        out.append({
            **profile.to_dict(),
            "active": (profile.key == active_key),
        })
    return out
