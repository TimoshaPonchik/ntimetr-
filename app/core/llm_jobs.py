"""Фоновые задачи для управления LLM-моделями (pull / create_from_gguf).

Долгие операции с Ollama (скачивание модели из реестра, регистрация
GGUF-файла) могут идти десятки минут, поэтому они запускаются в
отдельном потоке. Прогресс публикуется в общий реестр и
запрашивается фронтендом polling-ом.
"""
from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import dataclass, field, asdict
from typing import Optional


logger = logging.getLogger(__name__)


@dataclass
class LLMJob:
    job_id: str
    kind: str  # "pull" | "create"
    target_name: str
    status: str = "Запуск..."
    ratio: float = 0.0
    done: bool = False
    error: Optional[str] = None
    started_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


class _LLMJobRegistry:
    def __init__(self) -> None:
        self._jobs: dict[str, LLMJob] = {}
        self._lock = threading.Lock()

    def create(self, *, kind: str, target_name: str) -> LLMJob:
        job = LLMJob(job_id=uuid.uuid4().hex[:12], kind=kind, target_name=target_name)
        with self._lock:
            self._jobs[job.job_id] = job
        return job

    def get(self, job_id: str) -> Optional[LLMJob]:
        with self._lock:
            return self._jobs.get(job_id)

    def all(self) -> list[LLMJob]:
        with self._lock:
            return list(self._jobs.values())


_REGISTRY: _LLMJobRegistry | None = None
_REGISTRY_LOCK = threading.Lock()


def get_llm_job_registry() -> _LLMJobRegistry:
    global _REGISTRY
    if _REGISTRY is None:
        with _REGISTRY_LOCK:
            if _REGISTRY is None:
                _REGISTRY = _LLMJobRegistry()
    return _REGISTRY
