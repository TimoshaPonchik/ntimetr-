"""Фоновые задачи индексирования документов.

В прототипе используется простой потоковый исполнитель и in-memory
реестр статусов: достаточно для одного-двух пользователей одновременно
и полностью отвечает требованиям прототипа из раздела 2.2 отчёта.
"""
from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class FileProgress:
    file_name: str
    stage: str = "В очереди"
    ratio: float = 0.0
    chunks_count: int = 0
    tokens_estimate: int = 0
    error: Optional[str] = None
    done: bool = False


@dataclass
class IngestJob:
    job_id: str
    files: List[FileProgress] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None
    overall_ratio: float = 0.0
    error: Optional[str] = None
    skipped: List[str] = field(default_factory=list)

    @property
    def done(self) -> bool:
        return self.finished_at is not None

    def to_dict(self) -> dict:
        return {
            "job_id": self.job_id,
            "done": self.done,
            "overall_ratio": round(self.overall_ratio, 3),
            "error": self.error,
            "skipped": list(self.skipped),
            "files": [
                {
                    "file_name": f.file_name,
                    "stage": f.stage,
                    "ratio": round(f.ratio, 3),
                    "chunks_count": f.chunks_count,
                    "tokens_estimate": f.tokens_estimate,
                    "error": f.error,
                    "done": f.done,
                }
                for f in self.files
            ],
        }


class JobRegistry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: Dict[str, IngestJob] = {}

    def create(self, files: List[Path | str]) -> IngestJob:
        job = IngestJob(
            job_id=uuid.uuid4().hex,
            files=[FileProgress(file_name=Path(f).name) for f in files],
        )
        with self._lock:
            self._jobs[job.job_id] = job
        return job

    def get(self, job_id: str) -> Optional[IngestJob]:
        with self._lock:
            return self._jobs.get(job_id)

    def cleanup(self, max_age_seconds: float = 3600.0) -> None:
        cutoff = time.time() - max_age_seconds
        with self._lock:
            stale = [jid for jid, job in self._jobs.items() if job.done and (job.finished_at or 0) < cutoff]
            for jid in stale:
                self._jobs.pop(jid, None)


_registry = JobRegistry()


def get_registry() -> JobRegistry:
    return _registry
